"""Bind the same TileSpan policy to dense Megatron-Core TE decoders."""
from types import SimpleNamespace
from dataclasses import dataclass
import os


@dataclass(frozen=True)
class Geometry:
    tokens: int
    hidden: int
    ffn: int
    layers: int
    tp: int
    proj: int = 0

    def __post_init__(self):
        if self.tp != 2 or min(self.tokens,self.hidden,self.ffn,self.layers) <= 0:
            raise ValueError("Expected positive dimensions and TP2")
        if self.tokens % 512 or self.hidden % 256 or self.ffn % 512:
            raise ValueError("Unaligned token, hidden or FFN dimension")
        if self.proj and (self.proj < 0 or self.proj % 128):
            raise ValueError("Unaligned attention projection")
        if self.hidden > 8192:
            raise ValueError("RMSNorm shared-memory limit")

    def kernels(self):
        m, h, f = self.tokens, self.hidden, self.ffn
        return {"ag": (m, 2*f, h), "rs": (m, h, f), "ar": (m, h, (self.proj or h)//self.tp)}

    def weights(self):
        h, f = self.hidden, self.ffn
        return ((2*f//self.tp, h), (h, f//self.tp), (h, (self.proj or h)//self.tp))


def install(model, seq_length, *, micro_batch_size=1, global_batch_size=1, checks=True, execution=None):
    """Install once on an unwrapped GPTModel before DDP or graph capture.

    Set TILESPAN_TRAIN_PLAN before calling. Keep a single microbatch in flight.
    Return the live list of lazily allocated buffers, to close in reverse order.
    """
    import torch
    from .config import PathConfig
    from .megatron import install_layer
    cfg = model.config
    layers = list(model.decoder.layers)
    geom = Geometry(seq_length, cfg.hidden_size, cfg.ffn_hidden_size,
                    cfg.num_layers, cfg.tensor_model_parallel_size, cfg.num_attention_heads * cfg.kv_channels)
    if not os.environ.get("TILESPAN_TRAIN_PLAN"):
        raise ValueError("Select an explicit baseline or TileSpan policy")
    if (len(layers) != geom.layers or cfg.num_moe_experts or cfg.fp8
            or cfg.pipeline_model_parallel_size != 1 or cfg.context_parallel_size != 1
            or not cfg.gated_linear_unit or cfg.activation_func is not torch.nn.functional.silu
            or cfg.num_attention_heads % geom.tp):
        raise ValueError("Expected full dense SwiGLU decoder with TP-aligned heads")
    for layer in layers:
        if getattr(layer,"_tilespan_installed",False):
            raise ValueError("Already installed")
        weights = (layer.mlp.linear_fc1.weight, layer.mlp.linear_fc2.weight,
                   layer.self_attention.linear_proj.weight)
        if tuple(tuple(w.shape) for w in weights) != geom.weights() or not all(
            w.dtype == torch.bfloat16 and w.is_cuda and w.is_contiguous() for w in weights
        ):
            raise ValueError(f"Incompatible linear weights at layer {layer.layer_number}")
    args = SimpleNamespace(**{**vars(cfg), "seq_length":seq_length,
        "transformer_impl":"transformer_engine", "swiglu":True,
        "micro_batch_size":micro_batch_size, "global_batch_size":global_batch_size})
    from .execution import Execution
    execution = execution or Execution()
    buffers = []
    for i, layer in enumerate(layers):
        install_layer(layer, PathConfig(), buffers, args=args, execution=execution,
                      checks=checks and i==0, layer_count=geom.layers)
        if execution.enable_qkv:
            from .postq import install as install_postq
            install_postq(layer.self_attention, execution, seq_length)
        layer._tilespan_installed=True
    return buffers



def install_auto(model, seq_length, profiles, **kwargs):
    """Apply profiles from analyze.py only on matching TP2/H100 training shapes.

    Each rank must install the same policy before the first microbatch.
    Unmeasured eligible shapes use the original TileSpan path.
    """
    import torch.distributed as dist
    from .execution import Execution
    from .select_policy import geometry, lookup
    cfg = model.config
    key = geometry(cfg, seq_length, cfg.tensor_model_parallel_size)
    choice = lookup(profiles, key)
    choices = [None] * dist.get_world_size()
    dist.all_gather_object(choices, (choice,key))
    if any(item != (choice,key) for item in choices):
        raise ValueError("Ranks disagree on geometry or execution policy")
    execution = Execution(choice)
    buffers = install(model, seq_length, execution=execution, **kwargs)
    return buffers, execution
