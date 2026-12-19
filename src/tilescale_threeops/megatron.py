"""Install the retained paths on dense Megatron-Core TransformerLayer objects."""

from functools import wraps
import json
import os
import torch
import torch.distributed as dist
from megatron.core import parallel_state
from megatron.core.utils import make_viewless_tensor

from transformer_engine.pytorch.module.rmsnorm import _RMSNorm

from .autograd import MLPFunction, ProjectionFunction, ResidualNormFunction
from .training_plan import load_training_payload
from .runtime import LayerBuffers


def te_rmsnorm(x, fc1):
    return _RMSNorm.apply(
        x.contiguous(),
        fc1.layer_norm_weight,
        fc1.eps,
        fc1.fwd_ln_sm_margin,
        fc1.bwd_ln_sm_margin,
        fc1.inf_ln_sm_margin,
        fc1.zero_centered_gamma,
        torch.is_grad_enabled(),
        x.dtype,
    )


def install_layer(layer, config, shared_buffers, *, checks=True, args, execution, layer_count):
    P = args.num_attention_heads * args.kv_channels
    M, H, F = args.seq_length, args.hidden_size, args.ffn_hidden_size
    group = parallel_state.get_tensor_model_parallel_group()
    rank, ranks = dist.get_rank(group), dist.get_world_size(group)
    if (
        ranks != 2
        or dist.get_world_size() != 2
        or rank != torch.cuda.current_device()
        or args.transformer_impl != "transformer_engine"
        or not args.sequence_parallel
        or not args.swiglu
        or not args.bf16
        or args.normalization != "RMSNorm"
        or args.micro_batch_size != 1
        or args.global_batch_size != 1
        or args.hidden_dropout
        or args.attention_dropout
        or args.recompute_granularity is not None
        or args.gradient_accumulation_fusion
        or args.add_bias_linear
        or M % 512 or H % 256 or F % 512 or min(M,H,F) <= 0
    ):
        raise ValueError("Expected the validated tile-aligned TP2/SP BF16 single-microbatch workload")
    device = torch.cuda.get_device_properties(rank)
    if device.major < 9 or device.multi_processor_count != 132:
        raise ValueError("This release validates H100 with 132 SMs")
    fc1, fc2 = layer.mlp.linear_fc1, layer.mlp.linear_fc2


    proj = layer.self_attention.linear_proj
    if (
        fc1.weight.shape != (F, H)
        or fc2.weight.shape != (H, F // ranks)
        or proj.weight.shape != (H, P // ranks)
        or fc1.eps != args.layernorm_epsilon
        or fc1.zero_centered_gamma
        or isinstance(layer.self_attn_bda, torch.nn.Module)
    ):
        raise ValueError("Expected bias-free SwiGLU weights and functional residual addition")
    native_mlp, native_projection, native_bda = (
        layer._forward_mlp,
        proj.forward,
        layer.self_attn_bda,
    )
    h = None
    pending_mlp, pending_proj, pending_norm = checks, checks, checks
    pending_joined = checks
    cached_norm = None

    def get_buffers():
        nonlocal h
        if h is None:
            owner = shared_buffers[0] if shared_buffers else None
            h = LayerBuffers(rank, ranks, group, config, owner, layer_count, (M, H, F, P))
            h.execution = execution
            h.layer_number = layer.layer_number
            h.label_launches(layer.layer_number)
            shared_buffers.append(h)
            if rank == 0:
                print(f"TILELANG_THREEOP_ABLATION mode={config.name} joint_rs=0", flush=True)
                print(
                    f"TILELANG_MLP layer={layer.layer_number} tokens={M} tp=2 "
                    f"ag_grid={h.ag_grid_ctas} rs_grid={h.rs_grid_ctas} ag_comm={h.ag_comm_ctas} "
                    f"native_qkv=1 proj_grid={h.ar_grid_ctas} "
                    f"retain_input={int(h.retain_input)}",
                    flush=True,
                )
        return h

    def check(label, native, replacement, x, weights):
        if h is not None and h.forward_graph_enabled:
            from .forward_graph import quiesce
            quiesce(h)
        probe = x.detach().clone().requires_grad_(True)
        expected = native(probe)
        upstream = torch.randn(
            expected.shape,
            device=x.device,
            dtype=x.dtype,
            generator=torch.Generator(device=x.device).manual_seed(101 + rank),
        )
        expected_grad = torch.autograd.grad(expected, (probe, *weights), upstream)
        if h is not None and h.forward_graph_enabled:
            quiesce(h)
        graph_check = h is not None and h.forward_graph_enabled and label == "MLP"
        if graph_check:
            # Capture on a different input so the checked call must refresh
            # dynamic inputs and replay the actual computation.
            replacement(-probe)
        static_check = (h is not None and h.component_metadata
                        and h.component_metadata["ag"].get("launch_policy") == "guarded_static")
        if static_check:
            # The initial call intentionally uses normal backend validation.
            # Bind it before the reference comparison, so the checked output
            # and gradients really exercise the new invocation path.
            replacement(probe)
            before = {op: getattr(h, op).fast_calls for op in ("ag", "rs", "ar")}
        actual = replacement(probe)
        actual_grad = torch.autograd.grad(actual, (probe, *weights), upstream)
        errors = torch.stack(
            [
                (a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12)
                for a, b in zip((actual, *actual_grad), (expected, *expected_grad))
            ]
        ).nan_to_num(nan=float("inf"), posinf=float("inf"), neginf=float("inf"))
        dist.all_reduce(errors, op=dist.ReduceOp.MAX, group=group)
        if rank == 0:
            print(
                f"TILELANG_{label}_CHECK layer={layer.layer_number} relative_errors={errors.tolist()}",
                flush=True,
            )
        if errors[0] > 0.03 or (errors[1:] > 0.1).any():
            raise RuntimeError(f"{label} output/gradient reference check failed")
        if graph_check and rank == 0:
            print("TILESPAN_GRAPH_CHECK " + json.dumps({"layer": layer.layer_number,
                  "input_refresh": True, "output_and_gradients": True}), flush=True)
        if static_check:
            used = {op for op in before if getattr(h, op).fast_calls > before[op]}
            if used != {"MLP": {"ag", "rs"}, "PROJ": {"ar"}}[label]:
                raise RuntimeError("reference check did not exercise the expected static launches")
            if rank == 0:
                print("TILESPAN_STATIC_CHECK " + json.dumps({"layer": layer.layer_number,
                      "label": label, "operators": sorted(used)}), flush=True)

    def eligible(x, rows):
        return (
            layer.training
            and x.shape == (rows, 1, H if rows == M // ranks else P // ranks)
            and x.dtype == torch.bfloat16
        )

    def run_mlp(x):
        nonlocal cached_norm
        residual = x.reshape(-1, H).contiguous()
        if cached_norm is not None and cached_norm[0] is x:
            normed = cached_norm[1]
            cached_norm = None
        else:
            normed = te_rmsnorm(x, fc1)
        output = MLPFunction.apply(
            normed.reshape_as(residual).contiguous(),
            residual,
            fc1.weight,
            fc2.weight,
            get_buffers(),
        ).view_as(x)
        return make_viewless_tensor(inp=output, requires_grad=output.requires_grad, keep_graph=True)

    @wraps(native_mlp)
    def forward_mlp(x, inference_context=None):
        nonlocal pending_mlp, pending_joined
        if inference_context is not None or not eligible(x, M // ranks):
            return native_mlp(x, inference_context)
        get_buffers()
        if pending_mlp or (pending_joined and execution.policy.joined):
            if execution.policy.joined:
                pending_joined = False
            check("MLP", native_mlp, run_mlp, x, (fc1.weight, fc2.weight, fc1.layer_norm_weight))
            pending_mlp = False
        return run_mlp(x)

    def run_projection(x):
        return ProjectionFunction.apply(
            x.reshape(-1, P // ranks).contiguous(), proj.weight, get_buffers()
        ).view(-1, 1, H)

    @wraps(native_projection)
    def forward_projection(x, *args, **kwargs):
        nonlocal pending_proj
        if args or kwargs or not eligible(x, M):
            return native_projection(x, *args, **kwargs)
        get_buffers()
        if pending_proj:
            check("PROJ", lambda x: native_projection(x)[0], run_projection, x, (proj.weight,))
            pending_proj = False
        if execution.policy.native_projection:
            execution.native_calls += 1
            return native_projection(x)
        return run_projection(x), None

    def residual_factory(training, use_fusion):
        native_add = native_bda(training, use_fusion)

        def add_and_norm(attention, residual, dropout):
            nonlocal cached_norm, pending_norm
            projected, bias = attention
            if not training or dropout or bias is not None or not eligible(residual, M // ranks):
                return native_add(attention, residual, dropout)
            if cached_norm is not None:
                raise RuntimeError("Unconsumed attention normalization")
            inputs = projected.reshape(-1, H), residual.reshape(-1, H), fc1.layer_norm_weight
            targets = None
            if h is not None and execution.policy.joined and "joined" in h.forward_graphs:
                targets = (h.forward_graphs["joined"].inputs[0], h.forward_graphs["rs"].inputs[2])
                execution.direct_calls += 1
            combined, normed = ResidualNormFunction.apply(*inputs, fc1.eps, targets)
            combined, normed = combined.view_as(residual), normed.view_as(residual)
            if pending_norm:
                p = projected.detach().requires_grad_(True)
                r = residual.detach().requires_grad_(True)
                expected = native_add((p, None), r, dropout)
                expected_norm = te_rmsnorm(expected, fc1)
                torch.testing.assert_close(combined, expected, atol=0.0078125, rtol=0.02)
                torch.testing.assert_close(normed, expected_norm, atol=0.015625, rtol=0.04)
                actual = ResidualNormFunction.apply(
                    p.reshape(-1, H), r.reshape(-1, H), fc1.layer_norm_weight, fc1.eps
                )
                upstream = tuple(torch.cos(value.detach()) for value in (expected, expected_norm))
                reference_grad = torch.autograd.grad(
                    (expected, expected_norm), (p, r, fc1.layer_norm_weight), upstream
                )
                actual_grad = torch.autograd.grad(
                    actual,
                    (p, r, fc1.layer_norm_weight),
                    tuple(g.reshape(-1, H) for g in upstream),
                )
                errors = [
                    (a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12)
                    for a, b in zip(actual_grad, reference_grad)
                ]
                if not all(torch.isfinite(e) and e <= 0.02 for e in errors):
                    raise RuntimeError(f"Residual/norm gradient mismatch {errors}")
                if rank == 0:
                    print(
                        f"TILELANG_RESNORM_CHECK layer={layer.layer_number} relative_errors={[e.item() for e in errors]}",
                        flush=True,
                    )
                pending_norm = False
            cached_norm = combined, normed
            return combined

        return add_and_norm

    layer._forward_mlp = forward_mlp
    proj.forward = forward_projection
    plan_path = os.environ.get("TILESPAN_TRAIN_PLAN")
    fuse_residual_norm = bool(plan_path and load_training_payload(plan_path).get("fuse_residual_norm", False))

    if config.ar or fuse_residual_norm:
        layer.self_attn_bda = residual_factory
