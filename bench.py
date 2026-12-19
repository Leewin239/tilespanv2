"""One fixed geometry per process. Full Megatron-Core GPT, TP2/SP, no DDP."""
import argparse, json, os, sys, time, statistics
from pathlib import Path
from types import SimpleNamespace
import torch
import torch.distributed as dist
sys.path.extend(filter(None, os.environ.get("TILESCALE_PYTHON_PATH", "").split(os.pathsep)))
from megatron.core import parallel_state as ps, tensor_parallel as tp
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_with_transformer_engine_spec
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.transformer.transformer_config import TransformerConfig

p = argparse.ArgumentParser()
p.add_argument("config")
p.add_argument("mode", choices=["join","joinproj","auto","baseline","span","native","screen","proj","dx","both","all","qkv","qdx","qproj"])
p.add_argument("--seq",type=int,default=4096)
p.add_argument("--layers",type=int)
p.add_argument("--steps",type=int,default=12)
p.add_argument("--warm",type=int,default=4)
p.add_argument("--profiles",default="configs/profiles.json")
p.add_argument("--paths",default="qkv,qproj,join,joinproj")
p.add_argument("--ag-grid",type=int,choices=[116,132])
p.add_argument("--seed",type=int,default=215)
a = p.parse_args()
Path("logs").mkdir(exist_ok=True)
c = SimpleNamespace(**json.loads(Path(a.config).read_text()))
qk = getattr(c,"qk_layernorm",c.model_type=="qwen3")
if (c.model_type not in ("llama","qwen3") or c.hidden_act!="silu"
    or getattr(c,"attention_bias",False) or getattr(c,"mlp_bias",False)
    or getattr(c,"rope_scaling",None) or getattr(c,"use_sliding_window",False)
    or a.seq>c.max_position_embeddings or c.num_key_value_heads%2 or c.vocab_size%2
    or c.num_attention_heads%c.num_key_value_heads):
    raise ValueError("Expected dense full-attention SwiGLU GPT with unscaled RoPE and TP2 GQA")
rank=int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(rank)
dist.init_process_group("nccl")
tp_size=dist.get_world_size()
assert tp_size==2 or (tp_size==1 and a.mode=="native")
ps.initialize_model_parallel(tensor_model_parallel_size=tp_size)
torch.manual_seed(1234)
tp.model_parallel_cuda_manual_seed(1234)
cfg=TransformerConfig(num_layers=a.layers or c.num_hidden_layers, hidden_size=c.hidden_size,
    ffn_hidden_size=c.intermediate_size,num_attention_heads=c.num_attention_heads,
    num_query_groups=c.num_key_value_heads,kv_channels=getattr(c,"head_dim",c.hidden_size//c.num_attention_heads),
    tensor_model_parallel_size=tp_size,sequence_parallel=tp_size>1, params_dtype=torch.bfloat16,bf16=True,
    add_bias_linear=False,gated_linear_unit=True,activation_func=torch.nn.functional.silu,
    hidden_dropout=0.,attention_dropout=0.,normalization="RMSNorm",layernorm_epsilon=c.rms_norm_eps,
    qk_layernorm=qk,gradient_accumulation_fusion=False,bias_activation_fusion=False)
model=GPTModel(config=cfg,transformer_layer_spec=get_gpt_layer_with_transformer_engine_spec(qk_layernorm=qk),
    vocab_size=c.vocab_size,max_sequence_length=c.max_position_embeddings,
    share_embeddings_and_output_weights=c.tie_word_embeddings,position_embedding_type="rope",
    rotary_base=int(c.rope_theta)).cuda().bfloat16().train()
from weights import load,MasterAdamW
load(model,c,rank,tp_size)
from tilescale_threeops.execution import Execution,schedule,POLICIES
auto=a.mode=="auto"
if auto:
    from tilescale_threeops.select_policy import lookup,geometry
    profile_file=Path(a.profiles)
    profiles=json.loads(profile_file.read_text())
    a.mode=lookup(profiles,geometry(cfg,a.seq,tp_size))
    print("AUTO",a.mode,flush=True)
modes=a.paths.split(",") if a.mode=="screen" else [a.mode]
order=[modes[i%len(modes)] for i in range(a.warm)]+schedule(modes,a.steps,a.seed)
execution=Execution(enable_qkv=any(POLICIES[k].fused_qkv for k in modes if k in POLICIES))
buffers=[]
if a.mode!="native":
    from tilescale_threeops.adapter import install

    plan=json.loads(Path("configs/anchor.json").read_text())
    plan["upstream_root"]=str(Path(os.environ.get("TILESCALE_ROOT") or plan["upstream_root"]).resolve())
    if auto:
        matches=[p for p in profiles if p["geometry"]==geometry(cfg,a.seq,tp_size)]
        if len(matches)==1: a.ag_grid=matches[0].get("ag_grid",132)
    if a.ag_grid: plan["ag_grid"]=a.ag_grid
    if a.mode=="baseline":
        plan={k:plan[k] for k in ("schema","baseline","upstream_root","plans","programs")}
    path=Path("logs")/(os.environ["TORCHELASTIC_RUN_ID"]+".json")
    if not rank: path.write_text(json.dumps(plan))
    dist.barrier()
    os.environ["TILESPAN_TRAIN_PLAN"]=str(path)
    if auto:
        from tilescale_threeops.adapter import install_auto
        buffers,execution=install_auto(model,a.seq,profiles)
    else:
        buffers=install(model,a.seq,execution=execution)
opt=MasterAdamW(model) if tp_size==2 else torch.optim.AdamW([dict(params=[w for w in model.parameters() if w.ndim>1],weight_decay=0.1),dict(params=[w for w in model.parameters() if w.ndim==1],weight_decay=0.)],lr=1e-5,betas=(0.9,0.95),fused=True)
probe=model.decoder.layers[0].mlp.linear_fc2.weight
initial=probe[:64].detach().clone()
events=[torch.cuda.Event(enable_timing=True) for _ in range(4)]
phases=[]
pos=torch.arange(a.seq,device="cuda")[None]
tokens=torch.randint(c.vocab_size,(a.steps+a.warm,a.seq+1),generator=torch.Generator().manual_seed(77)).cuda()
times=[]
losses=[]
for i,b in enumerate(tokens):
    if order[i] in POLICIES: execution.select(order[i])
    direct_before=execution.direct_calls
    before=(execution.native_calls,execution.scatter_calls,execution.qkv_calls)
    dist.barrier()
    torch.cuda.synchronize()
    t=time.perf_counter()
    opt.zero_grad(set_to_none=True)
    events[0].record()
    loss=model(b[None,:-1],pos,None,labels=b[None,1:]).float().mean()
    events[1].record()
    loss.backward()
    grads=[w.grad for w in model.parameters() if getattr(w,"sequence_parallel",False) and w.grad is not None]
    if grads:
        flat=torch._utils._flatten_dense_tensors(grads)
        dist.all_reduce(flat)
        torch._foreach_copy_(grads,torch._utils._unflatten_dense_tensors(flat,grads))
    events[2].record()
    opt.step()
    events[3].record()
    torch.cuda.synchronize()
    elapsed=torch.tensor((time.perf_counter()-t)*1000,device="cuda")
    dist.all_reduce(elapsed,op=dist.ReduceOp.MAX)
    if not torch.isfinite(loss): raise RuntimeError("nonfinite loss")
    if i>=a.warm: times.append(elapsed.item())
    if i>=a.warm: phases.append([x.elapsed_time(y) for x,y in zip(events,events[1:])])
    if i>=a.warm and order[i] in POLICIES:
        assert execution.direct_calls-direct_before==cfg.num_layers*execution.policy.joined
        assert execution.qkv_calls-before[2]==cfg.num_layers*execution.policy.fused_qkv, (order[i],execution.qkv_calls,before)
        assert execution.native_calls-before[0]==cfg.num_layers*execution.policy.native_projection
        assert execution.scatter_calls-before[1]==cfg.num_layers*execution.policy.overlap_dx
    losses.append(loss.item())
    if not rank: print("STEP",i,order[i],elapsed.item(),loss.item(),flush=True)
if a.mode!="native":
    assert len(buffers)==cfg.num_layers and all(h.mlp_generation>=len(tokens) and h.projection_calls>=sum(not POLICIES.get(k,POLICIES["span"]).native_projection for k in order) for h in buffers)
    if a.mode!="baseline":
        joined=sum(POLICIES[k].joined for k in order)
        for h in buffers:
            if joined: assert h.forward_graphs["joined"].calls >= joined
            if joined<len(tokens): assert min(h.forward_graphs[k].calls for k in ("ag","rs")) >= len(tokens)-joined
changed=int((probe[:64]!=initial).sum())
assert changed>0
if tp_size==2: opt.check(len(tokens))
else: assert all(v["step"].item()==len(tokens) for v in opt.state.values())
if not rank:
    print("RESULT",json.dumps(dict(ag_grid=a.ag_grid or 132,direct_calls=execution.direct_calls,qkv_calls=execution.qkv_calls,overlap_calls=execution.scatter_calls,native_calls=execution.native_calls,order=order,seed=a.seed,tp=tp_size,changed=changed,phases=phases,model=c.model_type,mode=a.mode,layers=cfg.num_layers,seq=a.seq,
        qk=qk,eps=c.rms_norm_eps,ms=times,median=statistics.median(times),mean=statistics.mean(times),
        loss=losses,allocated=torch.cuda.max_memory_allocated(),buffers=len(buffers),calls=[[h.mlp_generation,h.projection_calls] for h in buffers])),flush=True)
dist.barrier()
torch.cuda.synchronize()
for h in reversed(buffers): h.close()
dist.destroy_process_group()
