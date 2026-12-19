"""Optional Triton prototype. Fuse split, optional QK RMSNorm, and split-half RoPE."""
from functools import wraps
from types import SimpleNamespace
import torch
import triton
import triton.language as tl


@triton.jit
def _post(X, WQ, WK, F, Q, K, V, DX, DW, G:tl.constexpr, R:tl.constexpr,
          D:tl.constexpr, EPS:tl.constexpr, NORM:tl.constexpr, BWD:tl.constexpr):
    p=tl.program_id(0)
    g=p//(R+2)
    h=p%(R+2)
    i=tl.arange(0,D//2)
    b=p*D+i
    o=g*D+i
    if h==R+1:
        if BWD:
            tl.store(DX+b,tl.load(V+o))
            tl.store(DX+b+D//2,tl.load(V+o+D//2))
        else:
            tl.store(V+o,tl.load(X+b))
            tl.store(V+o+D//2,tl.load(X+b+D//2))
    else:
        f=tl.load(F+(g//G)*D+i).to(tl.float32)
        co=tl.cos(f)
        si=tl.sin(f)
        if NORM:
            a=tl.load(X+b).to(tl.float32)
            c=tl.load(X+b+D//2).to(tl.float32)
            r=tl.rsqrt(tl.sum(a*a+c*c,0)*(1.0/D)+EPS)
            if h==R:
                w=tl.load(WK+i).to(tl.float32)
                z=tl.load(WK+i+D//2).to(tl.float32)
            else:
                w=tl.load(WQ+i).to(tl.float32)
                z=tl.load(WQ+i+D//2).to(tl.float32)
        q=(R*g+h)*D+i
        if BWD:
            if h==R:
                u=tl.load(K+o).to(tl.float32)
                v=tl.load(K+o+D//2).to(tl.float32)
            else:
                u=tl.load(Q+q).to(tl.float32)
                v=tl.load(Q+q+D//2).to(tl.float32)
            da=(u*co+v*si).to(tl.bfloat16).to(tl.float32)
            dc=(v*co-u*si).to(tl.bfloat16).to(tl.float32)
            if NORM:
                j=(g*(R+1)+h)*D+i
                tl.store(DW+j,da*a*r)
                tl.store(DW+j+D//2,dc*c*r)
                dot=tl.sum(da*w*a+dc*z*c,0)*(1.0/D)*r*r
                tl.store(DX+b,r*(da*w-a*dot))
                tl.store(DX+b+D//2,r*(dc*z-c*dot))
            else:
                tl.store(DX+b,da)
                tl.store(DX+b+D//2,dc)
        else:
            if NORM:
                t=(a*r*w).to(tl.bfloat16).to(tl.float32)
                s=(c*r*z).to(tl.bfloat16).to(tl.float32)
            else:
                t=tl.load(X+b).to(tl.float32)
                s=tl.load(X+b+D//2).to(tl.float32)
            y=t*co-s*si
            m=s*co+t*si
            if h==R:
                tl.store(K+o,y)
                tl.store(K+o+D//2,m)
            else:
                tl.store(Q+q,y)
                tl.store(Q+q+D//2,m)


class Post(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,wq,wk,f,g,r,d,eps,norm):
        n=x.shape[0]
        q=x.new_empty((n,1,g*r,d))
        k=x.new_empty((n,1,g,d))
        v=torch.empty_like(k)
        ctx.grid=(n*g*(r+2),)
        ctx.spec=(g,r,d,eps,norm)
        _post[ctx.grid](x,wq,wk,f,q,k,v,x,x,*ctx.spec,False,num_warps=1)
        ctx.save_for_backward(x,wq,wk,f)
        return q,k,v

    @staticmethod
    def backward(ctx,q,k,v):
        x,wq,wk,f=ctx.saved_tensors
        g,r,d,eps,norm=ctx.spec
        dx=torch.empty_like(x)
        dw=torch.empty((x.size(0)*g,r+1,d),device=x.device,dtype=torch.float32) if norm else dx
        _post[ctx.grid](x,wq,wk,f,q.contiguous(),k.contiguous(),v.contiguous(),dx,dw,*ctx.spec,True,num_warps=1)
        dq=dk=None
        if norm:
            part=dw.sum(0)
            dq=part[:r].sum(0).to(wq.dtype)
            dk=part[r].to(wk.dtype)
        return dx,dq,dk,None,None,None,None,None,None


def install(sa, execution, length):
    from megatron.core.transformer.attention import apply_rotary_pos_emb
    old, split = sa.forward, sa.get_query_key_value_tensors
    cfg=sa.config
    d=sa.hidden_size_per_attention_head
    g=sa.num_query_groups_per_partition
    heads=sa.num_attention_heads_per_partition
    r=heads//g
    norm=cfg.qk_layernorm
    if (d not in (64,128,256) or r*g!=heads or cfg.rotary_interleaved
        or cfg.layernorm_zero_centered_gamma or cfg.add_qkv_bias or cfg.flash_decode
        or getattr(cfg,"no_rope_freq",None) or getattr(cfg,"qk_l2_norm",False) or getattr(cfg,"rope_scaling",False)):
        return False
    active=None
    checked=False

    def packed(hidden_states, key_value_states=None, *args, **kwargs):
        nonlocal checked
        if active is None:
            return split(hidden_states,key_value_states,*args,**kwargs)
        if key_value_states is not None or args or kwargs:
            raise RuntimeError("Unexpected self attention signature")
        x,_=sa.linear_qkv(hidden_states)
        f=active
        wq,wk=(sa.q_layernorm.weight,sa.k_layernorm.weight) if norm else (None,None)
        if x.shape!=(length,1,g*(r+2)*d) or x.dtype!=torch.bfloat16 or not x.is_contiguous():
            raise ValueError("Incompatible grouped QKV projection")
        args=(wq,wk,f,g,r,d,cfg.layernorm_epsilon,norm)
        if not checked:
            if norm and not all(w.shape==(d,) and w.is_contiguous() for w in (wq,wk)):
                raise ValueError("Incompatible QK RMSNorm weights")
            if not torch.equal(f[...,:d//2],f[...,d//2:]):
                raise ValueError("Expected duplicated split-half RoPE frequencies")
            inp=x.detach().requires_grad_()
            proxy=SimpleNamespace(linear_qkv=lambda _: (inp,None),num_query_groups_per_partition=g,
                num_attention_heads_per_partition=heads,hidden_size_per_attention_head=d,
                q_layernorm=sa.q_layernorm,k_layernorm=sa.k_layernorm,config=cfg)
            q,k,v=split.__func__(proxy,hidden_states,None)
            def rope(t):
                return apply_rotary_pos_emb(t,f,config=cfg,cu_seqlens=None,cp_group=sa.model_comm_pgs.cp)
            ref=(rope(q),rope(k),v)
            out=Post.apply(inp,*args)
            gen=torch.Generator(device=x.device).manual_seed(748+sa.layer_number)
            grad=tuple(torch.randn(z.shape,device=x.device,dtype=x.dtype,generator=gen) for z in ref)
            def check(z):
                return z+torch.autograd.grad(z,(inp,wq,wk) if norm else (inp,),grad)
            diff=[float((u.float()-v.float()).norm()/v.float().norm().clamp_min(1e-9)) for u,v in zip(check(out),check(ref))]
            print("QCHECK",torch.distributed.get_rank(),sa.layer_number,diff,flush=True)
            if not all(x<0.01 for x in diff[:3]) or not all(x<0.025 for x in diff[3:]):
                raise RuntimeError(f"QKV mismatch {diff}")
            checked=True
        execution.qkv_calls+=1
        return Post.apply(x,*args)

    @wraps(old)
    def forward(*args,**kw):
        nonlocal active
        if (not execution.policy.fused_qkv or not sa.training or not torch.is_grad_enabled()
            or len(args)>2 or any(kw.get(k) is not None for k in
                ("inference_context","inference_params","packed_seq_params","key_value_states",
                 "rotary_pos_cos","rotary_pos_sin"))):
            return old(*args,**kw)
        f=kw.get("rotary_pos_emb")
        if isinstance(f,tuple) and len(f)==2 and f[0] is f[1]:
            f=f[0]
        if (not torch.is_tensor(f) or f.shape!=(length,1,1,d) or f.requires_grad
            or not f.is_contiguous() or not f.is_cuda):
            return old(*args,**kw)
        if active is not None:
            raise RuntimeError("Reentrant attention")
        active=f
        kw["rotary_pos_emb"]=None
        try:
            return old(*args,**kw)
        finally:
            active=None

    sa.forward=forward
    sa.get_query_key_value_tensors=packed
    return True
