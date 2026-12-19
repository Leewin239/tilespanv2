import argparse,signal,json,torch,os
from pathlib import Path
from contextlib import ExitStack
from safetensors import safe_open

@torch.no_grad()
def load(model,c,rank,tp):
    seen=set()
    llama=c.model_type=='llama'
    if llama:
        L=Path(os.environ["LLAMA_CHECKPOINT"])
    else:
        Q=Path(os.environ["QWEN_ROOT"])
    with ExitStack() as stack:
        if llama:
            from megatron.core.transformer.enums import AttnBackend
            from megatron.core.enums import ModelType
            torch.serialization.add_safe_globals([argparse.Namespace,signal.Signals,AttnBackend,ModelType])
            checkpoint=torch.load(L,mmap=True,weights_only=True,map_location='cpu')
            state=checkpoint['model']
            keys={k for k in state if not k.endswith('_extra_state')}
            print('SOURCE',L,'rope_meta',checkpoint['args'].rotary_base,'effective',c.rope_theta,flush=True)
        else:
            if (Q/'model.safetensors.index.json').exists():
                index=json.loads((Q/'model.safetensors.index.json').read_text())['weight_map']
            else:
                with safe_open(str(Q/'model.safetensors'),framework='pt',device='cpu') as single:
                    index={k:'model.safetensors' for k in single.keys()}
            files={f:stack.enter_context(safe_open(str(Q/f),framework='pt',device='cpu')) for f in set(index.values())}
            keys=set(index)
            print('SOURCE',Q,flush=True)
        def get(k):
            assert k not in seen,k
            seen.add(k)
            return state[k] if llama else files[index[k]].get_tensor(k)
        def shard(t,dim=0):
            assert t.size(dim)%tp==0
            return t.chunk(tp,dim=dim)[rank]
        def lookup(k):
            if llama:
                t=get(k)
                if k.endswith(('linear_proj.weight','linear_fc2.weight')): return shard(t,1)
                if k.endswith('linear_fc1.weight'): return torch.cat([shard(x) for x in t.chunk(2)])
                return t if t.ndim==1 else shard(t)
            if k=='embedding.word_embeddings.weight': return shard(get('model.embed_tokens.weight'))
            if k=='output_layer.weight': return shard(get('lm_head.weight'))
            if k=='decoder.final_layernorm.weight': return get('model.norm.weight')
            _,_,idx,name=k.split('.',3)
            base=f'model.layers.{idx}.'
            if name=='self_attention.linear_qkv.weight':
                q,k1,v=[shard(get(base+'self_attn.'+x+'_proj.weight')) for x in 'qkv']
                g=c.num_key_value_heads//tp
                return torch.cat([x.reshape(g,-1,c.hidden_size) for x in (q,k1,v)],dim=1).reshape(-1,c.hidden_size)
            if name=='mlp.linear_fc1.weight':
                return torch.cat([shard(get(base+'mlp.'+x+'_proj.weight')) for x in ('gate','up')])
            if name=='self_attention.linear_proj.weight': return shard(get(base+'self_attn.o_proj.weight'),1)
            if name=='mlp.linear_fc2.weight': return shard(get(base+'mlp.down_proj.weight'),1)
            return get(base+{'self_attention.linear_qkv.layer_norm_weight':'input_layernorm.weight',
                'self_attention.q_layernorm.weight':'self_attn.q_norm.weight',
                'self_attention.k_layernorm.weight':'self_attn.k_norm.weight',
                'mlp.linear_fc1.layer_norm_weight':'post_attention_layernorm.weight'}[name])
        count=0
        for k,p in model.named_parameters():
            t=lookup(k)
            if t.shape!=p.shape or t.dtype!=p.dtype: raise ValueError((k,t.shape,p.shape,t.dtype,p.dtype))
            p.copy_(t)
            if not torch.equal(p.flatten()[:128].cpu(),t[:1].reshape(-1)[:128] if t.ndim>1 else t[:128]):
                raise ValueError(k)
            count+=p.numel()
        if c.tie_word_embeddings and "lm_head.weight" in keys-seen:
            other=get("lm_head.weight")
            if not torch.equal(other,files[index["model.embed_tokens.weight"]].get_tensor("model.embed_tokens.weight")):
                raise ValueError("Inconsistent tied weights")
        if keys!=seen: raise ValueError(sorted(keys-seen)[:8])
        print('LOADED',rank,len(seen),'source tensors',count,'parameters',flush=True)

class MasterAdamW:
    """FP32 masters and moments. Bound the size of temporary FP32 gradients."""
    def __init__(self,model):
        self.model=model
        self.buckets=[]
        for decay in (True,False):
            group=[]
            size=0
            for w in model.parameters():
                if (w.ndim>1)!=decay: continue
                group.append(w)
                size+=w.numel()
                if size>=120_000_000:
                    self.add(group,decay)
                    group=[]
                    size=0
            if group: self.add(group,decay)
    def add(self,group,decay):
        masters=[p.detach().float() for p in group]
        opt=torch.optim.AdamW(masters,lr=1e-5,betas=(0.9,0.95),eps=1e-8,weight_decay=0.1 if decay else 0.,fused=True)
        self.buckets.append((group,masters,opt))
    def zero_grad(self,set_to_none=True):
        self.model.zero_grad(set_to_none=set_to_none)
    @torch.no_grad()
    def step(self):
        for group,masters,opt in self.buckets:
            for p,m in zip(group,masters):
                m.grad=p.grad.float()
                p.grad=None
            opt.step()
            opt.zero_grad(set_to_none=True)
            torch._foreach_copy_(group,masters)
    def check(self,n):
        for group,masters,opt in self.buckets:
            for m in masters:
                assert opt.state[m]['step'].item()==n
                assert opt.state[m]['exp_avg_sq'].dtype==torch.float32
        print('ADAMW_VERIFIED',n,flush=True)
