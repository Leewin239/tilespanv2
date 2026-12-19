"""Fit on complete training steps, never on isolated kernel times."""
from statistics import median, mean
from math import isfinite
from .execution import POLICIES

def geometry(config, seq, tp):
    # Independent of the model family or tokenizer name.
    return dict(tokens=seq,tp=tp,hidden=config.hidden_size,ffn=config.ffn_hidden_size,
                layers=config.num_layers,heads=config.num_attention_heads,
                groups=config.num_query_groups,dim=config.kv_channels,
                qk=config.qk_layernorm,eps=config.layernorm_epsilon)

def blocks(record):
    times=record["ms"]
    order=record["order"][-len(times):]
    modes=set(order)
    n=len(modes)
    if (not n or "span" not in modes or modes-POLICIES.keys() or len(times)%n or
            len(order)!=len(times) or not all(isfinite(x) and x>0 for x in times)):
        raise ValueError("Invalid sample set")
    result=[]
    for start in range(0,len(order),n):
        block=dict(zip(order[start:start+n],times[start:start+n]))
        if set(block)!=modes:
            raise ValueError("Incomplete or duplicate measurement")
        result.append(block)
    return result

def fit(record):
    rows=blocks(record)
    # Last half is only used to veto, never to nominate another candidate.
    if len(rows)<10:
        raise ValueError("At least 10 independent shuffle blocks required")
    train=rows[:len(rows)//2]
    test=rows[len(train):]
    def gain(name,data):
        return [100*(1-r[name]/r["span"]) for r in data]
    ranked=sorted(rows[0],key=lambda k:(-median(gain(k,train)),k))
    best=ranked[0]
    valid=gain(best,test)
    passed=(median(gain(best,train))>=1 and median(valid)>=1
            and sum(v>0 for v in valid)>=0.75*len(valid)
            and mean(r[best] for r in test)<mean(r["span"] for r in test))
    return dict(choice=best if passed else "span",candidate=best,
                train_pct=median(gain(best,train)),holdout_pct=median(valid),
                wins=sum(v>0 for v in valid),n=len(valid))

def lookup(profiles, signature):
    matches=[row for row in profiles if row["geometry"]==signature]
    return matches[0]["choice"] if len(matches)==1 else "span"
