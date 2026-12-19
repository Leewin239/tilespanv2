"""Choose on eight randomized blocks and check the decision on eight more."""
import csv
import json
import sys
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1] / "configs"

def read(path):
    rows = [json.loads(s[7:]) for s in path.read_text(errors="replace").splitlines()
            if s.startswith("RESULT ")]
    assert len(rows) == 1, path
    return rows[0]

def choose(path):
    model = path.stem.split("_")[-2]
    c = json.loads((ROOT / (model + ".json")).read_text())
    d = read(path)
    geo = dict(tokens=d["seq"], tp=d["tp"], hidden=c["hidden_size"],
               ffn=c["intermediate_size"], layers=d["layers"],
               heads=c["num_attention_heads"], groups=c["num_key_value_heads"],
               dim=c.get("head_dim") or c["hidden_size"]//c["num_attention_heads"],
               qk=d["qk"], eps=d["eps"])
    times = d["ms"]
    assert len(times) == 64 and d["direct_calls"] > 0
    pairs = list(zip(d["order"][-len(times):], times))
    blocks = [dict(pairs[i:i+4]) for i in range(0,len(times),4)]
    assert all(set(b)=={"qkv","qproj","join","joinproj"} for b in blocks)
    train, test = blocks[:8], blocks[8:]
    def best(*paths):
        return min(paths,key=lambda p: median(b[p] for b in train))
    ref, new = best("qkv","qproj"), best("join","joinproj")
    def gains(data):
        return [100*(1-b[new]/b[ref]) for b in data]
    fit = median(gains(train))
    held = median(gains(test))
    wins = sum(x>0 for x in gains(test))
    use = fit>=0.5 and held>0 and wins>=5 and mean(b[new]-b[ref] for b in test)<0
    profile = dict(geometry=geo,ag_grid=d.get("ag_grid",132),source=path.name,choice=new if use else ref,
                   candidate=new,reference=ref,train_pct=fit,holdout_pct=held,wins=wins,n=len(test))
    row = dict(model=model,**{k:v for k,v in profile.items() if k!="geometry"})
    for p in ("qkv","qproj","join","joinproj"):
        row[p]=median(b[p] for b in test)
        row[p+"_mean"]=mean(b[p] for b in test)
    # Robust paired summaries for the eight veto blocks. Do not pool different shapes.
    from statistics import quantiles
    q1, _, q3 = quantiles(gains(test),n=4,method="inclusive")
    row.update(q1_pct=q1,q3_pct=q3,mean_pct=mean(gains(test)))
    phases = list(zip(d["order"][-len(times):],d["phases"]))
    timed = [dict(phases[i:i+4]) for i in range(32,64,4)]
    for j,label in enumerate(("forward","backward_sync","adamw")):
        row[label+"_saved_ms"]=median(b[ref][j]-b[new][j] for b in timed)
    return profile,row

if __name__=="__main__":
    folder=Path(sys.argv[1])
    data=[choose(p) for p in sorted(folder.glob("*_screen.log"))]
    assert data and len({str(p["geometry"]) for p,_ in data})==len(data)
    (folder/"profiles.json").write_text(json.dumps([p for p,_ in data],indent=2)+"\n")
    with open(folder/"screen.csv","w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(data[0][1]))
        writer.writeheader()
        writer.writerows(r for _,r in data)
