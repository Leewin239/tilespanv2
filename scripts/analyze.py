import argparse,csv,json,sys,statistics as st

from pathlib import Path
here=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(here/"src"))

from tilescale_threeops.execution import POLICIES
p=argparse.ArgumentParser()
p.add_argument("folder",type=Path)

a=p.parse_args()
rows=[]

for f in sorted(a.folder.glob("*.log")):
    text=f.read_text()
    lines=[l for l in text.splitlines() if l.startswith("RESULT ")]
    if not lines:
        print("Excluded",f.name)
        continue
    d=json.loads(lines[0][7:])
    assert d["changed"] and d["tp"]==2 and text.count("ADAMW_VERIFIED")==2
    n=len(d["ms"])
    order=d["order"][-n:]
    name=f.stem.split("_")[-2]
    c=json.loads((here/"configs"/(name+".json")).read_text())
    assert c["num_hidden_layers"]==d["layers"] and d["eps"]==c["rms_norm_eps"]
    if any(POLICIES[k].fused_qkv for k in order if k in POLICIES):
        assert d["qkv_calls"]==sum(POLICIES[k].fused_qkv for k in d["order"])*d["layers"]
    for k in sorted(set(order)):
        sample=[(t,*ph) for m,t,ph in zip(order,d["ms"],d["phases"]) if m==k]
        times=[x[0] for x in sample]
        vals=[st.median(x) for x in zip(*sample)]
        row=[f.stem,name,k,len(sample),*vals,st.mean(times),st.quantiles(times,n=20,method="inclusive")[-1] if len(times)>1 else times[0]]
        rows.append(row)
        print(name,k,*[round(x,2) for x in row[4:]])
with (a.folder/"summary.csv").open("w",newline="") as out:
    w=csv.writer(out)
    w.writerow("run model path n step_ms forward_ms backward_sync_ms adamw_ms mean_ms p95_ms".split())
    w.writerows(rows)
