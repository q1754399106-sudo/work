import numpy as np,json,csv,sys
from pathlib import Path
from scipy.stats import wilcoxon
base=Path(sys.argv[1])
rng=np.random.default_rng(68057)
out=Path("results")
out.mkdir(exist_ok=True)
keys=["snr","beta","absolute_ms","prefix_ms","window_ms","lag","oob","deep_snr","l0"]
seeds=[61001,61002,61003]
summary,paired,individual,sections=[],[],[],[]
def save(name,rows):
    with (out/(name+".csv")).open("w",encoding="utf-8-sig",newline="") as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
for split in ["dev","standard","prevH","H","newS1","newS2","newS3"]:
    data={}
    ids=None
    for arm in ["E","F75","KD","GT"]:
        byseed=[]
        for seed in seeds:
            r=json.loads((base/"eval"/f"{arm}_{seed}_{split}.json").read_text())
            names=[x["id"] for x in r]
            if ids is None: ids=names
            assert names==ids and len(set(ids))==len(r)==dict(dev=240,standard=120,H=48,prevH=48).get(split,24)
            a=np.array([[x[k] for k in keys] for x in r])
            assert np.isfinite(a).all()
            byseed.append(a)
            individual.append(dict(split=split,arm=arm,seed=seed,**dict(zip(keys,a.mean(0)))))
            sections.extend(dict(split=split,arm=arm,seed=seed,**x) for x in r)
        data[arm]=np.stack(byseed)
        mean=data[arm].mean((0,1))
        summary.append(dict(split=split,arm=arm,**dict(zip(keys,mean))))
        print(split,arm,*np.round(mean[:4],5))
    boot=rng.integers(0,len(ids),size=(10000,len(ids)))
    for x,y in [(u,v) for u in data for v in ("E","F75","GT") if u!=v]:
        for j,k in enumerate(keys):
            delta=(data[x]-data[y])[:,:,j]
            vals=delta.mean(0)
            lo,hi=np.quantile(vals[boot].mean(1),[.025,.975])
            paired.append(dict(split=split,contrast=x+"-"+y,metric=k,mean=vals.mean(),lo=lo,hi=hi,
                p=wilcoxon(vals).pvalue if vals.any() else 1,**dict(zip(map(str,seeds),delta.mean(1)))))
for name,rows in [("summary",summary),("paired",paired),("seeds",individual),("sections",sections)]:
    save(name,rows)
print(len(sections),"rows verified")


for split in ["standard","H","newS1","newS2","newS3","dev","prevH"]:
    delta={r["metric"]:r["mean"] for r in paired if r["split"]==split and r["contrast"]=="KD-E"}
    print(split,"reference thresholds",delta["snr"]>=-.1 and delta["beta"]<=.01)
