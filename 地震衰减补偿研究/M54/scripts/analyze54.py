from pathlib import Path
import numpy as np,json,csv,sys
from scipy.stats import wilcoxon
root=Path(sys.argv[1])
cfg=json.loads(Path("config54.json").read_text(encoding="utf8"))
seeds=cfg["training"]["pilot_seeds"]
rng=np.random.default_rng(68001)
out=Path("results")
out.mkdir(exist_ok=True)
def save(file,rows):
    with (out/(file+".csv")).open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
keys=["snr_full","beta_rmse","tstar_absolute_rmse_ms","abs_lag_ms_p95","deep_oob_ratio","mean_l0","snr_deep","snr_shallow","tstar_window_rmse_ms"]
summary,paired,sections,individual=[],[],[],[]
splits=["dev_dev_240"]+[prefix+"_"+x["name"] for prefix in ("old","fresh") for x in cfg["dataset_splits"]["time_ood_scenarios"]]
for split in splits:
    ids=None
    A={}
    for arm in "BGL":
        matrix=[]
        for seed in seeds:
            r=json.loads((root/f"{arm}_{seed}_{split}.json").read_text())
            assert r["relative_input"]==(arm!="B") and r["seed"]==seed
            rows=r["per_section"]
            names=[x["mother_model_id"] for x in rows]
            if ids is None: ids=names
            assert ids==names and len(set(ids))==len(ids)==(240 if split.startswith("dev") else 24)
            m=np.array([[row[k] for k in keys] for row in rows])
            assert np.isfinite(m).all()
            matrix.append(m)
            individual.append(dict(split=split,arm=arm,seed=seed,**dict(zip(keys,m.mean(0)))))
            for row in rows:
                sections.append(dict(split=split,arm=arm,seed=seed,id=row["mother_model_id"],stratum=row["stratum"],**{k:row[k] for k in keys}))
        A[arm]=np.array(matrix)
        summary.append(dict(split=split,arm=arm,**dict(zip(keys,A[arm].mean((0,1))))))
    if split.startswith("dev"):
        print("standard max abs deviation",np.max(abs(A["G"]-A["B"])))
    boot=rng.integers(0,len(ids),size=(10000,len(ids)))
    for a,b in [("G","B"),("L","B"),("L","G")]:
        for j,k in enumerate(keys[:5]):
            raw=A[a][:,:,j]-A[b][:,:,j]
            d=raw.mean(0)
            lo,hi=np.quantile(d[boot].mean(1),[.025,.975])
            paired.append(dict(split=split,contrast=a+"-"+b,metric=k,mean=d.mean(),lo=lo,hi=hi,p=wilcoxon(d).pvalue if d.any() else 1.,**dict(zip(map(str,seeds),raw.mean(1)))))
for name,rows in [("summary",summary),("paired",paired),("sections",sections),("seeds",individual)]:
    save(name,rows)
print(len(sections),"rows verified")
for row in summary:
    if row["split"].startswith("fresh") or row["split"].startswith("dev"):
        print(row["split"],row["arm"],*(round(row[k],5) for k in keys[:5]))
