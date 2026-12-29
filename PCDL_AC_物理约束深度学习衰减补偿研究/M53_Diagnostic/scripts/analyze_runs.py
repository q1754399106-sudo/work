import numpy as np, sys,json,csv
from pathlib import Path
from scipy.stats import wilcoxon
base=Path(sys.argv[1])
out=Path("results")
out.mkdir(exist_ok=True)
seeds=[61001,61002,61003]
sets=["dev_240","S1_Short_064s","S2_Long_141s","S3_Shifted_026s"]
rng=np.random.default_rng(20261227)
def save(name,rows):
    with (out/(name+".csv")).open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
def read(name):
    return json.loads((base/(name+".json")).read_text(encoding="utf8"))
allrows=[]
grad=[]
means=[]
runs=[]
diffs=[]
for seed in seeds:
    for tag in ["","_StopDecoder"]:
        name=f"M53_QOnly_PhysTime_G{tag}_{seed}"
        report=read(name)
        assert len(report["history"])==22
        values=[e["first_batch_shared_grad_cosine"] for e in report["history"]]
        vv=[v for v in values if v is not None and np.isfinite(v)]
        grad.append(dict(seed=seed,model=tag or "Original",best=report["best_epoch"],valid=len(vv),negative=sum(v<0 for v in vv),mean=np.mean(vv),seconds=report["wall_time_s"]))
save("gradients",grad)
for split in sets:
    a={}
    ids=None
    for seed in seeds:
        for tag in ["","_StopDecoder"]:
            name=f"M53_QOnly_PhysTime_G{tag}_{seed}_{split}"
            data=read(name)["per_section"]
            assert len(data)==(240 if split=="dev_240" else 24)
            current=[x["mother_model_id"] for x in data]
            if ids is None: ids=current
            assert ids==current and len(set(ids))==len(ids)
            rel=read(name+"_relative")["per_section"] if split!="dev_240" else None
            if rel: assert [x["mother_model_id"] for x in rel]==ids
            r=[]
            for i,x in enumerate(data):
                row=dict(beta=x["beta_rmse"],snr=x["snr_full"],absolute=x["tstar_absolute_rmse_ms"],window=x["tstar_window_rmse_ms"],aci=x.get("aci_pred_snr_db"),oracle=x.get("aci_oracle_snr_db"),relbeta=rel[i]["beta_rmse"] if rel else None,relsnr=rel[i]["snr_full"] if rel else None)
                allrows.append(dict(split=split,seed=seed,model=tag or "Original",id=ids[i],**row))
                r.append([v for v in row.values() if v is not None])
            arr=np.array(r)
            assert np.isfinite(arr).all()
            a.setdefault(tag,[]).append(arr)
            runs.append(dict(split=split,seed=seed,model=tag or "Original",**dict(zip(row,arr.mean(0))),**{k:None for k,v in row.items() if v is None}))
    for tag,arr in a.items():
        means.append(dict(split=split,model=tag or "Original",**dict(zip(row,np.mean(arr,axis=(0,1)))),**{k:None for k,v in row.items() if v is None}))
    original,stop=np.array(a[""]),np.array(a["_StopDecoder"])
    checks={"Stop-Orig SNR":stop[:,:,1]-original[:,:,1],"Stop-Orig beta":stop[:,:,0]-original[:,:,0]}
    if split!="dev_240":
        assert np.allclose(original[:,:,5],stop[:,:,5])
        checks.update({"Oracle-Pred ACI":original[:,:,5]-original[:,:,4],"Relative-Orig SNR":original[:,:,7]-original[:,:,1],"Relative-Orig beta":original[:,:,6]-original[:,:,0],"Stop-Orig ACI":stop[:,:,4]-original[:,:,4]})
    for key,delta in checks.items():
        d=delta.mean(0)
        lo,hi=np.percentile(rng.choice(d,(10000,len(d))).mean(1),[2.5,97.5])
        diffs.append(dict(split=split,contrast=key,mean=d.mean(),lo=lo,hi=hi,p=wilcoxon(d).pvalue if d.any() else 1,**dict(zip(map(str,seeds),delta.mean(1)))))
for file,rows in [("summary",means),("paired",diffs),("seeds",runs),("sections",allrows)]: save(file,rows)
print(len(allrows),"validated")
