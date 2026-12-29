from setup56 import *
from m53_train import build_m53_model,compute_multiband_features_torch,evaluate_joint_section,file_sha256
from physics_jointq import compute_cumulative_tstar
import csv

def data(split):
    if split in ["H","prevH"]:
        source=prior if split=="prevH" else root
        def hist(k): return np.load(source/f"history_{k}.npy")[:,64:320]
        y,d,b,t,m=map(hist,["D_obs","D_sta","beta_true","tstar_true","anom_mask"])
        scale=np.maximum(np.sqrt(np.mean(y*y,axis=(1,2),keepdims=True)),1e-8)
        meta=json.loads((source/"history_meta.json").read_text())
        return y/scale,d/scale,b,t,m,meta,.256
    if split=="standard": p=root/"standard120.npz"
    elif split=="dev": p=old/"dev_240.npz"
    else: p,=list((previous if split.startswith("old") else root).glob("data/time*/"+split[-2:]+"_*.npz"))
    with np.load(p) as arr:
        y,d,b,t,m=(arr[k] for k in ["D_obs","D_sta","beta_true","tstar_true","anom_mask"])
    meta=json.loads(p.with_name(p.stem+"_meta.json").read_text(encoding="utf8"))
    start=float(meta[0].get("t_start_s",0.))
    assert all(float(s.get("t_start_s",0.))==start for s in meta)
    return y,d,b,t,m,meta,start

@torch.no_grad()
def evaluate(model,split):
    y,d,b,t,m,meta,start=data(split)
    rows=[]
    for i in paced(range(0,len(y),8),gpu):
        xf=compute_multiband_features_torch(torch.from_numpy(y[i:i+8]).to(gpu),dt=.004)
        with torch.amp.autocast("cuda",dtype=torch.float16):
            z=model(xf,t_start_s=start)
        pred,bet,ts=[z[k].float().cpu().numpy() for k in ["d_hat","beta_hat","tstar_hat"]]
        for j in range(len(pred)):
            k=i+j
            metrics=evaluate_joint_section(pred[j],bet[j],d[k],b[k],y[k],anom_mask=m[k].astype(bool),t_start_s=start)
            err=ts[j].astype(np.float64)-t[k]
            # Use model-specific prefix estimates and the actual synthetic history,
            # including true pre-window integration in H.
            a=float(1000*np.sqrt(np.mean(err**2)))
            p=float(1000*np.sqrt(np.mean(err[0]**2)))
            if not start: assert p==0
            assert np.all(np.diff(ts[j],axis=0)>=0)
            rows.append(dict(id=meta[k]["mother_model_id"],snr=metrics["snr_full"],beta=metrics["beta_rmse"],
                absolute_ms=a,prefix_ms=p,window_ms=metrics["tstar_window_rmse_ms"],lag=metrics["abs_lag_ms_p95"],
                oob=metrics["deep_oob_ratio"],deep_snr=metrics["snr_deep"],l0=metrics["mean_l0"]))
    return rows


class PairedAverage(torch.nn.Module):
    def __init__(self,models):
        super().__init__()
        self.models=models
    def forward(self,x,t_start_s=0.):
        pair=("B","F90") if x.shape[2]==256 and t_start_s==0 else ("F52","F75")
        a,b=[self.models[tag](x,t_start_s=t_start_s) for tag in pair]
        return {key:(a[key].float()+b[key].float())*.5 for key in ["d_hat","beta_hat","tstar_hat"]}

def load_models(seed):
    models={}
    for arm in ["B","F52","F75","F90","N75"]:
        path={"B":previous/f"M54_QTime_G_{seed}.pt","F52":prior/f"M55_F_{seed}.pt"}.get(arm,root/f"M56_{arm}_{seed}.pt")
        if arm!="B":
            log=json.loads(path.with_suffix(".json").read_text())
            assert file_sha256(path)==log["sha"] and len(log["history"])==22
        ck=torch.load(path,map_location="cpu",weights_only=True)
        assert ck["seed"]==seed
        model=build_m53_model(ck["arch_name"])
        model.load_state_dict(ck["state_dict"],strict=True)
        models[arm]=model.to(gpu).eval()
    return models

if __name__=="__main__":
    assert json.loads((root/"verified.json").read_text())["unique"]==2616
    out=root/"eval"
    out.mkdir(exist_ok=True)
    for seed in cfg["training"]["pilot_seeds"]:
        logs=[json.loads((root/f"M56_{arm}_{seed}.json").read_text()) for arm in ["F75","N75"]]
        assert [x["schedule_hash"] for x in logs[0]["history"]]==[x["schedule_hash"] for x in logs[1]["history"]]
        models=load_models(seed)
        avg=PairedAverage(models)
        for arm,model in list(models.items())+[("E",avg)]:
            for split in ["dev","standard","prevH","H","newS1","newS2","newS3"]:
                dest=out/f"{arm}_{seed}_{split}.json"
                if dest.exists():continue
                rows=evaluate(model,split)
                print(dest.stem,*(round(np.mean([r[k] for r in rows]),5) for k in ["snr","beta","absolute_ms","prefix_ms"]),flush=True)
                dest.write_text(json.dumps(rows,allow_nan=False))
        del model,models,avg
        torch.cuda.empty_cache()
    print("complete")
