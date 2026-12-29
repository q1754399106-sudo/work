"""Use the pre-defined E rule on a single 2D seismic section sampled at 4 ms."""
import argparse
from pathlib import Path
import torch,numpy as np
from m53_train import build_m53_model,compute_multiband_features_torch

@torch.no_grad()
def predict(y,weights,start=0.,seed=61001,device="cpu"):
    y=np.asarray(y,dtype=np.float32)
    if y.ndim!=2 or y.shape[1]!=128 or not 160<=len(y)<=352 or not np.isfinite(y).all():
        raise ValueError("Expected finite 160..352 x 128 data, time first")
    if not np.isfinite(start) or start<0: raise ValueError("Invalid time origin")
    scale=float(np.sqrt(np.mean(y.astype(np.float64)**2)))
    if scale==0: raise ValueError("Zero RMS")
    pair=["M54_QTime_G","M56_F90"] if len(y)==256 and start==0 else ["M55_F","M56_F75"]
    x=compute_multiband_features_torch(torch.from_numpy((y/scale).astype(np.float32))[None].to(device),dt=.004)
    pred=[]
    for arch in pair:
        record=torch.load(Path(weights)/f"{arch}_{seed}.pt",map_location="cpu",weights_only=True)
        assert record["seed"]==seed and record["arch_name"]==arch
        net=build_m53_model(arch)
        net.load_state_dict(record["state_dict"],strict=True)
        net.to(device).eval()
        with torch.amp.autocast("cuda",dtype=torch.float16,enabled=device=="cuda"):
            a=net(x,t_start_s=start)
        pred.append([a[k][0].float().cpu().numpy() for k in ("d_hat","beta_hat","tstar_hat")])
    wave,beta,tstar=np.mean(pred,axis=0)
    return dict(wave=wave*scale,beta=beta,Q=100/beta,tstar_s=tstar,models=np.array(pair))
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("input",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--weights",type=Path,default=Path(__file__).resolve().parents[1]/"weights")
    p.add_argument("--seed",type=int,choices=[61001,61002,61003],default=61001)
    p.add_argument("--start",type=float,default=0.)
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    a=p.parse_args()
    result=predict(np.load(a.input,allow_pickle=False),a.weights,a.start,a.seed,a.device)
    with a.output.open("xb") as f: np.savez(f,**result)
