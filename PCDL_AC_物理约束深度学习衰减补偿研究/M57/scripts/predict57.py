"""M5.7 single-network prediction. Input shape [time,128], dt 4 ms."""
from pathlib import Path
import numpy as np,torch,argparse
from m53_models import build_m53_model
from physics_jointq import compute_multiband_features_torch

def load_student(path,device="cpu"):
    ck=torch.load(path,map_location="cpu",weights_only=True)
    if ck["arch_name"]!="M57" or ck["arm"]!="KD": raise ValueError("Expected an M57 KD checkpoint")
    model=build_m53_model("M57")
    model.load_state_dict(ck["state_dict"],strict=True)
    return model.eval().to(device)

@torch.inference_mode()
def predict(model,y,start=0.):
    y=np.asarray(y,dtype=np.float32)
    if y.ndim!=2 or y.shape[1]!=128 or not 160<=len(y)<=352 or not np.isfinite(y).all():
        raise ValueError("Expected finite [160..352,128] data")
    if not np.isfinite(start) or start<0:raise ValueError("Time origin must be nonnegative in seconds")
    scale=float(np.sqrt(np.mean(y.astype(np.float64)**2)))
    if scale==0: raise ValueError("Zero RMS")
    dev=next(model.parameters()).device
    x=compute_multiband_features_torch(torch.from_numpy(np.ascontiguousarray(y/scale,dtype=np.float32))[None].to(dev),dt=.004)
    with torch.amp.autocast("cuda",dtype=torch.float16,enabled=dev.type=="cuda"):
        out=model(x,t_start_s=float(start))
    wave,beta,tstar=[out[k][0].float().cpu().numpy() for k in ("d_hat","beta_hat","tstar_hat")]
    return dict(wave=wave*scale,beta=beta,Q=100/beta,tstar_s=tstar)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("input",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--weights",type=Path,default=Path(__file__).resolve().parents[1]/"student.pt")
    p.add_argument("--start",type=float,default=0.)
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    args=p.parse_args()
    result=predict(load_student(args.weights,args.device),np.load(args.input,allow_pickle=False),args.start)
    with args.output.open("xb") as f: np.savez(f,**result)
