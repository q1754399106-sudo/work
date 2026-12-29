import torch as t, torch.nn as nn, numpy as np, csv
import wang
from pathlib import Path
root=Path(__file__).resolve().parent
dev='cuda' if t.cuda.is_available() else 'cpu'
t.set_num_threads(3)
t.backends.cuda.matmul.allow_tf32=False
N=501
def write(name,rows):
    with open(root/name,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def mat(b):
    return wang.explicit_matrix((100/b[:,None,None]).expand(-1,N,1),dt=.002)
def power(x):
    return x.square().mean((-2,-1))
def wmat(f):
    s=t.arange(N,device=f.device,dtype=f.dtype)*.002
    u=(np.pi*f[:,None,None]*(s[:,None]-s[None,:]))**2
    return (1-2*u)*t.exp(-u)
def features(y,x,start,b,b0,A,J,k,frac,f):
    r=A@x-y
    j=J@x
    grad=(r*j).mean((-2,-1))
    d=(-grad/power(j).clamp_min(1e-12)).clamp(-.25*b,.25*b)
    rel=(power(r)/power(y)/frac).sqrt()
    change=(power(x-start)/power(x)).sqrt()
    # Confidence proxy: downweight unsettled waveform iterates and residuals far from white noise floor
    gate=(1/(1+(change/.10)**2))*t.exp(-2*rel.log().abs())
    z=t.stack([b,b/b0-1,d/b,rel,change,(power(x)/power(y)).sqrt(),
              (power(t.diff(x,dim=1))/power(x)).sqrt(),(power(t.diff(r,dim=1))/power(r)).sqrt(),
              (power(r[:,:250])/power(r)).sqrt(),(power(x[:,250:])/power(x)).sqrt(),
              f/30,frac.sqrt(),b*0+k/30],1)
    return z,d,gate
class Gain(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('mu',t.zeros(13)); self.register_buffer('sd',t.ones(13))
        self.mlp=nn.Sequential(nn.Linear(13,24),nn.SiLU(),nn.Linear(24,12),nn.SiLU(),nn.Linear(12,1))
    def forward(self,z):
        return 2*t.sigmoid(self.mlp(((z-self.mu)/self.sd).clamp(-5,5)).flatten())
