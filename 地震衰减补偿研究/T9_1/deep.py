"""T9.1: residual correction of a frozen T9.0, on 2 ms [time, trace] gathers."""
import sys
from pathlib import Path
from functools import lru_cache
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'T9_0'))
from model import torch, nn, F, np, DT, prepare, operators
from benchmark import load


@lru_cache(24)
def inverse(nt, first, last):
    a,w,q=operators(nt,first,last)
    fine=torch.linalg.solve(a.T@a+.003*torch.eye(nt),a.T)
    return a,w,q,fine


@torch.no_grad()
def features(backbone,y,first,last):
    a,w,q,fine=inverse(len(y),first,last)
    pair,p=prepare(y,(a,w,q))
    # All temporal operations span the full record. Only lateral convolutions are tiled.
    parts=[]
    for i in range(0,y.shape[1],48):
        lo=max(0,i-10)
        sl=slice(lo,i+58)
        parts.append(backbone(pair[:,:,sl],p[:,:,sl])[:,i-lo:i-lo+48])
    base=torch.cat(parts,dim=1)
    innovation=fine@(y-a@base)
    return torch.stack([base,pair[1],innovation,y,p[2],p[3],p[5]])


def ramp(n):
    u=((torch.arange(n)*DT-.30)/.35).clamp(0,1)
    return (u*u*(3-2*u))[:,None]


class TF(nn.Module):
    """Bounded complex mask on the base estimate and the regularized data innovation."""
    def __init__(self):
        super().__init__()
        self.mask=nn.Sequential(nn.Conv2d(10,16,3,padding=1),nn.SiLU(),
                                nn.Conv2d(16,16,3,padding=1),nn.SiLU(),nn.Conv2d(16,4,1))
        nn.init.zeros_(self.mask[-1].weight)
        nn.init.zeros_(self.mask[-1].bias)

    def forward(self,x,n):
        nt,nx=x.shape[1:]
        hop=n//4
        win=torch.hann_window(n)
        z=torch.stft(x[:4].transpose(1,2).reshape(-1,nt),n,hop,window=win,
                     normalized=True,return_complex=True).reshape(4,nx,n//2+1,-1)
        base,coarse,innovation,obs=z.unbind()
        f=torch.linspace(0,1,n//2+1)[None,:,None].expand_as(base.real)
        risk=x[4,::hop].T[:,None,:]*f*(250/35)
        noise=x[5,::hop].T[:,None,:].expand_as(f)
        cross=base.conj()*innovation/(.1+base.abs().square()+innovation.abs().square())
        coherence=(base.conj()*coarse).real/(.1+base.abs().square()+coarse.abs().square())
        inp=torch.stack([v.abs().log1p() for v in z]+[cross.real,cross.imag,coherence,
                          f,risk.log1p(),noise],dim=1)
        a,b,c,d=self.mask(inp).tanh().unbind(1)
        delta=base*torch.complex(.75*a,.5*b)+innovation*torch.complex(c,.5*d)
        return torch.istft(delta,n,hop,window=win,normalized=True,length=nt).T


class Correction(nn.Module):
    def __init__(self,mode='tf'):
        super().__init__()
        if mode not in ('tf','time'):
            raise ValueError(mode)
        self.mode=mode
        self.temporal=nn.Sequential(nn.Conv2d(7,24,(7,3),padding=(3,1)),nn.SiLU(),
              nn.Conv2d(24,24,(5,3),padding=(2,1)),nn.SiLU(),
              nn.Conv2d(24,16,(5,1),padding=(4,0),dilation=(2,1)),nn.SiLU(),
              nn.Conv2d(16,1,(5,1),padding=(2,0)))
        nn.init.zeros_(self.temporal[-1].weight)
        nn.init.zeros_(self.temporal[-1].bias)
        if mode=='tf':
            self.tf=TF()

    def forward(self,x):
        correction=self.temporal(x[None])[0,0]
        if self.mode=='tf':
            correction=correction+.5*(self.tf(x,64)+self.tf(x,128))
        return x[0]+ramp(x.shape[1])*correction


@torch.no_grad()
def predict(head,x):
    blocks=[]
    for i in range(0,x.shape[2],48):
        lo=max(0,i-3)
        blocks.append(head(x[:,:,lo:i+51])[:,i-lo:i-lo+48])
    return torch.cat(blocks,dim=1)


def restore(seed,mode='tf'):
    ck=torch.load(ROOT/f'{mode}_{seed}.pt',map_location='cpu',weights_only=True)
    assert ck['mode']==mode and ck['seed']==seed
    net=Correction(mode)
    net.load_state_dict(ck['weights'])
    return net.eval()
