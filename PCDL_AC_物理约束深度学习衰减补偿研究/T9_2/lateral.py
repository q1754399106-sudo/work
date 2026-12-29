"""T9.2. All tensors on CPU. Time by trace, dt=2 ms."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'T9_1'))
from deep import torch, nn, F, np, load, restore, predict, features, inverse, DT, ramp
from functools import lru_cache

MODES=('full','open','local','broad')


def band(x):
    """Real even response; unity 40-70 Hz with cosine shoulders. Reflect at endpoints."""
    pad=48
    padded=F.pad(x.T,(pad,pad),mode='reflect')
    freq=torch.fft.rfftfreq(padded.size(-1),DT)
    p=torch.minimum((freq-32)/8,(80-freq)/10).clamp(0,1)
    weight=.5-.5*torch.cos(torch.pi*p)
    return torch.fft.irfft(torch.fft.rfft(padded)*weight,n=padded.size(-1))[:,pad:-pad].T


def smooth(z,size):
    # Running time mean with replicated edges, for [...,time,trace].
    p=size//2
    z=torch.cat([z[...,0:1,:].expand(*z.shape[:-2],p,z.size(-1)),z,
                 z[...,-1:,:].expand(*z.shape[:-2],p,z.size(-1))],-2)
    sums=torch.cat([torch.zeros_like(z[...,:1,:]),z.cumsum(-2)],-2)
    return (sums[...,size:,:]-sums[...,:-size,:])/size


def shifts(a,b):
    # Local normalized mismatch. A small displacement penalty stabilizes quiet windows.
    t=torch.arange(len(a))
    offsets=torch.arange(-4,5)
    pairs=b[(t[None]+offsets[:,None]).clamp(0,len(a)-1)]
    cost=smooth((pairs-a).square(),25)/(smooth(pairs.square()+a.square(),25).clamp_min(0)+.08)
    cost=cost.clamp_min(0)+.0015*offsets[:,None,None].square()
    value,idx=cost.min(0)
    prev=cost.gather(0,(idx-1).clamp_min(0)[None])[0]
    nxt=cost.gather(0,(idx+1).clamp_max(8)[None])[0]
    sub=.5*(prev-nxt)/(prev+nxt-2*value).clamp_min(1e-5)
    d=(idx-4)+sub.clamp(-.5,.5)*((idx>0)&(idx<8))
    d=smooth(d,5)
    conf=torch.exp(-5*value)
    return d,conf


def warp(stack,d):
    t=(torch.arange(len(d))[:,None]+d).clamp(0,len(d)-1)
    a=t.long()
    gather=lambda ix: stack.gather(1,ix[None].expand(stack.size(0),-1,-1))
    return torch.lerp(gather(a),gather((a+1).clamp_max(len(d)-1)),(t-a)[None])


def propagate(stack,side):
    # Chain through two adjacent edges. The second neighbor must pass both gates.
    n=stack.shape[-1]
    ix=(torch.arange(n)+side).clamp(0,n-1)
    valid=(ix!=torch.arange(n)).float()[None]
    d,w=shifts(stack[0],stack[0][:,ix])
    w=w*valid
    near=warp(stack[:,:,ix],d)
    far=warp(near[:,:,ix],d)
    w2=w*warp(w[:,ix][None],d)[0]
    v2=valid*valid[:,ix]
    return near,far,w,w2,valid,v2


def aggregate(stack,edges,protect):
    acc=stack.clone()
    norm=1
    for a,b,w,w2,valid,v2 in edges:
        if not protect:
            w,w2=valid,v2
        acc=acc+w*a+.7*w2*b
        norm=norm+w+.7*w2
    return acc/norm


def context(z,x,innovation):
    stack=torch.stack([z,x[1],innovation])
    edges=[propagate(stack,d) for d in (-1,1)]
    out={}
    for mode in ['full','open','local']:
        if mode=='local':
            m=stack
        else:
            m=aggregate(stack,edges,mode=='full')
        gates=[edge[2] if mode=='full' else torch.ones_like(z) for edge in edges]
        out[mode]=torch.stack([z,x[1],innovation,x[4],x[5],m[0]-z,m[1]-x[1],m[2]-innovation,
                               torch.minimum(*gates),torch.maximum(*gates),band(z),band(m[0]),band(m[2])])
    out['broad']=out['full']
    return out


@torch.no_grad()
def encode(base,head,y,q):
    x=features(base,y,*q)
    z=predict(head,x)
    a,_,_,fine=inverse(len(y),*q)
    innovation=fine@(y-a@z)
    return context(z,x,innovation)


class Refiner(nn.Module):
    """Shared temporal filters. Lateral information only enters via the context."""
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        self.net=nn.Sequential(nn.Conv1d(13,24,7,padding=3),nn.SiLU(),
                               nn.Conv1d(24,24,5,padding=4,dilation=2),nn.SiLU(),
                               nn.Conv1d(24,16,5,padding=2),nn.SiLU(),
                               nn.Conv1d(16,2,5,padding=2))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self,c):
        z=c[0]
        if self.mode=='broad':
            c=torch.cat([c[:10],torch.zeros_like(c[10:])])
        local,hf=self.net(c.permute(2,0,1)).permute(1,2,0)
        if self.mode!='broad':
            local=local+ramp(len(z))*band(hf)
        return z+local


def refiner(seed,mode='full'):
    ck=torch.load(ROOT/f'{mode}_{seed}.pt',weights_only=True,map_location='cpu')
    assert ck['seed']==seed and ck['mode']==mode
    model=Refiner(mode)
    model.load_state_dict(ck['weights'])
    return model.eval()


def protection(c):
    # A local discontinuity has poor agreement on one side and good
    # agreement on the other. Do not treat two noisy sides as a fault.
    lo,hi=c['full'][8:10]
    evidence=(hi-lo)*hi
    support=F.max_pool2d(evidence[None,None],(1,3),stride=1,padding=(0,1))[0,0]
    u=((smooth(support,11)-.25)/.45).clamp(0,1)
    return u.square()*(3-2*u)


def adaptive(c,protected,aligned):
    gate=protection(c)
    return torch.lerp(aligned(c['open']),protected(c['full']),gate)
