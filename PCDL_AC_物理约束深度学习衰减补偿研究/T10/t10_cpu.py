"""T10 standalone inference. Generated from the project modules by export10.py."""
from __future__ import annotations
from pathlib import Path
from functools import lru_cache
from typing import Union,Optional
import math
import argparse
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parent
DT=.002
SEEDS=(91,92,93)


def build_attenuation_matrix(
    nt: int,
    dt: float,
    q_profile: Union[float, np.ndarray],
    f_ref: Optional[float] = None,
    t_offset: float = 0.0,
    nfft: Optional[int] = None,
) -> np.ndarray:
    """Exact real (nt, nt) time-domain Wang power-law forward attenuation operator L_Q."""
    if f_ref is None:
        f_ref = 1.0 / (2.0 * dt)
    if nfft is None:
        nfft = 1 << int(math.ceil(math.log2(max(2 * nt, 256))))

    freqs = np.fft.rfftfreq(nfft, d=dt)
    nf = freqs.shape[0]
    omega = 2.0 * np.pi * freqs
    ratio = np.maximum(freqs / float(f_ref), 1e-12)

    if np.ndim(q_profile) == 0:
        q_arr = np.full(nt, float(q_profile), dtype=np.float64)
        is_const = True
    else:
        q_arr = np.asarray(q_profile, dtype=np.float64).ravel()
        if q_arr.shape[0] != nt:
            raise ValueError(f"q_profile length {q_arr.shape[0]} != nt {nt}")
        is_const = bool(np.allclose(q_arr, q_arr[0]))

    t_local = np.arange(nt, dtype=np.float64) * dt
    t_abs = t_offset + t_local

    if is_const:
        q0 = float(q_arr[0])
        if np.isinf(q0) or q0 > 1e12:
            amp_exp = np.zeros((nt, nf), dtype=np.float64)
            disp_shift = np.zeros((nt, nf), dtype=np.float64)
        else:
            gamma = 1.0 / (np.pi * q0)
            pow_w = ratio ** gamma
            pow_w[0] = 1.0
            amp_exp = -np.outer(t_abs, (omega / (2.0 * q0)) * pow_w)
            disp_shift = np.outer(t_abs, omega * (pow_w - 1.0))
    else:
        gamma_arr = np.where(np.isfinite(q_arr) & (q_arr < 1e12), 1.0 / (np.pi * q_arr), 0.0)
        inv_2q = np.where(np.isfinite(q_arr) & (q_arr < 1e12), 1.0 / (2.0 * q_arr), 0.0)
        pow_w = np.power(ratio[None, :], gamma_arr[:, None])
        pow_w[:, 0] = 1.0
        atten_rate = (omega[None, :] * inv_2q[:, None]) * pow_w
        disp_rate = omega[None, :] * (pow_w - 1.0)

        amp_exp = np.zeros((nt, nf), dtype=np.float64)
        disp_shift = np.zeros((nt, nf), dtype=np.float64)
        if t_offset > 0.0:
            amp_exp[0] = -t_offset * atten_rate[0]
            disp_shift[0] = t_offset * disp_rate[0]
        if nt > 1:
            amp_exp[1:] = amp_exp[0:1] - np.cumsum(0.5 * (atten_rate[:-1] + atten_rate[1:]) * dt, axis=0)
            disp_shift[1:] = disp_shift[0:1] + np.cumsum(0.5 * (disp_rate[:-1] + disp_rate[1:]) * dt, axis=0)

    H = np.exp(amp_exp + 1j * disp_shift)
    k_idx = np.arange(nf, dtype=np.float64)
    m_idx = np.arange(nt, dtype=np.float64)
    phase_m = np.exp(1j * (2.0 * np.pi / nfft) * np.outer(m_idx, k_idx))
    L_full = np.fft.irfft(np.conj(H * phase_m), n=nfft, axis=1)
    return np.ascontiguousarray(L_full[:, :nt], dtype=np.float64)


@lru_cache(48)
def operators(n, start, end, dt=DT):
    """Linear Q(t). Return forward operator, ridge inverse and profile on CPU."""
    q = np.linspace(start, end, n)
    if min(q) <= 0 or dt <= 0:
        raise ValueError('Q and sample interval must be positive')
    a = torch.Tensor(build_attenuation_matrix(n, dt, q))
    w = torch.linalg.solve(a.T @ a + .035*torch.eye(n), a.T)
    return a, w, torch.Tensor(q)


def prepare(y, op, dt=DT):
    a, w, q = op
    x = w @ y
    r = a @ x-y
    t = torch.arange(len(q), device=y.device)*dt
    # Cumulative log amplitude loss at 35 Hz (trapezoidal quadrature).
    invq = q.reciprocal()
    loss = F.pad(((invq[1:]+invq[:-1])*.5).cumsum(0), (1,0))*(np.pi*35*dt)
    sigma = torch.diff(y,n=4,dim=0).abs().median()/(.67449*np.sqrt(70))
    local = F.avg_pool1d(r.T[:,None].square(), 9, 1, 4)[:,0].T.sqrt()
    context = torch.stack([v[:,None].expand_as(y) for v in
                           (t/.5, 50*invq-1, loss, sigma.expand_as(q)*5)] + [r, local*4])
    return torch.stack([y,x]), context


def scan(u, delta, b, c, rates, chunk=32):
    """Diagonal selective recurrence. Carry hidden state across chunk boundaries."""
    state = 0.
    outputs = []
    for i in range(0, u.size(1), chunk):
        s = slice(i,i+chunk)
        d = delta[:,s,:,None]
        p = torch.exp(-d.cumsum(1)*rates)
        drive = d*u[:,s,:,None]*b[:,s,None,:]
        h = p*(state+(drive/p).cumsum(1))
        state = h[:,-1:]
        outputs.append((h*c[:,s,None,:]).sum(-1))
    return torch.cat(outputs,1)


class BiSSM(nn.Module):
    """Shared direction weights. Reversing time also reverses all conditions."""
    def __init__(self, width=128, inner=16, states=16):
        super().__init__()
        self.inner, self.states = inner, states
        self.norm = nn.LayerNorm(width)
        self.input_proj = nn.Linear(width,2*inner)
        self.local = nn.Conv1d(inner,inner,4,padding=3,groups=inner)
        self.select = nn.Linear(inner,inner+2*states)
        self.condition = nn.Sequential(nn.Linear(6,24),nn.SiLU(),nn.Linear(24,inner+2*states))
        self.logits = nn.Parameter(torch.linspace(-5,2,states).repeat(inner,1))
        self.skip = nn.Parameter(torch.ones(inner))
        self.output_proj = nn.Linear(inner,width)

    def forward(self, x, context, disable_memory=False):
        # [trace,time,channel]
        n = x.size(1)
        z = self.input_proj(self.norm(x))
        u,g = torch.cat([z,z.flip(1)]).chunk(2,-1)
        u = F.silu(self.local(u.transpose(1,2))[:,:,:n].transpose(1,2))
        cond = self.condition(context)
        params = self.select(u) + torch.cat([cond,cond.flip(1)])
        d,b,c = params.split([self.inner,self.states,self.states],-1)
        # Bounds keep exp(-sum(delta)*rate) above exp(-31) in float32.
        delta = .002+.15*torch.sigmoid(d-1)
        rates = .01+6*self.logits.sigmoid()
        if disable_memory:
            h = torch.zeros_like(u)
        else:
            h = scan(u,delta,b.tanh(),c.tanh(),rates)
        f,r = self.output_proj((h+self.skip*u)*F.silu(g)).chunk(2)
        return x + (f+r.flip(1))*.5


class Residual(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(ch,ch,(5,3),padding=(2,1),groups=ch),
                                 nn.SiLU(),nn.Conv2d(ch,ch,1))

    def forward(self,x):
        return x+self.net(x)


class T90(nn.Module):
    def __init__(self, mode='physics'):
        super().__init__()
        if mode not in ('physics','feature'):
            raise ValueError(mode)
        self.mode = mode
        self.stem = nn.Sequential(nn.Conv2d(2,32,(7,3),padding=(3,1)),Residual(32))
        self.mid = nn.Sequential(nn.Conv2d(32,64,(4,1),(2,1),(1,0)),Residual(64))
        self.deep = nn.Sequential(nn.Conv2d(64,128,(4,1),(2,1),(1,0)),Residual(128))
        self.ssm = BiSSM()
        self.up1 = nn.Sequential(nn.Conv2d(128,64,1),Residual(64))
        self.up2 = nn.Sequential(nn.Conv2d(64,32,1),Residual(32))
        self.head = nn.Conv2d(32,1,(5,3),padding=(2,1))

    def forward(self, inputs, context, disable_memory=False):
        a = self.stem(inputs[None])
        b = self.mid(a)
        z = self.deep(b)[0].permute(2,1,0)
        p = F.avg_pool2d(context,(4,1)).permute(2,1,0)
        if self.mode == 'feature':
            p = z[:,:,:6]
        z = self.ssm(z,p,disable_memory).permute(2,1,0)[None]
        z = self.up1(F.interpolate(z,size=b.shape[-2:]))+b
        z = self.up2(F.interpolate(z,size=a.shape[-2:]))+a
        return inputs[1]+self.head(z)[0,0]


@lru_cache(24)
def inverse(nt, first, last):
    a,w,q=operators(nt,first,last)
    fine=torch.linalg.solve(a.T@a+.003*torch.eye(nt),a.T)
    return a,w,q,fine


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


def protection(c):
    # A local discontinuity has poor agreement on one side and good
    # agreement on the other. Do not treat two noisy sides as a fault.
    lo,hi=c['full'][8:10]
    evidence=(hi-lo)*hi
    support=F.max_pool2d(evidence[None,None],(1,3),stride=1,padding=(0,1))[0,0]
    u=((smooth(support,11)-.25)/.45).clamp(0,1)
    return u.square()*(3-2*u)


def power(a,n=21):
    return smooth(a.square(),n).clamp_min(0)


class Noise(nn.Module):
    """AR(1) observation noise from robust high-pass scale and high-frequency PSD bins."""
    def __init__(self):
        super().__init__()
        self.fit=nn.Sequential(nn.Linear(9,24),nn.SiLU(),nn.Linear(24,2))
        nn.init.normal_(self.fit[-1].weight,std=.01)
        nn.init.zeros_(self.fit[-1].bias)

    def forward(self,y):
        diff=torch.diff(y,n=4,dim=0)
        mad=diff.abs().median()/(.67449*70**.5)+1.e-5
        # Reflection energy above 100 Hz is usually small for the training wavelets.
        p=torch.fft.rfft(y,dim=0,norm='ortho').abs().square().mean(1)
        bins=F.adaptive_avg_pool1d(p[int(.4*len(p)):][None,None],8).flatten()
        ratios=(bins/(mad.square())+.001).log().clamp(-6,6)
        raw=self.fit(torch.cat([ratios,mad.log()[None]]))
        rho=.96*torch.sigmoid(raw[0]-1.8)
        sigma=mad*torch.exp(1.7*torch.tanh(raw[1]))
        return sigma.clamp(.005,.8),rho


def whiten(x,rho):
    return torch.cat([(1-rho.square()).sqrt()*x[:1],x[1:]-rho*x[:-1]],0)


def precision(x,rho):
    # Transpose of stationary AR(1) whitening times whitening, up to scale.
    w=whiten(x,rho)
    return torch.cat([(1-rho.square()).sqrt()*w[:1],w[1:]],0)-rho*F.pad(w[1:],(0,0,0,1))


def wavelet(x,f0=30.):
    t=torch.arange(-32,33)*DT
    u=(torch.pi*f0*t).square()
    g=(1-2*u)*torch.exp(-u)
    return F.conv1d(x.T[:,None],(g/g.norm())[None,None],padding=32)[:,0].T


class Inversion(nn.Module):
    """One trainable graph, one state_dict. No detached intermediate estimates."""
    def __init__(self):
        super().__init__()
        self.encoder=T90('physics')
        self.dual=Correction()
        self.edge=Refiner('full')
        self.dip=Refiner('open')
        self.noise=Noise()
        self.gates=nn.Sequential(nn.Conv1d(14,24,7,padding=3),nn.SiLU(),
            nn.Conv1d(24,24,5,padding=4,dilation=2),nn.SiLU(),nn.Conv1d(24,4,5,padding=2))
        nn.init.normal_(self.gates[-1].weight,std=.002)
        nn.init.zeros_(self.gates[-1].bias)
        self.steps=nn.Parameter(torch.tensor([-2.7,-2.7]))

    def forward(self,y,q,ablate='',global_stats=None):
        a,w,profile,fine=inverse(len(y),*q)
        sigma,rho=self.noise(y) if global_stats is None else global_stats[:2]
        if ablate=='white':
            rho=rho*0
        pair,p=prepare(y,(a,w,profile))
        if global_stats is not None:
            p=torch.cat([p[:3],global_stats[2].expand_as(y)[None],p[4:]])
        weight=1/(1+12*sigma.square())
        def dc(x,i):
            r=a@x-y
            grad=a.T@precision(r,rho)
            return x-self.steps[i].sigmoid()*weight*grad/(1+rho).square()
        # Use the legacy scale in encoder context and learned AR scale in all updates.
        b=dc(self.encoder(pair,p),0)
        feat=torch.stack([b,pair[1],fine@(y-a@b),y,p[2],p[3],p[5]])
        z=self.dual(feat)
        r=y-a@z
        c=context(z,feat,fine@r)
        e=self.edge(c['full'])
        d=self.dip(c['open'])
        g0=protection(c)
        prior=torch.lerp(d,e,g0)
        raw=precision(y-a@prior,rho)/(1+rho).square()
        bp=fine@raw
        local=power(prior).add(.04).sqrt()
        hf=band(prior)
        hfscale=power(hf).add(.001).sqrt()
        # Matched-filter evidence in the observation domain and its backprojection.
        matched=wavelet(a.T@raw)
        reliability=power(band(y))/(power(band(y))+.17*sigma.square()+1e-6)
        inputs=torch.stack([prior/local,hf/local,bp/local,band(bp)/local,matched/local,
                (e-d)/local,g0,c['full'][8],c['full'][9],p[2],local.log1p(),reliability,
                sigma.expand_as(y)*5,rho.expand_as(y)])
        delta,detail,gate,rel=self.gates(inputs.permute(2,0,1)).permute(1,2,0)
        quality=rel.sigmoid()
        mixing=(g0+.35*gate.tanh()).clamp(0,1)
        low=torch.lerp(d,e,mixing)+.3*local*delta.tanh()
        if ablate=='no_hf':
            detail=detail*0
        high=band((.25+.75*quality)*hfscale*detail.tanh())
        pred=dc(low+ramp(len(y))*high,1)
        return pred,(sigma,rho,quality,prior,high)


def load10(seed=91,variant='mixed'):
    path=ROOT/f'{variant}_{seed}.pt'
    state=torch.load(path,map_location='cpu',weights_only=True)
    assert state['seed']==seed and state['variant']==variant
    model=Inversion()
    model.load_state_dict(state['weights'],strict=True)
    return model.eval()


@torch.no_grad()
def tiled(net,y,q,ablate='',width=96):
    if y.size(1)<=width:
        return net(y,q,ablate)
    # Both estimators are global, so lateral tiles share identical normalization.
    scale=5*torch.diff(y,n=4,dim=0).abs().median()/(.67449*np.sqrt(70))
    stats=(*net.noise(y),scale)
    blocks=[]
    for i in range(0,y.size(1),width):
        lo=max(0,i-16)
        part=y[:,lo:i+width+16]
        pred,aux=net(part,q,ablate,stats)
        blocks.append([v[:,i-lo:i-lo+width] for v in (pred,*aux[2:])])
    out,rel,prior,high=(torch.cat(parts,dim=1) for parts in zip(*blocks))
    return out,(*aux[:2],rel,prior,high)


@torch.no_grad()
def invert(net,y,q,ablate='',twice=True):
    scale=y.std().clamp_min(1e-7)
    obs=y/scale
    x,aux=tiled(net,obs,q,ablate)
    one=x*scale
    if twice:
        alt,aux2=tiled(net,-obs.flip(1),q,ablate)
        x=(x-alt.flip(1))*.5
        aux=(aux[0],aux[1],(aux[2]+aux2[2].flip(1))*.5,
             (aux[3]-aux2[3].flip(1))*.5,(aux[4]-aux2[4].flip(1))*.5)
    return x*scale,one,aux


def predict(data,q0=50.,q1=None,seed=91,one_pass=False):
    if data.ndim!=2 or len(data)<129 or data.shape[1]<2:
        raise ValueError('Expected >=129 samples and >=2 traces, array [time, trace]')
    if not np.isfinite(data).all() or np.iscomplexobj(data):
        raise ValueError('Expected finite real data')
    q=(float(q0),float(q0 if q1 is None else q1))
    if not np.isfinite(q).all() or min(q)<=0:
        raise ValueError('Q must be positive and finite')
    y=torch.as_tensor(np.ascontiguousarray(data),dtype=torch.float32)
    if y.std()==0:
        return y.numpy()
    out,_,_=invert(load10(seed,'mixed'),y,q,twice=not one_pass)
    if not torch.isfinite(out).all():
        raise RuntimeError('Invalid result')
    return out.numpy()

if __name__=='__main__':
    torch.set_num_threads(1)
    p=argparse.ArgumentParser()
    p.add_argument('input')
    p.add_argument('output')
    p.add_argument('--q',type=float,nargs='+',default=[50.])
    p.add_argument('--seed',type=int,choices=SEEDS,default=91)
    p.add_argument('--one-pass',action='store_true')
    args=p.parse_args()
    if len(args.q) not in (1,2):
        p.error('Use one Q value or two endpoints')
    result=predict(np.load(args.input),args.q[0],args.q[-1],args.seed,args.one_pass)
    with open(args.output,'xb') as f:
        np.save(f,result)


