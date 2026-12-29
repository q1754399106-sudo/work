import torch as t, torch.nn as nn, torch.nn.functional as F
import numpy as np, csv, time, sys
from pathlib import Path
import wang
t.set_num_threads(2)
t.backends.cudnn.allow_tf32=False
root=Path(__file__).resolve().parent
data=root.parent/'M6_PhysicsCoupled'/'data'
def load(name):
    d=np.load(data/(name+'.npz'))
    y,x,b=[t.tensor(d[k],dtype=t.float32,device='cuda') for k in ['D_obs','D_sta','beta_true']]
    scale=y.square().mean((1,2),True).sqrt().clamp_min(1e-7)
    return t.stack([y/scale,x/scale,b],1)
class Scan(nn.Module):
    # Mamba-style selective SSM, forward in time, 4 states per channel
    def __init__(self):
        super().__init__()
        self.inp=nn.Linear(16,32)
        self.local=nn.Conv1d(16,16,4,padding=3,groups=16)
        self.sel=nn.Linear(16,24)
        self.A=nn.Parameter(t.arange(1.,5.).log().repeat(16,1))
        self.D=nn.Parameter(t.ones(16))
        self.out=nn.Linear(16,16)
    def forward(self,x):
        B,C,L,W=x.shape
        u,g=self.inp(x.permute(0,3,2,1).reshape(-1,L,C)).chunk(2,-1)
        u=F.silu(self.local(u.transpose(1,2))[...,:L].transpose(1,2))
        dt,b,c=self.sel(u).split([16,4,4],-1)
        dt=F.softplus(dt-3).clamp(max=.25)[...,None]
        a=-dt*self.A.exp().clamp(max=5)
        v=dt*u[...,None]*b[:,:,None,:]
        parts=[];state=0
        for s,d in zip(a.split(16,1),v.split(16,1)):
            p=s.cumsum(1).exp()
            h=p*(state+(d/p).cumsum(1))
            state=h[:,-1:]
            parts.append(h)
        z=(t.cat(parts,1)*c[:,:,None,:]).sum(-1)+self.D*u
        return self.out(z*F.silu(g)).reshape(B,W,L,C).permute(0,3,2,1)
def conv(i,o,k=3):
    return nn.Conv2d(i,o,k,padding=k//2)
class Net(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.wave=nn.Sequential(conv(4,16),nn.SiLU(),conv(16,16),nn.SiLU(),conv(16,1))
        self.enc=nn.Sequential(conv(7,16),nn.SiLU(),conv(16,16),nn.SiLU())
        self.head=nn.Sequential(conv(16,12),nn.SiLU(),conv(12,2))
        self.mix=Scan() if kind in ('A4','A5') else nn.Sequential(nn.Conv2d(16,16,(5,1),padding=(2,0)),nn.SiLU())
        self.use_star=kind=='A5'
        if self.use_star:
            self.star=nn.Conv2d(1,16,3,padding=1,bias=False)
            nn.init.zeros_(self.star.weight)
    def forward(self,y,fixed=False,dt=.004,q0=55):
        b=t.full_like(y,100/q0)
        x=y
        stages=[];self.audit=[]
        for k in range(3):
            # Exact partial derivatives at current iterate, omit Hessian terms in training.
            with t.enable_grad():
                beta=b.detach().requires_grad_()
                A=wang.explicit_matrix(100/beta,dt=dt)
                def fwd(z):return A@wang.flat(z.detach()).unsqueeze(-1)
                obs=wang.flat(y).unsqueeze(-1)
                with t.no_grad():
                    gx=wang.restore((A.mT@(fwd(x)-obs)).squeeze(-1),y.shape)
            u=x-.85*gx
            x=u+self.wave(t.stack([u,y,gx,b/2],1)).squeeze(1)
            if fixed:
                continue
            with t.enable_grad():
                r=fwd(x)-obs
                gb=t.autograd.grad(.5*r.square().sum(),beta)[0]
            res=wang.restore(r.detach().squeeze(-1),y.shape)
            g=gb/(gb.square().mean((1,2),True).sqrt()+1e-5)
            h=self.enc(t.stack([y.abs(),x.abs(),res.abs(),b/2,g,gx.abs(),y],1))
            if self.use_star:
                # Center cumulative attenuation at the common starting model, in 10 ms units.
                h=h+self.star((100*wang.cumulative_tstar(100/b,dt)-100*wang.cumulative_tstar(t.full_like(b,55),dt))[:,None])
            h=F.avg_pool2d(h,(8,1))
            step,prior=F.interpolate(self.head(h+self.mix(h)),size=y.shape[1:],mode='bilinear',align_corners=False).unbind(1)
            if not fixed:
                phys=-.25*t.sigmoid(step)*g.clamp(-3,3)
                learned=.55*t.tanh(prior)
                self.audit.append(t.stack([x,b,gb,phys,learned,res],0))
                b=(b+phys+learned).clamp(.5,10)
            stages.append((x,b))
        # Recompensate with final Q
        with t.no_grad():
            A=wang.explicit_matrix(100/b,dt=dt)
            gx=wang.restore((A.mT@(fwd(x)-obs)).squeeze(-1),y.shape)
        u=x-.85*gx
        return u+self.wave(t.stack([u,y,gx,b/2],1)).squeeze(1),b,stages

