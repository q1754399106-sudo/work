"""T9.0. Sections [time, trace], one estimated Q profile per section."""
from pathlib import Path
from functools import lru_cache
import sys
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent/'T6_Parallel/scripts'))
from physics_ops import build_attenuation_matrix

DT = .002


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


@torch.no_grad()
def compensate(net, section, q_start, q_end, dt=DT):
    """CPU inference on a single floating-point section; preserve input scale."""
    scale = section.std().clamp_min(1e-8)
    inputs = prepare(section/scale, operators(len(section),q_start,q_end,dt),dt)
    return net(*inputs)*scale
