"""Real, tracewise Wang map. Layout (...,time,trace). History excludes first window sample."""
import math
import torch as t
from torch.utils.checkpoint import checkpoint

def integral(v,dt,offset,history):
    z=t.cat((v[:,:1]*0,((v[:,1:]+v[:,:-1])*(dt/2)).cumsum(1)),1)
    if history:
        if abs(history*dt-offset)>1e-8:
            raise ValueError('history length inconsistent with offset')
        return z[:,history:]
    return z+offset*v[:,:1]

def flat(a):
    return a.transpose(-2,-1).reshape(-1,a.shape[-2])

def restore(a,shape):
    return a.reshape(*shape[:-2],shape[-1],shape[-2]).transpose(-2,-1)

def cumulative_tstar(Q,dt=.004,t_offset=0.,history=None):
    h=0 if history is None else history.shape[-2]
    q=Q if not h else t.cat((history,Q),-2)
    return restore(integral(flat(q).reciprocal(),dt,t_offset,h),Q.shape)

def kernel(q,dt,f_ref,t_offset,nfft,h):
    n=q.size(1)-h
    N=nfft or 1<<(max(2*n,256)-1).bit_length()
    if N<n or dt<=0 or t_offset<0 or (f_ref is not None and f_ref<=0):
        raise ValueError('invalid grid')
    f=t.fft.rfftfreq(N,dt,device=q.device,dtype=q.dtype)
    w=2*math.pi*f
    iq=t.where(q<1e12,1/q,0.)[...,None]
    shift=t.expm1(iq*((f/(f_ref or .5/dt)).clamp_min(1e-12).log()/math.pi))
    a=integral(-.5*w*iq*(1+shift),dt,t_offset,h)
    b=integral(w*shift,dt,t_offset,h)
    k=t.arange(len(f),device=q.device)
    phase=((t.arange(n,device=q.device)[:,None]*k)%N).to(q.dtype)*(2*math.pi/N)
    return t.polar(a.exp(),b+phase),N

def matrix(q,*args):
    H,N=kernel(q,*args)
    return t.fft.irfft(H.conj().resolve_conj(),n=N)[...,:H.size(1)]

def explicit_matrix(Q,dt=.004,f_ref=None,t_offset=0.,nfft=None):
    return matrix(flat(Q),dt,f_ref,t_offset,nfft,0)

def bound(A):
    u=A.abs()
    return (u.sum(-1).amax(-1)*u.sum(-2).amax(-1)).view(-1,1,1)

def apply(x,Q,dt=.004,f_ref=None,t_offset=0.,nfft=None,history=None,
          chunk=64,mode='forward',steps=None,lam=.1,y=None,recompute=True):
    if x.shape!=Q.shape or lam<0: raise ValueError('shape or regularization')
    h=0 if history is None else history.size(-2)
    q=flat(Q if not h else t.cat((history,Q),-2))
    def block(d,p,obs):
        args=(dt,f_ref,t_offset,nfft,h)
        if mode in ('forward','adjoint'):
            H,N=kernel(p,*args)
            if mode=='adjoint':
                return t.fft.irfft((d[...,None]*H.conj()).sum(1),n=N)[:,:d.size(1)]
            W=t.ones(H.size(-1),device=d.device,dtype=d.dtype)*2
            W[0]=1
            if N%2==0: W[-1]=1
            return (H*(t.fft.rfft(d,n=N)*W/N)[:,None,:]).real.sum(-1)
        A=matrix(p,*args)
        B=bound(A)
        if mode=='bound': return B.flatten()
        z=d.unsqueeze(-1)
        start=z
        for s in steps:
            g=A.mT@(A@z-obs.unsqueeze(-1))+lam*(z-start)
            z=z-s.sigmoid()/(B+lam)*g
        return z.squeeze(-1)
    parts=[]
    for a in zip(flat(x).split(chunk),q.split(chunk),flat(x if y is None else y).split(chunk)):
        if recompute and t.is_grad_enabled() and any(b.requires_grad for b in a):
            parts.append(checkpoint(block,*a,use_reentrant=False))
        else: parts.append(block(*a))
    r=t.cat(parts)
    return r.max() if mode=='bound' else restore(r,x.shape)

def forward_operator(d,Q,**kw): return apply(d,Q,**kw)
def adjoint_operator(y,Q,**kw): return apply(y,Q,mode='adjoint',**kw)
def operator_norm_bound(Q,**kw): return apply(Q,Q,mode='bound',**kw)
def solve(d,Q,y,steps,**kw): return apply(d,Q,y=y,steps=steps,mode='solve',**kw)
