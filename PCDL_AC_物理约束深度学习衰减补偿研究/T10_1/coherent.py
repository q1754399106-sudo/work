"""Dip-aligned physical evidence for a weak event in low-support time windows."""
import torch
from torch.nn import functional as F

def evidence(y,a,pn,dt=.002):
    nt,nx=y.shape
    t=torch.arange(nt)
    f=torch.fft.rfftfreq(nt,dt)
    # A band-limited whitened matched filter. A maps each centered wavelet
    # into the actual observation domain, including its time-dependent phase.
    taper=torch.exp(-.5*((f-39)/9)**2)
    inv=taper/(pn+1.e-7).sqrt()
    def whiten(x):
        window=(torch.minimum(t,nt-1-t)/30).clamp(0,1)
        window=torch.sin(window*torch.pi/2)**2
        return torch.fft.irfft(torch.fft.rfft(x*window[:,None],dim=0)*inv[:,None],n=nt,dim=0)
    u=(torch.pi*34*dt*(t[:,None]-t[None,:]))**2
    atoms=whiten(a@((1-2*u)*torch.exp(-u)))
    scores=F.normalize(atoms,dim=0).T@whiten(y)
    scores[:27]=0
    scores[-27:]=0
    rad=min(14,(nx-1)//2)
    if rad<4:return torch.zeros_like(y),torch.zeros_like(y)
    offsets=torch.arange(-rad,rad+1)
    padded=F.pad(scores,(rad,rad,16,16))
    valid=F.pad(torch.ones(1,1,nx),(rad,rad))
    cnt=F.avg_pool1d(valid,2*rad+1,1).flatten()*(2*rad+1)
    candidates=[]
    for slope in torch.linspace(-.8,.8,9):
        shifts=torch.round(offsets*slope).long()+16
        stacked=sum(padded[j:j+nt,i:i+nx] for i,j in enumerate(shifts.tolist()))
        candidates.append(stacked/cnt.sqrt())
    bank=torch.stack(candidates)
    height,idx=bank.abs().max(0)
    return height,idx

def rescue(y,a,pn):
    height,idx=evidence(y,a,pn)
    # Require both a high matched score and support from nearby event picks.
    mask=F.max_pool2d(height[None,None],(7,1),1,(3,0))
    consensus=F.avg_pool2d(mask,(1,11),1,(0,5),count_include_pad=False)[0,0]
    ok=((consensus-3.65)/.95).clamp(0,1)
    win=F.max_pool2d(ok[None,None],(21,1),1,(10,0))
    win=F.avg_pool2d(win,(11,3),1,(5,1),count_include_pad=False)[0,0]
    return win


