"""Factorial axial mixer for one unrolled stage. Input and output [time, trace]."""
import torch
from torch import nn
import torch.nn.functional as F

class Mixer(nn.Module):
    def __init__(self, active, dim=16):
        super().__init__()
        self.active=active
        self.norm=nn.LayerNorm(dim)
        self.qkv=nn.Linear(dim,dim*3)
        self.out=nn.Linear(dim,dim)
    def forward(self,x):
        b,n,d=x.shape
        q,k,v=self.qkv(self.norm(x)).reshape(b,n,3,2,d//2).permute(2,0,3,1,4).unbind(0)
        if self.active:
            u=F.scaled_dot_product_attention(q,k,v,dropout_p=0.)
        else:
            # Parameter-matched local control. No interaction between tokens.
            u=v*(2*torch.sigmoid((q*k).sum(-1,keepdim=True)/(d//2)**.5))
        return x+self.out(u.transpose(1,2).reshape(b,n,d))

class Axial(nn.Module):
    def __init__(self,key):
        super().__init__()
        self.embed=nn.Linear(12,16)
        self.time=Mixer(key in ('AT','ATS'))
        self.space=Mixer(key in ('AS','ATS'))
        self.ff=nn.Sequential(nn.LayerNorm(16),nn.Linear(16,32),nn.GELU(),nn.Linear(32,16))
        self.head=nn.Linear(16,12)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
    def forward(self,x,slope,coherency):
        nt,nx=x.shape
        tokens=F.pad(x.T,(0,(-nt)%12)).reshape(nx,-1,12)
        z=self.embed(tokens)
        # Separate fixed time and spatial coordinates, no sample labels.
        for_t=torch.arange(z.shape[1],device=x.device,dtype=x.dtype)[:,None]
        for_x=(torch.arange(nx,device=x.device,dtype=x.dtype)+self.offset)[:,None]
        def pos(u):
            a=u*(10000.**(-torch.arange(4,device=x.device,dtype=x.dtype)/4))
            return torch.cat((a.sin(),a.cos()),-1)
        z=z+0.1*(F.pad(pos(for_t),(0,8))[None,:,:]+F.pad(pos(for_x),(8,0))[:,None,:])
        z=self.time(z)
        z=self.space(z.transpose(0,1)).transpose(0,1)
        delta=self.head(z+self.ff(z)).reshape(nx,-1)[:,:nt].T
        return x+coherency.clamp(0,1).square()*delta
