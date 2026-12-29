"""Parallel X1 and spatial axial Transformer. Each stage has its own weights."""
import torch
from torch import nn
from torch.nn import functional as F

class Hybrid(nn.Module):
    def __init__(self,cnn,mode):
        super().__init__()
        self.cnn=cnn
        self.mode=mode
        self.offset=0
        self.embed=nn.Linear(12,16)
        self.norm=nn.LayerNorm(16)
        self.qkv=nn.Linear(16,48)
        self.proj=nn.Linear(16,16)
        self.ff=nn.Sequential(nn.LayerNorm(16),nn.Linear(16,32),nn.GELU(),nn.Linear(32,16))
        self.head=nn.Linear(16,12)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.gate=nn.Parameter(torch.tensor(0.))
        self.bypass=False
    def forward(self,x,slope,coherency):
        local=self.cnn(x,slope,coherency)
        if self.bypass:return local
        nt,nx=x.shape
        tokens=F.pad(x.T,(0,(-nt)%12)).reshape(nx,-1,12).transpose(0,1)
        z=self.embed(tokens)
        b,n,d=z.shape
        idx=torch.arange(nx,device=x.device)
        def pos(u):
            a=u[:,None]*(10000.**(-torch.arange(4,device=x.device,dtype=x.dtype)/4))
            return torch.cat([a.sin(),a.cos()],-1)
        z=z+.1*(F.pad(pos(torch.arange(b,device=x.device)),(0,8))[:,None,:]+F.pad(pos(idx+self.offset),(8,0))[None,:,:])
        q,k,v=self.qkv(self.norm(z)).reshape(b,n,3,2,8).permute(2,0,3,1,4).unbind(0)
        if self.mode=='B4P':
            u=v*(2*torch.sigmoid((q*k).sum(-1,keepdim=True)/8**.5))
        else:
            mask=((idx[:,None]-idx).abs()<=3) if self.mode=='B4L' else None
            u=F.scaled_dot_product_attention(q,k,v,attn_mask=mask)
        z=z+self.proj(u.transpose(1,2).reshape(b,n,d))
        delta=self.head(z+self.ff(z)).transpose(0,1).reshape(nx,-1)[:,:nt].T
        return local+self.gate.sigmoid()*coherency.clamp(0,1).square()*delta
