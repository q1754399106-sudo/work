import torch
from torch import nn
import torch.nn.functional as F

class Temporal(nn.Module):
    """Shared forward/backward selective SSM on 12-sample windows."""
    def __init__(self, mode):
        super().__init__()
        self.mode=mode
        self.proj=nn.Linear(16,16)
        self.conv=nn.Conv1d(8,8,4,groups=8,padding=3)
        self.select=nn.Linear(8,16)
        self.log_A=nn.Parameter(torch.arange(1.,5.).log().repeat(8,1))
        self.D=nn.Parameter(torch.ones(8))
        self.out=nn.Linear(8,16,bias=False)

    def forward(self,x):
        nt=x.size(2)
        z=F.avg_pool2d(x,(12,1),ceil_mode=True)[0].transpose(0,2)
        n=z.size(1)
        u,g=self.proj(torch.cat([z,z.flip(1)])).chunk(2,-1)
        u=F.silu(self.conv(u.transpose(1,2))[:,:,:n].transpose(1,2))
        dt,b,c=self.select(u).split([8,4,4],-1)
        dt=F.softplus(dt-3).unsqueeze(-1)
        decay=-dt*self.log_A.exp()
        drive=dt*u.unsqueeze(-1)*b.unsqueeze(2)
        # Parallel prefix solution within short chunks, carrying state across chunks.
        state=0
        parts=[]
        for a,v in zip(decay.split(16,1),drive.split(16,1)):
            p=a.cumsum(1).exp()
            h=p*(state+(v/p).cumsum(1))
            state=h[:,-1:]
            parts.append(h)
        h=torch.cat(parts,1) if self.mode!='Local' else drive*decay.exp()
        y=(h*c.unsqueeze(2)).sum(-1)+self.D*u
        f,r=self.out(y*F.silu(g)).chunk(2)
        y=f if self.mode=='Uni' else (f+r.flip(1))/2
        return x+y.transpose(0,2).unsqueeze(0).repeat_interleave(12,2)[:,:,:nt]
