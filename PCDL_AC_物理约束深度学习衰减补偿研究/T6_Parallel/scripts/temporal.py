import torch
from torch import nn
import torch.nn.functional as F

class Temporal(nn.Module):
    """Shared forward/backward selective SSM on 6-sample windows."""
    def __init__(self, mode):
        super().__init__()
        self.mode=mode
        self.encode=nn.Linear(18,16)
        self.decode=nn.Linear(16,96)
        self.proj=nn.Linear(16,16)
        self.conv=nn.Conv1d(8,8,4,groups=8,padding=3)
        self.select=nn.Linear(8,16)
        self.log_A=nn.Parameter(torch.arange(1.,5.).log().repeat(8,1))
        self.D=nn.Parameter(torch.ones(8))
        self.out=nn.Linear(8,16,bias=False)

    def forward(self,x):
        nt=x.size(2)
        patch=F.pad(x[0].permute(2,1,0),(0,0,0,(-nt)%6)).reshape(x.size(3),-1,18)
        z=self.encode(patch)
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
        h=torch.cat(parts,1) if self.mode!='Local' else drive
        y=(h*c.unsqueeze(2)).sum(-1)+self.D*u
        f,r=self.out(y*F.silu(g)).chunk(2)
        y=f if self.mode=='Uni' else (f+r.flip(1))/2
        return self.decode(z+y).reshape(x.size(3),-1,16)[:,:nt].permute(2,1,0).unsqueeze(0)


class Parallel(nn.Module):
    def __init__(self,cnn,mode):
        super().__init__()
        self.cnn=cnn
        self.ssm=Temporal(mode)
        self.gate=nn.Conv2d(32,16,1)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)
        self.fixed=mode=='Fixed'

    def forward(self,x):
        a,b=self.cnn(x),self.ssm(x)
        g=0.5 if self.fixed else self.gate(torch.cat([a,b],1)).sigmoid()
        if not self.training and not self.fixed:
            self.stats=(g.mean().item(),g.std().item())
        return a+g*(b-a)
