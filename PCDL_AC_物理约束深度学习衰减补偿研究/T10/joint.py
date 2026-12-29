"""T10 joint inversion. CPU float32, time x trace, 2 ms dt."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'T9_3'))
from refine import (torch,nn,F,np,DT,band,power,ramp,upstream,SEEDS,inverse)
from model import T90,prepare
from deep import Correction
from lateral import Refiner,context,protection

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
    def __init__(self,init_seed=None):
        super().__init__()
        if init_seed is None:
            self.encoder=T90('physics')
            self.dual=Correction()
            self.edge=Refiner('full')
            self.dip=Refiner('open')
        else:
            self.encoder,self.dual,self.edge,self.dip=upstream(init_seed)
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



def load10(seed=91,variant='joint'):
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
