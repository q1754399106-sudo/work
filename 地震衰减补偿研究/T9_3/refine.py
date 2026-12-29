"""T9.3. All waveforms have axes [time,trace], dt=2 ms. Frozen T9.2 upstream."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'T9_2'))
from lateral import (np,torch,nn,F,DT,band,smooth,warp,shifts,load,restore,refiner,
                     inverse,encode,adaptive,protection,ramp)

VARIANTS=('adaptive','fixed','single')
SEEDS=(91,92,93)


def upstream(seed):
    return load('physics',seed),restore(seed),refiner(seed),refiner(seed,'open')


def power(a,n=21):
    return smooth(a.square(),n).clamp_min(0)


def directional(z,h,innov):
    # Match on broadband data; measure high-band agreement independently.
    stack=torch.stack([z,h,innov])
    nx=z.size(1)
    merged=torch.zeros_like(stack)
    mass=torch.zeros_like(z)
    supports=[]
    for side in (-1,1):
        ix=(torch.arange(nx)+side).clamp(0,nx-1)
        lag,conf=shifts(z,z[:,ix])
        aligned=warp(stack[:,:,ix],lag)
        coh=(2*smooth(h*aligned[1],21)/(power(h)+power(aligned[1])+.01)).clamp(-1,1)
        w=(conf.sqrt()*coh.relu())*(ix!=torch.arange(nx))
        supports.append(w)
        merged+=w*aligned
        mass+=w
    return (merged-mass*stack)/(1+mass),torch.minimum(*supports),torch.maximum(*supports)


@torch.no_grad()
def prepare93(nets,y,q):
    base,head,protected,aligned=nets
    c=encode(base,head,y,q)
    z=adaptive(c,protected,aligned)
    a,_,_,fine=inverse(len(y),*q)
    innov=fine@(y-a@z)
    h=band(z)
    # Limit feature magnitudes in quiet zones and reduce strong-event dominance.
    energy=power(z).sqrt()
    scale=(.20+energy).clamp_max(6.)
    henergy=power(h).sqrt()
    delta,lo,hi=directional(z,h,innov)
    noise=c['full'][4]/5
    obs_h=band(y)
    support=power(obs_h)/(power(obs_h)+.17*noise.square()+1e-6)
    pack=torch.stack([z/scale,h/scale,innov/scale,band(innov)/scale,
                      (c['full'][0]-z)/scale,energy.log1p(),henergy/scale,
                      c['full'][3],noise*5,support,protection(c),
                      lo,hi,delta[0]/scale,delta[1]/scale,delta[2]/scale])
    return z,h,scale,pack


class Calibrator(nn.Module):
    def __init__(self,mode):
        super().__init__()
        if mode not in VARIANTS:
            raise ValueError(mode)
        self.mode=mode
        self.layers=nn.Sequential(nn.Conv1d(16,32,7,padding=3),nn.SiLU(),
            nn.Conv1d(32,32,5,padding=4,dilation=2),nn.SiLU(),
            nn.Conv1d(32,24,5,padding=2),nn.SiLU(),
            nn.Conv1d(24,4,5,padding=2))
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self,inputs):
        z,h,scale,x=inputs
        if self.mode=='single':
            x=torch.cat([x[:11],torch.zeros_like(x[11:])])
        low,detail,rel,gain=self.layers(x.permute(2,0,1)).permute(1,2,0)
        confidence=smooth(rel,9).sigmoid()
        if self.mode=='fixed':
            confidence=torch.full_like(z,.5)
        # Shrink unreliable energy, allow bounded amplification where supported.
        strength=.15+.85*confidence
        mult=1+.50*strength*torch.tanh(smooth(gain,9))-.52*(1-confidence).square()
        if self.mode=='fixed':
            mult=torch.ones_like(mult)
        correction=.40*scale*low.tanh()
        high=band((mult-1)*h+.5*scale*strength*detail.tanh())
        weight=ramp(len(z))
        return z+weight*(correction+high),confidence,1+weight*(mult-1)


def restore93(seed,mode='adaptive'):
    ck=torch.load(ROOT/f'{mode}_{seed}.pt',map_location='cpu',weights_only=True)
    assert ck['seed']==seed and ck['mode']==mode
    model=Calibrator(mode)
    model.load_state_dict(ck['weights'])
    return model.eval()


@torch.no_grad()
def consensus(nets,head,y,q,inputs=None):
    """Same section, two symmetry-related views. No time reversal or reference data."""
    a=inputs if inputs is not None else prepare93(nets,y,q)
    b=prepare93(nets,-y.flip(1),q)
    xa,ra,ga=head(a)
    xb,rb,gb=head(b)
    zb=-b[0].flip(1)
    mean=(a[0]+zb)*.5
    confidence=(ra+rb.flip(1))*.5
    h1,h2=a[1],-b[1].flip(1)
    agreement=(1-power(h1-h2)/(power(h1)+power(h2)+.01)).clamp(0,1)
    support=.5*(a[3][12]+b[3][12].flip(1))
    # Shrink weak, uncorroborated energy. Protect coherent events from aggressive revision.
    trust=(.22+.42*(1-confidence)+.16*support)*(.5+.5*agreement)
    w=ramp(len(y))
    baseline=a[0]+w*(mean-a[0])
    residual=.5*((xa-a[0])-(xb-b[0]).flip(1))
    # Conflicting predictions and intermediate reliability indicate uncertain
    # signal. Do not let a large learned residual erase it.
    certainty=(2*confidence-1).abs().square()
    ratio=power(residual)/(power(mean)+.01)
    trust=trust*(.12+.88*certainty)/(1+8*ratio)
    pred=baseline+trust*residual
    mult=1+trust*((ga+gb.flip(1))*.5-1)
    return pred,confidence,mult,baseline,trust,agreement

