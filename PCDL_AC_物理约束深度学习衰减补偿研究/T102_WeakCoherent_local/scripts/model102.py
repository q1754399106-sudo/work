import os,sys
from pathlib import Path
for var in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']: os.environ[var]='1'
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT.parent/'baseline'
sys.path.insert(0,str(BASE/'T10_1'))
from net101 import Adaptive,restore101,torch,nn,F,DT,np,inverse,predict,band,SEEDS
from slim import Inversion
from functools import lru_cache
W=ROOT/'weights'
R=ROOT/'results'

@lru_cache(6)
def atoms(q):
    n=501
    t=torch.arange(n)
    a=inverse(n,*q)[0]
    u=(torch.pi*DT*torch.tensor([28,38,50])[:,None,None]*(t[:,None]-t)).square()
    return torch.fft.rfft(a@((1-2*u)*torch.exp(-u)),dim=1)

def evidence(y,q,pn):
    # Analytic inner products normalized by expected noise variance.
    n,x=y.shape
    f=torch.fft.rfftfreq(n,DT)
    taper=torch.exp(-.5*((f[None,:]-torch.tensor([30.,38.,47.])[:,None])/7)**2)
    taper=taper*torch.sigmoid((f-21)*2)
    w=taper/(pn+1e-8)
    b=atoms(q)
    scale=((2/n)*(b.abs().square()*(w.square()*pn)[:,:,None]).sum(1)).sqrt()
    yy=torch.fft.rfft(y,dim=0)
    h=(2/n)*(b.mH@(yy*w[:,:,None]))/scale.clamp_min(.0001)[:,:,None]
    # Fractional phase compensation by linear interpolation in time.
    pad=F.pad(h,(5,5,6,6))
    valid=F.pad(torch.ones(1,x),(5,5))
    stacks=[]
    for slope in (-1.,-.5,0.,.5,1.):
        lt=rt=h
        lc=rc=valid[:,5:5+x]
        total=h.abs()
        feats=[]
        for k in range(1,6):
            def shift(j):
                i=6+j*slope
                l=int(i)
                return torch.lerp(pad[:,l:l+n,5+j:5+j+x],pad[:,l+1:l+n+1,5+j:5+j+x],i-l)
            left,right=shift(-k),shift(k)
            lt,rt=lt+left,rt+right
            lc,rc=lc+valid[:,5-k:5-k+x],rc+valid[:,5+k:5+k+x]
            total=total+left.abs()+right.abs()
            if k in [2,5]:
                amp=(lt+rt-h).abs()
                feats.extend([amp/(lc+rc-1).sqrt(),amp/(total+1e-6),
                              torch.maximum(lt.abs()/lc.sqrt(),rt.abs()/rc.sqrt())])
        stacks.append(torch.cat(feats))
    peaks=torch.stack(stacks).amax(0)
    # Pool evidence over wavelet duration, retaining short-aperture lateral support.
    p=F.max_pool2d(peaks[None],(11,1),1,(5,0))
    p=F.avg_pool2d(p,(11,9),1,(5,4),count_include_pad=False)[0]
    p=p.reshape(2,3,3,n,x)
    local=torch.cat([p[:,0]-2.9,(p[:,1]-.8)*5,p[:,2]-2.8]).flatten(0,1)
    global_score=local[3:6].mean(-1,keepdim=True).expand(-1,-1,x)
    fsel=(f>=43)&(f<=62)
    power=torch.fft.rfft(y*torch.hann_window(n,periodic=False)[:,None],dim=0).abs().square().mean(1)/(3*(n-1)/8)
    r=power[fsel].mean()/(pn[fsel].mean()+1e-9)
    return torch.cat([local,global_score,((r-1.22)*6).expand(1,n,x)]).clamp(-4,5)

class CoherentGate(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp=nn.Sequential(nn.Linear(22,20),nn.SiLU(),nn.Linear(20,1))
    def forward(self,f,asym):
        if not asym:
            f=torch.cat([f[:12],torch.zeros_like(f[12:18]),f[18:]])
        raw=self.mlp(f.permute(1,2,0)).squeeze(-1)
        return raw+2*f[-1]+1.7*f[18]+f[3]-2.

class Network(Adaptive):
    def __init__(self,learn=True):
        nn.Module.__init__(self)
        self.core=Inversion()
        self.mask=nn.Sequential(nn.Linear(10,24),nn.SiLU(),nn.Linear(24,16),nn.SiLU(),nn.Linear(16,1))
        if learn:self.detector=CoherentGate()
        self.core.requires_grad_(False)
    def forward(self,y,q,mode=''):
        if not hasattr(self,'detector'):return super().forward(y,q,mode)
        assert len(y)==501
        stats,_,pn=self.statistics(y)
        x,aux=super().forward(y,q,'no_guard')
        f=evidence(y,q,pn)
        logits=self.detector(f,mode!='no_asym')
        if mode!='no_hardguard':
            from calibrate import calibrate
            logits=calibrate(f,logits)
        pred=combine(x,logits,y,pn,mode=='no_hardguard')
        return pred,aux

def combine(x,logits,y,pn,unguarded=False):
    # Complementary FIR-like spectral split. Logistic confidence controls
    # unsupported upper-band energy, gain cap only for near-zero noise PSD.
    n=len(x)
    f=torch.fft.rfftfreq(n,DT)
    win=(.5-.5*torch.cos(torch.pi*((f-21)/11).clamp(0,1)))[:,None]
    z=torch.fft.rfft(x,dim=0)
    if not unguarded and pn[(f>=43)&(f<=62)].mean()<1e-5:
        obs=torch.fft.rfft(y,dim=0)
        cap=3*obs.norm(dim=1)/z.norm(dim=1).clamp_min(1e-7)
        z=z*(1+win*(cap[:,None].clamp_max(1)-1))
    low=torch.fft.irfft(z*(1-win),n=n,dim=0)
    high=torch.fft.irfft(z*win,n=n,dim=0)
    g=F.avg_pool1d(logits.sigmoid().T[:,None],7,1,3,count_include_pad=False)[:,0].T
    return low+high*g

def init(seed,variant):
    torch.manual_seed(seed)
    net=Network(variant!='pruned')
    state=restore101(seed).state_dict()
    for name in ['weight','bias']:
        k='core.gates.4.'+name
        state[k]=state[k][[0,2]]
    miss,extra=net.load_state_dict(state,strict=False)
    assert not extra and all(k.startswith('detector.') for k in miss)
    return net

def load(seed,variant='full'):
    m=Network(variant!='pruned')
    m.load_state_dict(torch.load(W/f'{variant}_{seed}.pt',weights_only=True,map_location='cpu'))
    return m.eval()

def infer(net,y,q=(50.,50.),mode=''):
    if np.shape(y)[0]!=501:raise ValueError('Expected 501 samples at 2 ms')
    return predict(net,y,q,mode)[0]

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('input')
    parser.add_argument('output')
    parser.add_argument('--q',type=float,nargs=2,default=(50.,50.))
    parser.add_argument('--seed',type=int,choices=SEEDS,default=91)
    args=parser.parse_args()
    with open(args.output,'xb') as file:
        np.save(file,infer(load(args.seed),np.load(args.input),tuple(args.q)))

