"""T10.1 joint model. CPU, 2 ms. Inputs are unscaled time by trace."""
from pathlib import Path
import sys
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/'T10'))
from joint import Inversion,inverse,band,power,ramp,DT,torch,nn,F,np,SEEDS,load10
torch.set_num_threads(1)

def psd(y):
    win=torch.hann_window(len(y),periodic=False)
    return torch.fft.rfft(y*win[:,None],dim=0).abs().square().mean(1)/win.square().sum()

def pooled(x):
    # Mean over five traces and three consecutive STFT frames, no frequency blur.
    return F.avg_pool2d(x.permute(1,0,2)[None],(5,3),1,(2,1),count_include_pad=False)[0].permute(1,0,2)

class Adaptive(nn.Module):
    def __init__(self,seed=None):
        super().__init__()
        self.core=Inversion() if seed is None else load10(seed,'mixed')
        self.mask=nn.Sequential(nn.Linear(10,24),nn.SiLU(),nn.Linear(24,16),nn.SiLU(),nn.Linear(16,1))
        nn.init.zeros_(self.mask[-1].weight)
        nn.init.constant_(self.mask[-1].bias,1.6)

    def statistics(self,y):
        sigma,rho=self.core.noise(y)
        p=psd(y)
        f=torch.fft.rfftfreq(len(y),DT)
        def avg(a,b):return p[(f>=a)&(f<b)].mean()
        mid=avg(88,109)
        top=avg(156,220)
        # Interpolation from a 4 ms acquisition cuts off above 125 Hz.
        sampled=bool(top<mid*.025 and mid>1e-5)
        scale=5*torch.diff(y,n=4,dim=0).abs().median()/(.67449*70**.5)
        if sampled:
            sigma=(mid*.5).sqrt().clamp(.005,.8)
            rho=sigma.new_tensor(.30)
            scale=sigma*5
        # Estimate a stationary AR spectrum from high-frequency bands independent
        # of the learned prior. Fit the normalized shape, anchored at 88-109 Hz.
        rs=torch.arange(0,96,dtype=y.dtype)[:,None]*.01
        shape=1/(1+rs**2-2*rs*torch.cos(2*torch.pi*DT*f))
        shape=shape/shape[:,(f>=88)&(f<109)].mean(1,keepdim=True)
        j=(shape[:,(f>=156)&(f<220)].mean(1)-top/(mid+1e-12)).abs().argmin()
        pn=mid*(torch.ones_like(f) if sampled else shape[j])
        return (sigma,rho,scale),p,pn

    def forward(self,y,q,mode=''):
        # Shared normalization and noise spectrum for all lateral tiles.
        stats,p,pn=self.statistics(y)
        a=inverse(len(y),*q)[0]
        blocks=[]
        for i in range(0,y.size(1),96):
            lo=max(0,i-16)
            z,_=self.core(y[:,lo:i+112],q,'no_hf',stats)
            blocks.append(z[:,i-lo:i-lo+96])
        z=torch.cat(blocks,1)
        n=128
        win=torch.hann_window(n)
        f=torch.fft.rfftfreq(n,DT)
        ff=torch.fft.rfftfreq(len(y),DT)
        index=torch.round(f*DT*len(y)).long().clamp_max(len(p)-1)
        def st(x):return torch.stft(x.T.contiguous(),n,16,window=win,return_complex=True)
        u,v,b=st(y),st(z),st(a@z)
        noise=pn[index][None,:,None]*win.square().sum()+1e-7
        ey=pooled(u.abs().square())+1e-7
        ez=pooled(v.abs().square())+1e-7
        eb=pooled(b.abs().square())+1e-7
        dot=pooled((u*b.conj()).real)/(ey*eb).sqrt()
        phase=pooled(torch.cat([(u[1:]*u[:-1].conj()).real,torch.zeros_like(u[-1:].real)],0))/ey
        def log(x):return torch.log(x.clamp(1e-5,1e5))*.25
        depth=torch.linspace(0,1,u.size(2))[None,None,:]
        freq=f[None,:,None]
        gy=F.avg_pool1d(p[None,None],9,1,4,count_include_pad=False).flatten()[index][None,:,None]
        feats=[log(ey/noise),log(ez/ey),log(eb/noise),log(gy*win.square().sum()/noise),
               dot,phase.clamp(-1,1),freq/60,depth,log(ez/48),log(noise/48)]
        gain=1.2*torch.sigmoid(self.mask(torch.stack([x.expand_as(ey) for x in feats],-1)).squeeze(-1))
        # Smooth transition preserves the low-frequency solution.
        high=((freq-24)/15).clamp(0,1)
        if mode=='raw':gain=torch.ones_like(gain)
        # Reject unsupported high frequencies when even the section-wide power
        # in the source band cannot be distinguished from estimated noise.
        sub=(ff>=43)&(ff<=62)
        support=((p[sub].mean()/(pn[sub].mean()+1e-10)-1.08)/.95).clamp(0,1)
        g=1+high*(gain-1)
        unrestricted=g
        recovered=None
        if mode not in ('raw','no_guard'):
            if mode=='global' or self.training:
                # Training regularizer, retained as the global ablation.
                gain=gain*(1-(1-support)*((freq-30)/10).clamp(0,1))
                g=1+high*(gain-1)
            elif support<1:
                # Fallback for sections whose global estimate is ambiguous.
                # Estimate support per time frame over the section. Cross-trace
                # agreement can retain a weak wavelet even close to the PSD floor.
                k=(f>=30)&(f<=54)
                spec=u[:,k]
                def smooth(a):
                    return F.avg_pool1d(a[None,None],5,1,2,count_include_pad=False)[0,0]
                energy=smooth(spec.abs().square().mean((0,1)))
                base=noise[:,k].mean()
                cross=smooth((spec[1:]*spec[:-1].conj()).real.mean((0,1)))
                coh=cross/(energy+1.e-7)
                margin=max(.055,2.5/(6*y.shape[1])**.5)
                conf=torch.maximum((energy/base-1.22)/.55,(coh-margin)/.13).clamp(0,1)
                # Relax the section ceiling only when this frame itself has
                # sufficient power in the upper band, not just around 30 Hz.
                upper=(f>=43)&(f<=62)
                ratio=smooth(u[:,upper].abs().square().mean((0,1)))/noise[:,upper].mean()
                ceiling=torch.maximum(support,((ratio-1.25)/1.25).clamp(0,1))
                g=g*(1-high*(1-ceiling[None,None,:]))
                stop=((freq-21)/11).clamp(0,1)
                g=g*(1-stop*(1-conf[None,None,:]))
                if mode!='no_rescue':
                    from coherent import rescue
                    mask=rescue(y,a,pn)
                    valid=F.interpolate((1-conf)[None,None],size=len(y),mode='linear',align_corners=True).view(-1,1)
                    # A physically matched isolated packet can raise conf itself.
                    # Allow it through when surrounding frames are otherwise quiet.
                    quiet=1-F.avg_pool1d(mask.mean(1)[None,None],129,1,64,count_include_pad=False).view(-1,1)
                    recovered=mask*torch.maximum(valid,((quiet-.25)/.4).clamp(0,1))
            if pn[sub].mean()<1.e-5:
                cap=3*(ey/ez).sqrt()
                g=torch.minimum(g,1+high*(cap-1))
        pred=torch.istft(v*g,n,16,window=win,length=len(y)).T
        if recovered is not None and recovered.max()>0:
            missing=torch.istft(v*(unrestricted-g).clamp_min(0),n,16,window=win,length=len(y)).T
            pred=pred+recovered*missing
        return pred,(stats[0],stats[1],support,g[:,(f>=40)&(f<=70)].mean(),z)

def restore101(seed,variant='full'):
    ck=torch.load(OUT/f'{variant}_{seed}.pt',weights_only=True,map_location='cpu')
    assert ck['seed']==seed and ck['variant']==variant
    net=Adaptive()
    net.load_state_dict(ck['weights'])
    return net.eval()

@torch.no_grad()
def predict(net,y,q=(50.,50.),mode=''):
    if np.iscomplexobj(y):raise ValueError("Real amplitudes required")
    obs=torch.as_tensor(np.ascontiguousarray(y),dtype=torch.float32)
    if obs.ndim!=2 or len(obs)<129 or obs.size(1)<2 or not torch.isfinite(obs).all() or not np.isfinite(q).all() or min(q)<=0:
        raise ValueError('Expected finite [time,trace], >=129 samples, >=2 traces and positive Q')
    if not bool(obs.any()):return np.zeros_like(obs.numpy()),dict(sigma=0.,rho=0.,support=0.,gain=0.)
    if obs.std()<1.e-12:raise ValueError("Input has no usable amplitude variation")
    scale=obs.std().clamp_min(1.e-9)
    x,aux=net(obs/scale,q,mode)
    alt,other=net(-obs.flip(1)/scale,q,mode)
    out=((x-alt.flip(1))*.5*scale).numpy()
    if not np.isfinite(out).all():raise ValueError('Invalid result')
    return out,dict(zip(['sigma','rho','support','gain'],[float(v) for v in aux[:4]]))

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('input')
    parser.add_argument('output')
    parser.add_argument('--q',type=float,default=50.)
    parser.add_argument('--seed',type=int,choices=SEEDS,default=91)
    args=parser.parse_args()
    data=np.load(args.input,allow_pickle=False)
    if np.iscomplexobj(data):raise ValueError('Expect real amplitudes')
    out,meta=predict(restore101(args.seed),data,(args.q,args.q))
    with open(args.output,'xb') as f:np.save(f,out)
    print(meta)
