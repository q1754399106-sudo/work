"""Paired diagnostics for T10. All spectra use the locked deep window."""
from pathlib import Path
import sys,csv
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/'T10'))
from joint import *
from score93 import load_case,edge_masks,weak_areas,measurements,write,summarize,spectrum,norm
from predict93 import infer93
from scipy.signal import lfilter,hilbert
torch.set_num_threads(1)

def fidelity(ref,z):
    u,v=spectrum(ref),spectrum(z)
    w=np.abs(u)**2
    selected=w>=.01*w.max()
    ang=np.abs(np.angle(v*u.conj(),deg=True))
    ang[np.abs(v)==0]=180
    return dict(phase_deg=np.average(ang[selected],weights=w[selected]),
                power_kept=w[selected].sum()/w.sum(),
                amp_err=norm(np.abs(v)-np.abs(u))/norm(u))

def score_one(name,data,seed,key,out,regions):
    assert np.isfinite(out).all()
    return dict(section=name,seed=seed,model=key,**measurements(data,out,regions),
                **fidelity(data['reference'],out))

def export(label,rows):
    keys=dict.fromkeys(k for row in rows for k in row)
    write(OUT/(label+'.csv'),[{k:r.get(k,'') for k in keys} for r in rows])
    write(OUT/(label+'_summary.csv'),summarize(rows,['section','model']))

def standard(ablate=False):
    rows=[]
    for name in ['control','marmousi']:
        data=load_case(name)
        reg=(*edge_masks(data),*weak_areas(data))
        for s in SEEDS:
            for k,folder in [('T93',ROOT.parent/'T9_3'),('T10',ROOT)]:
                z=np.load(folder/name/f'{k}_{s}.npy')
                rows.append(score_one(name,data,s,k,z,reg))
            if ablate:
                from refit import FLAGS
                for k,flag in FLAGS.items():
                    ck=torch.load(OUT/f'{k}_{s}.pt',map_location='cpu',weights_only=True)
                    assert ck['variant']==k and ck['seed']==s
                    net=load10(s,'joint')
                    net.load_state_dict(ck['weights'])
                    z=invert(net,torch.Tensor(data['observed']),(float(data['q']),)*2,flag)[0].numpy()
                    rows.append(score_one(name,data,s,k,z,reg))
                    print(name,s,k,ck['step'],flush=True)
    export('standard' if ablate else 'fidelity',rows)

def geology(name):
    # Same TWT interpolation for both, different velocity parameterizations.
    nx=241
    if name=='viking':
        v=np.load(OUT.parent/'M6_PhysicsCoupled/data/viking_initial_vp_12.5m.npy')
        mid=v.shape[1]//2
        v=v[:,mid-120:mid+121]
        dz=12.5
        start=1.15
    else:
        rng=np.random.default_rng(141115)
        x=np.linspace(-1,1,nx)[None]
        dz=2.5
        z=dz*np.arange(1100)[:,None]
        fault=65*(x>(-.5+z*.00021))-42*(x>(.56-z*.00012))
        fold=95*np.cos(5*x+z/780)+38*np.sin(8*x-z/1100)
        geo=z-fault-fold
        unconformity=755+37*np.sin(5*x)
        geo=np.where(z<unconformity,z-26*np.sin(4*x)+2500,geo)
        tops=np.r_[0,np.cumsum(rng.uniform(8,53,200))]
        contrasts=rng.normal(0,.065,len(tops))
        layers=contrasts[np.searchsorted(tops,geo,side='right')-1]
        amp=np.where((geo>1220)&(geo<1480),.25,1.)
        channel=((x-.16)/.3)**2+((geo-1160)/45)**2<1
        v=(1950+.78*z)*(1+layers*amp-.095*channel)
        start=.35
    tau=np.zeros_like(v)
    tau[1:]=np.cumsum(4*dz/(v[1:]+v[:-1]),axis=0)
    ts=start+DT*np.arange(-40,541)
    assert ts[-1]<tau[-1].min()
    imp=np.stack([np.interp(ts,tau[:,j],v[:,j]) for j in range(nx)],1)**1.25
    r=np.zeros_like(imp)
    r[1:]=np.diff(imp,axis=0)/(imp[1:]+imp[:-1])
    a=(np.pi*30*DT*np.arange(-40,41))**2
    wave=(1-2*a)*np.exp(-a)
    if name=='fold':
        wave=np.real(hilbert(wave)*np.exp(1j*np.deg2rad(20)))
    return np.stack([np.convolve(trace,wave,'valid') for trace in r.T],1)

def blind():
    rows=[]
    for name in ['viking','fold']:
        ref=geology(name)
        assert ref.shape==(501,241)
        clean=inverse(501,50.,50.)[0].numpy()@ref
        d=dict(reference=ref,time_s=np.arange(501)*DT,distance_km=np.arange(241)*.0125)
        reg=(*edge_masks(d),*weak_areas(d))
        print(name,ref.std(),ref[350:].std(),reg[2].sum(),reg[3].sum(),flush=True)
        for i,rho in enumerate([0.,.75]):
            n=lfilter([1],[1,-rho],np.random.default_rng(210110+(name=='fold')).normal(size=ref.shape),axis=0)
            y=clean+n*norm(clean)/norm(n)*10**(-15/20)
            tag=name+('_ar' if i else '_white')
            sample=dict(observed=y,reference=ref)
            for s in SEEDS:
                for key in ['T93','T10','T10white']:
                    if key=='T93':
                        z=infer93(y,50.,50.,s)
                    else:
                        z=invert(load10(s,'mixed'),torch.Tensor(y),(50.,50.),'white' if key=='T10white' else '')[0].numpy()
                    rows.append(score_one(tag,d,s,key,z,reg))
                    if s==91: sample[key]=z
                print(tag,s,flush=True)
            np.savez_compressed(OUT/(tag+'.npz'),**sample)
    export('external',rows)

if __name__=='__main__':
    if 'refit' in sys.argv: standard(True)
    else:
        standard()
        blind()
