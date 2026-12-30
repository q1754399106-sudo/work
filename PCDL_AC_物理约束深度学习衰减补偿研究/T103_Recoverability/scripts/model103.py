"""T10.3 inference, [501, traces] unscaled amplitudes, 2 ms."""
from data103 import *
from criterion import estimate,DT,roll_on
from scipy.fft import dct,idct,rfft,rfftfreq
def lateral_risk(y):
    a=rfft(y*np.hanning(len(y))[:,None],axis=0)
    f=rfftfreq(len(y),DT)
    b=a[(f>=85)&(f<=110)]
    return float(np.vdot(b[:,1:],b[:,:-1]).real/max(norm(b[:,1:])*norm(b[:,:-1]),1e-24))
def band_risk(y):
    # Median over short frames keeps a single isolated reflector from
    # determining the spatial-noise screen.
    frames=np.lib.stride_tricks.sliding_window_view(y,96,axis=0)[::48]
    f=rfftfreq(96,DT)
    b=rfft(frames*np.hanning(96),axis=-1)[:,:,(f>=30)&(f<=70)]
    cross=(b[:,1:]*b[:,:-1].conj()).real.sum((1,2))
    total=np.sum(abs(b)**2,axis=(1,2))
    return float(np.median(cross/np.maximum(total,1.e-24)))
def hp(y):
    f=np.arange(len(y))/(2*DT*len(y))
    return idct(dct(y,axis=0)*roll_on(f,29.,37.)[:,None],axis=0)
def plan(y,q,support):
    # Fixed applicability check, with no dependence on filenames or targets.
    rho=lateral_risk(y)
    spatial=band_risk(y)
    if abs(spatial)>.12 or support>=1-1.e-6 or abs(rho)>.12 or y.shape[1]<48 or not np.any(y):
        return None,dict(active=0,rho_x=rho,rho_band=spatial,accepted=0,direct=0)
    proposed,meta=estimate(y,q)
    return proposed,dict(active=1,rho_x=rho,rho_band=spatial,**meta)
def correct(base,proposal,meta,mode='full'):
    if proposal is None:return base
    fade=roll_on(np.arange(len(base))*DT,.58,.695)[:,None]
    if mode=='reject' or not meta['accepted'] or (mode=='direct' and not meta['direct']):
        return base-fade*hp(base)
    return base+fade*hp(proposal-base)
def run(y,q=(50.,50.),seed=91,mode='full'):
    y=np.asarray(y)
    q=tuple(q)
    if y.ndim!=2 or len(y)!=501 or y.shape[1]<2 or len(q)!=2:raise ValueError('Expected 501 samples and two Q endpoints')
    if mode not in ['full','direct','reject']:raise ValueError(mode)
    z,st=predict(restore101(seed),y,q)
    proposal,meta=plan(y,q,st['support'])
    return correct(z,proposal,meta,mode),dict(support=st['support'],**meta)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('input')
    p.add_argument('output')
    p.add_argument('--q',nargs=2,type=float,default=(50.,50.))
    p.add_argument('--seed',choices=SEEDS,type=int,default=91)
    p.add_argument('--mode',choices=['full','direct','reject'],default='full')
    args=p.parse_args()
    z,d=run(np.load(args.input,allow_pickle=False),args.q,args.seed,args.mode)
    with open(args.output,'xb') as f:np.save(f,z)
    print(json.dumps(d,indent=2))

