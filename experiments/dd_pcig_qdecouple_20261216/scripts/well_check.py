"""W only. No data loaded on import."""
import numpy as np
def load_matrix(sigma,k,disable_tan=False):
    val,vec=np.linalg.eigh(sigma)
    root=(vec*np.sqrt(np.maximum(val,0)))@vec.T
    return np.array([[.5,0,.5],[0,-4*k,-2*k],[0 if disable_tan else .5,0,0]])@root
def mix(bases,coeff):
    return coeff.reshape(-1,9)@bases.reshape(9,-1)

from pathlib import Path
import os,warnings
FILES={
'F-11 A':{'15_9_F_11A_NPD7079.las':'b27b2d10a88695cc486ad2b165ed10623ba49d3122d61da662efdf3f6d4ab5ff',
'15_9_F_11A_survey.csv':'175cf8dff7b0322926ec644ff687fb3e2016285cdee33b9c1c54313e32e18e8a'},
'F-1 A':{'15_9_F_1A_NPD7224.las':'5a37fa49bc9223cde5657e29a39189e47bac9b53b0b47c9b010905f390ca3e7a',
'15_9_F_1A_survey.csv':'56b51b7f55c258ffe813bec185b5be9a338077517e7652f025cf848a6d293535'}}
def segments(las,survey,size=11,dt=.002):
    from scipy.integrate import cumulative_trapezoid
    md=np.asarray(las.index)
    tvd=np.interp(md,survey['md_m'],survey['tvdss_m'] if 'tvdss_m' in survey.dtype.names else survey['tvd_m'])
    with np.errstate(divide='ignore',invalid='ignore'):
        data=np.column_stack((304800/las['DT'],304800/las['DTS'],las['RHOB']))
    data[~np.isfinite(data)]=np.nan
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        filt=np.nanmedian(np.lib.stride_tricks.sliding_window_view(np.pad(data,((size//2,size//2),(0,0)),constant_values=np.nan),size,axis=0),axis=-1)
    rat=filt[:,0]/filt[:,1]
    valid=np.isfinite(filt).all(1)&(rat>=1.4)&(rat<=4)&(filt[:,2]>=1.8)&(filt[:,2]<=3.2)
    missing=~valid|~np.isfinite(data).all(1)
    pos=np.where(valid)[0]
    stats=[]; pieces=[]; ks=[]; bad=total=0
    for run in np.split(pos,np.where(np.diff(md[pos])>10)[0]+1):
        if len(run)<2: continue
        sl=slice(run[0],run[-1]+1)
        vp,vs,rho=[np.interp(md[sl],md[run],col[run]) for col in filt.T]
        twt=cumulative_trapezoid(2/vp,tvd[sl],initial=0)
        if twt[-1]<.15: continue
        idx=np.floor(twt/dt).astype(int)
        count=np.bincount(idx)
        def avg(x): return np.bincount(idx,x)[count>0]/count[count>0]
        rh=avg(rho)
        p,s=[np.sqrt(1/(rh*avg(1/(rho*v**2)))) for v in (vp,vs)]
        ks.extend((s/p)**2)
        pieces.append(np.diff(np.log(np.column_stack([p,s,rh])),axis=0))
        bad+=missing[sl].sum(); total+=len(vp)
        stats.append(dict(md=md[run[[0,-1]]],tvd=tvd[run[[0,-1]]],twt=twt[-1],n=len(vp),missing=int(missing[sl].sum()),n_diff=len(p)-1))
    return stats,pieces,np.mean(ks) if ks else None,bad/total if total else None
def spectra(seq,dt=.002,hi=26):
    f=np.fft.rfftfreq(4096,dt)
    sel=(f>=10)&(f<=hi)
    S=0
    for x in seq:
        w=np.arange(len(x))
        w=.5-.5*np.cos(np.pi*np.minimum(1,np.minimum(w,w[::-1])/(.1*len(x))))
        X=np.fft.rfft((x-x.mean(0))*w[:,None],4096,axis=0)[sel]
        S=S+X[:,:,None]*X[:,None,:].conj()
    return f[sel],S
def sigma(seq,dt=.002,hi=26): return spectra(seq,dt,hi)[1].real.sum(0)
def describe(seq,k,S):
    A=np.array([.5,0,.5]); B=np.array([.5,-4*k,-2*k])
    def slope(xs):
        f,cross=spectra(xs)
        ratio=abs((A@cross@B)/(A@cross@A))
        return np.polyfit(np.log(f),ratio,1)[0]
    pairs=[S[i,j]/np.sqrt(S[i,i]*S[j,j]) for i,j in [(0,1),(0,2),(1,2)]]
    up=slope([x[:len(x)//2] for x in seq])
    lo=slope([x[len(x)//2:] for x in seq])
    return np.array([*pairs,(A@S@B)/np.sqrt((A@S@A)*(B@S@B)),up,lo,up-lo])
def prepare(t,name,seed):
    import lasio
    root=Path(os.environ['WELL_DIR'])
    f,g=FILES[name]
    las=lasio.read(str(root/f))
    survey=np.genfromtxt(root/g,delimiter=',',names=True,encoding='utf-8-sig',case_sensitive='lower')
    stats,x,k,frac=segments(las,survey)
    record=dict(sha256=FILES[name],segments=stats,missing_frac=frac,K=k,Sigma=None,corr=None,corr_AB=None,
                p_on=None,p_on_ci=None,verdict=['UNDET']*2,sensitivity=None,descriptive=None)
    if not x: return record,[]
    S=sigma(x)
    v=describe(x,k,S)
    co=[load_matrix(S,k)]
    rng=np.random.default_rng(seed)
    boot=[]
    for _ in range(200):
        b=[rng.multivariate_normal(np.zeros(3),S,len(z)) for z in x]
        sb=sigma(b)
        co.append(load_matrix(sb,k))
        boot.append(describe(b,k,sb))
    co.append(load_matrix(sigma(x,hi=60),k))
    for window,dt in [(31,.002),(11,.001)]:
        _,xx,kk,_=segments(las,survey,window,dt)
        co.append(load_matrix(sigma(xx,dt),kk))
    cal=las['CALI']-las['BS']
    record.update(Sigma=S,corr=v[:3],corr_AB=v[3],descriptive=dict(
        cali_excess=np.mean(cal[np.isfinite(cal)]>2) if np.isfinite(cal).any() else None,
        slope_upper=v[4],slope_lower=v[5],upper_minus_lower=v[6],
        ci_order=['VpVs','VpRho','VsRho','AB','upper','lower','upper-lower'],ci=np.quantile(boot,[.025,.975],axis=0).T))
    return record,co
def single(p,frac):
    if frac is None or frac>.05: return ['UNDET']*2
    return ['PASS' if l>=.50 else 'FAIL' if h<.50 else 'UNDET' for l,h in p]
def execute(t):
    for files in FILES.values():
        for f,h in files.items():
            if t.sha(Path(os.environ['WELL_DIR'])/f)!=h: raise RuntimeError('hash mismatch '+f)
    fr=t.read(t.FREEZE)
    threshold=np.array(list(fr['t_cal']['wide'].values()))
    wells={}; coeff=[]; ids={}
    for i,name in enumerate(FILES):
        wells[name],c=prepare(t,name,490011+i)
        if c:
            ids[name]=len(coeff)
            coeff.extend(c)
    t.dump(t.TMP/'well_segments.json',wells)
    if not coeff:
        t.dump(t.TMP/'wells.json',dict(well=wells,wiring=[]))
        np.savez(t.TMP/'well.npz',empty=np.array([]))
        return
    norm=lambda c: np.array(c)/np.linalg.norm(c,axis=(1,2),keepdims=True)
    cc=norm(coeff)
    idx=list(ids.values())
    a=t.AX['wide']
    bank={e:np.stack([t.kernel(eta=e,kind=b) for b in ['A','sin','tan']]) for e in [0,10]}
    def basis(n,e):
        r=np.hstack([t.reflect(t.spectrum(start+n)) for start in [450001,460001,470001]])
        return (bank[e]@r).reshape(3,450,3,40).transpose(0,2,1,3).copy()
    def compute(base,c):
        y=mix(base,c).reshape(-1,3,25,6,40)
        return t.reading(t.fits(t.power(y),a,t.FT))
    wire=[]
    b=np.zeros((3,3,450,40),complex)
    rng=np.random.default_rng(300001)
    for j in range(3):
        r=t.reflect(t.spectrum(rng))
        b[:,j]=bank[10]@r
    # Evaluate on trace realization 300001 for all independent channels using successive draws of the same RNG.
    for name,j in ids.items():
        unit=load_matrix(np.eye(3),wells[name]['K'])
        h=compute(b,norm([coeff[j],unit]))
        wire.append(t.wiring('Sigma '+name,load_matrix,'@root',h[0,:,0],h[1,:,0]))
    def seed(n):
        base=basis(n,10)
        hh=np.concatenate([compute(base,cc[j:j+24]) for j in range(0,len(cc),24)])
        return dict(h10=hh,h0=compute(basis(n,0),cc[idx]))
    data=t.parallel(seed,600,'well',workers=3)
    np.savez(t.TMP/'well.npz',**data,coeff=cc)
    def on(x): return t.gate(x[...,0],x[...,1],threshold)
    p=on(data['h10']).mean(0)
    for i,(name,j) in enumerate(ids.items()):
        rec=wells[name]
        ci=np.quantile(p[j+1:j+201],[.025,.975],axis=0).T
        rec.update(p_on=p[j],p_on_ci=ci,verdict=single(ci,rec['missing_frac']),
                   sensitivity=dict(zip(['10-60Hz','median31','dt1ms'],p[j+201:j+204])))
        h=data['h10'][:,j]
        use=np.where(on(h),h[...,0],0)
        rec['descriptive'].update(false_on=on(data['h0'][:,i]).mean(0),
           loss_reduction={op:[1-t.loss(a[z,0],10,use[:,z],op).mean()/t.loss(a[z,0],10,0,op)[0] for z in range(2)] for op in t.OPS})
    t.dump(t.TMP/'wells.json',dict(well=wells,wiring=wire))
