"""Frozen A. All angles in radians internally, all reported readings in 1000/Q.
Compose the linear forward and migration matrices before applying real reflectivities.
"""
import os, sys, hashlib, json, subprocess, shutil, time, inspect, itertools, datetime
from pathlib import Path
from functools import lru_cache
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
from numpy import pi
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results'
TMP=Path(os.environ['DD_WORK'])
REPO=ROOT.parents[1]
BRIDGE=REPO/'地震衰减补偿研究/eta_to_rtm_bridge_20261216/scripts/bridge_theory.py'
ANCHOR='734f118c838fa2802d8323a3d0049d81b8c43f8c'
def sha(p):
    with open(p,'rb') as fp: return hashlib.file_digest(fp,'sha256').hexdigest()
SPEC=ROOT/'02_REVIEW_AND_SPEC_v3_FROZEN.md'
assert sha(SPEC)=='1072af55f32edd79d942b37f51e0249369bed42bed0752c3d23afc877496cafb'
assert sha(BRIDGE)=='1e171887707fbd8b4e1f801477b7b1fca03edde70553fbcbd4ef682d3df71c94'
sys.path.insert(0,str(BRIDGE.parent))
import bridge_theory as bridge
def dump(p,o):
    tmp=p.with_suffix('.part')
    tmp.write_text(json.dumps(o,ensure_ascii=False,allow_nan=False,default=lambda x:x.tolist(),indent=None),encoding='utf8')
    tmp.replace(p)
def read(p): return json.loads(p.read_text(encoding='utf8'))
def now(): return datetime.datetime.now().astimezone().isoformat()
def git(*args): return subprocess.check_output(['git','-C',str(REPO),*args],encoding='utf8').strip()
def resource():
    import ctypes
    buf=(ctypes.c_ulonglong*8)()
    buf[0]=64
    assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(buf))
    return dict(available=int(buf[2]),disk=shutil.disk_usage('D:/').free)
def check():
    r=resource()
    print(r,flush=True)
    if r['available']<4_000_000_000 or r['disk']<30_000_000_000: raise RuntimeError('resource limit')
    return r
Z=np.arange(150,2281,5)
F=np.linspace(8,38,76)
P=np.linspace(-.0004,.0004,201)
FT=np.linspace(12,24,25)
TH=np.deg2rad([0,12,20,26,32,38])
TN=2.3646242510102993
C=[0,-.8,-.4,.4]
OPS=['W1b20','UQWSym20','ideal']
SETS={'wide':[(400,850),(1000,1600),(1600,2200)],'mid':[(400,800),(1050,1550),(1650,2150)],'std':[(400,700),(1100,1500),(1700,2100)]}
SW=(F/20)**2*np.exp(1-(F/20)**2)
def speed(v,z):
    return {'VG':1800+.5*z,'VC':2400+0*z,'VR':2400-.35*z}[v]
def path(v,p,eta=1,ov=False):
    mid=np.arange(2.5,2400,5)
    vel=speed(v,mid)
    pv=np.asarray(p)[...,None]*vel
    q=np.where((mid<=400)&ov,.025,eta)
    def integ(a): return np.cumsum(a*10,axis=-1)[...,Z//5-1]
    return integ(np.sqrt(np.maximum(vel**-2-np.asarray(p)[...,None]**2,1e-12))),integ(q/(vel*np.sqrt(np.maximum(1-pv**2,.001))))
def axes(w='wide',v='VG',abl=0,eta=1,ov=False):
    rows=[]
    f=np.linspace(14,28,29) if abl else FT
    for lo,hi in SETS[w]:
        center=(lo+hi)/2
        vc=speed(v,center)
        p=np.sin(TH)/(speed(v,np.mean(SETS[w][abl])) if abl else vc)
        cos=np.sqrt(1-(p*vc)**2)
        tau,ts=path(v,p,eta,ov)
        sel=(Z>=lo)&(Z<=hi)
        hann=np.sin(pi*(Z[sel]-lo)/(hi-lo))**2
        mean=ts[:,sel]@hann**2/(hann@hann)
        fm=f[:,None]*(cos if abl else np.ones(6))
        phase=2*pi*(fm/cos)[:,:,None]*(tau[:,sel]-tau[:,Z==center])
        kh=4*pi*fm*p/cos
        rows.append((sel,hann,phase,kh,mean))
    a=np.array([(r[-1]-rows[0][-1])/(1 if abl else np.cos(TH)) for r in rows[1:]])
    return rows,a,f
def design(a,f,center=True):
    slope=a-a.mean(-1,keepdims=True) if center else a
    return -pi*(f-f.mean())[:,None]*slope[...,None,:]
def forward(v,eta,ov,p):
    tau,ts=path(v,p,eta/1000,ov)
    m=np.clip((.97-abs(p[:,None])*speed(v,Z))/.06,0,1)
    wave=np.exp(-2j*pi*F[:,None,None]*tau)
    decay=np.exp(-pi*F[:,None,None]*ts)
    return wave*m*decay,wave*m
def angle(v,p,kind):
    s2=np.minimum(abs(p[:,None])*speed(v,Z),.97)**2
    return {'sin':s2,'tan':s2/(1-s2),'A':1}[kind]
def migration(w='wide',v='VG',h=400,abl=0,taper=True):
    p=P
    _,wave=forward(v,0,False,p)
    # Section 3.3 fixes +kh only. Each signed p has its own aperture weight.
    grid=4*pi*F[:,None]*p
    weights=np.ones_like(p)
    hh=np.arange(0,h+1,10)
    wh=np.where(hh==0,1,2)*(.5+.5*np.cos(pi*np.clip((hh-.75*h)/(.25*h),0,1)))
    cc=(np.cos(grid.reshape(-1,1)*hh)*wh).T.copy()
    ss=(np.sin(grid.reshape(-1,1)*hh)*wh).T.copy()
    wf=.5-.5*np.cos(pi*np.minimum(np.minimum(F-8,38-F)/3,1)) if taper else np.ones_like(F)
    for i,(sel,hann,phase,kh,_) in enumerate(axes(w,v,abl)[0]):
        if abl and i not in (0,abl): continue
        q=(np.exp(-1j*phase)*hann).reshape(-1,len(hann))
        u=wave[:,:,sel].reshape(-1,len(hann)).T.copy()
        k=kh.reshape(-1,1)*hh
        co=np.cos(k)@cc
        si=np.sin(k)@ss
        scale=np.broadcast_to(wf[:,None]*weights,grid.shape).ravel()
        e1=q@u.conj()
        e2=q@u
        yield (co+si)*e1*scale,(co-si)*e2*scale
def compose(pair,d,jac=True,ricker=False):
    scale=F if jac else np.ones_like(F)
    if ricker: scale=scale*SW**2
    mat=(d*scale[:,None,None]).reshape(-1,len(Z))
    return pair[0]@mat+pair[1]@mat.conj()
def kernel(w='wide',v='VG',h=400,abl=0,taper=True,eta=0,ov=False,kind='A',jac=True,ricker=False):
    d=forward(v,eta,ov,P)[0]*angle(v,P,kind)
    return np.vstack([compose(pair,d,jac,ricker) for pair in migration(w,v,h,abl,taper)])
def spectrum(seed):
    white=np.random.default_rng(seed).standard_normal((4096,64))
    g=np.exp(-.5*(np.arange(-12,13)/3)**2)
    data=np.lib.stride_tricks.sliding_window_view(white,25,axis=1)@(g/np.linalg.norm(g))
    freq=np.fft.rfftfreq(4096,.002)
    filt=np.clip((freq-2)/3,0,1)*np.clip((60-freq)/12,0,1)
    return np.fft.rfft(data,axis=0)*filt[:,None]
def reflect(spec,v='VG',color=0,ref=20):
    freq=np.fft.rfftfreq(4096,.002)
    colored=spec*(np.maximum(freq,1)[:,None]/ref)**color
    def sample(s):
        y=np.fft.irfft(s,axis=0)
        pos=path(v,0)[0]/.002
        j=np.floor(pos).astype(int)
        t=pos-j
        return sum(y[j+i]*np.prod([(t-k)/(i-k) for k in range(-1,3) if k!=i],axis=0)[:,None] for i in range(-1,3))
    r=sample(spec)
    b=np.clip((Z-850)/100,0,1)[:,None]
    return (1-b)*r+b*sample(colored) if color else r
def power(y):
    # trailing axes: window, f, theta, x. Return full + eight delete-one-block log spectra
    blocks=(abs(y.reshape(*y.shape[:-2],6,8,5))**2).sum(-1)
    total=blocks.sum(-1,keepdims=True)
    l=.5*np.log(np.concatenate([total,total-blocks],axis=-1))
    return l[...,1:,:,:,:]-l[...,:1,:,:,:]
def fits(d,a,f,center=True):
    x=design(a,f,center)
    return np.einsum('...wftj,wft->...wj',d,x)*1000/np.sum(x*x,axis=(1,2))[:,None]
def loc(d,a,f):
    df=f-f.mean()
    return -1000*np.einsum('...wfj,f->...wj',d[...,0,:],df)/(pi*a[:,0,None]*(df@df))
def se(j):
    return np.sqrt(.875*((j[...,1:]-j[...,1:].mean(-1,keepdims=True))**2).sum(-1))
def reading(j): return np.stack((j[...,0],se(j)),axis=-1)
def gate(h,s,t):
    return (h>1000/600)&(h<1000/30)&(h>t*s)
def loss(a,eta,use,op):
    return bridge.loss_band(a,eta/1000,np.asarray(use)/1000,np.linspace(10,34,61),op)
def image(k,r,abl=False):
    return (k@r).reshape(-1,29 if abl else 25,6,40)
def mainfit(k,r,w='wide',v='VG',abl=0,center=True):
    _,a,f=axes(w,v,abl)
    if abl: a=a[[abl-1]]
    return fits(power(image(k,r,abl)),a,f,center)
def selftest():
    import well_check as wc
    initial=check()
    start=now()
    tests={}
    def test(key,values,tol):
        value=np.max(np.abs(values))
        tests[key]=dict(value=value,tol=tol,**{'pass':bool(value<=tol)})
        print(key,tests[key],flush=True)
    rows,a,f=axes()
    print('a0',a[:,0],flush=True)
    k0,k10=[kernel(eta=e) for e in (0,10)]
    ktan=kernel(eta=10,kind='tan')
    ksin=kernel(eta=10,kind='sin')
    s1=[]; s2=[]; s3=[]; s4=[]; ours=[]
    for seed in range(300001,300011):
        sp=spectrum(seed)
        r=reflect(sp)
        for e,mat in [(0,k0),(10,k10)]:
            d=power(image(mat,r))
            independent=loc(d,a,f)
            single=fits(d[...,:1,:],a[:,:1],f,False)
            s1.extend(((single-independent)/independent).ravel())
            rd=reading(fits(d,a,f))
            ours.extend([[seed,e,'res'+str(j+1),*v] for j,v in enumerate(rd)])
        bases=np.stack([m@r for m in (k10,ksin,ktan)])
        full=np.zeros((3,3,*bases.shape[1:]),complex)
        full[:,0]=bases
        y=wc.mix(full,wc.load_matrix(np.diag([1,0,0]),.25,True)).reshape(3,25,6,40)
        s4.extend((reading(fits(power(y),a,f))-rd).ravel())
        for e in (4,10):
            fake=-pi*f[:,None]*a[:,None,:]*e/1000+np.log(f[:,None])+np.sin(TH)
            s2.extend((fits(fake[...,None],a,f)-e).ravel())
            for j,av in enumerate(a[:,0]):
                for op in OPS:
                    s3.extend(loss(av,e,np.where(False,rd[j,0],0),op)-loss(av,e,0,op))
    for n,v,t in [('S1',s1,1e-12),('S2',s2,1e-9),('S3',s3,1e-12),('S4',s4,1e-9)]: test(n,v,t)
    oracle=TMP/'probe.json'
    subprocess.run([sys.executable,str(ROOT/'scripts/s5_only.py'),str(oracle)],check=True)
    probe=read(oracle)
    assert [r[:3] for r in ours]==[r[:3] for r in probe]
    test('S5',np.array([r[3:] for r in ours])-np.array([r[3:] for r in probe]),.01)
    tests['S5'].update(independent=ours,probe=probe)
    dump(TMP/'selftests.json',tests)
    if not all(x['pass'] for x in tests.values()): raise SystemExit('S0 blocked')
    sp=spectrum(300001)
    r=reflect(sp)
    base=mainfit(k10,r)
    wire=[]
    def add(name,fn,needle,on,off):
        wire.append(wiring(name,fn,needle,on,off))
        print(name,wire[-1]['diff'],flush=True)
    for key,fn,needle,off in [('taper',migration,'wf=',kernel(eta=10,taper=False)),('jacobian',compose,'scale=F',kernel(eta=10,jac=False))]:
        add(key,fn,needle,base[:,0],mainfit(off,r)[:,0])
    add('centering',design,'slope=',base[:,0],mainfit(k10,r,center=False)[:,0])
    abl=np.array([mainfit(kernel(eta=10,abl=i),r,abl=i)[0,0] for i in (1,2)])
    add('fixed_ft',axes,'fm=',base[:,0],abl)
    add('color',reflect,'b*sample',mainfit(k10,reflect(sp,color=-.8))[:,0],base[:,0])
    add('attenuation',forward,'decay=',base[:,0],mainfit(k0,r)[:,0])
    add('AB',angle,'s2=',mainfit(k10-.5*ksin,r)[:,0],base[:,0])
    ison=gate(base[:,0],se(base),TN)
    for j in np.where(ison)[0]:
        add('loss_res'+str(j+1),loss,'bridge.loss_band',loss(a[j,0],10,base[j,0],OPS[0]),loss(a[j,0],10,0,OPS[0]))
    assert ison.any() and all(np.all(np.asarray(w['diff'])!=0) for w in wire)
    dump(TMP/'pre.json',dict(start=start,resources=initial,selftests=tests,wiring=wire))
def wiring(name,fn,needle,on,off):
    lines,first=inspect.getsourcelines(fn)
    line=first+next(i for i,x in enumerate(lines) if needle in x)
    return dict(module=name,file='scripts/'+Path(inspect.getfile(fn)).name,line=line,on=on,off=off,diff=np.asarray(on)-np.asarray(off))

# Execution controls. One process, three concurrent seed tasks, single-threaded BLAS.
from concurrent.futures import ThreadPoolExecutor
R=['res1','res2']
PRE=OUT/'selfcheck/repaired/pre.json'
FREEZE=OUT/'freeze_params.json'
def parallel(fn,n,label,workers=3):
    rows=[]
    with ThreadPoolExecutor(workers) as pool:
        for i,row in enumerate(pool.map(fn,range(n))):
            rows.append(row)
            if (i+1)%100==0:
                print(now(),label,i+1,flush=True)
                np.savez(TMP/f'{label}_{i+1}.npz',**{k:np.stack([x[k] for x in rows[-100:]]) for k in row})
    return {k:np.stack([x[k] for x in rows]) for k in rows[0]}
def cutoff(hs):
    h,s=hs[...,0],hs[...,1]
    stats=np.where((h>1000/600)&(h<1000/30),h/s,-np.inf)
    return np.maximum(TN,np.sort(stats,axis=0)[-41].max(axis=0))
def thresholds(data):
    fr=dict(config=dict(windows=SETS,band=[8,38,3],n=1000,seed=[310001,311000],color=C),
            t_nom=TN,t_cal={},t_cal_loc={})
    for w in SETS:
        for m,name in enumerate(['t_cal','t_cal_loc']):
            fr[name][w]=dict(zip(R,cutoff(data[w][:,:,m])))
    return fr
AX={w:axes(w)[1] for w in SETS}
def dev():
    assert not FREEZE.exists()
    code=git('rev-parse','HEAD')
    assert git('rev-parse','origin/main')==code
    assert all(i['pass'] for i in read(PRE)['selftests'].values())
    mats={w:kernel(w) for w in SETS}
    def seed(i):
        sp=spectrum(i+310001)
        r=np.stack([reflect(sp,color=c) for c in C])
        out={}
        for w,k in mats.items():
            d=power((k@r).reshape(4,3,25,6,40))
            out[w]=np.stack([reading(fun(d,AX[w],FT)) for fun in (fits,loc)],axis=1)
        return out
    data=parallel(seed,1000,'dev')
    np.savez(TMP/'dev.npz',**data)
    fr=thresholds(data)
    fr['code_commit']=code
    fr['dev_sha256']=sha(TMP/'dev.npz')
    fr['diff_count']={}
    for w,hs in data.items():
        fr['diff_count'][w]={}
        for j,key in enumerate(['t_cal','t_cal_loc']):
            x=hs[:,:,j]
            t=np.array(list(fr[key][w].values()))
            fr['diff_count'][w][key]=(gate(x[...,0],x[...,1],t)!=gate(x[...,0],x[...,1],TN)).sum((0,1))
    dump(FREEZE,fr)
    print(read(FREEZE),flush=True)
def specs():
    cases=[]
    def add(g,e=0,c=0,w='wide',v='VG',ov=False,h=400,rick=False,noise=None,ab=None):
        cases.append(dict(group='G'+str(g),window_set=w,wavelet='Ricker' if rick or g==6 else 'flat',
                 whitened=not rick if rick or g==6 else None,snr_db=noise,hmax=h,velocity=v,overburden=ov,
                 eta=e,colour=c,AB=dict(zip(['rho0','psi','gamma','rho'],ab or [None]*4))))
    for e in (0,4,10):
        for c in C:
            add(1,e,c)
            add(5,e,c,rick=True)
            for w in ['mid','std']: add(7,e,c,w)
            add(8,e,c)
            if e!=4 and c in (0,-.8):
                for rick in [False,True]:
                    for snr in [None,15,6]: add(6,e,c,rick=rick,noise=snr)
    for v in ['VG','VC','VR']:
        add(2,v=v)
        for e in ([0,4,10] if v=='VG' else [0]): add(2,e,v=v,ov=True)
    for h in [300,600]: add(3,h=h)
    for e,r0,psi in itertools.product([0,10],[-1,-.5,.5],['sin','tan']):
        for gm,rho in [(0,1),(.2,1),(-.2,1),(.4,1),(-.4,1),(0,.97),(0,.9),(0,.7),(0,.3),(0,0)]:
            add(4,e,ab=[r0,psi,gm,rho])
    return cases
CASES=specs()
def primary(s): return s['group'] in ('G1','G5','G6','G7','G8')
def matkey(s):
    return (s['window_set'],s['velocity'],s['hmax'],s['eta'],s['overburden'],s['group']!='G8',s['whitened'] is False)
def bank():
    mats={}
    for key in dict.fromkeys(map(matkey,CASES)):
        w,v,h,e,o,j,b=key
        print(now(),key,flush=True)
        mats[key]=kernel(w,v,h,eta=e,ov=o,jac=j,ricker=b)
        if any(primary(s) and matkey(s)==key for s in CASES):
            for r in (1,2): mats[key,r]=kernel(w,v,h,abl=r,eta=e,jac=j,ricker=b)
    for e,psi in itertools.product([0,10],['sin','tan']):
        mats[e,psi]=kernel(eta=e,kind=psi)
    return mats
@lru_cache(None)
def perm_weights():
    x=design(AX['wide'],FT)
    return np.array([x[:,:,list(p)] for p in itertools.permutations(range(6))])/np.sum(x*x,axis=(1,2))[None,:,None,None]
def rank(d):
    h=np.einsum('pwft,wft->pw',perm_weights(),d[...,0])
    return (h>=h[0]).mean(0)
def noise_bank():
    # Write the two independent complex projection branches once, including fixed-f ablations.
    out=[]
    for a in (0,1,2):
        for m,n in migration(abl=a):
            out.append((m,n))
    return tuple(np.vstack(z) for z in zip(*out))
def noise(seed,r,ref,proj):
    signal=ref@r
    rms=np.sqrt(np.mean(abs(signal)**2))
    n=np.random.default_rng(seed).standard_normal((len(F),len(P),40,2)).view(np.complex128).reshape(len(F),len(P),40)/np.sqrt(2)
    fields=np.concatenate([n*(F/SW)[:,None,None],n*(F*SW)[:,None,None]],axis=2).reshape(-1,80)
    y=(proj[0]@fields+proj[1]@fields.conj())*rms
    return {(b,i):v for b,u in enumerate(np.split(y,2,axis=1)) for i,v in enumerate(np.split(u,[450,798]))}
def fuse(j,l):
    def cov(a,b):
        a,b=a[:,1:],b[:,1:]
        return .875*((a-a.mean(1,keepdims=True))*(b-b.mean(1,keepdims=True))).sum(1)
    delta=l-j
    wt=np.clip((cov(j,j)-cov(l,j))/np.maximum(cov(delta,delta),delta[:,0]**2),0,1)
    return j+wt[:,None]*delta
def confirm():
    fr=read(FREEZE)
    assert git('rev-parse','HEAD')==git('rev-parse','origin/main')
    assert sha(TMP/'dev.npz')==fr['dev_sha256']
    mats=bank()
    aa={(w,i):axes(w,abl=i)[1][[i-1]] for w in SETS for i in [1,2]}
    paths={v:axes(v=v)[1] for v in ['VG','VC','VR']}
    zmask=(Z>=1000)&(Z<=2200)
    ref=(forward('VG',0,False,P)[0][:,:,zmask]*SW[:,None,None]).reshape(-1,zmask.sum())
    proj=noise_bank()
    def seed(i):
        sp=spectrum(i+410001)
        rr={('VG',c):reflect(sp,color=c) for c in C}
        for v in ['VC','VR']: rr[v,0]=reflect(sp,v)
        base=rr['VG',0]
        cols={gm:reflect(sp,color=gm,ref=18) for gm in (.2,-.2,.4,-.4)}
        cols[0]=base
        cols['ind']=reflect(spectrum(i+430001))
        n=noise(i+420001,base[zmask],ref,proj)
        memo={}
        def project(key,r,c):
            if (key,c) not in memo: memo[key,c]=mats[key]@r
            return memo[key,c]
        perm=[]; results=[]; extra=[]
        for s in CASES:
            w,v,e,c=s['window_set'],s['velocity'],s['eta'],s['colour']
            key=matkey(s)
            def field(a):
                y=project((key,a) if a else key,rr[v,c],c)
                if s['snr_db'] is not None:
                    y=y+n[int(not s['whitened']),a]*10**(-s['snr_db']/20)
                return y
            y=field(0)
            if s['group']=='G4':
                r0,psi,gm,rho=s['AB'].values()
                b=project((e,psi),cols[gm],gm)*rho
                if rho!=1: b=b+np.sqrt(1-rho*rho)*project((e,psi),cols['ind'],'ind')
                y=y+r0*b
            d=power(y.reshape(3,25,6,40))
            if s['group']=='G1' and c==0 and e!=4: perm.append(rank(d))
            a=AX[w] if v=='VG' else paths[v]
            j=fits(d,a,FT)
            results.append(reading(j))
            if primary(s):
                l=loc(d,a,FT)
                abl=np.vstack([fits(power(field(t).reshape(2,29,6,40)),aa[w,t],np.linspace(14,28,29)) for t in (1,2)])
                extra.append([reading(l),reading(abl),reading(fuse(j,l))])
        return dict(dd=results,comparators=extra,rank=perm)
    data=parallel(seed,1000,'confirm')
    np.savez(TMP/'confirm.npz',**data)
def run_stage(mode):
    import threading
    start=time.monotonic()
    def stop():
        print(now(),'TIMEOUT',mode,flush=True)
        os._exit(124)
    watchdog=threading.Timer({'dev':1200,'confirm':5400,'well':1800}[mode],stop)
    watchdog.daemon=True
    watchdog.start()
    record=dict(start=now(),resources=check())
    dump(TMP/(mode+'_time.json'),record)
    if mode=='dev': dev()
    elif mode=='confirm': confirm()
    else:
        import well_check
        well_check.execute(sys.modules[__name__])
    record.update(end=now(),seconds=time.monotonic()-start)
    dump(TMP/(mode+'_time.json'),record)
    print(record)
if __name__=='__main__':
    if sys.argv[1]=='selftest': selftest()
    else: run_stage(sys.argv[1])
