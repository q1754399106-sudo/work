"""Evaluate the locked standard sections. References are only used for scoring."""
import csv
from lateral import *
sys.path.insert(0,str(ROOT.parent/'Section_v1'))
from evaluate import load_case, masks, assess
from test_sections import weak_areas,supplemental

SEEDS=(91,92,93)


def write(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def edge_masks(data):
    """Exclude known fault neighborhood in control; Marmousi score uses every edge."""
    ref=data['reference']
    outside=np.ones((ref.shape[0],ref.shape[1]-1),bool)
    boundary=np.zeros_like(outside)
    if 'horizon_s' in data:
        mask=masks(data)['fault']
        outside=~(mask[:,1:]|mask[:,:-1])
        for h,x in zip(data['horizon_s'],data['fault_x_km']):
            if not np.isfinite(x):
                continue
            k=np.searchsorted(data['distance_km'],x)
            t=data['time_s']
            boundary[:,k-1]|=(t>=min(h[k-1:k+1])-.025)&(t<=max(h[k-1:k+1])+.025)
    return outside,boundary


def spectrum(a):
    # Distinct from the training filter: evaluate the actual 151-sample deep interval.
    deep=a[350:]
    taper=np.hanning(len(deep))[:,None]
    f=np.fft.rfftfreq(len(deep),DT)
    return np.fft.rfft(deep*taper,axis=0)[(f>=40)&(f<=70)]


def norm(v):
    return np.sqrt(np.sum(np.abs(v)**2))


def score(data,pred,regions):
    ref=data['reference']
    outside,boundary,weak,quiet=regions
    metrics={}
    for name,db,cc,amp in assess(data,pred):
        metrics[name+'_db']=db
        if name=='deep':
            metrics['deep_cc']=cc
            metrics['deep_norm']=amp
    w,_,_,n=supplemental(data,pred,weak,quiet)
    metrics.update(weak_db=w,quiet_nrmse=n)
    err=pred-ref
    d=np.diff(err,axis=1)
    metrics['lateral_nrmse']=norm(d[outside])/norm(ref[:,:-1][outside])
    if boundary.any():
        target=np.diff(ref,axis=1)[boundary]
        metrics['jump_error']=norm(d[boundary])/norm(target)
        metrics['jump_ratio']=norm(np.diff(pred,axis=1)[boundary])/norm(target)
    u,v=spectrum(ref),spectrum(pred)
    metrics['hf_db']=20*np.log10(norm(u)/norm(v-u))
    metrics['hf_ratio']=norm(v)/norm(u)
    metrics['hf_cc']=np.sum((v*u.conj()).real)/(norm(u)*norm(v))
    return metrics


@torch.no_grad()
def run():
    torch.set_num_threads(2)
    summary=[]
    for name in ['control','marmousi']:
        dest=ROOT/name
        dest.mkdir(exist_ok=True)
        data=load_case(name)
        regions=(*edge_masks(data),*weak_areas(data))
        y=torch.Tensor(data['observed'])
        q=(float(data['q']),)*2
        scale=y.std()
        rows=[]
        for seed in SEEDS:
            c=encode(load('physics',seed),restore(seed),y/scale,q)
            old=np.load(ROOT.parent/'T9_1'/name/f'T91_{seed}.npy')
            np.testing.assert_allclose(old,(c['full'][0]*scale).numpy(),atol=2e-6,rtol=1e-5)
            for mode in ('T91','adaptive',*MODES):
                if mode=='T91':
                    pred=old
                elif mode=='adaptive':
                    pred=(adaptive(c,refiner(seed),refiner(seed,'open'))*scale).numpy()
                    np.save(dest/f'{mode}_{seed}.npy',pred)
                    if seed==91:
                        np.save(dest/'protection.npy',protection(c).numpy())
                else:
                    pred=(refiner(seed,mode)(c[mode])*scale).numpy()
                    if mode=='full' or seed==91:
                        np.save(dest/f'{mode}_{seed}.npy',pred)
                rows.append(dict(section=name,seed=seed,model=mode,**score(data,pred,regions)))
            print(name,seed,flush=True)
        write(dest/'scores.csv',rows)
        for mode in ('T91','adaptive',*MODES):
            line=dict(section=name,model=mode)
            for key in list(rows[0])[3:]:
                v=[row[key] for row in rows if row['model']==mode]
                line[key]=round(float(np.mean(v)),6)
                line[key+'_sd']=round(float(np.std(v,ddof=1)),6)
            summary.append(line)
            print(mode,*[line.get(k,'-') for k in ('all_db','deep_db','lateral_nrmse','fault_db','jump_error','hf_db','hf_ratio')],flush=True)
    write(ROOT/'summary.csv',summary)


if __name__=='__main__':
    run()

