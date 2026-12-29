"""Locked v1 scoring. Reference-based masks are used only after prediction."""
from deep import *
import csv
from scipy.ndimage import uniform_filter1d
sys.path.insert(0,str(ROOT.parent/'Section_v1'))
from evaluate import load_case, masks, assess

SEEDS=(91,92,93)
METHODS=('T90','time','T91')


def weak_areas(data):
    ref=data['reference']
    deep=masks(data)['deep']
    rms=np.sqrt(np.maximum(0,uniform_filter1d(ref**2,21,axis=0,mode='reflect')))
    quiet=deep&(rms<.1*np.sqrt(np.mean(ref[deep]**2)))
    active=deep&~quiet
    weak=active&(rms<=np.median(rms[active]))
    return weak,quiet


def supplemental(data,out,weak,quiet):
    ref=data['reference']
    u,v=ref[weak],out[weak]
    deep=masks(data)['deep']
    ratio=np.sqrt(np.mean((out[quiet]-ref[quiet])**2)/np.mean(ref[deep]**2))
    return [20*np.log10(np.linalg.norm(u)/np.linalg.norm(u-v)),np.corrcoef(u,v)[0,1],
            np.linalg.norm(v)/np.linalg.norm(u),ratio]


def save(name,rows):
    with (ROOT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


@torch.no_grad()
def test():
    torch.set_num_threads(2)
    rows=[]
    summary=[]
    for name in ['control','marmousi']:
        data=load_case(name)
        y=torch.Tensor(data['observed'])
        scale=y.std()
        q=float(data['q'])
        old=np.load(ROOT.parent/'Section_v1'/name/'results.npz')
        weak,quiet=weak_areas(data)
        folder=ROOT/name
        folder.mkdir(exist_ok=True)
        np.savez_compressed(folder/'regions.npz',weak=weak,quiet=quiet)
        print(name,'weak/quiet',weak.sum(),quiet.sum(),flush=True)
        for seed in SEEDS:
            x=features(load('physics',seed),y/scale,q,q)
            outputs={'T90':old[f'physics_{seed}']}
            np.testing.assert_allclose((x[0]*scale).numpy(),outputs['T90'],atol=2e-6,rtol=1e-5)
            for kind,label in [('time','time'),('tf','T91')]:
                result=(predict(restore(seed,kind),x)*scale).numpy()
                assert np.array_equal(result[:150],outputs['T90'][:150])
                outputs[label]=result
                np.save(folder/f'{label}_{seed}.npy',result)
            for label,out in outputs.items():
                r=dict(section=name,seed=seed,method=label)
                for area,snr,corr,norm in assess(data,out):
                    r[area+'_db']=snr
                    r[area+'_cc']=corr
                    r[area+'_norm']=norm
                for metric,v in zip(['weak_db','weak_cc','weak_norm','quiet_nrmse'],supplemental(data,out,weak,quiet)):
                    r[metric]=v
                rows.append(r)
        for label in METHODS:
            group=[r for r in rows if r['section']==name and r['method']==label]
            line=dict(section=name,method=label)
            for key in group[0]:
                if key not in ['section','method','seed']:
                    vals=[r[key] for r in group]
                    line[key]=round(np.mean(vals),5)
                    if key in ('deep_db','weak_db'):
                        line[key+'_sd']=round(np.std(vals,ddof=1),5)
            summary.append(line)
            print(name,label,line['deep_db'],line['weak_db'],line['quiet_nrmse'],flush=True)
        save(name+'/scores.csv',[r for r in rows if r['section']==name])
    save('summary.csv',summary)


if __name__=='__main__':
    test()

