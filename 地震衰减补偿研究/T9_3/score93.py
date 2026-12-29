"""Evaluate unchanged Section_v1 waveforms. Only observed y and assumed Q enter the model."""
from refine import *
from score92 import load_case,score,edge_masks,weak_areas,spectrum,norm,write
import csv

CASES=('control','marmousi')


def measurements(data,z,regions):
    r=score(data,z,regions)
    # Decompose complex high-frequency spectrum into reference projection and orthogonal error.
    u,v=spectrum(data['reference']),spectrum(z)
    beta=np.sum((v*u.conj()).real)/norm(u)**2
    r['hf_projection']=beta
    r['hf_orth_error']=norm(v-beta*u)/norm(u)
    err=band(torch.Tensor(z-data['reference'])).numpy()
    quiet=regions[3]
    deep_scale=np.sqrt(np.mean(data['reference'][350:]**2))
    r['quiet_hf_error']=np.sqrt(np.mean(err[quiet]**2))/deep_scale
    return r


def summarize(records,fields):
    rows=[]
    for key in dict.fromkeys(tuple(r[k] for k in fields) for r in records):
        group=[r for r in records if tuple(r[k] for k in fields)==key]
        row=dict(zip(fields,key))
        for k in group[0]:
            if k not in fields and k not in ('seed','trial'):
                vals=[r[k] for r in group]
                row[k]=round(float(np.mean(vals)),6)
                row[k+'_sd']=round(float(np.std(vals,ddof=1)),6)
        rows.append(row)
    keys=dict.fromkeys(k for row in rows for k in row)
    return [{k:row.get(k,'') for k in keys} for row in rows]


@torch.no_grad()
def run():
    torch.set_num_threads(2)
    allrows=[]
    maps=[]
    for name in CASES:
        data=load_case(name)
        dest=ROOT/name
        dest.mkdir(exist_ok=True)
        regions=(*edge_masks(data),*weak_areas(data))
        y=torch.Tensor(data['observed'])
        q=(float(data['q']),)*2
        s=y.std()
        rows=[]
        for seed in SEEDS:
            nets=upstream(seed)
            inp=prepare93(nets,y/s,q)
            final,r0,g0,base,trust,agree=consensus(nets,restore93(seed,"single"),y/s,q,inp)
            old=np.load(ROOT.parent/'T9_2'/name/f'adaptive_{seed}.npy')
            np.testing.assert_allclose(old,(s*inp[0]).numpy(),atol=2e-6,rtol=1e-5)
            for mode in ('T92','T93','two_view',*VARIANTS):
                if mode=='T92':
                    z=old
                else:
                    if mode=='T93':
                        result,reliability,mult=final,r0,g0
                    elif mode=='two_view':
                        result=base
                    else:
                        result,reliability,mult=restore93(seed,mode)(inp)
                    z=(s*result).numpy()
                    assert np.array_equal(old[:150],z[:150])
                    if mode=='T93':
                        np.save(dest/f'T93_{seed}.npy',z)
                        r,g=reliability.numpy(),mult.numpy()
                        if seed==91:
                            np.savez_compressed(dest/'maps.npz',reliability=r,multiplier=g,trust=trust.numpy(),agreement=agree.numpy())
                        ref=torch.Tensor(data['reference'])/s
                        clean=power(band(ref))
                        error=power(band(ref-inp[0]))
                        oracle=(clean/(clean+error+.003)).numpy()
                        deep=np.arange(len(r))[:,None]>=350
                        for region,mask in zip(['active','weak','quiet'],
                              [deep&~regions[2]&~regions[3],regions[2],regions[3]]):
                            maps.append(dict(section=name,seed=seed,region=region,
                                reliability=r[mask].mean(),reference_score=oracle[mask].mean(),
                                multiplier=g[mask].mean(),mult_p10=np.quantile(g[mask],.10),
                                mult_p90=np.quantile(g[mask],.90)))
                rows.append(dict(section=name,seed=seed,model=mode,**measurements(data,z,regions)))
            print(name,seed,flush=True)
        write(dest/'scores.csv',rows)
        allrows+=rows
    summary=summarize(allrows,['section','model'])
    write(ROOT/'summary.csv',summary)
    write(ROOT/'gates.csv',maps)
    write(ROOT/'gates_summary.csv',summarize(maps,['section','region']))
    for r in summary:
        print(r['section'],r['model'],*[r[k] for k in ('deep_db','hf_db','weak_db','hf_ratio','quiet_nrmse','quiet_hf_error')])


if __name__=='__main__':
    run()
