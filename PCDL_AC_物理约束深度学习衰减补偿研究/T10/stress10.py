"""Match the exact noise realizations and 24 independently generated weak-layer cases from T9.3."""
from benchmark10 import *
from probe import probe
from scipy.signal import lfilter


def previous(key):
    records=[]
    with (ROOT.parent/'T9_3'/(key+'.csv')).open() as f:
        for r in csv.DictReader(f):
            if r['model']=='T93':
                records.append({k:v if k in ('section','noise','model') else float(v) for k,v in r.items()})
    return records


@torch.no_grad()
def paired():
    records=previous('paired')
    stats=[]
    for name in CASES:
        case=load_case(name)
        for seed in SEEDS:
            model=load10(seed,'mixed')
            for j,center in enumerate((80,240,400)):
                sl=slice(center-40,center+40)
                crop=slice(16,-16)
                t=case['reference'][:,sl][:,crop]
                clean=case['attenuated'][:,sl]
                target=spectrum(t)
                for rho in [0.,.75]:
                    noise_name='white' if rho==0 else 'AR075'
                    outputs={'T10':[],'white_override':[]}
                    for realization in (0,1):
                        rng=np.random.default_rng(26000000+100*j+realization)
                        noise=lfilter([1],[1,-rho],rng.standard_normal(clean.shape),axis=0)
                        noise*=norm(clean)/norm(noise)*10**(-15/20)
                        y=torch.Tensor(clean+noise)
                        s=y.std()
                        for k,ab in [('T10',''),('white_override','white')]:
                            z,_,aux=invert(model,y,(50.,50.),ab)
                            outputs[k].append(spectrum(z.numpy()[:,crop]))
                            if k=='T10':
                                sigma=float(aux[0]*s)
                                stats.append(dict(section=name,seed=seed,trial=2*j+realization,noise=noise_name,
                                    rho=float(aux[1]),rho_error=abs(float(aux[1])-rho),
                                    sigma_relative_error=abs(sigma/noise.std()-1)))
                    for mode,(a,b) in outputs.items():
                        records.append(dict(section=name,seed=seed,trial=j,noise=noise_name,model=mode,
                            hf_noise_ratio=norm(a-b)/(np.sqrt(2)*norm(target)),
                            reference_projection=np.sum(((a+b)*.5*target.conj()).real)/norm(target)**2,
                            hf_db=10*np.log10(2*norm(target)**2/(norm(a-target)**2+norm(b-target)**2))))
            print(name,seed,flush=True)
    write(ROOT/'paired.csv',records)
    write(ROOT/'paired_summary.csv',summarize(records,['section','noise','model']))
    write(ROOT/'estimates.csv',stats)
    write(ROOT/'estimates_summary.csv',summarize(stats,['section','noise']))


@torch.no_grad()
def weak():
    rows=previous('probe')
    for seed in SEEDS:
        models={k:load10(seed,v) for k,v in [('T10','mixed')]}
        for i in range(24):
            y,ref,q,mask=probe(i)
            for k,model in models.items():
                out=invert(model,y,(q,q))[0].numpy()
                err=ref-out
                rows.append(dict(seed=seed,trial=i,model=k,
                    weak_db=20*np.log10(norm(ref[mask])/norm(err[mask])),
                    deep_db=20*np.log10(norm(ref[350:])/norm(err[350:])),
                    hf_db=20*np.log10(norm(spectrum(ref))/norm(spectrum(err)))))
        print('weak',seed,flush=True)
    write(ROOT/'probe.csv',rows)
    write(ROOT/'probe_summary.csv',summarize(rows,['model']))


if __name__=='__main__':
    torch.set_num_threads(1)
    if sys.argv[1]=='paired':
        paired()
    else:
        weak()

