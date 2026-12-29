"""Paired noise stress test. Supplement only; never overwrite the two frozen inputs."""
from score93 import *
from scipy.signal import lfilter


@torch.no_grad()
def run():
    torch.set_num_threads(1)
    records=[]
    # Three separated locations in each section with 16 extra traces on both sides.
    for name in CASES:
        case=load_case(name)
        for seed in SEEDS:
            nets=upstream(seed)
            head=restore93(seed,'single')
            for j,center in enumerate((80,240,400)):
                sl=slice(center-40,center+40)
                crop=slice(16,-16)
                t=case['reference'][:,sl][:,crop]
                clean=case['attenuated'][:,sl]
                target=spectrum(t)
                for rho in [0.,.75]:
                    outputs={'T92':[],'two_view':[],'T93':[]}
                    for realization in (0,1):
                        rng=np.random.default_rng(26000000+100*j+realization)
                        noise=lfilter([1],[1,-rho],rng.standard_normal(clean.shape),axis=0)
                        noise*=norm(clean)/norm(noise)*10**(-15/20)
                        y=torch.Tensor(clean+noise)
                        s=y.std()
                        inp=prepare93(nets,y/s,(50.,50.))
                        z93,_,_,base,_,_=consensus(nets,head,y/s,(50.,50.),inp)
                        for key,z in [('T92',inp[0]),('two_view',base),('T93',z93)]:
                            outputs[key].append(spectrum((z*s).numpy()[:,crop]))
                    for model,(a,b) in outputs.items():
                        # For independent draws, half the squared difference estimates noise variance.
                        noise_ratio=norm(a-b)/(np.sqrt(2)*norm(target))
                        projection=np.sum(((a+b)*.5*target.conj()).real)/norm(target)**2
                        records.append(dict(section=name,seed=seed,trial=j,noise='white' if rho==0 else 'AR075',
                                    model=model,hf_noise_ratio=noise_ratio,reference_projection=projection,
                                    hf_db=10*np.log10(2*norm(target)**2/(norm(a-target)**2+norm(b-target)**2))))
            print(name,seed,flush=True)
    write(ROOT/'paired.csv',records)
    table=summarize(records,['section','noise','model'])
    write(ROOT/'paired_summary.csv',table)
    for row in table:
        print(row['section'],row['noise'],row['model'],row['hf_noise_ratio'],row['hf_db'])


if __name__=='__main__':
    run()
