"""Fresh fixed synthetic stress cases. No training, threshold fitting or model selection."""
from score92 import *
from scipy.signal import lfilter


def synthetic(i):
    rng=np.random.default_rng(12000000+i)
    t=np.arange(501)[:,None]*DT
    x=np.arange(40)
    f=int(rng.integers(10,31))
    shift=rng.choice([-1,1])*rng.uniform(.016,.044)
    slope=rng.uniform(-.003,.003)
    y=np.zeros((len(t),len(x)))
    freq=rng.uniform(25,37)
    for pos in np.linspace(.10,.89,16):
        h=pos+rng.uniform(-.015,.015)+slope*(x-20)+.012*np.sin(x/8+pos*3)
        h+=shift*(x>=f)
        lag=(np.pi*freq*(t-h))**2
        y+=rng.normal()*(1-2*lag)*np.exp(-lag)
    q=[45,55,65][i%3]
    snr=[12,18][(i//3)%2]
    rho=[0,.7][(i//6)%2]
    clean=inverse(len(t),q,q)[0]@torch.Tensor(y)
    noise=torch.Tensor(lfilter([1],[1,-rho],rng.normal(size=y.shape),axis=0))
    obs=clean+noise*(clean.norm()/noise.norm())*10**(-snr/20)
    return obs,y,f,q,rho,snr


@torch.no_grad()
def evaluate_new():
    torch.set_num_threads(2)
    rows=[]
    for seed in SEEDS:
        backbone,head=load('physics',seed),restore(seed)
        full,op=refiner(seed),refiner(seed,'open')
        for i in range(24):
            y,ref,f,q,rho,db=synthetic(i)
            s=y.std()
            c=encode(backbone,head,y/s,(q,q))
            a,b=full(c['full']),op(c['open'])
            outs={'T91':c['full'][0],'full':a,'open':b,'adaptive':torch.lerp(b,a,protection(c))}
            for mode,z in outs.items():
                pred=(s*z).numpy()
                err=pred-ref
                de=np.diff(err,axis=1)
                valid=np.abs(np.arange(de.shape[1])-f+1)>2
                rows.append(dict(seed=seed,case=i,model=mode,q=q,rho=rho,noise_db=db,
                    overall_db=20*np.log10(norm(ref)/norm(err)),
                    lateral_nrmse=norm(de[:,valid])/norm(ref[:,:-1][:,valid]),
                    jump_error=norm(de[:,f-1])/norm(np.diff(ref,axis=1)[:,f-1]),
                    hf_db=20*np.log10(norm(spectrum(ref))/norm(spectrum(err)))))
        print('seed',seed,flush=True)
    write(ROOT/'stress.csv',rows)
    summary=[]
    for mode in outs:
        group=[r for r in rows if r['model']==mode]
        vals={key:round(float(np.mean([r[key] for r in group])),5)
              for key in ['overall_db','lateral_nrmse','jump_error','hf_db']}
        summary.append(dict(model=mode,**vals))
        print(mode,vals)
    write(ROOT/'stress_summary.csv',summary)


if __name__=='__main__':
    evaluate_new()
