"""Independent weak-packet check. Each faint packet shares structure with larger events."""
from score93 import *
from scipy.signal import lfilter


def probe(i):
    rng=np.random.default_rng(34000000+i)
    n=32
    x=np.arange(n)
    t=np.arange(501)[:,None]*DT
    shift=rng.uniform(-.002,.002)*(x-16)+.015*np.sin(x/4)+rng.uniform(.018,.035)*(x>=rng.integers(9,24))
    ref=np.zeros((501,n))
    f=rng.uniform(25,36)
    for j in range(11):
        center=.053+j*.086+shift
        u=(np.pi*f*(t-center))**2
        amp=rng.uniform(.16,.30) if j==9 else rng.uniform(.6,1.15)
        ref+=rng.choice([-1.,1.])*amp*(1-2*u)*np.exp(-u)
        if j==9:
            mask=np.abs(t-center)<.032
    q=[44,54,64][i%3]
    clean=inverse(501,q,q)[0]@torch.Tensor(ref)
    n=torch.Tensor(lfilter([1],[1,-[0.,.7][(i//3)%2]],rng.normal(size=ref.shape),axis=0))
    y=clean+n*(clean.norm()/n.norm())*10**(-[13,18][(i//6)%2]/20)
    return y,ref,q,mask


@torch.no_grad()
def run():
    torch.set_num_threads(1)
    rows=[]
    for seed in SEEDS:
        nets,head=upstream(seed),restore93(seed,'single')
        for i in range(24):
            y,ref,q,weak=probe(i)
            s=y.std()
            a=prepare93(nets,y/s,(q,q))
            z,_,_,avg,_,_=consensus(nets,head,y/s,(q,q),a)
            for k,v in [('T92',a[0]),('two_view',avg),('T93',z)]:
                err=ref-(s*v).numpy()
                rows.append(dict(seed=seed,trial=i,model=k,
                    weak_db=20*np.log10(norm(ref[weak])/norm(err[weak])),
                    deep_db=20*np.log10(norm(ref[350:])/norm(err[350:])),
                    hf_db=20*np.log10(norm(spectrum(ref))/norm(spectrum(err)))))
        print(seed,flush=True)
    write(ROOT/'probe.csv',rows)
    summary=summarize(rows,['model'])
    write(ROOT/'probe_summary.csv',summary)
    print(summary)


if __name__=='__main__':
    run()
