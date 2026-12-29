"""Two independent noise draws on each of the six original windows."""
from assess101 import *
def paired(seed):
    net=final_model(seed,'full')
    rows=[]
    for name in ['control','marmousi']:
        d=load_case(name)
        for j,c in enumerate([80,240,400]):
            t=spectrum(d['reference'][:,c-24:c+24])
            a=d['attenuated'][:,c-40:c+40]
            for rho in [0.,.75]:
                pair=[]
                for h in range(2):
                    noise=lfilter([1],[1,-rho],np.random.default_rng(26000000+100*j+h).normal(size=a.shape),axis=0)
                    obs=a+noise*norm(a)/norm(noise)*10**(-15/20)
                    z,_=predict(net,obs)
                    pair.append(spectrum(z[:,16:-16]))
                u,v=pair
                rows.append(dict(section=name,seed=seed,trial=j,noise='white' if rho==0 else 'AR075',model='T101',
                    hf_noise_ratio=norm(u-v)/(np.sqrt(2)*norm(t)),
                    reference_projection=np.sum(((u+v)*.5*t.conj()).real)/norm(t)**2,
                    hf_db=10*np.log10(2*norm(t)**2/(norm(u-t)**2+norm(v-t)**2))))
        print(name,seed,flush=True)
    save(f'paired_{seed}',rows)
if __name__=='__main__':
    for s in SEEDS:paired(s)
