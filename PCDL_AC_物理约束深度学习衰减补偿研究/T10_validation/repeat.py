"""Re-attenuation test on original field waveforms. This is not a field ground truth."""
from validation import *
from scipy.signal import resample_poly

def run():
    ref=np.load(OUT/'field_local.npz')['observed']
    clean=inverse(len(ref),50.,50.)[0].numpy()@ref
    rows=[]
    stats=[]
    for trial in range(3):
        n=np.random.default_rng(845009+trial).normal(size=(251,ref.shape[1]))
        for kind,noise in [('native',resample_poly(n,2,1,axis=0)[:501]),('white',np.random.default_rng(845109+trial).normal(size=ref.shape))]:
            y=clean+noise*norm(clean)/norm(noise)*10**(-15/20)
            stat=np.std(y-clean)/y.std()
            for s in SEEDS:
                z,_,aux=invert(load10(s,'mixed'),torch.Tensor(y),(50.,50.))
                stats.append(dict(section=kind,seed=s,trial=trial,true_sigma=stat,
                    estimated_sigma=float(aux[0]),rho=float(aux[1])))
                for key,v in [('input',y),('T93',infer93(y,50.,50.,s)),('T10',z.numpy())]:
                    e=v-ref
                    rows.append(dict(section=kind,model=key,seed=s,trial=trial,all_db=20*np.log10(norm(ref)/norm(e)),
                        deep_db=20*np.log10(norm(ref[350:])/norm(e[350:])),
                        hf_db=20*np.log10(norm(spectrum(ref))/norm(spectrum(e))),
                        hf_ratio=norm(spectrum(v))/norm(spectrum(ref)),**fidelity(ref,v)))
                print(trial,kind,s,flush=True)
            write(OUT/'repeat_noise.csv',stats)
            export('repeat',rows)
if __name__=='__main__':run()
