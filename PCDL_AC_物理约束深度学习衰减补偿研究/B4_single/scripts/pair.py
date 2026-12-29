from cal import *
from diagnose import gs,write
diag=json.loads(Path('diag.json').read_text())
def phase(src,f):
    return gs(f,diag) if src=='G' else rate('KJ',f)+2j*np.pi*f*.001*float(src)
def truth(src,k):
    f=np.array([30.])
    return float(((phase(src,f)-rate(k,f)).imag/(2*np.pi*f*.001))[0])
def second(src):
    f=np.fft.rfftfreq(NF,dt)
    t=np.arange(N)[:,None]*dt
    return np.fft.irfft(np.exp((t+.5)*phase(src,f)+2j*np.pi*f*t).conj(),n=NF,axis=1)[:,:N].copy()@x
def estimate(y,z,k):
    f=np.fft.rfftfreq(N,dt)
    sel=(f>=20)&(f<=40)
    def spec(a):return np.fft.rfft(np.hanning(N)[:,None]*a,axis=0)[sel]
    cross=(spec(z)*spec(y).conj()).sum(1)
    f=f[sel]
    omega=2*np.pi*.001*f*.5
    residual=np.angle(cross*np.exp(-.5j*rate(k,f).imag))
    return float(np.clip(np.sum(omega*residual*abs(cross))/np.sum(omega**2*abs(cross)),-6,6))
if __name__=='__main__':
    rows=[]
    for src in ['G','-3','0','3']:
        clean1=synth(src)@x
        clean2=second(src)
        for seed in [62001,62002,62003]:
            y=add_gaussian_noise_snr(clean1,5.,np.random.default_rng(seed))
            z=add_gaussian_noise_snr(clean2,5.,np.random.default_rng(seed+8000))
            for k in (['KJ','Legacy','Wang'] if src=='G' else ['KJ']):
                u=estimate(y,z,k)
                print(src,k,seed,u,truth(src,k),flush=True)
                rows.append(dict(src=src,k=k,seed=seed,estimate=u,target=truth(src,k)))
    write('paired',rows)
