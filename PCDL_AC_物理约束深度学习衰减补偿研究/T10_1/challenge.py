"""Fixed disjoint Viking interval, matched noise with and without an inserted reflector."""
from assess101 import *
from joint import invert

def heldout(second=False):
    v=np.load(OUT.parent/'M6_PhysicsCoupled/data/viking_initial_vp_12.5m.npy')
    left=[400,1660,1940][int(second)]
    v=v[:,left:left+128]
    tau=np.zeros_like(v)
    tau[1:]=np.cumsum(50/(v[1:]+v[:-1]),axis=0)
    ts=1.15+DT*np.arange(-40,541)
    assert tau[-1].min()>ts.max()
    imp=np.stack([np.interp(ts,ti,vi)**1.25 for ti,vi in zip(tau.T,v.T)],1)
    refl=np.zeros_like(imp)
    refl[1:]=np.diff(imp,axis=0)/(imp[1:]+imp[:-1])
    a=(np.pi*30*DT*np.arange(-40,41))**2
    return np.stack([np.convolve(t,(1-2*a)*np.exp(-a),'valid') for t in refl.T],1)

def run(second=False,only=None):
    ref=heldout(second)
    x=np.arange(ref.shape[1])
    u=(np.pi*38*(DT*np.arange(501)[:,None]-.84-.015*np.sin(x/23)))**2
    if second:
        u=(np.pi*32*(DT*np.arange(501)[:,None]-.79-.011*np.cos(x/18)-.024*(x>68)))**2
    if second==2:
        u=(np.pi*35*(DT*np.arange(501)[:,None]-.865+.018*np.sin(x/29)-.009*(x>85)))**2
    packet=(1-2*u)*np.exp(-u)*ref.std()
    a=inverse(len(ref),50.,50.)[0].numpy()
    clean=a@ref
    rows=[]
    for rho in [0.,.75]:
        noise=lfilter([1],[1,-rho],np.random.default_rng(8710201+int(second)).normal(size=ref.shape),axis=0)
        y=clean+noise*norm(clean)/norm(noise)*10**(-15/20)
        for s in ([only] if only else SEEDS):
            for k in (['T10','T101'] if second else ['T101']):
                if k=='T10':
                    base=load10(s,'mixed')
                    def process(obs):return invert(base,torch.Tensor(obs),(50.,50.))[0].numpy()
                else:
                    net=restore101(s)
                    def process(obs):return predict(net,obs)[0]
                z0=process(y)
                for amp in [.65,1.4]:
                    delta=amp*packet
                    v=process(y+a@delta)
                    sig=spectrum(delta)
                    resp=spectrum(v-z0)
                    target=spectrum(ref+delta)
                    rows.append(dict(section=f'AR{rho}_A{amp}',seed=s,model=k,
                         null_hf_error=norm(spectrum(z0-ref))/norm(spectrum(ref)),
                         response=np.sum((sig.conj()*resp).real)/norm(sig)**2,
                         response_error=norm(resp-sig)/norm(sig),
                         hf_db=20*np.log10(norm(target)/norm(spectrum(v)-target))))
                print(s,k,rho,flush=True)
    if only:
        save(f'inject_{int(second)}_{only}',rows)
    else:
        report(second,rows)
def report(second,rows):
    if not second:
        rows=read(OUT/'pre_rescue.csv')+rows
        for r in rows[:len(read(OUT/'pre_rescue.csv'))]:
            if r['model']=='T101':r['model']='no_rescue'
    key=['challenge','transfer','unseen'][int(second)]
    save(key,rows)
    save(key+'_summary',summarize(rows,['section','model']))
if __name__=='__main__':
    if len(sys.argv)==1:
        for second in [0,1,2]:run(second)
    elif sys.argv[1]=='collect':
        for second in [0,1,2]:
            report(second,sum([read(OUT/f'inject_{int(second)}_{s}.csv') for s in SEEDS],[]))
    else:
        for second in [0,1,2]:run(second,int(sys.argv[1]))
