"""Joint domain refinement using independently generated layered velocity gathers."""
from fit10 import *
from scipy.ndimage import gaussian_filter1d


def strata(seed):
    rng=np.random.default_rng(seed)
    nx,n=10,501
    x=np.arange(nx)-nx/2
    nz=206
    z=np.arange(nz)[:,None]
    v0=rng.uniform(1750,2800)
    dip=rng.uniform(-1.18,1.18)
    layers=np.zeros(nz+80)
    levels=rng.normal(0,1,nz+80)
    for i in range(1,len(layers)):
        layers[i]=rng.choice([levels[i],layers[i-1]],p=[.27,.73])
    # Vary contrast and structural complexity independently of the two evaluation panels.
    layers*=rng.uniform(.035,.115)
    layers*=.2+.8*(np.sin(np.arange(len(layers))*.065+rng.uniform(0,6.28))>-.4)
    cut=rng.integers(2,nx-1)
    offset=(np.arange(nx)>=cut)*rng.uniform(-7,7) if rng.random()<.27 else 0
    geom=z+dip*x+offset+rng.uniform(-.04,.04)*x*x+.28*x*np.sin(z/23)
    shift=geom+34
    amp=layers[np.rint(shift).astype(int)]
    # Some depth boundaries fall between grid points.
    if rng.random()<.5:
        amp=np.interp(shift,np.arange(len(layers)),layers)
    v=(v0+z*rng.uniform(2.,9.))*(1+amp)
    v=np.clip(v,1450,5300)
    tau=np.zeros_like(v)
    tau[1:]=np.cumsum(50/(v[1:]+v[:-1]),axis=0)
    query=np.arange(n)*DT+.15
    vt=np.stack([np.interp(query,tau[:,j],v[:,j]) for j in range(nx)],axis=1)
    imp=vt**1.25
    refl=np.zeros_like(imp)
    refl[1:]=np.diff(imp,axis=0)/(imp[1:]+imp[:-1])
    u=(np.pi*rng.uniform(26,35)*DT*np.arange(-32,33))**2
    target=torch.Tensor(np.stack([np.convolve(trace,(1-2*u)*np.exp(-u),'same') for trace in refl.T],axis=1))
    q=[(40,40),(50,50),(60,60),(70,40)][rng.integers(4)]
    clean=inverse(n,*q)[0]@target
    rho=rng.choice([0.,0.,0.,.4,.75])
    noise=torch.Tensor(lfilter([1],[1,-rho],rng.normal(size=target.shape),axis=0))
    y=clean+noise*(clean.norm()/noise.norm())*10**(-rng.uniform(11,21)/20)
    return y/y.std(),target/y.std(),q,torch.tensor(float(rho)),(y-clean).std()/y.std()


def mix(seed):
    return generate(seed) if seed%3==0 else strata(seed)


def train_more(seed):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    net=load10(seed).train()
    opt=torch.optim.AdamW([
        dict(params=net.encoder.parameters(),lr=.000025),
        dict(params=net.dual.parameters(),lr=.00007),
        dict(params=list(net.edge.parameters())+list(net.dip.parameters()),lr=.00015),
        dict(params=list(net.noise.parameters())+list(net.gates.parameters())+[net.steps],lr=.0008)],
        weight_decay=.0003,foreach=True)
    steps=750
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=4e-6)
    val=[mix(54000000+i) for i in range(18)]
    best=np.inf
    start=time.monotonic()
    with (ROOT/f'mixed_{seed}.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['step','seconds','train','validation'])
        for i in range(1,steps+1):
            opt.zero_grad(set_to_none=True)
            sample=mix(56000000+seed*10000+i)
            loss=objective(net,sample)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            schedule.step()
            if i in (1,20) or i%150==0:
                with torch.no_grad():
                    v=np.mean([float(objective(net,item,validate=True)) for item in val])
                    if v<best:
                        best=v
                        torch.save(dict(weights=net.state_dict(),seed=seed,variant='mixed',step=i),ROOT/f'mixed_{seed}.pt')
                row=[i,round(time.monotonic()-start,1),loss.item(),float(v)]
                print(row,flush=True)
                writer.writerow(row)
                f.flush()


if __name__=='__main__':
    train_more(int(sys.argv[1]))
