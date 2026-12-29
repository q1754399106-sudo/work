import argparse
import time
import csv
from scipy.signal import lfilter
from model import DT, ROOT, T90, prepare, operators, torch, np, F


def sample(seed, n=256, nx=8):
    rng = np.random.default_rng(seed)
    # Layered reflectivity with spatially correlated amplitudes, dips and throws.
    t,x = np.mgrid[:n,:nx]
    fault = rng.integers(1,nx)
    warp = rng.uniform(-1,1)*x+rng.uniform(-6,6)*np.sin(x/5)
    if rng.random()<.6:
        warp += (x>=fault)*rng.integers(-12,13)
    ref = np.zeros_like(t,dtype=float)
    for _ in range(rng.integers(12,65)):
        pos = rng.uniform(0,n)+warp[0]+rng.uniform(-.6,.6)*x[0]
        index = np.floor(pos).astype(int)
        amp = rng.normal()*(1+rng.uniform(-.06,.06)*x[0])
        for j in (0,1):
            good = (index+j>=0)&(index+j<n)
            ref[index[good]+j,x[0,good]] += (amp*(1-abs(pos-index-j)))[good]
    tau = np.arange(-32,33)*DT
    u = (np.pi*rng.uniform(20,46)*tau)**2
    wave = (1-2*u)*np.exp(-u)
    target = torch.Tensor(np.stack([np.convolve(v,wave,'same') for v in ref.T],1))
    q = [(30,30),(40,40),(60,60),(80,80),(75,35),(35,65),(60,30)][rng.integers(7)]
    obs = operators(n,*q)[0]@target
    rho = rng.choice([0.,0.,.55,.8,.9])
    noise = torch.Tensor(lfilter([1],[1,-rho],rng.normal(size=ref.shape),axis=0))
    obs += noise*(obs.norm()/noise.norm())*10**(-rng.uniform(9,30)/20)
    scale = obs.std().clamp_min(1e-6)
    factor = rng.choice([.9,1.,1.,1.,1.1])
    estimated = operators(n,*(round(v*factor) for v in q))
    return prepare(obs/scale,estimated),target/scale


def fit(mode, seed, steps):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    net = T90(mode)
    opt = torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.001,foreach=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00006)
    start = time.monotonic()
    print(sum(v.numel() for v in net.parameters()),flush=True)
    val = [sample(900000+i) for i in range(12)]
    best = -float('inf')
    key = f'{mode}_{seed}'
    with (ROOT/(key+'.csv')).open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['step','seconds','train_loss','validation_db'])
        for i in range(1,steps+1):
            features,truth = sample(10000*seed+i)
            pred = net(*features)
            e = pred-truth
            loss = e.square().mean()+.2*torch.diff(e,dim=0).square().mean()+.1*torch.diff(e,dim=1).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            sched.step()
            if i%250==0 or i in (1,50,steps):
                with torch.no_grad():
                    score = np.mean([float(20*torch.log10(t.norm()/(net(*v)-t).norm())) for v,t in val])
                if score>best:
                    best=score
                    torch.save(dict(weights=net.state_dict(),mode=mode,seed=seed,step=i,score=float(score)),ROOT/(key+'.pt'))
                row = [i,round(time.monotonic()-start,2),round(loss.item(),6),round(score,4)]
                writer.writerow(row)
                f.flush()
                print(mode,row,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['physics','feature'])
    parser.add_argument('--seed',type=int,default=91)
    parser.add_argument('--steps',type=int,default=5000)
    args=parser.parse_args()
    fit(args.mode,args.seed,args.steps)
