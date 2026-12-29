"""Reproduce 72 paired Marmousi2 windows and compare against locked T8.1 scores."""
import csv
from model import ROOT, T90, operators, prepare, DT, torch, np
from datasets import _build_marmousi2_reflectivity

SEEDS = [91,92,93]
OLD = ROOT.parent/'T8_1/validation/scores.csv'
CASES = ('constant','known','mismatch')
NOISE = ('white','colored')
METRICS = ['input','phys6','phys30','T81','ridge','feature','physics','no_memory','no_Q','no_noise','no_residual']


def load(mode,seed):
    state = torch.load(ROOT/f'{mode}_{seed}.pt',weights_only=True,map_location='cpu')
    assert (state['mode'],state['seed'])==(mode,seed)
    net = T90(mode)
    net.load_state_dict(state['weights'])
    return net.eval()


def sections():
    path = ROOT.parent/'M6_PhysicsCoupled/data/marmousi2_vp_12p5m_full.mat'
    data = _build_marmousi2_reflectivity(330,576,320,DT,marmousi2_mat=path)[0]
    constant = operators(256,50,50)
    varying = operators(256,70,30)
    for case in CASES:
        forward = constant[0] if case=='constant' else varying[0]
        inv = varying if case=='known' else constant
        for noise in NOISE:
            for i in range(12):
                target = torch.Tensor(data[32:288,48*i:48*(i+1)])
                clean = forward@target
                n = torch.randn(clean.shape,generator=torch.Generator().manual_seed(880+i))
                if noise=='colored':
                    for j in range(1,len(n)):
                        n[j] = .85*n[j-1]+np.sqrt(1-.85**2)*n[j]
                obs = clean+n*(clean.norm()/n.norm())*10**(-15/20)
                yield (case,noise,i),obs/obs.std(),target/obs.std(),inv


def score(x,y):
    s = float(20*torch.log10(y.norm()/(x-y).norm()))
    assert np.isfinite(s)
    return s


def write(name,rows):
    with (ROOT/name).open('w',newline='') as f:
        writer = csv.DictWriter(f,list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def aggregate(rows):
    out = []
    for case,noise in [(a,b) for a in CASES for b in NOISE]+[('all','white'),('all','colored'),('all','all')]:
        group = [r for r in rows if case in ('all',r['case']) and noise in ('all',r['noise'])]
        means = {m:np.mean([r[m] for r in group]) for m in METRICS}
        gain = np.array([np.mean([r['physics']-r['feature'] for r in group if r['seed']==seed]) for seed in SEEDS])
        out.append(dict(case=case,noise=noise,**{k:round(v,4) for k,v in means.items()},
                        gain=round(gain.mean(),4),gain_seed_sd=round(gain.std(ddof=1),4)))
    write('summary.csv',out)
    for r in out:
        print(r['case'],r['noise'],*[r[k] for k in ('T81','feature','physics','gain','gain_seed_sd')])


@torch.no_grad()
def benchmark():
    torch.set_num_threads(1)
    with OLD.open() as f:
        old = {(r['case'],r['noise'],int(r['tile'])):r for r in csv.DictReader(f)}
    nets = {seed:(load('physics',seed),load('feature',seed)) for seed in SEEDS}
    rows = []
    for key,y,target,op in sections():
        case,noise,i = key
        base = old[key]
        x,p = prepare(y,op)
        refs = {'input':score(y,target),'ridge':score(x[1],target),'T81':float(base['full'])}
        a = op[0]
        step = 1/torch.linalg.matrix_norm(a,2).square()
        u = y
        for j in range(1,31):
            u = u-step*(a.T@(a@u-y))
            if j in (6,30):
                refs['phys'+str(j)] = score(u,target)
        for name in ['input','phys6','phys30']:
            assert abs(refs[name]-float(base[name]))<.0002, (name,key)
        for seed,(net,ctrl) in nets.items():
            pred = net(x,p)
            feature = ctrl(x,p)
            values = dict(physics=score(pred,target),feature=score(feature,target),
                          no_memory=score(net(x,p,True),target))
            # Diagnostics only: hold ridge initialization fixed and perturb a single input group.
            for mode,index in [('no_Q',[1,2]),('no_noise',[3]),('no_residual',[4,5])]:
                ablated = p.clone()
                ablated[index] = 0
                values[mode] = score(net(x,ablated),target)
            rows.append(dict(case=case,noise=noise,tile=i,seed=seed,**refs,**values))
            if seed==91 and i==5 and case=='mismatch':
                np.savez(ROOT/(noise+'.npz'),target=target.numpy(),input=y.numpy(),
                         ridge=x[1].numpy(),feature=feature.numpy(),physics=pred.numpy())
    assert len(rows)==216
    write('scores.csv',rows)
    aggregate(rows)


if __name__=='__main__':
    benchmark()
