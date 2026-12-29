from functools import lru_cache
import sys
import numpy as np
import torch
from model import ROOT, T81, build_attenuation_matrix
from physics_ops import estimate_structure_tensor_dip
sys.path.insert(0, str(ROOT.parent.parent/'T8'))
from network import T8

DT = .002

@lru_cache(None)
def operator(q):
    A = torch.Tensor(build_attenuation_matrix(128, DT, float(q)))
    return A, 1/torch.linalg.matrix_norm(A, 2).square()


def section(seed, q, db):
    rng = np.random.default_rng(seed)
    t, x = np.mgrid[:128, :32]
    a,b = rng.integers(7,14), rng.integers(19,26)
    shift = rng.uniform(-.4,.4)*(x-16) + (x>=a)*rng.integers(5,11) - (x>=b)*rng.integers(4,10)
    clean = np.zeros_like(t, dtype=float)
    for center in range(18,111,15):
        delay = t-center-shift-rng.uniform(-4,4)-rng.uniform(1,5)*np.sin(x/6+rng.uniform(0,6))
        u = (np.pi*DT*rng.uniform(22,45)*delay)**2
        clean += rng.normal()*(1-2*u)*np.exp(-u)
    target = torch.Tensor(clean)
    obs = operator(q)[0] @ target
    obs += obs.square().mean().sqrt()*10**(-db/20)*torch.Tensor(rng.normal(size=t.shape))
    y = obs/obs.std()
    p,c = estimate_structure_tensor_dip(y.numpy(), (2,1),(4,2))
    return y, torch.Tensor(p), torch.Tensor(c), target/obs.std(), [a,b]


def init(mode):
    net = T8() if mode=='tuned' else T81()
    net.load_state_dict(torch.load(ROOT.parent.parent/'T8/weights.pt', weights_only=True), strict=mode=='tuned')
    return net


def fit(mode):
    net = init(mode)
    opt = torch.optim.Adam(net.parameters(), lr=.00065)
    rng = np.random.default_rng(81)
    for i in range(150):
        q = int(rng.choice([30,40,60]))
        estimate = round(q*float(rng.choice([.8,1.,1.2])))
        y,p,c,target,faults = section(3000+i,q,int(rng.choice([8,12,20,30])))
        opt.zero_grad()
        pred = net(y,p,c,*operator(estimate),estimate,DT,mode)
        e = pred-target
        loss = e.square().mean()+.15*torch.diff(e,dim=1).square().mean()
        loss.backward()
        if i==0:
            assert all(v.grad is not None and v.grad.abs().sum()>0 for name,v in net.named_parameters() if mode!='no_shrink' or name!='threshold')
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
    torch.save(net.state_dict(),ROOT/(mode+'.pt'))
    print(mode,loss.item(),flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    torch.manual_seed(81)
    for mode in ['no_shrink','no_band_q']:
        fit(mode)

