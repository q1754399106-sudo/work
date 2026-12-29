import json
import torch
import numpy as np
from network import ROOT, T8, sample, build_attenuation_matrix, WaveMamba

DT = .002


def operator(q):
    A = torch.Tensor(build_attenuation_matrix(128, DT, float(q)))
    return A, 1/torch.linalg.matrix_norm(A, 2).square()


def train(net, count=200):
    opt = torch.optim.Adam(net.parameters(), lr=.003)
    ops = [operator(q) for q in (30, 40, 60)]
    for i in range(count):
        A, step = ops[i%3]
        y, p, c, target, _ = sample(i, A)
        opt.zero_grad()
        pred = net(y, p, c, A, step, (30, 40, 60)[i%3], DT)
        loss = (pred-target).square().mean()
        loss.backward()
        if not i:
            assert all(a.grad is not None and a.grad.abs().sum()>0 for a in net.parameters())
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        if (i+1)%50 == 0:
            print(i+1, loss.item(), flush=True)
    torch.save(net.state_dict(), ROOT/'weights.pt')


@torch.no_grad()
def evaluate(net, old, q, start=1000):
    A, step = operator(q)
    rows = {}
    for seed in range(start, start+12):
        y, p, c, target, fault = sample(seed, A)
        preds = {'input': y, 'T7': old(y, p, c, A, step)[0]}
        x = y
        for k in range(30):
            x = x - step*(A.T @ (A @ x-y))
            if k+1 in (3, 6, 30):
                preds[f'physics{k+1}'] = x
        for mode in ('full', 'no_prior', 'open_gate'):
            checks = []
            preds[mode] = net(y, p, c, A, step, q, DT, mode, checks)
            assert len(checks)==3 and all(b <= a+1e-5 for a,b in checks)
        for name, x in preds.items():
            assert x.shape==y.shape and torch.isfinite(x).all()
            def snr(region):
                return float(20*torch.log10(target[:,region].norm()/(x-target)[:,region].norm()))
            jump = lambda v: v[:,fault]-v[:,fault-1]
            rows.setdefault(name, []).append([snr(slice(None)), snr(slice(fault-2,fault+2)),
                                              float(jump(x-target).norm()/jump(target).norm())])
    return {name: dict(zip(['snr_db','fault_db','jump_relative_error'],np.mean(v,0).tolist()))
            for name,v in rows.items()}


if __name__ == '__main__':
    torch.set_num_threads(2)
    torch.manual_seed(42)
    net = T8()
    old = WaveMamba()
    old.load_state_dict(torch.load(ROOT.parent/'T7_WaveMamba'/'weights.pt', weights_only=True))
    train(net)
    results = {q:evaluate(net.eval(),old.eval(),q) for q in (40, 50)}
    (ROOT/'results.json').write_text(json.dumps(results, indent=2))
    for q, table in results.items():
        print(q, {k:round(v['snr_db'],3) for k,v in table.items()})

