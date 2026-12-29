"""Command-line inference for uniformly sampled 2 ms real .npy gathers."""
from joint import ROOT, torch, np, SEEDS, load10, invert
import argparse


def predict(data,q0=50.,q1=None,seed=91,one_pass=False):
    if data.ndim!=2 or len(data)<129 or data.shape[1]<2:
        raise ValueError('Expected >=129 samples and >=2 traces, array [time, trace]')
    if not np.isfinite(data).all() or np.iscomplexobj(data):
        raise ValueError('Expected finite real data')
    q=(float(q0),float(q0 if q1 is None else q1))
    if not np.isfinite(q).all() or min(q)<=0:
        raise ValueError('Q must be positive and finite')
    y=torch.as_tensor(np.ascontiguousarray(data),dtype=torch.float32)
    if y.std()==0:
        return y.numpy()
    out,_,_=invert(load10(seed,'mixed'),y,q,twice=not one_pass)
    if not torch.isfinite(out).all():
        raise RuntimeError('Invalid result')
    return out.numpy()


if __name__=='__main__':
    torch.set_num_threads(1)
    p=argparse.ArgumentParser()
    p.add_argument('input')
    p.add_argument('output')
    p.add_argument('--q',type=float,nargs='+',default=[50.])
    p.add_argument('--seed',type=int,choices=SEEDS,default=91)
    p.add_argument('--one-pass',action='store_true')
    args=p.parse_args()
    if len(args.q) not in (1,2):
        p.error('Use one Q value or two endpoints')
    result=predict(np.load(args.input),args.q[0],args.q[-1],args.seed,args.one_pass)
    with open(args.output,'xb') as f:
        np.save(f,result)


