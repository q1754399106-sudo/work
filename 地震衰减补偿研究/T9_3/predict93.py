from refine import *
import argparse


@torch.no_grad()
def infer93(data,q0=50.,q1=None,seed=91):
    if data.ndim!=2 or len(data)<129 or data.shape[1]<2:
        raise ValueError('Expected [time,trace], at least 129 samples at 2 ms and two traces')
    if not np.isfinite(data).all() or np.iscomplexobj(data):
        raise ValueError('Finite real data required')
    q1=q0 if q1 is None else q1
    if not np.isfinite([q0,q1]).all() or min(q0,q1)<=0:
        raise ValueError('Q endpoints must be finite and positive')
    y=torch.as_tensor(np.ascontiguousarray(data),dtype=torch.float32)
    s=y.std()
    if s==0:
        return y.numpy()
    pred=consensus(upstream(seed),restore93(seed,'single'),y/s,(q0,q1))[0]*s
    if not torch.isfinite(pred).all():
        raise RuntimeError('Nonfinite result')
    return pred.numpy()


if __name__=='__main__':
    torch.set_num_threads(2)
    parser=argparse.ArgumentParser()
    parser.add_argument('input')
    parser.add_argument('output')
    parser.add_argument('--q',nargs='+',type=float,default=[50.])
    parser.add_argument('--seed',type=int,choices=SEEDS,default=91)
    args=parser.parse_args()
    if len(args.q) not in (1,2):
        parser.error('Use one Q or two endpoints')
    z=infer93(np.load(args.input),args.q[0],args.q[-1],args.seed)
    with open(args.output,'xb') as f:
        np.save(f,z)
