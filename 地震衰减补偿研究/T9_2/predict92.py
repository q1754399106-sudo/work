"""CPU inference on a single record sampled at 2 ms."""
from lateral import *
import argparse


@torch.no_grad()
def compensate(data,q0=50.,q1=None,seed=91):
    if data.ndim!=2 or len(data)<129 or data.shape[1]<2:
        raise ValueError('Use a 2-ms array [time,trace] with at least 129 samples and two traces')
    if np.iscomplexobj(data) or not np.isfinite(data).all():
        raise ValueError('Expected finite real samples')
    q1=q0 if q1 is None else q1
    if not np.isfinite([q0,q1]).all() or min(q0,q1)<=0:
        raise ValueError('Positive finite Q required')
    y=torch.as_tensor(np.ascontiguousarray(data),dtype=torch.float32)
    scale=y.std()
    if scale==0:
        return y.numpy()
    c=encode(load('physics',seed),restore(seed),y/scale,(q0,q1))
    result=adaptive(c,refiner(seed),refiner(seed,'open'))*scale
    if not torch.isfinite(result).all():
        raise ValueError('Nonfinite result')
    return result.numpy()


if __name__=='__main__':
    torch.set_num_threads(2)
    p=argparse.ArgumentParser()
    p.add_argument('input')
    p.add_argument('output')
    p.add_argument('--seed',type=int,default=91,choices=[91,92,93])
    p.add_argument('--q',type=float,nargs='+',default=[50.])
    args=p.parse_args()
    if len(args.q) not in (1,2):
        p.error('Use one Q or two endpoints')
    result=compensate(np.load(args.input),args.q[0],args.q[-1],args.seed)
    with open(args.output,'xb') as f:
        np.save(f,result)

