from deep import ROOT, torch, np, features, load, restore, predict
import argparse


@torch.no_grad()
def compensate(data, q0=50., q1=None, seed=91):
    if data.ndim!=2 or data.shape[0]<129 or data.shape[1]<1:
        raise ValueError('Expected [time,trace] at 2 ms, at least 129 samples')
    if np.iscomplexobj(data) or not np.isfinite(data).all():
        raise ValueError('Expected finite real data')
    q1=q0 if q1 is None else q1
    if not np.isfinite([q0,q1]).all() or min(q0,q1)<=0:
        raise ValueError('Positive finite Q required')
    y=torch.as_tensor(np.ascontiguousarray(data),dtype=torch.float32)
    scale=y.std()
    if scale==0:
        return y.numpy()
    x=features(load('physics',seed),y/scale,q0,q1)
    output=predict(restore(seed),x)*scale
    if not torch.isfinite(output).all():
        raise ValueError('Nonfinite prediction')
    return output.numpy()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('input')
    p.add_argument('output')
    p.add_argument('--q',type=float,nargs='+',default=[50.])
    p.add_argument('--seed',type=int,choices=(91,92,93),default=91)
    args=p.parse_args()
    if len(args.q) not in (1,2):
        p.error('Use one Q or two endpoints')
    torch.set_num_threads(2)
    out=compensate(np.load(args.input),args.q[0],args.q[-1],args.seed)
    with open(args.output,'xb') as f:
        np.save(f,out)
