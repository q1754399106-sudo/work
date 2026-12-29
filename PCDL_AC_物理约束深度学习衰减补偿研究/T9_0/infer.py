"""Compensate a time-by-trace NumPy section with constant, linear or sampled Q."""
import argparse
from model import DT, torch, np, prepare, build_attenuation_matrix
from benchmark import load


def infer(net, data, q, dt=DT):
    if data.ndim!=2 or len(data)<8 or data.shape[1]<1:
        raise ValueError('Need a [time,trace] section with at least 8 time samples')
    if np.iscomplexobj(data) or not np.isfinite(data).all():
        raise ValueError('Use real finite amplitudes')
    q = np.broadcast_to(np.asarray(q,dtype=float),(len(data),)).copy()
    if not np.all(np.isfinite(q)&(q>0)) or not np.isfinite(dt) or dt<=0:
        raise ValueError('Q and dt must be finite and positive')
    a = torch.Tensor(build_attenuation_matrix(len(q),dt,q))
    w = torch.linalg.solve(a.T@a+.035*torch.eye(len(q)),a.T)
    y = torch.as_tensor(np.ascontiguousarray(data),dtype=torch.float32)
    scale = y.std()
    if scale==0:
        return y.numpy()
    with torch.no_grad():
        inputs,conditions = prepare(y/scale,(a,w,torch.Tensor(q)),dt)
        # Convolutions have finite lateral support. Keep overlapping halos and global normalization.
        blocks = []
        for i in range(0,y.size(1),48):
            left = max(0,i-10)
            region = slice(left,i+48+10)
            result = net(inputs[:,:,region],conditions[:,:,region])
            blocks.append(result[:,i-left:i-left+48])
        pred = torch.cat(blocks,1)*scale
        if not torch.isfinite(pred).all():
            raise RuntimeError('Nonfinite model output')
        return pred.numpy()


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('input',help='float .npy [time,trace]')
    parser.add_argument('output',help='new .npy file')
    parser.add_argument('--seed',type=int,default=91)
    parser.add_argument('--dt',type=float,default=DT,help='sample interval in seconds')
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--q',type=float,nargs='+',help='constant Q or first and last Q')
    group.add_argument('--profile',help='1-D .npy with one Q per time sample')
    args = parser.parse_args()
    torch.set_num_threads(2)
    data = np.load(args.input,allow_pickle=False)
    if args.profile:
        q = np.load(args.profile,allow_pickle=False)
    elif len(args.q) in (1,2):
        q = np.linspace(args.q[0],args.q[-1],len(data))
    else:
        parser.error('Use one or two Q values')
    pred = infer(load('physics',args.seed),data,q,args.dt)
    with open(args.output,'xb') as f:
        np.save(f,pred)
    print('Saved',args.output,pred.shape)

