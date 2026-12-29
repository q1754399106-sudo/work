from scalar import *
from network import Net,F
# Controlled intervention at first update. gx remains the initial waveform gradient, X is replaced by the reference.
@t.no_grad()
def swap(case):
    ref,y,_=load(case)
    scale=y.square().mean().sqrt()
    y=(y/scale).float()
    ref=(ref/scale).float()
    nets={}
    for kind in ['A2','A4','A5']:
        for seed in [73,74,75]:
            net=Net(kind).to(dev)
            net.load_state_dict(t.load(root.parent/'A5_tstar'/f'{kind}_{seed}.pt',weights_only=True,map_location=dev))
            nets[kind,seed]=net.eval()
    out={k:[] for k in nets}
    for j in range(0,481,24):
        start=max(0,j-4);s=slice(j-start,j-start+24)
        obs=y[None,:,start:j+28];x=ref[None,:,start:j+28]
        b=t.full_like(obs,100/55)
        with t.enable_grad():
            beta=b.clone().requires_grad_()
            op=wang.explicit_matrix(100/beta,dt=.002)
            raw=wang.flat(obs).unsqueeze(-1)
            r=op@wang.flat(x).unsqueeze(-1)-raw
            gb=t.autograd.grad(.5*r.square().sum(),beta)[0]
        gx=wang.restore((op.mT@(op@raw-raw)).squeeze(-1),obs.shape)
        res=wang.restore(r.squeeze(-1),obs.shape)
        g=gb/(gb.square().mean((1,2),True).sqrt()+1e-5)
        for k,net in nets.items():
            h=net.enc(t.stack([obs.abs(),x.abs(),res.abs(),b/2,g,gx.abs(),obs],1))
            # Centered t* is identically zero at the fixed initial condition.
            h=F.avg_pool2d(h,(8,1))
            step,prior=F.interpolate(net.head(h+net.mix(h)),size=obs.shape[1:],mode='bilinear',align_corners=False).unbind(1)
            phys=-.25*t.sigmoid(step)*g.clamp(-3,3)
            learned=.55*t.tanh(prior)
            q=lambda delta:100/(b+delta).clamp(.5,10)
            out[k].append(t.stack([q(phys),q(learned),q(phys+learned),gb])[:,0,:,s])
    rows=[]
    for (m,seed),pieces in out.items():
        p,l,z,g=t.cat(pieces,-1)
        rms=lambda a:float((a-50).square().mean().sqrt())
        rows.append(dict(case=case,kind=m,seed=seed,grad_beta=float(g.sum()/y.square().sum()),Q_phys_only=float(p.mean()),Q_prior_only=float(l.mean()),Q_actual=float(z.mean()),phys_Q_RMSE=rms(p),actual_Q_RMSE=rms(z)))
    return rows
if __name__=='__main__':save('swap.csv',swap('control')+swap('marmousi'))
