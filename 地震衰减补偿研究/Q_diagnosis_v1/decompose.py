from scalar import *
from network import Net
from torch.nn.functional import conv2d
@t.no_grad()
def diagnose(case):
    rows=[]
    ref,y,clean=load(case)
    b=100/55;op=A(b);h=1e-5
    jac=(A(b+h)-A(b-h))/(2*h)
    def record(x,source,seed=0):
        j=jac@x
        def proj(v):return dot(j,v)/dot(y,y)
        terms=[proj(op@ref-clean),proj(op@(x-ref)),proj(clean-y)]
        g=proj(op@x-y)
        assert abs(sum(terms)-g)<1e-10
        rows.append(dict(case=case,source=source,seed=seed,SNR=snr(x,ref),Q_mismatch=terms[0],wave_error=terms[1],noise=terms[2],sum_grad_beta=g))
    record(ref,'reference')
    x=y
    for i in range(31):
        if i in (0,1,5,30):record(x,'X'+str(i))
        x=x-step(b)*(op.T@(op@x-y))
    # First wave update has one shared 3-layer CNN with radius 3, the 4-trace context covers it.
    s=y.square().mean().sqrt()
    obs=(y/s).float()
    gx=(op.T@(op@y-y)/s).float()
    u=obs-.85*gx
    for m in ['A2','A4','A5']:
        for seed in [73,74,75]:
            net=Net(m).to(dev)
            net.load_state_dict(t.load(root.parent/'A5_tstar'/f'{m}_{seed}.pt',map_location=dev,weights_only=True))
            x=(u+net.wave(t.stack([u,obs,gx,t.full_like(u,b/2)])[None])[0,0]).double()*s
            record(x,m,seed)
    for a in rows[:5]:print(case,a['source'],np.round(list(a.values())[4:],6))
    # Check scalar derivative and first beta-field update under true X.
    v=t.tensor(b,device=dev,dtype=t.double,requires_grad=True)
    with t.enable_grad():
        a=wang.explicit_matrix((100/v).expand(501,1),dt=.002)[0]
        g=t.autograd.grad(.5*((a@ref-y).square().sum())/y.square().sum(),v)[0]
    print('oracle autograd vs finite diff',float(g),rows[0]['sum_grad_beta'])
    assert abs(float(g)-rows[0]['sum_grad_beta'])<1e-8
    return rows
if __name__=='__main__':save('gradient.csv',diagnose('control')+diagnose('marmousi'))
