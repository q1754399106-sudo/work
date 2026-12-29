from study import *
from operators import rate, NF,dt,N
from functools import lru_cache
out=Path('fits');out.mkdir(exist_ok=True)
def synth(src):
    if src=='G': return matrix('G')
    f=np.fft.rfftfreq(NF,dt)
    t=np.arange(N)[:,None]*dt
    return np.fft.irfft(np.exp(t*(rate('KJ',f)+2j*np.pi*f*(1+float(src)*.001))).conj(),n=NF,axis=1)[:,:N].copy()
def tensor(a):return torch.as_tensor(a,device=dev,dtype=torch.float32)
class Operator:
    def __init__(self,k):
        f=np.fft.rfftfreq(NF,dt)
        t=np.arange(N)[:,None]*dt
        self.base=torch.as_tensor(np.exp(t*(rate(k,f)+2j*np.pi*f)).conj().copy(),device=dev,dtype=torch.complex64)
        self.phase=tensor(-2*np.pi*.001*t*f)
    def pair(self,u):
        h=self.base*torch.polar(torch.ones_like(self.phase),self.phase*u.detach())
        def ir(a):return torch.fft.irfft(a,n=NF,dim=1)[:,:N].contiguous()
        return ir(h),ir(h*(1j*self.phase))
class Solve(torch.autograd.Function):
    @staticmethod
    def forward(ctx,rho,d,u,A,D,W,y,H,b):
        C,info=torch.linalg.cholesky_ex(H+rho*torch.eye(N,device=dev))
        z=torch.cholesky_solve(b+rho*d,C)
        ctx.save_for_backward(C,rho,d,z,A,D,W,y)
        return z
    @staticmethod
    def backward(ctx,g):
        C,rho,d,z,A,D,W,y=ctx.saved_tensors
        v=torch.cholesky_solve(g.contiguous(),C)
        gu=((D@v)*W*(y-A@z)-(A@v)*W*(D@z)).sum()
        return (v*(d-z)).sum().reshape_as(rho),rho*v,gu,None,None,None,None,None,None
def solve(d,rho,c,x_offset,nx_slice):
    s=slice(x_offset,x_offset+nx_slice)
    y=c['Y'][:,s]
    return Solve.apply(rho,torch.zeros_like(y) if d is None else d,c['u'],c['A'],c['D'],c['W'],y,c['H'],c['b'][:,s])
def context(op,u,Y,T):
    A,D=op.pair(u)
    W=T[:,None].square()
    H=A.T@(W*A)
    b=A.T@(W*Y)
    return dict(A=A,D=D,Y=Y,W=W,H=H,b=b,u=u)
def setup(src,k,seed):
    y=add_gaussian_noise_snr(synth(src)@x,5.,np.random.default_rng(seed))
    p,c=estimate_structure_tensor_dip(y)
    scale=np.sqrt(np.mean(y*y))
    _,rho=trainers.estimate_unsupervised_mu_and_rho(y/scale,tw,matrix(k),None)
    lat=.2*max(estimate_noise_sigma(y/scale),.1)
    F=min(85.,estimate_coherence_band(y,dt=.001,t_slice=slice(600,None),min_fmax_hz=65.)['f_max_hz'])
    Y,P,C,T=map(tensor,(y/scale,p,c,tw))
    torch.manual_seed(162001)
    m=models.build_combo_model('T4_UnrolledProx','B4',rho_init=rho)
    replace_padding(m)
    return m.cuda(),Y,P,C,T,scale,lat,F,sha(y)
tiles=trainers._build_interior_tiles(nx=700,chunk_nx=128,margin=16)
def predict(m,Y,P,C,ctx,tile):
    i,j,a,b=tile
    return m(Y[:,i:j],P[:,i:j],C[:,i:j],hqs_ctx=ctx,x_offset=i)[:,a:b]
def metrics(z):
    def sn(a,b):return -20*np.log10(np.linalg.norm(a-b)/np.linalg.norm(a))
    a=np.linalg.norm(x,axis=0)
    return dict(snr=sn(x,z),deep=sn(x[600:],z[600:]),complex=sn(x[:,cm],z[:,cm]),amp=np.linalg.norm(a-np.linalg.norm(z,axis=0))/np.linalg.norm(a))
def fit(src,k,mode='joint',w=4,init=0.,seed=62001):
    name=f'{src}_{k}_{mode}_{w}_{init:.2f}_{seed}'
    path=out/(name+'.json')
    if path.exists():return
    models.hqs_exact_solve=solve
    m,Y,P,C,T,scale,lat,F,h=setup(src,k,seed)
    op=Operator(k)
    u=torch.tensor(float(init),device=dev,requires_grad=True)
    opt=torch.optim.Adam(m.parameters(),lr=.002)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=180,eta_min=.00024)
    cal=torch.optim.Adam([u],lr=.2)
    history=[]
    for ep in range(1,31):
        m.train()
        ctx=context(op,u,Y,T)
        cal.zero_grad(set_to_none=True)
        total=0.
        for j in np.random.default_rng(62001+ep).permutation(8):
            tile=tiles[j];i,_,a,b=tile;s=slice(i+a,i+b)
            opt.zero_grad(set_to_none=True)
            pred=predict(m,Y,P,C,ctx,tile)
            A=ctx['A']
            if mode!='hqs':A=A+(u-u.detach())*ctx['D']
            data=(((A@pred-Y[:,s])*T[:,None])**2).sum(0).mean()
            loss=data+.005*pred.abs().sum(0).mean()+.01*(pred.square().sum(0)+1e-12).sqrt().mean()+lat*models.dip_steered_lateral_loss(pred,P[:,s],C[:,s])+w*models.oob_nullspace_loss(pred,.001,F)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),5.)
            opt.step()
            total+=loss.detach()
        sched.step()
        grad=u.grad.item()/8
        if mode!='fixed':
            cal.step()
            u.data.clamp_(-6.,6.)
        row=dict(epoch=ep,u=u.item(),grad=grad,loss=total.item()/8)
        assert np.isfinite(list(row.values())).all()
        if ep in (1,10,20,30):
            m.eval()
            with torch.no_grad():
                ctx=context(op,u,Y,T)
                z=torch.cat([predict(m,Y,P,C,ctx,t) for t in tiles],1).cpu().numpy()*scale
            row.update(metrics(z))
            print(name,ep,round(u.item(),4),round(row['snr'],4),flush=True)
        history.append(row)
    np.save(out/(name+'.npy'),z)
    torch.save(m.state_dict(),out/(name+'.pt'))
    save(path,dict(src=src,k=k,mode=mode,w=w,init=init,seed=seed,hash=h,history=history))
if __name__=='__main__':
    for k in ['KJ','Legacy','Wang']:fit('G',k)
    for s in ['-3','0','3']:fit(s,'KJ')
    fit('G','KJ','fixed')
    fit('G','KJ',w=1)
