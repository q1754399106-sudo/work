from run_h import *
import models,trainers
from strict import replace_padding
torch.set_num_threads(4)
seed=62001
epochs=180
weights={'B4_main':4.,'B4_amp':1.}
keys={name:'B4' for name in weights}
if not Path('data.npz').exists():
    d=make_marmousi2_benchmark(x_start=330,nx_target=700,nt_target=1200,q_const=50.,snr_db=5.,seed=seed,marmousi2_mat=Path('marmousi2_vp_12p5m_full.mat'))
    y=d['D_obs'];p,c=estimate_structure_tensor_dip(y)
    tw=build_time_weight(nt=1200,dt=.001,q_eff=50.,f_dom=30.,max_gain=4.)
    scale=np.sqrt(np.mean(y*y))
    mu,rho=trainers.estimate_unsupervised_mu_and_rho(y/scale,tw,d['L_Q'],None)
    lat=.2*max(estimate_noise_sigma(y/scale),.1)
    F=min(85.,estimate_coherence_band(y,dt=.001,t_slice=slice(600,None),min_fmax_hz=65.)['f_max_hz'])
    np.savez('data.npz',y=y,p=p,c=c,tw=tw,L=d['L_Q'],x=d['D_sta'],complex=d['fault_mask'],gentle=d['gentle_mask'],scale=scale,rho=rho,lat=lat,F=F)
with np.load('data.npz') as d:
    y,p,c,tw,L,x,cm,gm=[d[k] for k in ('y','p','c','tw','L','x','complex','gentle')]
    scale,rho,lat,F=[float(d[k]) for k in ('scale','rho','lat','F')]
assert y.shape==(1200,700)
dev='cuda'
ctx=models.precompute_hqs_context(y/scale,tw,L_Q=L,device=torch.device(dev))
Y,P,C,T,A=[torch.tensor(a,device=dev,dtype=torch.float32) for a in (y/scale,p,c,tw,L)]
tiles=trainers._build_interior_tiles(nx=700,chunk_nx=128,margin=16)
assert len(tiles)==8
nets={}
hashes={}
Path('out').mkdir(exist_ok=True)
for name,key in keys.items():
    torch.manual_seed(seed+100000)
    m=models.build_combo_model('T4_UnrolledProx',key,rho_init=rho)
    replace_padding(m)
    hashes[name]=hashlib.sha256(b''.join(a.detach().numpy().tobytes() for a in m.parameters())).hexdigest()
    m.to(dev)
    opt=torch.optim.Adam(m.parameters(),lr=.002)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs,eta_min=.00024)
    path=Path('out')/(name+'.pt')
    start=0
    if path.exists():
        z=torch.load(path,map_location=dev,weights_only=True)
        m.load_state_dict(z['model']);opt.load_state_dict(z['opt']);sched.load_state_dict(z['sched']);start=z['epoch']
    nets[name]=(m,opt,sched,start,path)
assert hashes['B4_main']==hashes['B4_amp']
save(Path('setup.json'),dict(weights=weights,section="m330",init=hashes,seed=seed,rho=rho,lat=lat,F=F,shape=y.shape,hash=sha(y),tiles=tiles))
print('READY',rho,lat,F,flush=True)
def forward(m,tile):
    i,j,a,b=tile
    return m(Y[:,i:j],P[:,i:j],C[:,i:j],hqs_ctx=ctx,x_offset=i)[:,a:b]
def score(z):
    def snr(a,b):return 10*np.log10(np.sum(a*a)/np.sum((a-b)**2))
    return dict(snr=snr(x,z),complex=snr(x[:,cm],z[:,cm]),gentle=snr(x[:,gm],z[:,gm]),deep=snr(x[600:],z[600:]),gain=np.linalg.norm(z)/np.linalg.norm(x),corr=np.corrcoef(z.ravel(),x.ravel())[0,1],oob=models.oob_nullspace_loss(torch.Tensor(z/scale),.001,F).item())
@torch.no_grad()
def evaluate(m,name,ep):
    m.eval()
    z=torch.cat([forward(m,t) for t in tiles],1).cpu().numpy()*scale
    assert np.isfinite(z).all()
    np.save(f'out/{name}_{ep}.npy',z)
    torch.save(m.state_dict(),f'out/{name}_{ep}.pt')
    metrics=score(z)
    save(Path(f'out/{name}_{ep}.json'),metrics)
    print('SCORE',name,ep,metrics['snr'],flush=True)
for ep in range(1,epochs+1):
    for name,(m,opt,sched,start,path) in nets.items():
        if ep<=start:continue
        t0=time.time();m.train();losses=[]
        for j in np.random.default_rng(seed+ep).permutation(len(tiles)):
            tile=tiles[j];i,_,a,b=tile
            s=slice(i+a,i+b)
            opt.zero_grad(set_to_none=True)
            pred=forward(m,tile)
            data=(((A@pred-Y[:,s])*T[:,None])**2).sum(0).mean()
            loss=data+.005*pred.abs().sum(0).mean()+.01*(pred.square().sum(0)+1e-12).sqrt().mean()+lat*models.dip_steered_lateral_loss(pred,P[:,s],C[:,s])+weights[name]*models.oob_nullspace_loss(pred,.001,F)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),5.)
            opt.step();losses.append(loss.detach())
        sched.step()
        val=torch.stack(losses).mean().item()
        assert np.isfinite(val)
        if ep in (1,10,30,50,100,150,180):evaluate(m,name,ep)
        if ep%5==0 or ep==1:
            torch.save(dict(epoch=ep,model=m.state_dict(),opt=opt.state_dict(),sched=sched.state_dict()),path.with_suffix('.tmp'))
            path.with_suffix('.tmp').replace(path)
        print(name,ep,round(val,5),round(time.time()-t0,2),torch.cuda.max_memory_allocated()//1048576,flush=True)

