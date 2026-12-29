from cal import *
import math
models.hqs_exact_solve=solve
freq=torch.fft.rfftfreq(N,dt,device=dev)
q=(freq/30)**2
wave=q*torch.exp(1-q)
inv=wave/(wave.square()+.04)
hil=-1j*((freq>0)&(freq<500)).float()
def priors(z,arm):
    Z=torch.fft.rfft(z,dim=0)
    p=s=0.
    if 'P' in arm:
        hz=torch.fft.irfft(Z*hil[:,None],n=N,dim=0)[48:-48]
        e=z[48:-48].square()+hz.square()
        # Penalize quadrature at strong envelope peaks, independent of polarity
        p=((e.square()*hz.square()).sum(0)/(e.pow(3).sum(0)+1e-6)).mean()
    if 'S' in arm:
        r=torch.fft.irfft(Z*inv[:,None],n=N,dim=0)[48:-48]
        s=(torch.sqrt(r.square()+1e-6).mean(0)/(r.square().mean(0)+1e-6).sqrt()).mean()
    return 40*p+30*s
def loss_fn(m,Y,P,C,T,lat,F,ctx,tile,arm,w):
    i,_,a,b=tile;s=slice(i+a,i+b)
    pred=predict(m,Y,P,C,ctx,tile)
    u=ctx['u']
    A=ctx['A']+(u-u.detach())*ctx['D']
    data=(((A@pred-Y[:,s])*T[:,None])**2).sum(0).mean()
    base=data+.005*pred.abs().sum(0).mean()+.01*(pred.square().sum(0)+1e-12).sqrt().mean()+lat*models.dip_steered_lateral_loss(pred,P[:,s],C[:,s])+w*models.oob_nullspace_loss(pred,.001,F)
    return base+priors(pred,arm)+(.1*u.square() if 'R' in arm else 0.)
def train(src,arm,w=4,seed=62001):
    tag=f'{arm}_{src}_{w}_{seed}'
    path=out/(tag+'.json')
    if path.exists():return
    m,Y,P,C,T,scale,lat,F,h=setup(src,'KJ',seed)
    op=Operator('KJ')
    u=torch.tensor(0.,device=dev,requires_grad=True)
    opt=torch.optim.Adam(m.parameters(),lr=.002)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=180,eta_min=.00024)
    cal=torch.optim.Adam([u],lr=.2)
    alt='A' in arm
    history=[]
    for ep in range(1,31):
        m.train()
        ctx=context(op,u,Y,T)
        cal.zero_grad(set_to_none=True)
        total=0.
        order=np.random.default_rng(62001+ep).permutation(8)
        for j in order:
            opt.zero_grad(set_to_none=True)
            loss=loss_fn(m,Y,P,C,T,lat,F,ctx,tiles[j],arm,w)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),5.)
            opt.step()
            total+=loss.detach()
        sched.step()
        if alt:
            cal.zero_grad(set_to_none=True)
            m.requires_grad_(False)
            for j in order:
                loss_fn(m,Y,P,C,T,lat,F,ctx,tiles[j],arm,w).backward()
            m.requires_grad_(True)
        grad=u.grad.item()/8
        cal.step()
        with torch.no_grad():u.clamp_(-6,6)
        row=dict(epoch=ep,u=u.item(),grad=grad,loss=total.item()/8)
        assert np.isfinite(list(row.values())).all()
        if ep in (1,10,20,30):
            m.eval()
            with torch.no_grad():
                ctx=context(op,u,Y,T)
                z=torch.cat([predict(m,Y,P,C,ctx,t) for t in tiles],1).cpu().numpy()*scale
            row.update(metrics(z))
            print(tag,ep,round(u.item(),4),round(row['snr'],4),flush=True)
        history.append(row)
    np.save(out/(tag+'.npy'),z)
    torch.save(m.state_dict(),out/(tag+'.pt'))
    save(path,dict(src=src,arm=arm,w=w,seed=seed,hash=h,history=history))
if __name__=='__main__':
    for arm in ['PSRA','P','S','PS','PSR','R']:
        for src in ['-3','0','3']:train(src,arm)
    for src in ['-3','0','3']:train(src,'PSRA',1)
