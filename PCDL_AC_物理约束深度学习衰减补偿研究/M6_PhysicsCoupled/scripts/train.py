import sys,json,math,time,os
from pathlib import Path
sys.path.insert(0,'original')
import torch as t,numpy as np
from torch import nn
from m5_models import build_m5_model
from train_jointq import compute_joint_loss,set_global_seed
from physics_jointq import compute_multiband_features_torch as features
from wang import solve,forward_operator,cumulative_tstar
cfg=json.load(open('config/frozen.json'))
opt=json.load(open('original/config.json'))['training']
dev='cuda' if t.cuda.is_available() else 'cpu'
t.set_num_threads(2)
class Film(nn.Module):
    def __init__(self,head):
        super().__init__()
        self.head=head
        self.mod=nn.Conv2d(2,head.wave_head[0].in_channels*2,1)
        nn.init.zeros_(self.mod.weight);nn.init.zeros_(self.mod.bias)
    def forward(self,x,q,y):
        o=self.head(x,q,y)
        g,h=self.mod(t.stack([o['beta_hat'],100*o['tstar_hat']],1)).chunk(2,1)
        o['d_hat']=y+self.head.wave_head((1+g)*x+h)[:,0]
        return o

class Net(nn.Module):
    def __init__(self,arch,arm):
        super().__init__()
        self.net=build_m5_model(arch)
        self.arm=arm
        if arm=='film': self.net.head=Film(self.net.head)
        k={'k1':1,'k5':5,'k3':3,'full':3,'stop':3,'w01':3,'w10':3}.get(arm,0)
        self.steps=nn.Parameter(t.zeros(k),requires_grad=k>0)
        self.weight={'full':.05,'stop':.05,'wave':.05,'joint':.05,'w01':.01,'w10':.1}.get(arm,0)
    def forward(self,x,override=None,dt=.004,offset=0.,ref=125.,amp=False):
        with t.autocast('cuda',enabled=amp):
            o=self.net(x)
        o={k:v.float() for k,v in o.items()}
        y=x[:,0].float()
        q=100/o['beta_hat']
        o['tstar_hat']=cumulative_tstar(q,dt,offset)
        o['d0']=o['d_hat']
        if self.arm in ('stop','wave'): q=q.detach()
        if override is not None:q=override(q)
        kw=dict(dt=dt,t_offset=offset,f_ref=ref,chunk=int(os.getenv('M6_CHUNK',128)))
        if len(self.steps):o['d_hat']=solve(o['d0'],q,y,self.steps,**kw)
        if self.weight and self.training:
            o['phys']=(forward_operator(o['d_hat'],q,**kw)-y).square().mean()
        return o

def batches(data,n):
    with np.load(data) as f:
        y,d,b,s=[t.from_numpy(f[k][:n].copy()).float() for k in ['D_obs','D_sta','beta_true','tstar_true']]
    x=t.cat([features(a.to(dev)).half().cpu() for a in y.split(16)])
    return x,d,b,s

def gradprobe(model,out,labels,w):
    pp=[p for name,p in model.net.named_parameters() if not any(s in name for s in ('head','q_fuse'))]
    def vector(task):
        l=compute_joint_loss(out,*labels,w,task)[0]
        return t.cat([a.flatten() for a in t.autograd.grad(l,pp,retain_graph=True,allow_unused=True) if a is not None])
    a,b=vector('q_only'),vector('d_only')
    return [float(t.nn.functional.cosine_similarity(a,b,dim=0)),float(a.norm()),float(b.norm())]

def fit(arch,arm,seed,train,val,stage,epochs,batch):
    name=f'{stage}_{arch}_{arm}_{seed}'
    ck=Path('checkpoints',name+'.pt')
    log=Path('results',name+'.json')
    if log.exists() and ck.exists():return
    set_global_seed(seed)
    rng=np.random.default_rng(seed)
    t.cuda.empty_cache();t.cuda.reset_peak_memory_stats()
    model=Net(arch,arm).to(dev)
    w=opt['loss_weights'].copy()
    if arm=='noTS': w['tstar_l1']=0
    if arm=='noB': w['beta_l1']=0
    optim=t.optim.AdamW(model.parameters(),lr=.002,weight_decay=.0001)
    sched=t.optim.lr_scheduler.LambdaLR(optim,lambda e:(e+1)/2 if e<2 else .51+.49*math.cos(math.pi*(e-2)/max(epochs-2,1)))
    amp=stage!='pilot'
    scaler=t.amp.GradScaler('cuda',init_scale=128,enabled=amp)
    best=float('inf');rows=[]
    for ep in range(epochs):
        start=time.perf_counter();model.train();losses=[];ph=[]
        for j,ids in enumerate(np.array_split(rng.permutation(len(train[0])),math.ceil(len(train[0])/batch))):
            x,d,b,s=[a[ids].float().to(dev) for a in train]
            flip=t.tensor(rng.random(len(ids))<.5,device=dev)[:,None,None]
            sign=t.tensor(rng.choice([-1.,1.],len(ids)),device=dev,dtype=t.float32)[:,None,None]
            x=t.where(flip[:,None],x.flip(-1),x)
            x[:,-1]=t.where(flip,-x[:,-1],x[:,-1]);x[:,0]*=sign
            d,b,s=[t.where(flip,a.flip(-1),a) for a in (d,b,s)]
            labels=(d*sign,b,s)
            optim.zero_grad(set_to_none=True)
            o=model(x,amp=amp)
            if j==0:probe=gradprobe(model,o,labels,w)
            phys=o.get('phys',0.)
            loss=compute_joint_loss(o,*labels,w)[0]+model.weight*phys
            assert t.isfinite(loss)
            scaler.scale(loss).backward();scaler.unscale_(optim)
            nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True)
            scaler.step(optim);scaler.update()
            losses.append(loss.item());ph.append(float(phys.detach()) if model.weight else 0.)
        sched.step();model.eval();scores=[]
        with t.no_grad():
            for arrays in zip(*(a.split(batch) for a in val)):
                x,*lab=[a.float().to(dev) for a in arrays]
                o=model(x,amp=amp)
                scores.append(compute_joint_loss(o,*lab,opt['loss_weights'])[0].item())
        score=np.mean(scores)
        assert np.isfinite([score,*probe]).all()
        if score<best:
            t.save(model.state_dict(),ck);best=score
        rows.append(dict(epoch=ep+1,train=np.mean(losses),val=score,seconds=time.perf_counter()-start,cos=probe[0],gq=probe[1],gw=probe[2],physics=np.mean(ph),steps=model.steps.sigmoid().tolist()))
        print(name,ep+1,round(score,5),round(rows[-1]['seconds'],2),flush=True)
    log.write_text(json.dumps(dict(name=name,params=sum(p.numel() for p in model.parameters()),peak_MB=t.cuda.max_memory_allocated()/1e6,history=rows),indent=1))

def main(stage,root,group):
    assert json.load(open('results/numerics.json'))['passed']
    small=stage=='pilot'
    tr=batches(root/'train.npz',32 if small else 1200)
    va=batches(root/'val.npz',8 if small else 120)
    assert len(tr[0])==(32 if small else 1200) and len(va[0])==(8 if small else 120)
    for arm in group.split(','):
        for arch in (['M2','M4','M5-G','M5-L'] if arm in ['base','full'] else ['M2','M4']):
            if arch not in os.getenv("M6_ARCH","M2,M4,M5-G,M5-L").split(","):continue
            for seed in cfg[stage]:
                fit(arch,arm,seed,tr,va,stage,4 if small else 22,4 if small else 16)
if __name__=='__main__':main(sys.argv[1],Path(sys.argv[2]),sys.argv[3])

