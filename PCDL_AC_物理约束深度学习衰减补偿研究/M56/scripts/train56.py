from setup56 import *
from m53_train import build_m53_model,compute_multiband_features_torch,compute_joint_loss,set_global_seed,count_parameters,file_sha256
import math,hashlib
T=cfg["training"]
C=cfg["crops"]
B=T["batch_size"]
DT=.004
keys=["D_obs","D_sta","beta_true","tstar_true"]
def loadfile(split,n):
    with np.load(old/(split+".npz")) as f:
        return [f[k][:n].copy() for k in keys]

def crop_batches(seed,ep,arm="F52"):
    rng=np.random.default_rng([seed,ep,55])
    blocks=[]
    for part,n in enumerate([C["original"],C["extended"]]):
        for idx in rng.permutation(n).reshape(-1,B):
            size=int(rng.choice(C["lengths"])) if part else 256
            start=int(rng.integers(1,min(C["max_start"],C["parent_nt"]-size)+1)) if part and rng.random()<.6 else 0
            blocks.append((part,idx.tolist(),size,start,rng.integers(2,size=B).tolist(),rng.integers(2,size=B).tolist()))
    rng.shuffle(blocks)
    if arm!="F52":
        # Standard batches use samples 0..255 of the same extended parents.
        # Rotate the extra batches after the original RNG draws and shuffle.
        nstd=(67+int(ep%2==1)) if arm=="F90" else (56+int(ep%4==2))
        order=[i for i,x in enumerate(blocks) if x[0]]
        # Count a random draw at (256,0) as standard too.
        order.sort(key=lambda i: blocks[i][2:4]!=(256,0))
        for i in order[:nstd-39]:
            part,idx,_,_,f,g=blocks[i]
            blocks[i]=(part,idx,256,0,f,g)
        assert sum(x[2:4]==(256,0) for x in blocks)==nstd
    return blocks

def batch(data,idx,size,start,flip=None,neg=None):
    obs,d,b,t=[torch.from_numpy(k[idx,start:start+size,:]).to(gpu) for k in data]
    if flip is not None:
        m=torch.tensor(flip,device=gpu,dtype=torch.bool).view(-1,1,1)
        obs,d,b,t=[torch.where(m,v.flip(-1),v) for v in [obs,d,b,t]]
        sign=1-2*torch.tensor(neg,device=gpu).view(-1,1,1)
        obs,d=sign*obs,sign*d
    norm=obs.square().mean((1,2),keepdim=True).sqrt().clamp_min(1e-8)
    xf=compute_multiband_features_torch(obs/norm,dt=DT).half().float()
    return xf,d/norm,b,t

def step(model,item,start,arm):
    x,d,b,t=item
    with torch.amp.autocast("cuda",dtype=torch.float16):
        out=model(x,t_start_s=start*DT)
        loss,_=compute_joint_loss(out,d,b,t,T["loss_weights"])
    return loss

def run(seed,arm,sets,val):
    name=f"M56_{arm}_{seed}"
    log=root/(name+".json")
    cp=root/(name+".pt")
    if log.exists() and cp.exists():
        assert json.loads(log.read_text())["sha"]==file_sha256(cp)
        return
    set_global_seed(seed)
    model=build_m53_model("M56_"+arm).to(gpu)
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.0001)
    scaler=torch.amp.GradScaler("cuda")
    schedule=torch.optim.lr_scheduler.LambdaLR(opt,lambda ep: (ep+1)/2 if ep<2 else .02+.98*.5*(1+math.cos(math.pi*(ep-2)/20)))
    hist=[]
    best=float("inf")
    for ep in range(1,23):
        model.train()
        blocks=crop_batches(seed,ep,arm)
        tr=[]
        for part,idx,n,s,f,g in paced(blocks,gpu):
            opt.zero_grad(set_to_none=True)
            loss=step(model,batch(sets[part],idx,n,s,f,g),s,arm)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            scaler.step(opt)
            scaler.update()
            tr.append(float(loss.item()))
        schedule.step()
        model.eval()
        va=[]
        with torch.no_grad():
            for i in paced(range(0,120,B),gpu):
                va.append(float(step(model,batch(val,list(range(i,min(i+B,120))),256,0),0,arm)))
        score=float(np.mean(va))
        assert np.isfinite(score) and np.isfinite(tr).all()
        hist.append(dict(epoch=ep,train=float(np.mean(tr)),val=score,shifted=sum(x[3]>0 for x in blocks),schedule_hash=hashlib.sha256(json.dumps(blocks).encode()).hexdigest()))
        print(name,ep,round(hist[-1]["train"],5),round(score,5),hist[-1]["shifted"],flush=True)
        if score<best:
            best=score
            best_ep=ep
            torch.save(dict(state_dict=model.state_dict(),arch_name="M56_"+arm,seed=seed,epoch=ep),cp)
    log.write_text(json.dumps(dict(name=name,history=hist,best_epoch=best_ep,n_params=count_parameters(model),sha=file_sha256(cp)),indent=2))
    print("done",name,best_ep,count_parameters(model),flush=True)
    del model,opt,scaler,schedule,loss
    torch.cuda.empty_cache()

def check():
    torch.set_num_threads(1)
    torch.manual_seed(1)
    a=build_m53_model("M55_A")
    torch.manual_seed(1)
    f=build_m53_model("M55_F")
    assert all(torch.equal(p,f.state_dict()[k]) for k,p in a.state_dict().items())
    x=torch.randn(2,8,96,16)
    z=f(x)
    assert torch.equal(a(x)["d_hat"],z["d_hat"])
    assert z["tstar_hat"][:,0].abs().max()==0
    for size in [64,160,352]:
        out=f(torch.randn(1,8,size,16),t_start_s=.256)
        assert torch.allclose(out["tstar_hat"][:,0],torch.full((1,16),.256*.0167))
        assert (out["tstar_hat"].diff(dim=1)>0).all()
        f.zero_grad()
        (out["tstar_hat"].mean()+out["beta_hat"].mean()+out["d_hat"].square().mean()).backward()
        for m in [f.wave_clock,f.q_clock,f.prefix_head]:
            assert torch.isfinite(m[-1].weight.grad).all() and m[-1].weight.grad.abs().sum()>0
    blocks=crop_batches(61001,1)
    assert sum(len(x[1]) for x in blocks)==1200 and all(x[2]+x[3]<=416 for x in blocks)
    torch.manual_seed(1)
    n=build_m53_model("M56_N75")
    assert not hasattr(n,'prefix_head') and hasattr(n,'wave_clock')
    assert all(torch.equal(p,f.state_dict()[k]) for k,p in n.state_dict().items())
    z=n(x,t_start_s=.256)
    torch.testing.assert_close(z['tstar_hat'][:,0],z['beta_hat'][:,0]*.00256)
    print("CPU PASS shared init, zero residual, 3 lengths, gradients, tstar and crop bounds",flush=True)
if __name__=="__main__":
    check()
    if "--check" not in sys.argv:
        assert (prior/"verified.json").exists()
        sets=[loadfile("train",624),[np.load(prior/f"parent_{k}.npy",mmap_mode="r") for k in keys]]
        val=loadfile("val",120)
        parent=sets[1]
        assert np.allclose(parent[3][:,64],np.trapezoid(parent[2][:,:65],dx=.004,axis=1)/100,atol=1e-7)
        print("true history PASS",flush=True)
        for seed in T["pilot_seeds"]:
            baseline=json.loads((prior/f"M55_F_{seed}.json").read_text())
            for ep in range(1,23):
                orig=crop_batches(seed,ep)
                assert hashlib.sha256(json.dumps(orig).encode()).hexdigest()==baseline["history"][ep-1]["schedule_hash"]
                for arm in cfg["models"]["arms"]:
                    blocks=crop_batches(seed,ep,arm)
                    assert all(a[:2]==b[:2] and a[4:]==b[4:] for a,b in zip(orig,blocks))
            print("schedule PASS",seed,flush=True)
            for arm in cfg["models"]["arms"]: run(seed,arm,sets,val)
        print("complete")
