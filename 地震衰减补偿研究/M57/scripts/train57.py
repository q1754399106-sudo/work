from setup57 import *
from m53_train import build_m53_model,compute_multiband_features_torch,compute_joint_loss,set_global_seed,count_parameters,file_sha256
import math,hashlib
T=cfg["training"]
C=cfg["crops"]
B=T["batch_size"]
DT=.004
keys=["D_obs","D_sta","beta_true","tstar_true"]
import zipfile,shutil
def from_npz(name):
    paths=[]
    with zipfile.ZipFile(old/(name+".npz")) as z:
        for k in keys:
            p=root/(name+"_"+k+".npy")
            if not p.exists():
                tmp=p.with_suffix(".tmp")
                with z.open(k+".npy") as src,tmp.open("wb") as dst: shutil.copyfileobj(src,dst)
                tmp.replace(p)
            paths.append(np.load(p,mmap_mode="r"))
    return paths

def schedule(seed,ep):
    rng=np.random.default_rng([seed,ep,57])
    blocks=[]
    for part,n in [(0,624),(1,576)]:
        for ix in rng.permutation(1200 if not part else n)[:n].reshape(-1,B):
            size=int(rng.choice(C["lengths"])) if part else 256
            start=int(rng.integers(1,min(C["max_start"],416-size)+1)) if part and rng.random()<.6 else 0
            blocks.append((part,ix.tolist(),size,start,rng.integers(2,size=B).tolist(),rng.integers(2,size=B).tolist()))
    rng.shuffle(blocks)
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


def frozen(path,seed):
    ck=torch.load(path,map_location="cpu",weights_only=True)
    assert ck["seed"]==seed
    m=build_m53_model(ck["arch_name"])
    m.load_state_dict(ck["state_dict"],strict=True)
    return m.to(gpu).eval().requires_grad_(False)

def teacher(seed):
    return {k:frozen(path,seed) for k,path in {
        "B":previous/f"M54_QTime_G_{seed}.pt","F90":last/f"M56_F90_{seed}.pt",
        "F52":prior/f"M55_F_{seed}.pt","F75":last/f"M56_F75_{seed}.pt"}.items()}

@torch.no_grad()
def teach(models,x,start):
    pair=("B","F90") if x.shape[2]==256 and start==0 else ("F52","F75")
    a,b=[models[tag](x,t_start_s=start) for tag in pair]
    return tuple((a[k].float()+b[k].float())*.5 for k in ("d_hat","beta_hat","tstar_hat"))

def init(models):
    net=build_m53_model("M57")
    state=net.load_state_dict(models["F75"].state_dict(),strict=False)
    assert state.missing_keys==["grid_affine"] and not state.unexpected_keys
    assert count_parameters(net)==264815
    return net.to(gpu)

def preflight():
    teachers=teacher(61001)
    m=init(teachers)
    for nt,start in [(256,0.),(256,.256),(352,0.)]:
        x=compute_multiband_features_torch(torch.randn(1,nt,128,device=gpu),dt=DT)
        z=m(x,t_start_s=start)
        target=teach(teachers,x,start)
        assert all(not t.requires_grad for t in target)
        with torch.no_grad():
            base=teachers["F75"](x,t_start_s=start)
            torch.testing.assert_close(z["d_hat"],base["d_hat"])
            assert torch.all(z["tstar_hat"].diff(dim=1)>=0)
        m.zero_grad(set_to_none=True)
        loss,_=compute_joint_loss(z,*target,T["loss_weights"])
        loss.backward()
        idx=int(nt!=256 or start!=0)
        g=m.grid_affine.grad
        assert g[idx].abs().sum()>0 and g[1-idx].abs().sum()==0 and torch.isfinite(g).all()
        assert all(p.grad is None for model in teachers.values() for p in model.parameters())
    print("PASS frozen teachers, F75 initialization, standard/shift/long, gradients, parameter count",flush=True)

@torch.no_grad()
def validation(net,val):
    net.eval()
    scores=[]
    for source,n,size,start in [(0,120,256,0),(1,24,160,0),(1,24,352,0),(1,24,256,64)]:
        score=0
        for i in range(0,n,B):
            ix=list(range(i,min(n,i+B)))
            x,d,b,t=batch(val[source],ix,size,start)
            with torch.amp.autocast("cuda",dtype=torch.float16):
                y=net(x,t_start_s=start*DT)
                loss,_=compute_joint_loss(y,d,b,t,T["loss_weights"])
            score+=loss.item()*len(ix)
        scores.append(score/n)
    return scores,float(.5*scores[0]+.5*np.mean(scores[1:]))

def fit(seed,arm,sets,val):
    name=f"M57_{arm}_{seed}"
    cp=root/(name+".pt")
    log=root/(name+".json")
    if log.exists():
        assert file_sha256(cp)==json.loads(log.read_text())["sha"]
        return
    set_global_seed(seed)
    models=teacher(seed)
    net=init(models)
    opt=torch.optim.AdamW(net.parameters(),lr=T["lr"],weight_decay=.0001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T["epochs"],eta_min=1e-5)
    scaler=torch.amp.GradScaler("cuda")
    best=float("inf")
    hist=[]
    for ep in range(1,T["epochs"]+1):
        net.train()
        blocks=schedule(seed,ep)
        losses=[]
        for src,idx,size,s,f,g in blocks:
            x,d,b,t=batch(sets[src],idx,size,s,f,g)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda",dtype=torch.float16):
                if arm=="KD": targets=teach(models,x,s*DT)
                y=net(x,t_start_s=s*DT)
                sup,_=compute_joint_loss(y,d,b,t,T["loss_weights"])
                loss=sup
                if arm=="KD":
                    soft,_=compute_joint_loss(y,*targets,T["loss_weights"])
                    loss=(1-T["kd_weight"])*sup+T["kd_weight"]*soft
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            scaler.step(opt)
            scaler.update()
            losses.append(float(loss.item()))
        sched.step()
        scores,total=validation(net,val)
        assert np.isfinite(total) and np.isfinite(losses).all()
        hist.append(dict(epoch=ep,train=float(np.mean(losses)),val=scores,score=total,hash=hashlib.sha256(json.dumps(blocks).encode()).hexdigest()))
        print(name,ep,round(total,6),np.round(scores,5),flush=True)
        if total<best:
            best,chosen=total,ep
            torch.save(dict(arch_name="M57",seed=seed,epoch=ep,arm=arm,state_dict=net.state_dict()),cp)
    log.write_text(json.dumps(dict(seed=seed,arm=arm,best=chosen,score=best,history=hist,sha=file_sha256(cp)),indent=2))
    print("done",name,chosen,best,flush=True)

if __name__=="__main__":
    assert json.loads((root/"verified.json").read_text())["unique"]==2880
    print(torch.cuda.get_device_name(),flush=True)
    preflight()
    torch.cuda.empty_cache()
    sets=[from_npz("train"),[np.load(prior/f"parent_{k}.npy",mmap_mode="r") for k in keys]]
    val=[from_npz("val"),[np.load(root/f"holdval_{k}.npy",mmap_mode="r") for k in keys]]
    for seed in T["pilot_seeds"]:
        for arm in cfg["models"]["arms"]:
            fit(seed,arm,sets,val)
            torch.cuda.empty_cache()
    print("complete")
