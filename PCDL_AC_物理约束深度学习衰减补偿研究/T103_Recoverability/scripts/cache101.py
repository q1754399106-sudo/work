from data103 import *
from engine import DEV,op as gpu_op
import net101,joint
@torch.inference_mode()
def run(synthetic=False):
    torch.backends.cudnn.allow_tf32=False
    models={s:restore101(s).to(DEV) for s in SEEDS}
    for m in [net101,joint]:m.inverse=gpu_op
    rows=[]
    def calculate(name,i,y,q):
        h=input_hash(y)
        with torch.device(DEV):
            obs=torch.as_tensor(np.ascontiguousarray(y),device=DEV,dtype=torch.float32)
            sc=obs.std()
            for s,net in models.items():
                p=cache_path(name,i,s)
                x,a=net(obs/sc,q)
                r,_=net(-obs.flip(1)/sc,q)
                z=((x-r.flip(1))*.5*sc).cpu().numpy()
                assert np.isfinite(z).all()
                np.save(p,z)
                rows.append(dict(section=name,case=i,seed=s,obs_hash=h,pred_hash=input_hash(z),support=float(a[2])))
        print(name,i,flush=True)
    for tag,i,y,_,__,q in cases():calculate(tag,i,y,q)
    if not synthetic:
        for tag,i,y,_,__,q in volve():calculate(tag,i,y,q)
    save(CACHE/'index.csv',rows)
if __name__=='__main__':run('--synthetic' in sys.argv)

