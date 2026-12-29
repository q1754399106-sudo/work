"""Select one checkpoint exclusively by validation score and verify CPU inference."""
from pathlib import Path
import torch,sys,shutil,json,hashlib,numpy as np
from predict57 import load_student,predict
base=Path(sys.argv[1])
torch.set_num_threads(2)
scores={seed:json.loads((base/f"M57_KD_{seed}.json").read_text())["score"] for seed in (61001,61002,61003)}
seed=min(scores,key=scores.get)
source=base/f"M57_KD_{seed}.pt"
assert hashlib.sha256(source.read_bytes()).hexdigest()==json.loads(source.with_suffix(".json").read_text())["sha"]
dest=Path("student.pt")
shutil.copyfile(source,dest)
model=load_student(dest)
n=sum(p.numel() for p in model.parameters())
assert n==264815 and not any("teacher" in k for k in model.state_dict())
x=np.load(base/"holdval_D_obs.npy",mmap_mode="r")[0]
for nt,s in [(256,0.),(160,0.),(352,0.),(256,.256)]:
    y=predict(model,x[:nt],s)
    assert all(v.shape==(nt,128) and np.isfinite(v).all() for v in y.values())
    assert np.all(np.diff(y["tstar_s"],axis=0)>=0)
    assert (y["tstar_s"][0]>0).all() if s else np.all(y["tstar_s"][0]==0)
print("export OK",seed,n,dest.stat().st_size)
Path("export.json").write_text(json.dumps(dict(validation=scores,selected=seed,count=n,bytes=dest.stat().st_size,sha256=hashlib.sha256(dest.read_bytes()).hexdigest()),indent=2))
