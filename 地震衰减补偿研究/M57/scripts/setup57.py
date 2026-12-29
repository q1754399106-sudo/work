import ctypes,time,sys,json,torch,numpy as np
from pathlib import Path
from m53_datasets import generate_time_ood_probe_72,array_sha256
import datasets_multisurvey as ds
from m53_train import paced
last=Path(sys.argv[5])
prior=Path(sys.argv[4])
root=Path(sys.argv[1])
old=Path(sys.argv[2])
previous=Path(sys.argv[3])
cfg=json.loads(Path("config57.json").read_text(encoding="utf8"))
import os
if os.environ.get("M55_FULL_SPEED")!="1" and sys.platform=="win32" and not ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1),0x4000): raise ctypes.WinError()
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
gpu=torch.device("cuda")
assert torch.cuda.is_available()
if __name__=="__main__":
    print(torch.cuda.get_device_name(),flush=True)
    for part,n,seed in [("holdval",24,2026122774),("history",48,2026122772)]:
        meta=root/(part+"_meta.json")
        if meta.exists(): continue
        rng=np.random.default_rng(seed)
        hashes=[]
        fields=["D_obs","D_sta","beta_true","tstar_true","anom_mask"]
        arrays={k:np.lib.format.open_memmap(root/f"{part}_{k}.npy","w+",dtype="float32",shape=(n,416,128)) for k in fields}
        for i in paced(range(n),gpu):
            fam=ds.SURVEY_FAMILIES[i%6]
            q=str(rng.choice(ds.Q_ARCHETYPES,p=[.22,.28,.18,.17,.15]))
            noise=str(rng.choice(["white","colored_corr","colored_coherent"],p=[.35,.45,.2]))
            snr=float(rng.uniform(2,20))
            refl=ds.generate_geological_reflectivity(fam,nt=416,nx=128,rng=rng)
            s=ds.synthesize_section(fam,q,noise,snr,416,128,.004,125,rng,custom_refl=refl)
            for k in fields: arrays[k][i]=s[k]
            hashes.append(dict(mother_model_id=f"M57_{part}_{i}",refl_sha256=array_sha256(refl.astype(np.float64)),family=fam))
            if i%48==0: print(part,i,flush=True)
        for a in arrays.values(): a.flush()
        meta.write_text(json.dumps(hashes))
    cfg.update(resolved_shared_data_dir=str(old),resolved_cache_dir=str(root),resolved_m52_cache_dir=str(old))
    generate_time_ood_probe_72(cfg)
    from standard56 import generate_structured_independent_split,_pack_split
    _pack_split(generate_structured_independent_split("NEW57",2026122773,30,256,128,.004,125.),root,"standard120")
    files=list(last.glob("*_meta.json"))+list(prior.glob("*_meta.json"))+list(old.glob("*_meta.json"))+list(root.glob("*_meta.json"))
    for d in [old,previous,prior,last,root]: files+=list(d.glob("data/time*/*_meta.json"))
    h=[s["refl_sha256"] for f in files for s in json.loads(f.read_text(encoding="utf8"))]
    print(len(h),len(set(h)),flush=True)
    assert len(set(h))==len(h)==2880
    (root/"verified.json").write_text(json.dumps(dict(unique=len(h))))
