import ctypes,json,sys,time,torch
from pathlib import Path
from m53_models import build_2d_attn_mask,build_m53_model,compute_phystime_multiband_features_torch
from m53_train import train_m53_single_run,evaluate_checkpoint_on_split,compute_multiband_features_torch,file_sha256
from m53_datasets import generate_time_ood_probe_72

if sys.platform=="win32":
    k=ctypes.windll.kernel32
    if not k.SetPriorityClass(ctypes.c_void_p(-1),0x4000):
        raise ctypes.WinError()
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
src=Path(sys.argv[1])
dst=Path(sys.argv[2])
dst.mkdir(exist_ok=True,parents=True)
cfg=json.loads(Path("config54.json").read_text(encoding="utf8"))
seeds=cfg["training"]["pilot_seeds"]
base="M53_QOnly_PhysTime_G"
assert torch.cuda.is_available()
print(torch.cuda.get_device_name(),flush=True)
torch.manual_seed(10)
with torch.no_grad():
    x=torch.randn(1,256,128,device="cuda")
    a=compute_multiband_features_torch(x,dt=.004)
    b=compute_phystime_multiband_features_torch(x,dt=.004)
    assert torch.equal(a.half(),b.half())
    time.sleep(.6)
    mask=build_2d_attn_mask(32,16,"local")[0,0]
    assert mask.sum(1).min()==9 and mask.sum(1).max()==25 and not mask[0,15]
    for scope in "GL":
        model=build_m53_model("M54_QTime_"+scope).eval()
        assert sum(p.numel() for p in model.parameters())==263274
        cp=torch.load(src/f"{base}_61001.pt",map_location="cpu",weights_only=True)
        model.load_state_dict(cp["state_dict"],strict=True)
        t=a.cpu()
        y=model(t,t_start_s=0)
        z=model(t,t_start_s=.256)
        assert torch.equal(y["d_hat"],z["d_hat"])
        assert not torch.equal(y["beta_hat"],z["beta_hat"])
        if scope=="G":
            old=build_m53_model(base).eval()
            old.load_state_dict(cp["state_dict"])
            for key in ["d_hat","beta_hat"]:
                assert torch.equal(old(b.half().float().cpu())[key],model(t.half().float())[key])
print("PASS half training equivalence, routing, masks and strict reload",flush=True)
for seed in seeds:
    old=src/f"{base}_{seed}.pt"
    history=json.loads(old.with_suffix(".json").read_text())
    assert file_sha256(old)==history["ckpt_sha256"]
    ck=torch.load(old,map_location="cpu",weights_only=True)
    assert ck["seed"]==seed and ck["arch_name"]==base
    g=f"M54_QTime_G_{seed}"
    ck.update(arch_name="M54_QTime_G",run_id=g,source_sha256=history["ckpt_sha256"])
    if not (dst/(g+".pt")).exists(): torch.save(ck,dst/(g+".pt"))
    l=f"M54_QTime_L_{seed}"
    rec=train_m53_single_run(l,"M54_QTime_L",src/"train.npz",src/"val.npz",dst/(l+".pt"),dst/(l+".json"),cfg,seed,"cuda")
    assert rec["init_state_sha256"]==history["init_state_sha256"]
    print("paired initialization verified",seed,flush=True)

cfg.update(resolved_shared_data_dir=str(src),resolved_m52_cache_dir=str(src),resolved_cache_dir=str(dst))
new=generate_time_ood_probe_72(cfg)
files=list(src.glob("*_meta.json"))+list(src.glob("data/time*/*_meta.json"))+list(dst.glob("data/time*/*_meta.json"))
hashes=[m["refl_sha256"] for f in files for m in json.loads(f.read_text(encoding="utf8"))]
assert len(set(hashes))==len(hashes)==1704
print("1704 unique reflectivities",flush=True)
for seed in seeds:
    for group,cp in [("B",src/f"{base}_{seed}.pt"),("G",dst/f"M54_QTime_G_{seed}.pt"),("L",dst/f"M54_QTime_L_{seed}.pt")]:
        for label,files in [("dev",[src/"dev_240.npz"]),("old",sorted(src.glob("data/time*/*.npz"))),("fresh",sorted(dst.glob("data/time*/*.npz")))]:
            for file in files:
                out=dst/f"{group}_{seed}_{label}_{file.stem}.json"
                if out.exists(): continue
                r=evaluate_checkpoint_on_split(cp,file,cfg,batch_size=8,device_str="cuda")
                print(out.stem,r["overall"]["snr_full"],r["overall"]["beta_rmse"],flush=True)
                out.write_text(json.dumps(r))
print("complete")
