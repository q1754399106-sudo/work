import json,sys,torch
from pathlib import Path
from m53_train import train_m53_single_run,evaluate_checkpoint_on_split
root=Path(sys.argv[1])
cfg=json.loads(Path("config.json").read_text(encoding="utf8"))
cfg["training"]["diagnose_gradients"]=True
assert torch.cuda.is_available()
print(torch.cuda.get_device_name(),flush=True)
for seed in cfg["training"]["pilot_seeds"]:
    for suffix in ["","_StopDecoder"]:
        arch="M53_QOnly_PhysTime_G"+suffix
        name=f"{arch}_{seed}"
        cp=root/(name+".pt")
        train_m53_single_run(name,arch,root/"train.npz",root/"val.npz",cp,root/(name+".json"),cfg,seed,"cuda")
        if "--train-only" in sys.argv: continue
        for file in sorted((root/"data/time_ood_72_absolute_v2").glob("*.npz")):
            dest=root/(name+"_"+file.stem+".json")
            if dest.exists(): continue
            r=evaluate_checkpoint_on_split(cp,file,cfg,device_str="cuda",batch_size=8,compare_aci=True)
            print(name,file.stem,{k:round(v,5) for k,v in r["overall"].items() if k in ["beta_rmse","snr_full","aci_pred_snr_db","aci_oracle_snr_db"]},flush=True)
            dest.write_text(json.dumps(r))
print("complete")
