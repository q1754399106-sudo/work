import sys,time,json
from pathlib import Path
from m53_train import evaluate_checkpoint_on_split
base=Path(sys.argv[1])
cfg=json.loads(Path("config.json").read_text(encoding="utf8"))
for seed in [61001,61002,61003]:
    for tag in ["","_StopDecoder"]:
        name=f"M53_QOnly_PhysTime_G{tag}_{seed}"
        for attempt in range(300):
            if (base/(name+".json")).is_file(): break
            time.sleep(5)
        else: raise TimeoutError(name)
        for file in sorted(base.glob("data/time*/*.npz")):
            dest=base/(name+"_"+file.stem+".json")
            if dest.exists(): continue
            t=time.time()
            r=evaluate_checkpoint_on_split(base/(name+".pt"),file,cfg,device_str="cuda",batch_size=8,compare_aci=True)
            print(dest.name,round(time.time()-t,1),{k:round(v,5) for k,v in r["overall"].items() if k in ["beta_rmse","snr_full","aci_pred_snr_db","aci_oracle_snr_db"]},flush=True)
            dest.write_text(json.dumps(r))
print("complete")
