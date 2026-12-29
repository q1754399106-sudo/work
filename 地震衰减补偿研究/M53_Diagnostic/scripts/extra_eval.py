from pathlib import Path
import json,sys,time
from m53_train import evaluate_checkpoint_on_split
base=Path(sys.argv[1])
cfg=json.loads(Path("config.json").read_text(encoding="utf8"))
for seed in [61001,61002,61003]:
    for tag in ["","_StopDecoder"]:
        name=f"M53_QOnly_PhysTime_G{tag}_{seed}"
        for attempt in range(300):
            if (base/(name+".json")).is_file(): break
            if list(base.glob(name+".failed*.json")): raise RuntimeError(name)
            time.sleep(5)
        else: raise TimeoutError(name)
        files=[base/"dev_240.npz",*sorted(base.glob("data/time*/*.npz"))]
        for f in files:
            rel=f.stem!="dev_240"
            out=base/(name+"_"+f.stem+("_relative" if rel else "")+".json")
            if out.exists(): continue
            r=evaluate_checkpoint_on_split(base/(name+".pt"),f,cfg,device_str="cuda",batch_size=8,relative_input=rel)
            out.write_text(json.dumps(r))
            print(out.name,r["overall"]["snr_full"],flush=True)
