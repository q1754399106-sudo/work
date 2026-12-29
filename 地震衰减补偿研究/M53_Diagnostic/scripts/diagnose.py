"""Local diagnostic fork. No publication or automatic training."""
import argparse
import json
import math
from pathlib import Path
from m53_train import train_m53_single_run, evaluate_checkpoint_on_split

def clean(value):
    if isinstance(value, dict):
        return {k: clean(v) for k,v in value.items()}
    if isinstance(value, list):
        return [clean(x) for x in value]
    return None if isinstance(value, float) and not math.isfinite(value) else value

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    train = sub.add_parser("train")
    train.add_argument("train_npz",type=Path)
    train.add_argument("val_npz",type=Path)
    train.add_argument("output_dir",type=Path)
    train.add_argument("--seed",type=int,default=61001)
    train.add_argument("--stop-decoder",action="store_true")
    ev = sub.add_parser("eval")
    ev.add_argument("checkpoint",type=Path)
    ev.add_argument("split",type=Path)
    ev.add_argument("output",type=Path)
    ev.add_argument("--aci",action="store_true")
    ev.add_argument("--relative-input",action="store_true")
    ev.add_argument("--m52-root", type=Path)
    for p in [train,ev]:
        p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    a = parser.parse_args()
    cfg = json.loads((Path(__file__).resolve().parents[1]/"config.json").read_text(encoding="utf-8"))
    if a.action == "train":
        cfg["training"]["diagnose_gradients"] = True
        arch = "M53_QOnly_PhysTime_G" + ("_StopDecoder" if a.stop_decoder else "")
        name = f"{arch}_{a.seed}"
        ckpt = a.output_dir / (name+".pt")
        log = a.output_dir / (name+".json")
        if ckpt.exists() or log.exists():
            parser.error("Select a new output directory to avoid mixing runs")
        train_m53_single_run(name,arch,a.train_npz,a.val_npz,ckpt,log,cfg,a.seed,a.device)
        print(log)
    else:
        if a.output.exists():
            parser.error("Output already exists")
        if a.m52_root:
            cfg["resolved_m52_root_dir"] = str(a.m52_root)
        result = evaluate_checkpoint_on_split(a.checkpoint,a.split,cfg,dt=cfg["grid"]["dt"],
            device_str=a.device,compare_aci=a.aci,relative_input=a.relative_input)
        a.output.parent.mkdir(parents=True,exist_ok=True)
        with a.output.open("x",encoding="utf-8") as f:
            json.dump(clean(result),f,ensure_ascii=False,indent=2,allow_nan=False)
        print(a.output)

if __name__ == "__main__":
    main()
