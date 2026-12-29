from eval57 import *
from m53_train import count_parameters
import statistics
def pick():
    return min(cfg["training"]["pilot_seeds"],key=lambda s:json.loads((root/f"M57_KD_{s}.json").read_text())["score"])
@torch.inference_mode()
def bench():
    seed=pick()
    models=teacher(seed)
    networks=[Reference(models).eval(),frozen(root/f"M57_KD_{seed}.pt",seed)]
    info=dict(seed=seed,device=torch.cuda.get_device_name(),student=count_parameters(networks[1]),
              teacher_params={k:sum(p.numel() for p in m.parameters()) for k,m in models.items()},timings={})
    # count_parameters may ignore non-trainable tensors
    info["student"]=sum(p.numel() for p in networks[1].parameters())
    for nt,start in [(256,0.),(160,0.),(352,0.),(256,.256)]:
        y=torch.randn(1,nt,128,device="cuda")
        samples=[[],[]]
        for i in range(60):
            for j in [i%2,1-i%2]:
                torch.cuda.synchronize()
                before=time.perf_counter()
                x=compute_multiband_features_torch(y,dt=.004)
                with torch.amp.autocast("cuda",dtype=torch.float16):
                    z=networks[j](x,t_start_s=start)
                torch.cuda.synchronize()
                if i>=10:samples[j].append(1000*(time.perf_counter()-before))
        a,b=map(statistics.median,samples)
        info["timings"][f"{nt}_{start}"]=dict(teacher_ms=a,student_ms=b,ratio=a/b,raw=samples)
        print(nt,start,a,b,a/b,flush=True)
    (root/"speed.json").write_text(json.dumps(info,indent=2))
if __name__=="__main__":bench()
