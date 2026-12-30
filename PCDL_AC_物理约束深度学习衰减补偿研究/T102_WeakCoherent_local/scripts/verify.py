"""CPU replay, timing and parameter checks independent of the pooled GPU path."""
from model102 import *
import time,json
from assess101 import load_case
from blind_data import injections
from train102 import prep,data,loss
def main():
    y=load_case('control')['observed']
    s=91
    torch.manual_seed(159)
    base=restore101(s)
    slim=init(s,'pruned')
    full=load(s)
    no_asym=load(s,'no_asym')
    sample=torch.randn(501,19)
    with torch.no_grad():
        x=base.core(sample,(50.,50.),'no_hf')[0]
        z=slim.core(sample,(50.,50.),'no_hf')[0]
        err=(x-z).abs().max().item()
        assert err<2e-5,err
    metrics={'prune_maxerr':err}
    for name,model in [('T101',base),('pruned',load(s,'pruned')),('full',full)]:
        metrics[name+'_params']=sum(p.numel() for p in model.parameters())
        infer(model,y[:,:25])
        times=[]
        for _ in range(2):
            start=time.perf_counter()
            out=infer(model,y)
            times.append(time.perf_counter()-start)
        metrics[name+'_seconds']=times
        if name!='pruned':
            other=np.load(R/f'control_{name}.npy')
            metrics[name+'_cpu_gpu_nrmse']=np.linalg.norm(out-other).item()/np.linalg.norm(out).item()
        print(metrics,flush=True)
    for name,m in [('full',full),('no_asym',no_asym)]:
        d=prep(m,data(711,5))
        loss(m,name,*d).backward()
        for sub in ['mask','detector']:
            g=sum(p.grad.norm().item() for p in getattr(m,sub).parameters())
            assert np.isfinite(g) and g>0
            metrics[name+'_'+sub+'_grad']=g
    (R/'checks.json').write_text(json.dumps(metrics,indent=2))
if __name__=='__main__':main()

