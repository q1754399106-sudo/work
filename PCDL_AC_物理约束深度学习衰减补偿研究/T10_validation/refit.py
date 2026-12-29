from pathlib import Path
import sys
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/'T10'))
from mixed10 import *
FLAGS={'no_phys':'','no_hf':'no_hf','white':'white'}

def objective(net,sample,variant,validate=False):
    y,t,q,rho,sigma=sample
    pred,(s,r,rel,prior,high)=net(y,q,FLAGS[variant])
    err=pred-t
    a=inverse(len(y),*q)[0]
    # An amplitude-sensitive weak-event prior plus the wavelet-domain physical error.
    energy=power(t).add(.001).sqrt()
    weak=(.35+energy).reciprocal().clamp(.25,2.5)
    depth=.6+ramp(len(y))
    wt=depth*weak
    reference=band(t)
    hferr=band(err)
    if variant=='plain' and not validate:
        return err.square().mean()+.1*torch.diff(err,dim=1).square().mean()
    wave_loss=(wt*err.square()).mean()
    band_loss=(wt*hferr.square()).mean()
    slope_loss=(depth*torch.diff(err,dim=1).square()).mean()
    # In training only: enforce the noise-free observed response of weak reflectors.
    physical=whiten(a@pred-a@t,rho)
    phys_loss=(wt*(physical.square()+.15*wavelet(physical).square())).mean()
    main=wave_loss+1.15*band_loss+.15*slope_loss+(.45 if validate or variant!="no_phys" else 0)*phys_loss
    if validate:
        return main
    # Calibrate noise parameters against known draws; no target enters inference.
    lab=power(reference)/(power(reference)+power(band(prior.detach())-reference)+.003)
    nloss=(s.log()-sigma.log()).square()+((rho-r).square() if variant!="white" else 0.)
    return main+.08*nloss+.065*(depth*(rel-lab).square()).mean()



def train_more(seed,variant):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    net=load10(seed).train()
    opt=torch.optim.AdamW([
        dict(params=net.encoder.parameters(),lr=.000025),
        dict(params=net.dual.parameters(),lr=.00007),
        dict(params=list(net.edge.parameters())+list(net.dip.parameters()),lr=.00015),
        dict(params=list(net.noise.parameters())+list(net.gates.parameters())+[net.steps],lr=.0008)],
        weight_decay=.0003,foreach=True)
    steps=750
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=4e-6)
    val=[mix(54000000+i) for i in range(18)]
    best=np.inf
    start=time.monotonic()
    with (OUT/f'{variant}_{seed}.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['step','seconds','train','validation'])
        for i in range(1,steps+1):
            opt.zero_grad(set_to_none=True)
            sample=mix(56000000+seed*10000+i)
            loss=objective(net,sample,variant)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            schedule.step()
            if i in (1,20) or i%150==0:
                with torch.no_grad():
                    v=np.mean([float(objective(net,item,variant,validate=True)) for item in val])
                    if v<best:
                        best=v
                        torch.save(dict(weights=net.state_dict(),seed=seed,variant=variant,step=i),OUT/f'{variant}_{seed}.pt')
                row=[i,round(time.monotonic()-start,1),loss.item(),float(v)]
                print(row,flush=True)
                writer.writerow(row)
                f.flush()



if __name__=='__main__':
    for variant in sys.argv[2:] or FLAGS:
        train_more(int(sys.argv[1]),variant)
