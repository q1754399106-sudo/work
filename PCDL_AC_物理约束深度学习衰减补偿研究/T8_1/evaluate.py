from train import ROOT, init, section, operator, DT
import torch
import numpy as np
import csv


@torch.no_grad()
def evaluate():
    nets = {'T8':init('tuned')}
    for mode in ['full','tuned','no_prior']:
        nets[mode] = init(mode)
        nets[mode].load_state_dict(torch.load(ROOT/(mode+'.pt'),weights_only=True))
    for net in nets.values():
        net.eval()
    rows = []
    for db in [10,20,30]:
        for seed in range(5000,5012):
            y,p,c,target,faults = section(seed,50,db)
            idx = [f+j for f in faults for j in (-2,-1,0,1)]
            for estimate in [40,50,60]:
                A,step = operator(estimate)
                preds = {'obs':y}
                x = y
                for k in range(30):
                    x = x-step*(A.T @ (A @ x-y))
                    if k in (5,29):
                        preds['phys'+str(k+1)] = x
                for name,net in nets.items():
                    checks = []
                    preds[name] = net(y,p,c,A,step,estimate,DT,name,checks)
                    assert len(checks)==3 and all(b<=a+1e-5 for a,b in checks)
                for name,x in preds.items():
                    assert x.shape==y.shape and torch.isfinite(x).all()
                    def snr(i):
                        return float(20*torch.log10(target[:,i].norm()/(x-target)[:,i].norm()))
                    jump = lambda z: torch.diff(z,dim=1)[:,np.array(faults)-1]
                    rows.append([seed,db,estimate,name,snr(slice(None)),snr(idx),
                                 float(jump(x-target).norm()/jump(target).norm())])
    with open(ROOT/'scores.csv','w',newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['seed','noise_snr_db','estimated_q','model','snr_db','fault_db','jump_error'])
        writer.writerows(rows)
    names = list(preds)
    with open(ROOT/'summary.csv','w',newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['noise_snr_db','estimated_q']+names)
        for db in [10,20,30]:
            for q in [40,50,60]:
                writer.writerow([db,q]+[round(np.mean([r[4] for r in rows if r[1:4]==[db,q,n]]),3) for n in names])
    for n in names:
        print(n,np.mean([r[4:] for r in rows if r[3]==n],0).round(4))


if __name__=='__main__':
    torch.set_num_threads(2)
    evaluate()
