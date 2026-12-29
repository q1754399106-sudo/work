from run import *
from scipy.io import loadmat
from metrics_jointq import evaluate_volve_well
from physics_jointq import estimate_noise_sigma
import sys
@t.no_grad()
def main(root):
    check()
    a=loadmat(root/'inputs/posthoc_curtain.mat',squeeze_me=True)
    b=loadmat(root/'analysis/posthoc_references.mat',squeeze_me=True)
    tw=a['tw'];assert np.allclose(np.diff(tw),.004) and np.allclose(tw,b['tw'])
    y=t.tensor(a['D'],device='cuda',dtype=t.float32)[None];y=y/rms(y)[:,None,None]
    obs=y[0].cpu().numpy();s=round(tw[0]/.004)
    rows=[];lat=[]
    for seed in [61001,61002,61003]:
        ms=models(seed)
        for name,pack in predict(ms,y,s).items():
            V,G,r,est,_,_=adaptive(pack,y,s)
            for k,v in dict(input=y,**V).items():
                d=v[0].cpu().numpy()
                m=evaluate_volve_well(d,obs,.004,tw,a['idx'].astype(int)-1,b['ref1'],b['w1'].astype(bool))
                rows.append(dict(seed=seed,model=name,arm=k,start_ms=4*s,proxy=r.item(),estimated=est.item(),gate=G[k].item() if k in G else 0,phase=float(phase(v,y)[0]),noise_proxy=estimate_noise_sigma(d)/estimate_noise_sigma(obs),**m))
        x=y[:,:256].repeat(1,1,2)[:,:,:128].contiguous()
        for name in ['E','F52']:
            for i in range(12):
                t.cuda.synchronize();st=time.perf_counter()
                data=ms if name=='E' else dict(ms,F75=ms['F52'])
                if name=='E':d,q,u=predict(data,x,64)['E']
                else:
                    with t.autocast('cuda'):o=ms['F52'](feat(x),t_start_s=.256)
                    d,q,u=o['d_hat'].float(),100/o['beta_hat'].float(),o['tstar_hat'][:,:1].float()
                t.cuda.synchronize();mid=time.perf_counter()
                adaptive((d,q,u),x,64)
                t.cuda.synchronize();en=time.perf_counter()
                if i>=2:lat.append(dict(seed=seed,model=name,raw_ms=(mid-st)*1000,extra_ms=(en-mid)*1000,total_ms=(en-st)*1000))
    for key,L in [('field',rows),('timing',lat)]:
        with open('results/'+key+'.csv','w',newline='') as f:
            wri=csv.DictWriter(f,L[0]);wri.writeheader();wri.writerows(L)
    print('field and timing OK')
if __name__=='__main__':main(Path(sys.argv[1]))

