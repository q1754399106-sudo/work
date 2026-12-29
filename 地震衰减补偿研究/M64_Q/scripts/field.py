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
        for name,pack in {'E':predict(ms,y,s)['E']}.items():
            V,_=evaluate(pack,y,s,0)
            for k,v in dict(input=y,**V).items():
                d=v[0].cpu().numpy()
                m=evaluate_volve_well(d,obs,.004,tw,a['idx'].astype(int)-1,b['ref1'],b['w1'].astype(bool))
                rows.append(dict(seed=seed,model=name,arm=k,start_ms=4*s,phase=float(phase(v,y)[0]),noise_proxy=estimate_noise_sigma(d)/estimate_noise_sigma(obs),**m))
    with open('results/field.csv','w',newline='') as f:
        wr=csv.DictWriter(f,rows[0]);wr.writeheader();wr.writerows(rows)
    print('field OK',len(rows))
if __name__=='__main__':main(Path(sys.argv[1]))
