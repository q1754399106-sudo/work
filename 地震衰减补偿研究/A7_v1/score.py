from invert import *
import frozen_score as sc
sc.ROOT=root.parent/'Section_v1'
def eval_tf(y):
    w=t.hann_window(96,device=y.device,dtype=y.dtype)
    z=t.stft(y.T,250,hop_length=24,win_length=96,window=w,center=True,pad_mode='constant',return_complex=True)
    return z[:,4:41,:] # 8-80 Hz at 2 Hz spacing
@t.no_grad()
def report():
    paths=list(csv.DictReader(open(root/'paths.csv')))
    assert len(paths)==len(modes)*12
    summary=[];regions=[];local=[]
    for case in cases:
        d=sc.load_case(case)
        assert np.array_equal(d['observed'],np.load(sc.ROOT/case/'observed.npy'))
        ref=d['reference'];Y=eval_tf(t.tensor(ref,device=dev))
        weight=Y.abs().square();weight/=weight.sum()
        for m in ['observed',*modes]:
            z=d['observed'] if m=='observed' else np.load(root/f'{case}_{m}.npy')
            metrics=list(sc.assess(d,z))
            for g,s,c,n in metrics:regions.append(dict(case=case,model=m,region=g,SNR=s,corr=c,norm=n))
            Z=eval_tf(t.tensor(z,device=dev))
            phase=float((t.angle(Z*Y.conj()).abs()*weight).sum())*180/np.pi
            amp=float((Z.abs()-Y.abs()).norm()/Y.norm())
            q=None if m=='observed' else float(next(r['Q_after'] for r in paths if r['case']==case and r['model']==m and r['k']=='30'))
            summary.append(dict(case=case,model=m,Q=q,Q_error=abs(q-float(d['q'])) if q else '',SNR=metrics[0][1],phase_deg=phase,amplitude_NRMSE=amp,correlation=metrics[0][2],norm=metrics[0][3]))
            print(case,m,*[round(v,4) if v else '-' for v in list(summary[-1].values())[2:7]])
            if case=='control':
                for i in [0,7,12]:
                    j=240;time=d['time_s'];a=d['horizon_s'][i,j]
                    sel=(time>=a-.029)&(time<=a+.035)
                    def spec(u):return np.sum(u[sel,j]*np.exp(-2j*np.pi*30*time[sel]))
                    ratio=spec(z)/spec(ref)
                    local.append(dict(model=m,event=i+1,time_s=a,phase30_deg=np.angle(ratio,deg=True),amp30_ratio=abs(ratio)))
    write('summary.csv',summary);write('regions.csv',regions);write('events.csv',local)
if __name__=='__main__':report()

