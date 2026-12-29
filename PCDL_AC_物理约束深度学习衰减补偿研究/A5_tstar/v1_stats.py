import numpy as np, csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
font=FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
root=Path(__file__).resolve().parent
out=root/'v1'
cases=['control','marmousi'];models=['A2','A4','A5']
seeds=[73,74,75]
def plot(case):
    d=np.load(root.parent/'Section_v1'/case/'section.npz')
    v=np.percentile(abs(d['reference']),99.8)
    fig,axes=plt.subplots(3,2,figsize=(13,10),layout='constrained')
    items=[('未衰减参考',d['reference']),('含噪观测',d['observed'])]
    for m in models:
        items.append((m+'  ·  迭代 Q',np.load(out/f'{case}_{m}_73_free.npy')))
    items.append(('A5  ·  已知 Q = 50',np.load(out/f'{case}_A5_73_known50.npy')))
    for ax,(label,z) in zip(axes.flat,items):
        ax.imshow(z,cmap='seismic',aspect='auto',extent=[0,6,1,0],vmin=-v,vmax=v,interpolation='nearest')
        if label!='未衰减参考':label+=f"    {20*np.log10(np.linalg.norm(d['reference'])/np.linalg.norm(d['reference']-z)):.2f} dB"
        ax.set_title(label,fontproperties=font,fontsize=13)
        ax.set_ylabel('时间 (s)',fontproperties=font)
        ax.set_xlabel('距离 (km)',fontproperties=font)
    fig.suptitle(('可控薄层与断层' if case=='control' else 'Marmousi2')+'   /   固定剖面 v1   /   种子 73',fontproperties=font,fontsize=17)
    fig.savefig(out/(case+'.png'),dpi=165)
    plt.close(fig)
def summary():
    with open(out/'summary.csv','w',newline='') as f,open(out/'q.csv','w',newline='') as g:
        w=csv.writer(f);q=csv.writer(g)
        w.writerow(['case','model','mode','region','snr','sd','corr','norm'])
        q.writerow(['case','model','stage','Q_avg','Q_RMSE','Q_spatial_std','beta_RMSE'])
        for case in cases:
            rows=list(csv.DictReader(open(out/(case+'.csv'))))
            for m in models:
                maps=np.stack([np.load(out/f'{case}_{m}_{s}_free_Q.npy') for s in seeds]).astype(float)
                assert np.isfinite(maps).all()
                for k in range(3):
                    z=maps[:,k]
                    rms=lambda a:np.sqrt((a*a).mean((1,2))).mean()
                    a=[z.mean(),rms(z-50),z.std((1,2)).mean(),rms(100/z-2)]
                    q.writerow([case,m,k+1,*a])
                    print(case,m,k+1,np.round(a,3))
            for key in dict.fromkeys((r['kind'],r['mode'],r['region']) for r in rows):
                a=np.array([[float(r[k]) for k in ['SNR','corr','norm']] for r in rows if (r['kind'],r['mode'],r['region'])==key])
                assert len(a)==(1 if key[0]=='input' else 3)
                w.writerow([case,*key,a[:,0].mean(),a[:,0].std(ddof=1) if len(a)>1 else '',*a.mean(0)[1:]])
                if key[-1]=='all':print(case,*key,a[:,0].mean().round(3))
            plot(case)
if __name__=='__main__':summary()
