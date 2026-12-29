import numpy as np,csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False})
x=np.load('data.npz')['x']
w=np.hanning(len(x))[:,None]
f=np.fft.rfftfreq(len(x),.001)
def spectrum(z):return np.fft.rfft(z*w,axis=0)
X=spectrum(x)
norm=np.linalg.norm
names=['B4new','B4','X1','X3','ATS']
labels=['改进 B4','原始 B4','X1','X3','ATS']
cols=['#007969','#cb552d','#465b82','#936598','#a67c12']
rows=[]
for ep in [1,10,30,50,100,150,180]:
    if not Path(f'out/X3_{ep}.json').exists():continue
    for name in names:
        pred=np.load(f'out/{name}_{ep}.npy')
        Z=spectrum(pred)
        row=dict(epoch=ep,model=name)
        for lo,hi in [(0,45),(45,65),(65,71),(71,100),(100,501)]:
            sel=(f>=lo)&(f<hi)
            a,b=X[sel],Z[sel]
            key=str(lo)+'_'+str(hi)
            row[key+'_err']=float(norm(b-a)/norm(a))
            row[key+'_level']=float(norm(b)/norm(a))
            row[key+'_misfit']=float((norm(b-a)/norm(X))**2)
        rows.append(row)
with open('bands.csv','w',newline='',encoding='utf-8-sig') as g:
    wr=csv.DictWriter(g,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
ep=rows[-1]['epoch']
fig,axs=plt.subplots(1,2,figsize=(12,4.6))
amp=lambda z:np.sqrt(np.mean(abs(z)**2,axis=1))
ref=amp(X).max()
for ax in axs:
    ax.axvspan(65,71,color='#e5e8ee');ax.set_xlim(0,110);ax.grid(alpha=.16);ax.set_xlabel('频率（Hz）');ax.spines[['top','right']].set_visible(False)
axs[0].plot(f,20*np.log10(amp(X)/ref+1e-12),color='#202020',ls='--',label='未衰减参考')
for name,label,color in zip(names,labels,cols):
    Z=spectrum(np.load(f'out/{name}_{ep}.npy'))
    for ax,a in zip(axs,[Z,Z-X]):ax.plot(f,20*np.log10(amp(a)/ref+1e-12),label=label,color=color,lw=1.45)
axs[0].set_title('预测波形');axs[1].set_title('预测减参考的残差')
for ax in axs:ax.set_ylim(-65,5);ax.set_ylabel('相对参考谱峰值（dB）')
fig.suptitle(f'第 {ep} 轮全剖面均方根谱   /   灰带标记 65–71 Hz 过渡区',fontsize=14)
fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',ncol=6,frameon=False)
fig.tight_layout(rect=(0,.08,1,1));fig.savefig('spectrum.png',dpi=160)
for r in rows[-5:]:print(r['model'],[round(v,5) for k,v in r.items() if k.endswith('misfit')])
