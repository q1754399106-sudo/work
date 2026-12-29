from pathlib import Path
import numpy as np,csv,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False})
names=['B4_main','B4_amp']
labels=['B4 主基准（4.0）','B4 保幅对照（1.0）']
colors=['#007969','#cb552d']
eps=[e for e in (1,10,30,50,100,150,180) if all(Path(f'out/{n}_{e}.json').exists() for n in names)]
d=np.load('data.npz')
x,y,cm,gm=[d[k] for k in ('x','y','complex','gentle')]
setup=json.load(open('setup.json'))
seam=np.zeros(700,bool)
for j in range(96,700,96):seam[j-2:j+2]=True
def snr(a,b):return 10*np.log10(np.sum(a*a)/np.sum((a-b)**2))
def norm(z):return np.linalg.norm(z)
def spec(z):
    f=np.fft.rfftfreq(1200,.001)
    return np.fft.rfft(z,axis=0)[(f>=45)&(f<=65)]
def load(n,e):return np.load(f'out/{n}_{e}.npy').astype(float)
rows=[]
for ep in eps:
    for n in names:
        z=load(n,ep);r=json.load(open(f'out/{n}_{ep}.json'))
        assert abs(snr(x,z)-r['snr'])<1e-5
        assert abs(snr(x[600:],z[600:])-r['deep'])<1e-5
        a=np.linalg.norm(x,axis=0);b=np.linalg.norm(z,axis=0)
        rows.append(dict(epoch=ep,model=n,**r,amp=norm(b-a)/norm(a),band=norm(spec(z-x))/norm(spec(x)),seam=snr(x[:,seam],z[:,seam]),interior=snr(x[:,~seam],z[:,~seam])))
with open('scores.csv','w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
ep=eps[-1]
print('input',snr(x,y),'epoch',ep)
for r in rows[-2:]:print(r['model'],*[round(float(r[k]),5) for k in ('snr','deep','complex','gentle','amp','gain','band','oob','corr')])
lines=[f'# m330 标准剖面 · 第 {ep} 轮','',f'输入相对未衰减参考的 SNR 为 {snr(x,y):.3f} dB。','', '|模型|整幅 dB|深部 dB|复杂区 dB|缓层 dB|逐道 RMS 相对误差|整体幅度比|45–65 Hz 误差|带外能量|相关系数|','|---|---:|---:|---:|---:|---:|---:|']
for n,r in zip(labels,rows[-2:]):
    lines.append('|'+n+'|'+'|'.join(f'{r[k]:.5f}' for k in ('snr','deep','complex','gentle','amp','gain','band','oob','corr'))+'|')
lines+=['','## 整幅 SNR 随轮数变化','', '|轮数|'+'|'.join(labels)+'|','|---|---:|---:|']
for e in eps:lines.append('|'+str(e)+'|'+'|'.join(f'{r["snr"]:.4f}' for r in rows if r['epoch']==e)+'|')
lines+=['','![过程](curve.png)','', '![剖面](sections.png)']
Path('TABLES.md').write_text('\n'.join(lines),encoding='utf8')
fig,axs=plt.subplots(1,2,figsize=(12,4.8))
for ax,k,title in zip(axs,['snr','deep'],['全剖面','深部 600 个采样点']):
    for n,label,color in zip(names,labels,colors):
        ax.plot(eps,[r[k] for r in rows if r['model']==n],'-o',ms=4,color=color,label=label,lw=2 if n=='B4new' else 1.4)
    ax.set_title(title);ax.set_xlabel('训练轮数');ax.set_ylabel('SNR（dB）');ax.grid(alpha=.2);ax.spines[['top','right']].set_visible(False)
fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',ncol=5,frameon=False)
fig.suptitle(f'Marmousi-II 标准剖面 m330    /    第 {ep} 轮',fontsize=15)
fig.tight_layout(rect=(0,.07,1,.99));fig.savefig('curve.png',dpi=160);plt.close(fig)
fig,axs=plt.subplots(3,2,figsize=(12,13),sharex=True,sharey=True)
zs=[x,y]+[load(n,ep) for n in names]+[load(n,ep)-x for n in names]
lim=np.percentile(abs(x),99.6)
for ax,z,title in zip(axs.flat,zs,['未衰减参考','含噪衰减观测']+labels+['主基准减参考','保幅对照减参考']):
    ax.imshow(z,aspect='auto',cmap='seismic',extent=(330,1030,1.85,.65),vmin=-lim,vmax=lim,interpolation='antialiased')
    ax.set_title(title,loc='left')
for ax in axs[:,0]:ax.set_ylabel('双程时间（s）')
for ax in axs[-1]:ax.set_xlabel('原模型道号（零基）')
fig.suptitle(f'Marmousi-II    /    第 {ep} 轮    /    统一振幅色标 ±{lim:.3f}',fontsize=16)
fig.tight_layout();fig.savefig('sections.png',dpi=170)
