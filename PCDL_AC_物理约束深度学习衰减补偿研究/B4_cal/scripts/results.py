from diagnose import *
from physics_ops import add_gaussian_noise_snr
d=np.load('data.npz')
x=d['x']
norm=np.linalg.norm
def snr(a,b):return -20*np.log10(rel(b,a))
def band(z):
    f=np.fft.rfftfreq(N,dt)
    return np.fft.rfft(z,axis=0)[(f>=45)&(f<=65)]
out=Path('out')
rows=[];states={};arrays={}
for path in sorted(out.glob('*_30.json')):
    tag=path.stem[:-3]
    cfg=json.loads((out/(tag+'_input.json')).read_text())
    g,k,w,s=tag.split('_')
    arm='Matched' if g==k else ('Aligned' if k.startswith('A') else ('Main' if w=='4' else 'Amp'))
    key=k.removeprefix('A')
    z=np.load(path.with_suffix('.npy')).astype(float)
    a=json.loads(path.read_text())
    for m,sel in [('snr',np.s_[:]),('deep',np.s_[600:]),('complex',np.s_[:,d['complex']]),('gentle',np.s_[:,d['gentle']])]:
        assert abs(snr(x[sel],z[sel])-a[m])<1e-5
    # test stability across adjacent, nonoverlapping 100-trace blocks
    blocks=[snr(x[:,j:j+100],z[:,j:j+100]) for j in range(0,700,100)]
    curve={f'e{i}':json.loads((out/f'{tag}_{i}.json').read_text())['snr'] for i in [1,10]}
    r=dict(arm=arm,model=key,**a,amp=rel(norm(z,axis=0),norm(x,axis=0)),hf=rel(band(z),band(x)),**curve,**cfg,**{f'block{i}':v for i,v in enumerate(blocks)})
    rows.append(r);states[arm,key]=r;arrays[arm,key]=z
assert len({r['hash'] for r in rows if r['source']=='G'})==1
write('scores',rows)
for arm in ('Main','Matched','Amp','Aligned'):
    print(arm,[(k,round(states[arm,k]['snr'],4)) for k in allk if (arm,k) in states])
if len(rows)<17:quit()
assert len(rows)==17
fig,axes=plt.subplots(2,2,figsize=(12,7),layout='constrained')
for ax,arm,title in zip(axes.flat,['Main','Amp','Matched','Aligned'],['共同 GSLS 观测，带外权重 4','共同 GSLS 观测，带外权重 1','各自匹配，带外权重 4','已知 30 Hz 相位对齐，带外权重 4']):
    labels=[k for k in allk if (arm,k) in states]
    vals=[states[arm,k]['snr'] for k in labels]
    base=min(vals)-.35
    ax.barh(labels,np.array(vals)-base,left=base,color=colors[:len(vals)],height=.54)
    ax.set_xlim(base,max(vals)+max(.17,(max(vals)-base)*.16))
    for i,v in enumerate(vals):ax.annotate(f'{v:.3f}',(v,i),xytext=(5,0),textcoords='offset points',va='center')
    ax.invert_yaxis()
    ax.set_title(title,loc='left')
    ax.grid(axis='x',alpha=.15)
    ax.set_xlabel('输出信噪比（dB）')
fig.suptitle('B4 标准剖面   |   第 30 轮，各面板横轴范围不同',fontsize=15)
fig.savefig('comparison.png',dpi=160)
G=matrix('G')@x
y=add_gaussian_noise_snr(G,5.,np.random.default_rng(62001))
print('noise SNR',snr(G,y),'input vs target',snr(x,y))
fig,axs=plt.subplots(2,3,figsize=(13,8),layout='constrained',sharex=True,sharey=True)
v=np.percentile(abs(x),99.45)
for ax,(k,z) in zip(axs.flat,[('无衰减目标',x),('GSLS 观测',y)]+[(k,arrays['Main',k]) for k in names]):
    ax.imshow(z,aspect='auto',extent=[330,1030,1.85,.65],vmin=-v,vmax=v,cmap='seismic',interpolation='bilinear')
    ax.set_title(k,loc='left')
fig.supxlabel('道号（从 0 计）');fig.supylabel('剖面时间（s）')
fig.suptitle('共同观测下的 B4 输出   |   带外权重 4，统一色标')
fig.savefig('sections.png',dpi=190)
lines=['# B4 算子验证结果','',f'输入相对干净衰减记录的信噪比为 {snr(G,y):.3f} dB，相对无衰减目标为 {snr(x,y):.3f} dB。所有输出均对无衰减目标评分。','']
for arm,title in zip(['Main','Amp','Matched','Aligned'],['共同 GSLS 观测，带外权重 4','共同 GSLS 观测，带外权重 1','各自匹配，带外权重 4','已知相位对齐，带外权重 4']):
    lines+=['## '+title,'','|算子|整体 dB|深部 dB|复杂区 dB|平缓区 dB|逐道振幅误差 %|45–65 Hz 误差 %|正演误差 %|','|---|---:|---:|---:|---:|---:|---:|---:|']
    for k in allk:
        if (arm,k) not in states:continue
        r=states[arm,k]
        lines.append('|'+k+'|'+ '|'.join(f'{r[m]:.3f}' for m in ['snr','deep','complex','gentle'])+'|'+'|'.join(f'{100*r[m]:.2f}' for m in ['amp','hf','misfit'])+'|')
    lines.append('')
Path('TABLES.md').write_text('\n'.join(lines),encoding='utf8')
