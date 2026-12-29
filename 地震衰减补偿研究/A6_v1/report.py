from common import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager, FontProperties
font='C:/Windows/Fonts/msyh.ttc'
fontManager.addfont(font)
plt.rcParams.update({'font.family':FontProperties(fname=font).get_name(),'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#ccd9dd','text.color':'#152f44','xtick.color':'#445769','ytick.color':'#445769','font.size':10})
rows=list(csv.DictReader(open(root/'paths.csv')))
reg=list(csv.DictReader(open(root/'regions.csv')))
cases=['control','marmousi'];models=['fixed55','known50','raw','A6.1','A6.2','A6.3']
labels=['固定 55','已知 50','直接更新','A6.1','A6.2','A6.3']
colors=['#798691','#242e3f','#cb5941','#146ab1','#cc8315','#098479']
def series(c,m,key):
    v=np.array([float(r[key]) for r in rows if r['case']==c and r['model']==m]).reshape(-1,7)
    assert len(v)==(3 if m=='A6.3' else 1) and np.isfinite(v).all()
    return v
summary=[]
for c in cases:
    for m in models:
        q,e,s=[series(c,m,key)[:,-1] for key in ['Q','Q_abs_error','snr']]
        sd=lambda a:a.std(ddof=1) if len(a)>1 else ''
        r=dict(case=c,model=m,Q=q.mean(),Q_sd=sd(q),Q_MAE=e.mean(),SNR=s.mean(),SNR_sd=sd(s))
        for region in ('shallow','middle','deep','wedge','fault'):
            v=[float(a['SNR']) for a in reg if a['case']==c and a['model']==m and a['region']==region]
            r[region]=np.mean(v) if v else ''
        summary.append(r)
    base=np.load(root.parent/'Q_diagnosis_v1'/f'{c}_covariance.npy')
    print(c,'init replay max abs difference',np.max(abs(base-np.load(root/f'{c}_A6.1_0.npy'))))
    np.testing.assert_allclose(base,np.load(root/f'{c}_A6.1_0.npy'),atol=1e-9)
    for m in ['fixed55','known50']:
        q=55 if m=='fixed55' else 50
        np.testing.assert_allclose(np.load(root.parent/'Q_diagnosis_v1'/f'{c}_fixed_{q}.npy'),np.load(root/f'{c}_{m}_0.npy'),atol=1e-9)
write('summary.csv',summary)
fig,ax=plt.subplots(2,2,figsize=(12,7.7))
fig.subplots_adjust(left=.075,right=.985,top=.815,bottom=.14,hspace=.50,wspace=.16)
fig.text(.032,.937,'A6 对照实验   /   后续更新能否改善初始 Q？',fontsize=18,weight='bold')
fig.text(.032,.877,'Section v1   ·   30 步波形补偿   ·   每隔 5 步允许更新一次 Q，共 5 次   ·   A6.3 为 3 个训练种子的均值',fontsize=11)
for i,c in enumerate(cases):
    left,right=ax[i]
    name=['可控薄层断层剖面','Marmousi2'][i]
    left.set_title(name+'   /   全局 Q',loc='left')
    right.set_title('最终补偿 SNR  (dB)',loc='left')
    left.axhline(50,ls='--',color='#242e3f',lw=1)
    for j in [4,5,3]:
        v=series(c,models[j],'Q')
        line=left.plot(range(0,31,5),v.mean(0),label=labels[j],lw=2,color=colors[j],marker=['o','s','x'][j-3],ms=5,ls='--' if j==3 else '-')
        if j==5:left.fill_between(range(0,31,5),v.min(0),v.max(0),color=colors[j],alpha=.12)
    left.set(xlabel='波形迭代步数',ylim=[(49,58.6),(48,52.6)][i],xticks=range(0,31,5))
    for j,m in enumerate(models):
        v=series(c,m,'snr')[:,-1]
        right.bar(j,v.mean(),color=colors[j],width=.67)
        right.text(j,v.mean()+.17,f'{v.mean():.3f}',ha='center')
    right.set(ylim=(0,11),xticks=range(6),xticklabels=labels)
    for a in [left,right]:
        a.set_axisbelow(True);a.grid(axis='y',alpha=.24);a.tick_params(length=0)
fig.text(.05,.04,'蓝色虚线为 A6.1，橙色为 A6.2，绿色为 A6.3，灰黑虚线为真实 Q。Marmousi2 上 A6.1 与 A6.3 重合。',fontsize=10)
fig.savefig(root/'compare.png',dpi=165)
fig.savefig(root/'preview.png',dpi=75)
fig,axs=plt.subplots(2,5,figsize=(17,8),layout='constrained')
for i,c in enumerate(cases):
    d=np.load(root.parent/'Section_v1'/c/'section.npz')
    x=d['reference'];lim=np.percentile(abs(x),99.8)
    plots=[x,d['observed']]+[np.load(root/f'{c}_{m}_{s}.npy') for m,s in [('A6.1',0),('A6.2',0),('A6.3',73)]]
    for j,(a,z) in enumerate(zip(axs[i],plots)):
        a.imshow(z,cmap='seismic',vmin=-lim,vmax=lim,extent=(0,6,1,0),aspect='auto',interpolation='nearest')
        title=['未衰减参考','观测','A6.1','A6.2','A6.3'][j]
        if j:title+=f'    {20*np.log10(np.linalg.norm(x)/np.linalg.norm(x-z)):.3f} dB'
        a.set_title(title,fontsize=12)
        if not j:a.set_ylabel(['可控剖面','Marmousi2'][i]+'   /   时间 (s)')
        if i:a.set_xlabel('距离 (km)')
fig.suptitle('固定剖面 v1    /    同一行共用振幅色限    /    A6.3 展示种子 73',fontsize=16)
fig.savefig(root/'sections.png',dpi=180)
