from pathlib import Path
import csv
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#ccd9dd','text.color':'#152f44','xtick.color':'#445769','ytick.color':'#445769','font.size':10})
summary={(r['case'],r['model']):r for r in csv.DictReader(open(root/'summary.csv'))}
paths=list(csv.DictReader(open(root/'paths.csv')))
cases=['control','marmousi'];names=['可控薄层断层剖面','Marmousi2']
fig,axes=plt.subplots(2,5,figsize=(16,7.8),layout='constrained')
for i,c in enumerate(cases):
    d=np.load(root.parent/'Section_v1'/c/'section.npz')
    x=d['reference'];lim=np.percentile(abs(x),99.8)
    for j,(m,label) in enumerate(zip(['reference','observed','A6.1','CG_fixed','A7'],['未衰减参考','观测','A6.1','新求解器 · 冻结初始 Q','A7'])):
        a=axes[i,j]
        z=d[m] if j<2 else np.load(root/f'{c}_{m}.npy')
        a.imshow(z,cmap='seismic',vmin=-lim,vmax=lim,extent=(0,6,1,0),aspect='auto',interpolation='nearest')
        a.set_title(label if j==0 else label+'   '+format(float(summary[c,m]['SNR']),'.2f')+' dB',fontsize=11)
        if j==0:a.set_ylabel(names[i]+'   /   时间 (s)')
        if i==1:a.set_xlabel('距离 (km)')
fig.suptitle('标准剖面 v1    /    每行共用参考波形的振幅色限',fontsize=16)
fig.savefig(root/'sections.png',dpi=175)
fig.savefig(root/'sections_small.png',dpi=64)
fig,axes=plt.subplots(1,2,figsize=(11,4.8))
fig.subplots_adjust(left=.07,right=.97,top=.8,bottom=.27,wspace=.19)
fig.text(.035,.905,'相同初始 Q 下的五次更新',fontsize=16,weight='bold')
for i,c in enumerate(cases):
    a=axes[i]
    for m,color,style,name in zip(['no_stat_Q','no_phase','no_amp','A7'],['#966bb0','#c45634','#138570','#1656a3'],['--',':','-.','-'],['去统计惩罚','去相位项','去振幅项','A7 完整']):
        z=[r for r in paths if r['case']==c and r['model']==m]
        a.plot(range(6),[float(z[0]['Q_before'])]+[float(r['Q_after']) for r in z[:5]],color=color,ls=style,lw=2,marker='o',ms=4,label=name)
    a.axhline(50,ls='--',color='#495366',lw=1,label='真实 Q')
    a.set(xlabel='Q 更新次数',ylabel='Q',xticks=range(6))
    a.set_title(names[i],loc='left',fontsize=12)
    a.grid(axis='y',alpha=.2)
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=5,frameon=False)
fig.savefig(root/'trajectories.png',dpi=175)
fig.savefig(root/'small.png',dpi=75)
