import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,csv
from pathlib import Path
def read(k):return list(csv.DictReader(open('results/'+k+'.csv')))
p=read('paired')
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'font.size':11,'pdf.fonttype':42})
fig,axes=plt.subplots(1,2,figsize=(14,4.8))
for ax,metric,title in zip(axes,['snr','noise'],['SNR 变化（dB）  ↑ 越高越好','噪声增益变化（倍）  ↓ 越低越好']):
    ax.axhline(0,c='#63758b',lw=1)
    for j,(arm,label,c) in enumerate([('fixed','固定三步','#c66436'),('adaptive','M6.2','#697995'),('cal','M6.3','#007874')]):
        v=np.array([[float(r[k]) for k in ['mean','lo','hi']] for r in p if r['model']=='E' and r['pair']==arm+'-raw' and r['metric']==metric])
        v=v[[0,1,5,2,3,4]]
        ax.errorbar(np.arange(6)+(j-1)*.2,v[:,0],yerr=np.abs(v[:,1:].T-v[:,0]),fmt='o',color=c,capsize=4,label=label)
    ax.set_xticks(range(6),['0 ms','128 ms','192 ms','256 ms','384 ms','极强噪声'])
    ax.set_title(title,loc='left',pad=12);ax.spines[['top','right','left']].set_visible(False)
    ax.grid(axis='y',alpha=.2);ax.legend(frameon=False,loc='upper left',ncol=3)
    ax.margins(y=.32,x=.09)
fig.subplots_adjust(bottom=.22,top=.78,wspace=.22,left=.07,right=.98)
fig.text(.065,.91,'M6.3   |   相对冻结 M5.6 组合 E 的配对差',fontsize=16,weight='bold')
fig.text(.065,.055,'每窗 48 个独立剖面。极强噪声组取自 256 和 384 ms 两窗，共 24 个剖面。误差线为分层重抽 95% 区间。',color='#435266')
for ext in ['pdf','png']:fig.savefig('figures/effects.'+ext,dpi=180)

