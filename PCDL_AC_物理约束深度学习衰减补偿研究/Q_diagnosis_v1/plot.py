from pathlib import Path
import csv,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager,FontProperties
font='C:/Windows/Fonts/msyh.ttc'
fontManager.addfont(font)
plt.rcParams.update({'font.family':FontProperties(fname=font).get_name(),'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#ccdae0','text.color':'#132f44','xtick.color':'#445769','ytick.color':'#445769','font.size':10})
def read(name):return list(csv.DictReader(open(name+'.csv')))
paths=read('paths')
def get(case,method,q0=55,obs='15dB',phase=None):
    z=[r for r in paths if r['case']==case and r['method']==method and r['q0']==str(q0) and r['obs']==obs and (phase is None or r['phase'] in ('start',phase))]
    return lambda k:np.array([float(r[k]) for r in z])
red='#c94732';blue='#2165a1';green='#138174';gray='#788795'
fig,axs=plt.subplots(2,3,figsize=(13.8,6.8))
fig.subplots_adjust(left=.068,right=.985,top=.81,bottom=.15,wspace=.26,hspace=.48)
fig.text(.032,.938,'真实波形能锁定 Q，交替迭代却让 Q 逐轮升高',fontsize=18,weight='bold')
fig.text(.033,.876,'Section v1    /    真实 Q = 50    /    起始 Q = 55    /    原始 15 dB 含噪观测    /    每 5 步波形更新后调整一次 Q',fontsize=11)
for i,c in enumerate(['control','marmousi']):
    a,b,d=axs[i];name=['可控剖面','Marmousi2'][i]
    a.set_title(name+'   |   Q 估计',loc='left')
    b.set_title('波形恢复 SNR  (dB)',loc='left')
    d.set_title('相对观测残差  (%)',loc='left')
    a.axhline(50,color=gray,ls='--',lw=1)
    for m,l,col in [('joint5','交替反演',red),('trueX','给定真实波形',green)]:
        q=get(c,m,phase='Q')('Q')
        a.plot(range(7),q,'o-',color=col,label=l,lw=2,ms=4)
        a.text(6.12,q[-1],f'{q[-1]:.2f}',color=col,va='center')
    a.set(xlim=(-.1,7.5),ylim=(45,85),xticks=range(7),xlabel='Q 更新次数')
    for m,q,l,col in [('fixed',50,'固定 Q = 50',blue),('joint5',55,'交替反演',red)]:
        z=get(c,m,q)
        for ax,key,mul in [(b,'SNR',1),(d,'relative_residual',100)]:
            val=z(key)*mul
            ax.plot(z('k'),val,color=col,label=l,lw=2)
            ax.text(30.5,val[-1],f'{val[-1]:.2f}',color=col,va='center')
            ax.set(xlim=(0,37),xlabel='波形更新次数',xticks=range(0,31,5))
    b.set_ylim(0,11)
    d.set_ylim(8,75)
    for ax in [a,b,d]:
        ax.grid(axis='y',alpha=.22);ax.tick_params(length=0)
fig.legend([axs[0,0].lines[2],axs[0,1].lines[0],axs[0,1].lines[1]],['给定真实波形','固定 Q = 50','交替反演'],loc='lower center',frameon=False,ncol=3)
fig.savefig('diagnosis.png',dpi=160)
fig.savefig('preview.png',dpi=70)
