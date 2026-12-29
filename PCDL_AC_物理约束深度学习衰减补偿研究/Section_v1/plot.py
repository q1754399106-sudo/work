from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import csv
from PIL import Image

ROOT=Path(__file__).resolve().parent
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'font.size':10,
                     'text.color':'#172939','axes.labelcolor':'#172939','axes.edgecolor':'#566572',
                     'xtick.color':'#344654','ytick.color':'#344654','axes.linewidth':.7})
CM=LinearSegmentedColormap.from_list('section',['#062453','#2563a3','#87b4d9','#ffffff','#efa085','#bc352e','#650d1b'],N=513)


def view(ax,v,limit,cm=CM):
    im=ax.imshow(v,cmap=cm,aspect='auto',extent=(-.00625,6.00625,1.001,-.001),
                 vmin=-limit,vmax=limit,interpolation='bilinear')
    ax.set_xticks(np.arange(7))
    ax.set_yticks(np.arange(0,1.01,.2))
    ax.set_xlabel('横向距离 (km)',labelpad=5)
    ax.set_ylabel('相对双程时间 (s)')
    ax.tick_params(length=3)
    return im


def save(fig,path):
    fig.savefig(path,dpi=220)
    plt.close(fig)
    with Image.open(path) as im:
        im.thumbnail((1120,840))
        im.save(path.with_name(path.stem+'_preview.png'))


def compare(folder,title):
    d=np.load(folder/'section.npz')
    o=np.load(folder/'results.npz')
    ref=d['reference']
    pred=o['physics_91']
    limit=np.percentile(np.abs(ref),99.8)
    fig,axes=plt.subplots(2,2,figsize=(13.6,9.25))
    fig.subplots_adjust(left=.069,right=.982,bottom=.135,top=.867,hspace=.42,wspace=.16)
    fig.text(.069,.954,title,fontsize=17,weight='bold')
    fig.text(.069,.913,'481 道   /   道距 12.5 m   /   采样 2 ms   /   30 Hz Ricker 子波   /   Q = 50   /   加噪信噪比 15 dB',fontsize=10,color='#455e74')
    for ax,v,t in zip(axes.flat,[ref,d['observed'],pred,pred-ref],
                       ['(a)  未衰减参考','(b)  衰减含噪输入','(c)  T9.0 补偿结果（种子 91）','(d)  补偿误差  (c) − (a)']):
        im=view(ax,v,limit)
        ax.set_title(t,loc='left',fontsize=11,pad=7)
    c=fig.colorbar(im,cax=fig.add_axes([.32,.044,.40,.014]),orientation='horizontal',extend='both')
    c.set_ticks(np.linspace(-limit,limit,5),labels=[f'{x:.2f}' for x in np.linspace(-limit,limit,5)])
    fig.text(.075,.042,'振幅（相对单位）',fontsize=10)
    fig.text(.979,.042,'共用色标，未使用自动增益',ha='right',fontsize=10)
    save(fig,folder/'comparison.png')


def geometry():
    folder=ROOT/'control'
    d=np.load(folder/'section.npz')
    ref=d['reference']
    fig,ax=plt.subplots(figsize=(12.8,6.9))
    fig.subplots_adjust(left=.074,right=.973,top=.838,bottom=.113)
    fig.text(.074,.93,'可控合成剖面   /   标志层与构造位置',fontsize=17,weight='bold')
    fig.text(.074,.888,'参考波形   ·   13 条反射界面   ·   蓝色为负振幅，红色为正振幅   ·   虚线为各层断点连线',fontsize=10)
    view(ax,ref,np.percentile(abs(ref),99.8))
    xx=d['fault_x_km'][2:]
    ts=[np.interp(x,d['distance_km'],h) for x,h in zip(xx,d['horizon_s'][2:])]
    ax.plot(xx,ts,ls='--',lw=1.4,color='#172939')
    for text,x,t,u,v in [('水平标志层',1.3,.075,.75,.036),('倾斜层',4.45,.168,5.1,.126),
                         ('薄层楔体  0–32 ms',.86,.46,.86,.566),('背斜轴部',2.1,.39,2.38,.355),
                         ('断层时差  32 ms',4.01,.49,4.97,.433),('深部反射',2.1,.812,2.54,.921)]:
        ax.annotate(text,(x,t),xytext=(u,v),ha='center',va='center',fontsize=10,
                    arrowprops=dict(arrowstyle='->',color='#1a3548',lw=1.1),
                    bbox=dict(boxstyle='round,pad=.23',fc='white',ec='none',alpha=.94))
    save(fig,folder/'geometry.png')


def summarize():
    with (ROOT/'scores.csv').open() as f:
        rows=list(csv.DictReader(f))
    with (ROOT/'summary.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['section','region','method','mean_snr_db','seed_sd_db','mean_corr','mean_norm_ratio'])
        for section,region in dict.fromkeys((r['section'],r['region']) for r in rows):
            for method in ['observed','phys6','phys30','feature','physics']:
                group=[r for r in rows if r['section']==section and r['region']==region and r['method'].split('_')[0]==method]
                a=np.array([[float(r[k]) for k in ('snr_db','correlation','norm_ratio')] for r in group])
                w.writerow([section,region,method,round(a[:,0].mean(),4),round(a[:,0].std(ddof=1),4) if len(a)>1 else '',*a[:,1:].mean(0).round(5)])


if __name__=='__main__':
    summarize()
    geometry()
    compare(ROOT/'control','01   可控合成剖面     |     薄层、背斜与断层')
    compare(ROOT/'marmousi','02   Marmousi2 合成剖面     |     连续 6 km 构造段')
