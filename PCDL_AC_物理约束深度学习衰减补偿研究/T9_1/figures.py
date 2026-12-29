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
    d=np.load(ROOT.parent/'Section_v1'/folder.name/'section.npz')

    ref=d['reference']
    pred=np.load(folder/'T91_91.npy')
    limit=np.percentile(np.abs(ref),99.8)
    fig,axes=plt.subplots(2,2,figsize=(13.6,9.25))
    fig.subplots_adjust(left=.069,right=.982,bottom=.135,top=.867,hspace=.42,wspace=.16)
    fig.text(.069,.954,title,fontsize=17,weight='bold')
    fig.text(.069,.913,'481 道   /   道距 12.5 m   /   采样 2 ms   /   30 Hz Ricker 子波   /   Q = 50   /   加噪信噪比 15 dB',fontsize=10,color='#455e74')
    for ax,v,t in zip(axes.flat,[ref,d['observed'],pred,pred-ref],
                       ['(a)  未衰减参考','(b)  衰减含噪输入','(c)  T9.1 补偿结果（种子 91）','(d)  补偿误差  (c) − (a)']):
        im=view(ax,v,limit)
        ax.set_title(t,loc='left',fontsize=11,pad=7)
    c=fig.colorbar(im,cax=fig.add_axes([.32,.044,.40,.014]),orientation='horizontal',extend='both')
    c.set_ticks(np.linspace(-limit,limit,5),labels=[f'{x:.2f}' for x in np.linspace(-limit,limit,5)])
    fig.text(.075,.042,'振幅（相对单位）',fontsize=10)
    fig.text(.979,.042,'共用色标，未使用自动增益',ha='right',fontsize=10)
    save(fig,folder/'comparison.png')



def deep_view():
    fig,axes=plt.subplots(5,2,figsize=(14,10.6),sharex=True,sharey=True)
    fig.subplots_adjust(left=.099,right=.976,top=.876,bottom=.082,hspace=.14,wspace=.058)
    fig.text(.06,.953,'深部波形恢复与误差对比',fontsize=18,weight='bold')
    fig.text(.06,.917,'相对双程时间 0.70–1.00 s   /   训练种子 91   /   每列按参考剖面统一色标，未做增益调整   /   误差 = 补偿 − 参考',color='#42586c')
    for j,(case,title) in enumerate([('control','可控合成剖面'),('marmousi','Marmousi2 合成剖面')]):
        folder=ROOT.parent/'Section_v1'/case
        ref=np.load(folder/'section.npz')['reference']
        old=np.load(folder/'results.npz')['physics_91']
        new=np.load(ROOT/case/'T91_91.npy')
        limit=np.percentile(np.abs(ref),99.8)
        axes[0,j].set_title(f'{title}    /    色限 ±{limit:.2f}',loc='left',fontsize=11,pad=7)
        for i,(v,label) in enumerate(zip([ref,old,new,old-ref,new-ref],['参考','T9.0','T9.1','T9.0 误差','T9.1 误差'])):
            ax=axes[i,j]
            ax.imshow(v[350:],aspect='auto',extent=(-.00625,6.00625,1.001,.699),vmin=-limit,vmax=limit,cmap=CM,interpolation='bilinear')
            ax.set_yticks([.7,.8,.9,1.])
            ax.tick_params(labelsize=8,length=2)
            if j==0:
                ax.set_ylabel(label,fontsize=10,labelpad=12)
        axes[-1,j].set_xlabel('横向距离 (km)')
    save(fig,ROOT/'deep.png')


if __name__=='__main__':
    compare(ROOT/'control','01   可控合成剖面     |     薄层、背斜与断层')
    compare(ROOT/'marmousi','02   Marmousi2 合成剖面     |     连续 6 km 构造段')
    deep_view()
