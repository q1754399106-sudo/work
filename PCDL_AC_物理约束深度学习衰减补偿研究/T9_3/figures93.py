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
    pred=np.load(folder/'T93_91.npy')
    limit=np.percentile(np.abs(ref),99.8)
    fig,axes=plt.subplots(2,2,figsize=(13.6,9.25))
    fig.subplots_adjust(left=.069,right=.982,bottom=.135,top=.867,hspace=.42,wspace=.16)
    fig.text(.069,.954,title,fontsize=17,weight='bold')
    fig.text(.069,.913,'481 道   /   道距 12.5 m   /   采样 2 ms   /   30 Hz Ricker 子波   /   Q = 50   /   加噪信噪比 15 dB',fontsize=10,color='#455e74')
    for ax,v,t in zip(axes.flat,[ref,d['observed'],pred,pred-ref],
                       ['(a)  未衰减参考','(b)  衰减含噪输入','(c)  T9.3 补偿结果（种子 91）','(d)  补偿误差  (c) − (a)']):
        im=view(ax,v,limit)
        ax.set_title(t,loc='left',fontsize=11,pad=7)
    c=fig.colorbar(im,cax=fig.add_axes([.32,.044,.40,.014]),orientation='horizontal',extend='both')
    c.set_ticks(np.linspace(-limit,limit,5),labels=[f'{x:.2f}' for x in np.linspace(-limit,limit,5)])
    fig.text(.075,.042,'振幅（相对单位）',fontsize=10)
    fig.text(.979,.042,'共用色标，未使用自动增益',ha='right',fontsize=10)
    save(fig,folder/'comparison.png')





def high(x):
    padded=np.pad(x,((48,48),(0,0)),mode='reflect')
    f=np.fft.rfftfreq(len(padded),.002)
    step=np.clip(np.minimum((f-32)/8,(80-f)/10),0,1)
    w=.5-.5*np.cos(np.pi*step)
    return np.fft.irfft(np.fft.rfft(padded,axis=0)*w[:,None],n=len(padded),axis=0)[398:-48]


def detail():
    fig,axes=plt.subplots(5,2,figsize=(14,11),sharex=True,sharey=True)
    fig.subplots_adjust(left=.093,right=.94,top=.878,bottom=.074,hspace=.16,wspace=.06)
    fig.text(.06,.95,'深部高频恢复与局部补偿调节',fontsize=18,weight='bold')
    fig.text(.06,.914,'0.70–1.00 s   /   种子 91   /   前三行显示 40–70 Hz 带限波形，每列共用振幅色限   /   最后两行是模型内部参数',fontsize=10)
    for j,name in enumerate(['control','marmousi']):
        folder=ROOT/name
        ref=high(np.load(ROOT.parent/'Section_v1'/name/'section.npz')['reference'])
        old=high(np.load(ROOT.parent/'T9_2'/name/'adaptive_91.npy'))
        new=high(np.load(folder/'T93_91.npy'))
        maps=np.load(folder/'maps.npz')
        lim=np.percentile(np.abs(ref),99.8)
        axes[0,j].set_title(['可控合成剖面','Marmousi2 合成剖面'][j]+f'    /    振幅色限 ±{lim:.2f}',loc='left',fontsize=11)
        for i,(v,label) in enumerate(zip([ref,old,new,maps['reliability'][350:],maps['trust'][350:]],
                                     ['参考','T9.2','T9.3','可靠性评分','校正权重'])):
            ax=axes[i,j]
            cmap,lo,hi=(CM,-lim,lim) if i<3 else (('viridis',0,1) if i==3 else ('cividis',0,.65))
            im=ax.imshow(v,aspect='auto',extent=(-.00625,6.00625,1.001,.699),vmin=lo,vmax=hi,cmap=cmap,interpolation='bilinear')
            ax.set_yticks([.7,.8,.9,1])
            ax.tick_params(labelsize=8,length=2)
            if j==0:
                ax.set_ylabel(label+'\n时间 (s)',fontsize=10,labelpad=11)
            elif i>=3:
                fig.colorbar(im,cax=ax.inset_axes([1.012,.04,.015,.92]),ticks=[lo,round(hi/2,2),hi]).ax.tick_params(labelsize=8,length=2)
        axes[-1,j].set_xlabel('横向距离 (km)')
    save(fig,ROOT/'detail.png')


if __name__=='__main__':
    compare(ROOT/'control','01   可控合成剖面     |     薄层、背斜与断层')
    compare(ROOT/'marmousi','02   Marmousi2 合成剖面     |     连续 6 km 构造段')
    detail()

def error_plot():
    fig,axes=plt.subplots(2,2,figsize=(13.5,6.1),sharex=True,sharey=True)
    fig.subplots_adjust(left=.08,right=.97,top=.80,bottom=.122,hspace=.19,wspace=.075)
    fig.text(.054,.93,'深部高频误差    /    补偿结果减去未衰减参考',fontsize=17,weight='bold')
    fig.text(.054,.872,'种子 91  ·  同一列共用误差色限（该列高频参考绝对振幅的 99.8 分位数乘 0.4）',fontsize=10)
    for j,name in enumerate(['control','marmousi']):
        ref=high(np.load(ROOT.parent/'Section_v1'/name/'section.npz')['reference'])
        limit=.4*np.percentile(abs(ref),99.8)
        axes[0,j].set_title(['可控合成剖面','Marmousi2 合成剖面'][j]+f'    /    色限 ±{limit:.3f}',loc='left',fontsize=10)
        for i,path in enumerate([ROOT.parent/'T9_2'/name/'adaptive_91.npy',ROOT/name/'T93_91.npy']):
            e=high(np.load(path))-ref
            ax=axes[i,j]
            ax.imshow(e,aspect='auto',extent=(-.00625,6.00625,1.001,.699),cmap=CM,vmin=-limit,vmax=limit,interpolation='bilinear')
            if j==0:
                ax.set_ylabel(['T9.2','T9.3'][i]+'\n时间 (s)')
            if i==1:
                ax.set_xlabel('横向距离 (km)')
    save(fig,ROOT/'error.png')


if __name__=='__main__':
    error_plot()
