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
    pred=np.load(folder/'adaptive_91.npy')
    limit=np.percentile(np.abs(ref),99.8)
    fig,axes=plt.subplots(2,2,figsize=(13.6,9.25))
    fig.subplots_adjust(left=.069,right=.982,bottom=.135,top=.867,hspace=.42,wspace=.16)
    fig.text(.069,.954,title,fontsize=17,weight='bold')
    fig.text(.069,.913,'481 道   /   道距 12.5 m   /   采样 2 ms   /   30 Hz Ricker 子波   /   Q = 50   /   加噪信噪比 15 dB',fontsize=10,color='#455e74')
    for ax,v,t in zip(axes.flat,[ref,d['observed'],pred,pred-ref],
                       ['(a)  未衰减参考','(b)  衰减含噪输入','(c)  T9.2 补偿结果（种子 91）','(d)  补偿误差  (c) − (a)']):
        im=view(ax,v,limit)
        ax.set_title(t,loc='left',fontsize=11,pad=7)
    c=fig.colorbar(im,cax=fig.add_axes([.32,.044,.40,.014]),orientation='horizontal',extend='both')
    c.set_ticks(np.linspace(-limit,limit,5),labels=[f'{x:.2f}' for x in np.linspace(-limit,limit,5)])
    fig.text(.075,.042,'振幅（相对单位）',fontsize=10)
    fig.text(.979,.042,'共用色标，未使用自动增益',ha='right',fontsize=10)
    save(fig,folder/'comparison.png')




def panels():
    fig,axes=plt.subplots(4,2,figsize=(13.5,10.3))
    fig.subplots_adjust(left=.091,right=.983,top=.877,bottom=.076,hspace=.185,wspace=.12)
    fig.text(.055,.947,'断层附近的波形与深部高频恢复',fontsize=18,weight='bold')
    fig.text(.055,.913,'种子 91   /   各列共用参考色标   /   左列虚线表示已知断点位置，右列显示 40–70 Hz 带限波形',fontsize=10)
    for col,name in enumerate(['control','marmousi']):
        d=np.load(ROOT.parent/'Section_v1'/name/'section.npz')
        folder=ROOT/name
        ref=d['reference']
        prev=np.load(ROOT.parent/'T9_1'/name/'T91_91.npy')
        full=np.load(folder/'adaptive_91.npy')
        def window(v):
            if col==0:
                return v[155:471,280:361]
            # Full time axis before cropping. Raised cosine transitions 32–40 and 70–80.
            padded=np.pad(v,((48,48),(0,0)),mode='reflect')
            f=np.fft.rfftfreq(len(padded),.002)
            w=(1-np.cos(np.pi*np.clip(np.minimum((f-32)/8,(80-f)/10),0,1)))/2
            return np.fft.irfft(np.fft.rfft(padded,axis=0)*w[:,None],n=len(padded),axis=0)[398:549]
        lim=np.percentile(abs(window(ref)),99.8)
        extent=(3.49375,4.50625,.941,.309) if col==0 else (-.00625,6.00625,1.001,.699)
        for row,(z,label) in enumerate(zip([ref,prev,full,full-ref],['参考','T9.1','T9.2','T9.2 误差'])):
            ax=axes[row,col]
            ax.imshow(window(z),aspect='auto',extent=extent,cmap=CM,vmin=-lim,vmax=lim,interpolation='bilinear')
            if col==0:
                ax.set_ylabel(label+'\n时间 (s)')
                ax.plot(d['fault_x_km'][2:],[(np.interp(x,d['distance_km'],h)) for x,h in zip(d['fault_x_km'][2:],d['horizon_s'][2:])],ls='--',lw=.9,color='#183140')
                ax.set_ylim(.941,.309)
            ax.tick_params(labelsize=8,labelbottom=row==3)
        axes[0,col].set_title(['可控剖面断层区','Marmousi2 深部高频'][col]+f'    /    色限 ±{lim:.2f}',loc='left',fontsize=11)
        axes[-1,col].set_xlabel('横向距离 (km)')
    save(fig,ROOT/'detail.png')


if __name__=='__main__':
    compare(ROOT/'control','01   可控合成剖面     |     薄层、背斜与断层')
    compare(ROOT/'marmousi','02   Marmousi2 合成剖面     |     连续 6 km 构造段')
    panels()

