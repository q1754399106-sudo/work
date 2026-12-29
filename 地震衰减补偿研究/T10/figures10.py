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
    pred=np.load(folder/'T10_91.npy')
    limit=np.percentile(np.abs(ref),99.8)
    fig,axes=plt.subplots(2,2,figsize=(13.6,9.25))
    fig.subplots_adjust(left=.069,right=.982,bottom=.135,top=.867,hspace=.42,wspace=.16)
    fig.text(.069,.954,title,fontsize=17,weight='bold')
    fig.text(.069,.913,'481 道   /   道距 12.5 m   /   采样 2 ms   /   30 Hz Ricker 子波   /   Q = 50   /   加噪信噪比 15 dB',fontsize=10,color='#455e74')
    for ax,v,t in zip(axes.flat,[ref,d['observed'],pred,pred-ref],
                       ['(a)  未衰减参考','(b)  衰减含噪输入','(c)  T10 补偿结果（种子 91）','(d)  补偿误差  (c) − (a)']):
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
    fig.subplots_adjust(left=.096,right=.975,top=.878,bottom=.074,hspace=.16,wspace=.055)
    fig.text(.06,.951,'深部高频恢复与波形误差',fontsize=18,weight='bold')
    fig.text(.06,.913,'相对双程时间 0.70–1.00 s    /    40–70 Hz 带限显示    /    同列共用色标    /    误差为补偿结果减参考    /    种子 91',fontsize=10)
    for j,name in enumerate(['control','marmousi']):
        ref=high(np.load(ROOT.parent/'Section_v1'/name/'section.npz')['reference'])
        old=high(np.load(ROOT.parent/'T9_3'/name/'T93_91.npy'))
        new=high(np.load(ROOT/name/'T10_91.npy'))
        lim=np.percentile(abs(ref),99.8)
        axes[0,j].set_title(['可控合成剖面','Marmousi2 合成剖面'][j]+f'    /    振幅色限 ±{lim:.2f}',loc='left',fontsize=11)
        for i,(v,label) in enumerate(zip([ref,old,new,old-ref,new-ref],
                                     ['参考','T9.3','T10','T9.3 误差','T10 误差'])):
            ax=axes[i,j]
            ax.imshow(v,aspect='auto',extent=(-.00625,6.00625,1.001,.699),vmin=-lim,vmax=lim,cmap=CM,interpolation='bilinear')
            ax.set_yticks([.7,.8,.9,1])
            ax.tick_params(labelsize=8,length=2)
            if j==0:
                ax.set_ylabel(label+'\n时间 (s)',fontsize=10,labelpad=11)
        axes[-1,j].set_xlabel('横向距离 (km)')
    save(fig,ROOT/'detail.png')


def spectrum():
    fig,axes=plt.subplots(2,2,figsize=(12,7.6),sharex=True)
    fig.subplots_adjust(left=.08,right=.975,top=.828,bottom=.10,hspace=.25,wspace=.17)
    fig.text(.075,.935,'深部频谱与误差谱',fontsize=18,weight='bold')
    fig.text(.075,.886,'0.70–1.00 s   /   Hann 窗   /   阴影为 40–70 Hz   /   各道和三个种子按功率平均，相对参考谱峰值',fontsize=10)
    for j,name in enumerate(['control','marmousi']):
        ref=np.load(ROOT.parent/'Section_v1'/name/'section.npz')['reference']
        def ft(x):
            return np.fft.rfft(x[350:]*np.hanning(151)[:,None],axis=0)
        f=np.fft.rfftfreq(151,.002)
        target=ft(ref)
        denom=np.mean(abs(target)**2,1).max()
        def db(z):
            return 10*np.log10(np.maximum(z/denom,1.e-12))
        a,b=axes[:,j]
        a.plot(f,db(np.mean(abs(target)**2,1)),color='#142b42',label='参考',lw=2)
        for folder,model,label,col in [('T9_3','T93','T9.3','#ba6124'),('T10','T10','T10','#007970')]:
            vals=np.stack([ft(np.load(ROOT.parent/folder/name/f'{model}_{seed}.npy')) for seed in [91,92,93]])
            a.plot(f,db(np.mean(abs(vals)**2,(0,2))),color=col,label=label,lw=1.8)
            b.plot(f,db(np.mean(abs(vals-target)**2,(0,2))),color=col,label=label,lw=1.8)
        for ax in (a,b):
            ax.axvspan(40,70,color='#288c83',alpha=.08)
            ax.set_xlim(0,100)
            ax.grid(axis='y',alpha=.18)
            ax.legend(loc='lower left',ncol=3,frameon=False)
        a.set_ylim(-56,4)
        b.set_ylim(-56,-5)
        a.set_title(['可控合成剖面','Marmousi2 合成剖面'][j],loc='left')
        b.set_xlabel('频率 (Hz)')
    axes[0,0].set_ylabel('波形谱 (dB)')
    axes[1,0].set_ylabel('误差谱 (dB)')
    save(fig,ROOT/'spectrum.png')


if __name__=='__main__':
    compare(ROOT/'control','01   可控合成剖面     |     薄层、背斜与断层')
    compare(ROOT/'marmousi','02   Marmousi2 合成剖面     |     连续 6 km 构造段')
    detail()
    spectrum()
