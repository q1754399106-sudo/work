"""Scientific plots of the fixed outputs, seed 91, time by trace."""
from pathlib import Path
import csv,sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
R=Path(__file__).resolve().parent
V=R.parent/'T10_validation'
ink='#152d46'
teal='#00796b'
gray='#637887'
red='#b9492d'
cm=LinearSegmentedColormap.from_list('signed',['#102e58','#347ab1','#d2e7f3','#fff','#fbe3da','#ce5241','#781327'],513)
plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':11,'text.color':ink,
 'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'axes.unicode_minus':False,'axes.edgecolor':'#bccad2',
 'axes.spines.right':False,'axes.spines.top':False})
def table(name):
    with (R/(name+'.csv')).open() as f:return list(csv.DictReader(f))
def title(fig,a,b):
    fig.text(.05,.962,a,fontsize=19,va='top',weight='bold')
    fig.text(.05,.902,b,fontsize=11,color=gray,va='top')
def save(fig,tag,foot):
    fig.text(.05,.03,foot,fontsize=10,color=gray)
    fig.savefig(R/(tag+'.png'),dpi=160,bbox_inches=None)
    plt.close(fig)
def panel(ax,v,lim,extent,label):
    ax.imshow(v,cmap=cm,vmin=-lim,vmax=lim,aspect='auto',extent=extent,interpolation='bilinear')
    ax.set_title(label,weight='bold',pad=8,color=teal if '10.1' in label else ink,fontsize=12)
    for s in ax.spines.values():s.set_visible(False)
def standard():
    fig,axes=plt.subplots(2,4,figsize=(16,9))
    title(fig,'两幅标准剖面   /   深部反射对比','固定输入与参考  ·  0.70–1.00 s  ·  481 道  ·  图像为种子 91，标题数字为三种子平均高频信噪比')
    fig.subplots_adjust(left=.074,right=.977,top=.803,bottom=.13,hspace=.35,wspace=.11)
    scores=table('scores_summary')
    for j,k in enumerate(['control','marmousi']):
        d=np.load(R.parent/'Section_v1'/k/'section.npz')
        early=np.load(R.parent/'T10'/k/'T10_91.npy')
        cur=np.load(R/f'{k}_91.npy')
        val=[float(next(r['hf_db'] for r in scores if r['model']==m and r['section']==k)) for m in ['T10','T101']]
        lim=np.percentile(np.abs(d['reference'][350:]),99.7)
        for i,(name,v) in enumerate(zip(['无衰减参考','衰减加噪',f'T10   ·   {val[0]:.2f} dB',f'T10.1   ·   {val[1]:.2f} dB'],[d['reference'],d['observed'],early,cur])):
            ax=axes[j,i]
            panel(ax,v[350:],lim,(-.00625,6.00625,1.001,.699),name)
            if i:ax.tick_params(labelleft=False)
            else:ax.set_ylabel(['标准控制剖面','Marmousi-II'][j]+'\n双程时间（s）')
            if j:ax.set_xlabel('距离（km）')
    save(fig,'standard','同排使用相同振幅范围，红正蓝负。高频信噪比按 40–70 Hz 复谱计算，图中显示全带波形。')
def field():
    fig,axes=plt.subplots(1,4,figsize=(16,7.4))
    title(fig,'Volve 实测检验   /   Q = 50 下的补偿差异','主测线 10177  ·  交叉测线 1932–2536  ·  原采样 4 ms，重采样至 2 ms  ·  截取 1.50–2.50 s')
    fig.subplots_adjust(left=.064,right=.977,top=.774,bottom=.167,wspace=.105)
    if (V/'field_local.npz').exists():
        d=np.load(V/'field_local.npz')
        y=d['observed']
    else:
        from net101 import load10,torch
        from joint import invert
        y=np.load(R/'local_input.npy')
        d={'Q50':invert(load10(91,'mixed'),torch.Tensor(y),(50.,50.))[0].numpy()}
    z=np.load(R/'local_Q50.npy')
    lim=np.percentile(abs(y),99.8)*1.65
    for j,(v,k) in enumerate(zip([y,d['Q50'],z,d['Q50']-z],['实测输入','T10','T10.1','差值   /   T10 − T10.1'])):
        ax=axes[j]
        panel(ax,v,lim,(1931,2537,2.501,1.499),k)
        if j:ax.tick_params(labelleft=False)
        else:ax.set_ylabel('双程时间（s）')
        ax.set_xticks([2000,2200,2400])
        ax.set_xlabel('交叉测线号')
    save(fig,'field','种子 91，四图共用同一振幅范围。差值包含真实信号和噪声，无法据此确定真实地层振幅。此图仅供本地分析。')
def viking():
    fig,ax=plt.subplots(2,3,figsize=(15,9))
    title(fig,'Viking 合成负对照   /   深部高频被大幅抑制','初始速度模型合成  ·  15 dB 相关噪声  ·  Q = 50  ·  上排为全带波形，下排显示 0.70–1.00 s 的 40–70 Hz 分量')
    fig.subplots_adjust(left=.072,right=.975,top=.8,bottom=.125,hspace=.31,wspace=.095)
    d=np.load(V/'viking_ar.npz')
    vals=[d['reference'],d['T10'],np.load(R/'viking_ar_91.npy')]
    def hf(v):
        a=np.fft.rfft(v[350:]*np.hanning(151)[:,None],axis=0)
        f=np.fft.rfftfreq(151,.002)
        a[(f<40)|(f>70)]=0
        return np.fft.irfft(a,151,axis=0)
    limits=[np.percentile(abs(vals[0]),99.3),np.percentile(abs(hf(vals[1])),99.7)]
    for i,(v,name) in enumerate(zip(vals,['参考','T10','T10.1'])):
        ratio=np.linalg.norm(hf(v))/np.linalg.norm(hf(vals[0]))
        panel(ax[0,i],v,limits[0],(-.5,240.5,1.001,-.001),name)
        panel(ax[1,i],hf(v),limits[1],(-.5,240.5,1.001,.699),f'{name}   ·   ×{ratio:.3f}')
        ax[1,i].set_xlabel('道号')
        for j in range(2):
            if i:ax[j,i].tick_params(labelleft=False)
            else:ax[j,i].set_ylabel('窗内时间（s）')
    save(fig,'viking','固定种子 91，同排同色标。高频范数倍数以参考为 1，下排色标按 T10 设定。接近零表示该频带几乎被关闭，不能解读为精确重建。')
if __name__=='__main__':
    for name in sys.argv[1:] or ['standard','viking','field']:globals()[name]()
