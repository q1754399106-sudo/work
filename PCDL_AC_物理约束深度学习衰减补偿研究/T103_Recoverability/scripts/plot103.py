from report103 import *
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
from PIL import Image
plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'axes.unicode_minus':False,
    'font.size':11,'axes.spines.right':False,'axes.spines.top':False,'axes.titleweight':'bold',
    'axes.labelcolor':'#193552','axes.titlepad':13,'axes.edgecolor':'#8ba3af','text.color':'#142e49'})
blue='#215689'
red='#b24416'
def plot(d):
    fig,ax=plt.subplots(1,2,figsize=(12,4.35),layout='constrained')
    a,b=ax
    x=np.arange(1,13)
    prev=d['new_ar_0.5','T101','response']
    full=d['new_ar_0.5','full','response']
    a.vlines(x,prev,full,color='#98aabc',lw=2)
    for z,lab,c,mark in [(prev,'T10.1',blue,'o'),(full,'T10.3',red,'D')]:
        a.scatter(x,z,s=38,label=lab,color=c,marker=mark,zorder=3)
    a.set_title('A    12 个既有弱事件的同相响应',loc='left')
    a.set_xticks(x)
    a.set_xlabel('事件编号  ·  相关噪声，幅度 0.5 倍')
    a.legend(frameon=False,ncol=2)
    rates=read(R/'rates.csv')[:4]
    x=np.arange(4)
    y=np.array([float(r['passed'])/120 for r in rates])
    low=np.array([float(r['ci_low']) for r in rates])
    high=np.array([float(r['ci_high']) for r in rates])
    b.bar(x-.17,y,width=.32,label='通过主检验',color=blue)
    b.errorbar(x-.17,y,yerr=[y-low,high-y],fmt='none',ecolor='#17283b',capsize=4)
    b.bar(x+.17,[int(r['direct'])/120 for r in rates],width=.32,color=red,label='同时有直接高频支撑')
    b.set_xticks(x,['0（虚警）','0.5','0.8','1.2'])
    b.set_ylim(0,1.18)
    b.set_xlabel('注入振幅 / 背景标准差')
    b.legend(frameon=False,loc='upper left',fontsize=10)
    b.set_title('B    120 个独立背景的判据通过率',loc='left')
    for p in ax:
        p.set_axisbelow(True)
        p.grid(axis='y',alpha=.2)
        p.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    fig.savefig(HOME/'diagnostic.png',dpi=160)
    plt.close(fig)
    fig,axs=plt.subplots(2,3,figsize=(12,5.8),layout='constrained',sharex=True,sharey=True)
    base=np.load(R/'T101_example.npz')
    curr=np.load(R/'full_example.npz')
    def band(a):
        f=np.fft.rfftfreq(501,.002)
        return np.fft.irfft(np.fft.rfft(a,axis=0)*((f>=40)&(f<=70))[:,None],n=501,axis=0)
    target=band(base['event'])
    assert np.array_equal(curr['event'],base['event'])
    aa=[target,band(base['diff']),band(curr['diff'])]
    lim=max(np.max(abs(a[380:476])) for a in aa+[aa[1]-target,aa[2]-target,band(curr['background'])])
    for j,z in enumerate(aa+[band(curr['background']),aa[1]-target,aa[2]-target]):
        p=axs.flat[j]
        im=p.imshow(z[380:476],aspect='auto',extent=[-.5,127.5,.951,.759],interpolation='nearest',cmap='RdBu_r',vmin=-lim,vmax=lim)
        p.set_title(['注入高频真值','T10.1 差分响应','T10.3 差分响应','T10.3 未注入背景误差','T10.1 差分响应误差','T10.3 差分响应误差'][j])
        if j%3==0:p.set_ylabel('时间 (s)')
        if j>=3:p.set_xlabel('局部道号')
    fig.colorbar(im,ax=axs,shrink=.8,label='振幅')
    fig.suptitle('Viking 1940 段   /   相关噪声，0.65 倍注入，40–70 Hz，种子 91',weight='bold')
    fig.savefig(HOME/'viking.png',dpi=160)
    plt.close(fig)
    for name in ['diagnostic','viking']:
        with Image.open(HOME/(name+'.png')) as im:
            im.thumbnail((780,420))
            im.save(R/(name+'_preview.png'))
if __name__=='__main__':plot(build())

