from tables import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import PercentFormatter
plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'axes.unicode_minus':False,'font.size':11,'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':'#b8c6d0','axes.titleweight':'bold','text.color':'#162d46','axes.labelcolor':'#162d46','axes.titlepad':15})
def plot(d):
    fig,(ax,b)=plt.subplots(1,2,figsize=(12,4.8),gridspec_kw={'width_ratios':[1.3,1]})
    fig.subplots_adjust(left=.08,bottom=.21,right=.97,top=.80,wspace=.29)
    x=np.arange(1,13)
    a=d['new_ar_0.5','T101','response']
    c=d['new_ar_0.5','full','response']
    ax.vlines(x,a,c,color='#9daeb9',lw=2)
    for m,label,co,pt in [('T101','T10.1','#215585','o'),('full','T10.2','#b44316','D')]:
        ax.scatter(x,d['new_ar_0.5',m,'response'],label=label,color=co,marker=pt,zorder=3,s=35)
    ax.axhline(0,color='grey',lw=.7)
    ax.set_xticks(x)
    ax.set_title('A    最弱注入事件的同相响应',loc='left')
    ax.set_xlabel('独立事件编号')
    ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    ax.legend(ncol=2,loc='lower center',bbox_to_anchor=(.5,1.18),frameon=False)
    for m,label,co,pt in [('T101','T10.1','#215585','o'),('full','T10.2','#b44316','D'),('no_hardguard','无校准','#824896','s'),('pruned','原门控','#237957','^'),('no_asym','无单边','#585c62','v'),('T10','T10','#222222','P')]:
        r=d['new_ar_0.5',m,'null_ratio'].mean()
        g=d['new_ar_0.5',m,'response'].mean()-a.mean()
        b.scatter(r,g,color=co,marker=pt,label=label,s=56)
    b.set_xscale('log')
    b.set_xlim(left=.13)
    b.axvline(.30,color='#567a65',ls='--',lw=1)
    b.axhline(.15,color='#567a65',ls='--',lw=1)
    b.set_title('B    相对 T10.1 的响应增量与背景增益',loc='left')
    b.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    b.legend(fontsize=9,loc='upper left',frameon=False,ncol=2)
    b.set_xlabel('无事件背景高频振幅比（对数轴）')
    for p in [ax,b]:p.grid(axis='y',alpha=.18)
    fig.text(.08,.038,'12 个弯曲错断事件  /  幅度 0.5 倍背景标准差  /  AR(1) 相关噪声  /  3 个种子均值       虚线为 +15 个百分点和 0.30 的预登记门槛',fontsize=10)
    fig.savefig(ROOT/'response.png',dpi=160,bbox_inches='tight')
    plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(12,6),layout='constrained')
    for i,(name,label) in enumerate([('control','可控'),('marmousi','Marmousi2')]):
        t=np.load(BASE/'Section_v1'/name/'section.npz')['reference']
        lim=np.percentile(abs(t),99.7)
        for ax,z,title in zip(axes[i],[t,np.load(R/f'{name}_T101.npy'),np.load(R/f'{name}_full.npy')],['参考','T10.1','T10.2']):
            im=ax.imshow(z[350:],extent=[0,6,1,.7],aspect='auto',cmap='seismic',vmin=-lim,vmax=lim,interpolation='nearest')
            ax.set_title(title if i==0 else '',pad=6)
            if ax==axes[i,0]:ax.set_ylabel(label+'   时间 (s)')
            if i:ax.set_xlabel('距离 (km)')
        fig.colorbar(im,ax=axes[i],shrink=.82,label='振幅')
    fig.suptitle('标准剖面深部波形    /    每行共用色标，种子 91',weight='bold')
    fig.savefig(ROOT/'sections.png',dpi=160)
    plt.close(fig)
    from PIL import Image
    for k in ('sections','response'):
        with Image.open(ROOT/(k+'.png')) as pic:
            pic.thumbnail((720,420))
            pic.save(R/(k+'_preview.png'))
if __name__=='__main__':plot(run())

