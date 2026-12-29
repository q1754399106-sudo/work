"""Make fixed-sample comparisons and show paired gains, not hand-picked checkpoints."""
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,
                     'text.color':'#142f45','axes.labelcolor':'#142f45',
                     'axes.spines.top':False,'axes.spines.right':False,
                     'axes.edgecolor':'#9cabb7','font.size':10})


def plot_sections():
    fig,axes=plt.subplots(2,5,figsize=(13,7.6),layout='constrained',sharey=True)
    fig.suptitle('Marmousi2   |   真实 Q 从 70 降到 30，反演固定 Q = 50   ·   第 6 窗，种子 91',fontsize=15)
    for row,noise in enumerate(('white','colored')):
        d=np.load(ROOT/(noise+'.npz'))
        limit=np.percentile(abs(d['target']),99.75)
        for ax,key,name in zip(axes[row],['target','input','ridge','feature','physics'],
                               ['参考剖面','衰减输入','正则化初值','特征条件对照','T9.0 物理条件']):
            v=d[key]
            if key!='target':
                snr=20*np.log10(np.linalg.norm(d['target'])/np.linalg.norm(v-d['target']))
                name+=f'  {snr:.2f} dB'
            ax.imshow(v,aspect='auto',extent=(569.5,617.5,511,-1),cmap='RdBu_r',vmin=-limit,vmax=limit)
            ax.set_title(name,fontsize=10)
            ax.set_xticks([570,590,610])
            if row:
                ax.set_xlabel('模型道号')
        axes[row,0].set_ylabel(['白噪声','彩色噪声'][row]+'  ·  相对时间 (ms)')
    fig.savefig(ROOT/'comparison.png',dpi=150)
    plt.close(fig)


def plot_scores():
    with (ROOT/'scores.csv').open() as f:
        scores=list(csv.DictReader(f))
    fig,(a,b)=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
    for mode,color,label in [('feature','#8197a9','特征条件对照'),('physics','#007c76','T9.0 物理条件')]:
        data=[np.genfromtxt(ROOT/f'{mode}_{s}.csv',delimiter=',',skip_header=1) for s in (91,92,93)]
        ys=np.array([d[:,3] for d in data])
        xs=data[0][:,0]
        a.plot(xs,ys.mean(0),color=color,label=label,linewidth=2)
        a.fill_between(xs,ys.min(0),ys.max(0),color=color,alpha=.13)
    a.set_title('合成验证集  /  三次训练的均值与范围',loc='left')
    a.set_xlabel('训练步数')
    a.set_ylabel('SNR (dB)')
    a.grid(axis='y',alpha=.16)
    a.legend(frameon=False)
    labels=[]
    b.axvline(0,color='#7990a1',linewidth=1)
    for i,(case,n) in enumerate((c,n) for c in ['constant','known','mismatch'] for n in ['white','colored']):
        labels.append({'constant':'恒定 Q','known':'已知时变 Q','mismatch':'Q 失配'}[case]+(' · 白噪声' if n=='white' else ' · 彩噪'))
        v=[np.mean([float(r['physics'])-float(r['feature']) for r in scores
                    if r['case']==case and r['noise']==n and r['seed']==str(s)]) for s in (91,92,93)]
        b.plot([min(v),max(v)],[i,i],color='#96afbf',lw=2)
        b.scatter(v,[i]*3,color='#8197a9',s=23)
        b.scatter(np.mean(v),i,color='#007c76',marker='D',s=54,zorder=4)
    b.set_yticks(range(6),labels)
    b.set_ylim(5.6,-.6)
    b.set_title('Marmousi2  /  三个种子及均值（菱形）',loc='left')
    b.set_xlabel('物理条件相对特征条件的 SNR 增益 (dB)')
    fig.savefig(ROOT/'paired.png',dpi=150)
    plt.close(fig)


if __name__=='__main__':
    plot_sections()
    plot_scores()
