from eval import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
F=Path('figures')
mpl.rcParams.update({'font.family':['Arial','Microsoft YaHei'],'axes.unicode_minus':False,'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
colors=['#27496d','#de6f39','#14867d','#833c72']
def finish(fig,name):
    for ext in ['pdf','png']:fig.savefig(F/(name+'.'+ext),dpi=220,bbox_inches='tight')
    plt.close(fig)
def chart():
    fig,ax=plt.subplots(figsize=(12,4.1))
    ax.set(xlim=(0,12),ylim=(0,4));ax.axis('off')
    def box(x,y,s,c=0):
        ax.add_patch(FancyBboxPatch((x-.89,y-.35),1.78,.7,boxstyle='round,pad=.05',facecolor=colors[c],edgecolor='none'))
        ax.text(x,y,s,color='white',ha='center',va='center',fontsize=10)
    def arr(a,b,grad=False):
        ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='->',color=colors[1 if grad else 0],lw=1.5,ls='--' if grad else '-'))
    box(1,2,'八通道输入\n观测、频带、坐标');box(3.4,2,'多尺度共享特征\nM2 / M4 / M5')
    box(5.9,3,'波形残差头\n$d_0=y+F$');box(5.9,1,'有界衰减头\nβ → Q, t*',2)
    box(8.45,2,'Wang 正演与伴随\nK 步梯度迭代',2)
    box(11,2,'最终波形\n波形与一致性损失',3)
    box(8.45,.45,'β、t*、TV 损失',3)
    arr((1.95,2),(2.45,2));arr((4.35,2.2),(4.95,3));arr((4.35,1.8),(4.95,1))
    arr((6.85,3),(7.75,2.4));arr((6.85,1),(7.75,1.6));arr((9.4,2),(10.05,2))
    arr((6.85,.8),(7.5,.45));arr((10.05,1.8),(9.4,1.8),True);arr((7.5,1.7),(6.85,1.25),True)
    arr((7.5,2.3),(6.85,2.75),True);arr((4.95,1.28),(4.35,2),True);arr((4.95,2.72),(4.35,2),True)
    ax.text(.1,3.6,'M6   |   前向计算与任务梯度',fontsize=15,weight='bold',color=colors[0])
    ax.text(.1,.25,'实线为前向计算，虚线为波形梯度。截断组阻断经 Q 返回的虚线。',color=colors[1])
    finish(fig,'architecture')
def curves(stage):
    groups=sorted(set(p.stem.split('_')[2] for p in Path('results').glob(stage+'_*.json') if len(p.stem.split('_'))==4))
    for metric in ['train','val','cos']:
        n=math.ceil(len(groups)/3)
        fig,axs=plt.subplots(n,3,figsize=(11,n*2.1),squeeze=False,layout='constrained')
        for a in axs.flat:a.set_visible(False)
        for a,arm in zip(axs.flat,groups):
            a.set_visible(True);a.set_title(arm,loc='left')
            for col,arch in zip(colors,['M2','M4','M5-G','M5-L']):
                data=[]
                for p in sorted(Path('results').glob(f'{stage}_{arch}_{arm}_*.json')):
                    v=[h[metric] for h in json.load(open(p))['history']]
                    data.append(v);a.plot(range(1,len(v)+1),v,color=col,lw=.55,alpha=.35)
                if data:a.plot(range(1,len(v)+1),np.mean(data,0),color=col,label=arch,lw=1.7)
            a.grid(alpha=.18);a.set_xlabel('Epoch')
            if metric=='cos':a.set_ylim(-1,1)
        axs[0,0].legend(fontsize=7,ncol=2)
        fig.suptitle(stage+'   /   '+metric+'     细线为各次训练，粗线为种子均值')
        finish(fig,stage+'_'+metric)
@t.no_grad()
def sections(stage,root):
    data=np.load(root/(stage+'.npz'))
    names=['M2_base','M4_base','M2_full','M4_full']
    with open('results/'+stage+'_summary.csv') as f:summary={r['model']:r for r in csv.DictReader(f)}
    meta=json.load(open(root/(stage+'_meta.json')))
    worst=[m['parent'] for m in meta].index(summary['M4_full']['worst'])
    for k in [len(meta)//2,worst]:
        y,d,b=[data[s][k] for s in ('D_obs','D_sta','beta_true')]
        x=features(t.tensor(y[None],device=dev));ds=[d,y];qs=[100/b]
        for name in names:
            o=loadnet(f'{stage}_{name}_{cfg[stage][0]}')(x)
            ds.append(o['d_hat'][0].cpu().numpy());qs.append(100/o['beta_hat'][0].cpu().numpy())
        for a,title,labels,v,cmap in [(ds,'seismic',['目标','观测']+names,[-3*rms(d),3*rms(d)],'gray'),(qs,'Q',['目标']+names,[16.67,250],'viridis')]:
            fig,axes=plt.subplots(1,len(a),figsize=(12,3.6),sharey=True,layout='constrained')
            for ax,u,lab in zip(axes,a,labels):
                im=ax.imshow(u,extent=[0,127,1.02,0],aspect='auto',cmap=cmap,vmin=v[0],vmax=v[1])
                ax.set_xlabel('Trace');ax.set_title(lab)
            axes[0].set_ylabel('TWT (s)');fig.colorbar(im,ax=axes,label=title)
            fig.suptitle(meta[k]['parent']+'    /    '+str(cfg[stage][0]))
            finish(fig,f'{stage}_{k}_{title}')
        fig,axes=plt.subplots(3,1,figsize=(10,6),layout='constrained')
        for a,lab,col in zip(ds,['目标','观测']+names,['black','gray']+colors):
            A=np.fft.rfft(a[:,64]);D=np.fft.rfft(d[:,64]);f=np.fft.rfftfreq(256,.004)
            axes[0].plot(np.arange(256)*.004,a[:,64],label=lab,color=col,lw=1)
            axes[1].plot(f,20*np.log10(abs(A)+1e-5),color=col,lw=1)
            axes[2].plot(f,np.where(abs(D)>.05*abs(D).max(),np.angle(A*D.conj(),deg=True),np.nan),color=col,lw=1)
        axes[0].legend(ncol=6,fontsize=8);axes[0].set(xlabel='TWT (s)',ylabel='Amplitude')
        axes[1].set(xlabel='Frequency (Hz)',ylabel='Amplitude (dB)')
        axes[2].set(xlabel='Frequency (Hz)',ylabel='Phase error (deg)',ylim=(-180,180))
        finish(fig,f'{stage}_{k}_trace')
if __name__=='__main__':
    chart();curves(sys.argv[1]);sections(sys.argv[1],Path(sys.argv[2]))
