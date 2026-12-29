from pathlib import Path
import csv,sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
R=Path(__file__).resolve().parent
ink='#17314a'
teal='#007967'
rust='#b44825'
blue='#376397'
plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':11,'text.color':ink,
    'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'axes.spines.right':False,
    'axes.spines.top':False,'axes.edgecolor':'#8ca0ad','axes.unicode_minus':False})
cm=LinearSegmentedColormap.from_list('s',['#132e56','#387eb1','#e4eff4','#ffffff','#fbe2d9','#cb5141','#751637'],513)
def read(name):
    with (R/(name+'.csv')).open() as f:return list(csv.DictReader(f))
def header(fig,title,sub):
    fig.text(.046,.952,title,size=19,weight='bold',va='top')
    fig.text(.047,.891,sub,size=11,color='#536b7c',va='top')
def save(fig,name,foot):
    fig.text(.047,.031,foot,fontsize=10,color='#476277')
    fig.savefig(R/(name+'.png'),dpi=170,facecolor='white')
    plt.close(fig)
def image(ax,z,extent,title,a):
    ax.imshow(z,extent=extent,aspect='auto',cmap=cm,vmin=-a,vmax=a,interpolation='bilinear')
    ax.set_title(title,size=12,pad=9,weight='bold')
    for s in ax.spines.values():s.set_visible(False)

def field():
    d=np.load(R/'field_local.npz')
    fig,axs=plt.subplots(1,4,figsize=(15,7.2),sharey=True)
    header(fig,'Volve 实测剖面   /   高频增益对假定 Q 值敏感',
       'ST0202  ·  叠后时间域  ·  主测线 10177  ·  303 道  ·  原采样 4 ms  ·  输入重采样至 2 ms')
    fig.subplots_adjust(left=.065,right=.976,bottom=.16,top=.78,wspace=.075)
    a=np.percentile(abs(d['observed']),99.8)*1.7
    for ax,k in zip(axs,['observed','Q60','Q50','Q40']):
        z=d[k]
        title='实测输入' if k=='observed' else f'Q = {k[1:]}   ·   均方根 ×{np.linalg.norm(z)/np.linalg.norm(d["observed"]):.2f}'
        image(ax,z,(1931,2537,2.501,1.499),title,a)
        ax.set_xlabel('交叉测线号')
        ax.set_xticks([2000,2200,2400])
    axs[0].set_ylabel('双程时间（s）')
    save(fig,'field','固定种子 91，同一振幅色标，红正蓝负。仅在 1.5–2.5 s 窗内施加局部反演，未标定真实 Q，缺少无衰减真值。')
def external():
    fig,axs=plt.subplots(2,4,figsize=(15.5,9.4))
    fig.subplots_adjust(left=.07,right=.976,bottom=.12,top=.806,wspace=.09,hspace=.32)
    header(fig,'独立合成检验   /   复杂构造与高频极弱剖面',
       'Q = 50  ·  15 dB 相关噪声  ·  相关系数 0.75  ·  上排显示深部波形，下排只保留深部 40–70 Hz 频带')
    for row,tag in enumerate(['fold_ar','viking_ar']):
        d=np.load(R/(tag+'.npz'))
        def view(k):
            z=d[k][350:]
            if not row:return z
            f=np.fft.rfftfreq(151,.002)
            a=np.fft.rfft(z*np.hanning(151)[:,None],axis=0)
            a[(f<40)|(f>70)]=0
            return np.fft.irfft(a,n=151,axis=0)
        lim=np.percentile(abs(view('reference' if not row else 'T10')),99.7)
        for i,(key,title) in enumerate(zip(['reference','observed','T93','T10'],['参考','衰减加噪','T9.3','T10'])):
            ax=axs[row,i]
            z=view(key)
            ratio=np.linalg.norm(z)/np.linalg.norm(view('reference'))
            image(ax,z,(-.5,240.5,1.001,.699),title+(f'   ·   ×{ratio:.1f}' if row else ''),lim)
            if i:ax.tick_params(labelleft=False)
            else:ax.set_ylabel(('褶皱断层模型' if row==0 else 'Viking 初始模型')+'\n窗内时间（s）')
            if row:ax.set_xlabel('道号')
    save(fig,'external','种子 91，同排同色标。下排用 Hann 窗提取频带，倍数为相对参考频带的振幅范数。Viking 的参考高频很弱，色标按 T10 设定，超限值按端点颜色显示。')
def standard():
    rows=read('standard_summary')
    fig,axs=plt.subplots(2,3,figsize=(14.3,8.25))
    fig.subplots_adjust(left=.133,right=.961,bottom=.143,top=.795,wspace=.29,hspace=.35)
    header(fig,'标准剖面   /   三个训练种子的配对比较',
       '点为三次均值，横线为样本标准差。橙色为原 T9.3，绿色为完整 T10，蓝色为 T10 第二阶段同预算重训。')
    for r,name in enumerate(['control','marmousi']):
        subset={a['model']:a for a in rows if a['section']==name}
        for c,(key,label) in enumerate([('weak_db','弱反射信噪比（dB） ↑'),('hf_db','深部高频信噪比（dB） ↑'),('phase_deg','加权绝对相位误差（°） ↓')]):
            ax=axs[r,c]
            if r==0:ax.set_title(label,fontsize=12,pad=11,weight='bold')
            for y,(k,col) in enumerate(zip(['T93','T10','no_phys','no_hf','white'],[rust,teal,blue,blue,blue])):
                m=float(subset[k][key])
                sd=float(subset[k][key+'_sd'])
                ax.errorbar(m,4-y,xerr=sd,fmt='o',c=col,capsize=3,lw=1.6,ms=6)
                ax.text(1.025,4-y,f'{m:.2f}',transform=ax.get_yaxis_transform(),color=col,va='center',fontsize=10)
            ax.set_yticks(range(4,-1,-1),['T9.3','T10','去物理损失','去高频修正','白噪声假设'] if not c else [])
            if not c:ax.set_ylabel(['标准控制剖面','Marmousi-II'][r],weight='bold',labelpad=12)
            ax.set_ylim(-.55,4.55)
            ax.grid(axis='x',color='#dee6ea')
            ax.spines['left'].set_visible(False)
            ax.tick_params(axis='y',length=0)
            ax.set_axisbelow(True)
    save(fig,'standard','深部为 0.70–1.00 s，频带为 40–70 Hz。相位误差按参考功率加权。两幅标准剖面用于开发对比，不能替代独立盲测。')
if __name__=='__main__':
    for name in sys.argv[1:] or ['standard','external','field']:
        globals()[name]()

