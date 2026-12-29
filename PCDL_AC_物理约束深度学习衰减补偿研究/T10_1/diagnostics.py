from plots101 import *
def plot():
    fig,axs=plt.subplots(2,2,figsize=(14.8,9.6))
    fig.subplots_adjust(left=.09,right=.97,bottom=.128,top=.81,hspace=.54,wspace=.25)
    title(fig,'T10.1   /   抑噪效果与弱反射代价','两个模型分别评分，再对种子 91、92、93 取均值。橙色为 T10，绿色为 T10.1。下排检验使用另一段 Viking 合成数据与 Volve 实测窗。')
    def bars(ax,name,keys,labels,metric,label,unit,scale=1):
        rows=table(name+'_summary')
        for step,m,col in [(-.185,'T10',red),(.185,'T101',teal)]:
            vals=[float(next(r[metric] for r in rows if r['section']==k and r['model']==m))*scale for k in keys]
            b=ax.bar(np.arange(len(keys))+step,vals,.34,color=col,label=m)
            ax.bar_label(b,fmt='%.1f' if scale>1 else '%.2f',fontsize=10,padding=3,color=col)
        ax.set_xticks(range(len(keys)),labels,fontsize=10)
        ax.set_title(label,loc='left',fontsize=12,weight='bold',pad=9)
        ax.set_ylabel(unit)
        ax.set_axisbelow(True)
        ax.grid(axis='y',lw=.6,color='#e3e9eb')
        ax.axhline(0,c=gray,lw=.6)
        lo,hi=ax.get_ylim()
        ax.set_ylim(min(0,lo*1.15),hi*1.13)
    bars(axs[0,0],'paired',['control_white','control_AR075','marmousi_white','marmousi_AR075'],
        ['控制 / 白','控制 / 相关','复杂 / 白','复杂 / 相关'],'hf_noise_ratio','01    高频输出对噪声的敏感度   ↓','归一化差值')
    bars(axs[0,1],'field',['Q40','Q50','Q60'],['Q = 40','Q = 50','Q = 60'],'late_hf_gain',
        '02    Volve 实测窗的晚段高频增益','输出 / 输入')
    bars(axs[1,0],'unseen',['AR0.0_A0.65','AR0.75_A0.65','AR0.0_A1.4','AR0.75_A1.4'],
        ['弱 / 白','弱 / 相关','较强 / 白','较强 / 相关'],'response','03    Viking 留出段的注入反射响应   ↑','投影系数（%）',100)
    bars(axs[1,1],'repeat',['native','white'],['4 ms 噪声重采样','2 ms 白噪声'],'hf_db',
        '04    Volve 额外施加已知衰减后的高频信噪比   ↑','信噪比（dB）')
    save(fig,'diagnostics','弱反射与较强反射的峰值分别为背景参考标准差的 0.65 倍和 1.40 倍。投影系数 100% 表示同相响应幅值准确。实测增益只说明放大量。')
if __name__=='__main__':plot()
