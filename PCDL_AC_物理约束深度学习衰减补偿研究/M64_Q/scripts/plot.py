from analyze import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'font.size':11,'pdf.fonttype':42})
fig,ax=plt.subplots(1,2,figsize=(13,5.7))
p=read('paired')
for a,labels,title in zip(ax,[
{'pred-raw':'预测 Q 三步 − 原输出','pred-q60':'预测 Q − 常数 60','pred-mean':'预测 Q − 调和均值','pred-swap':'预测 Q − 交换 Q','pred-smooth':'预测 Q − 平滑 Q','pred-low':'预测 Q − 0.8 倍 Q','pred-high':'预测 Q − 1.2 倍 Q'},
{'trueQ-pred':'仅换真 Q','hist-pred':'仅换真前史','edge-pred':'仅扣窗外贡献','full-pred':'三项全部替换','noNoise-full':'再移除更新中的噪声'}],['窗内 Q 的增量','真值替换的增量']):
    a.axvline(0,color='#64748b',lw=1)
    for i,(c,l) in enumerate(labels.items()):
        r=next(v for v in p if v['group']=='late' and v['contrast']==c and v['metric']=='snr')
        m,b,h=[float(r[k]) for k in ['mean','lo','hi']]
        a.errorbar(m,i,xerr=[[m-b],[h-m]],fmt='o',color='#00766f' if b>0 else '#b94e32' if h<0 else '#65738a',capsize=4)
        a.text(h+.006,i,f'{m:+.3f}',va='center',fontsize=10)
    a.set_yticks(range(len(labels)),list(labels.values()));a.invert_yaxis()
    a.set_xlim(-.06,.31);a.set_title(title,loc='left',pad=16);a.spines[['left','top','right']].set_visible(False)
    a.grid(axis='x',alpha=.15);a.set_xlabel('配对 SNR 差（dB）');a.margins(y=.14)
fig.subplots_adjust(left=.165,right=.98,bottom=.20,top=.79,wspace=.55)
fig.text(.035,.92,'M6.4    |    固定重建、步长与门控后，哪些替换有效？',fontsize=17,weight='bold')
fig.text(.035,.045,'256 与 384 ms 两窗合并，96 个独立剖面。误差线为分层配对簇重抽 95% 区间。真值仅用于机制诊断。',color='#455265')
for ext in ['png','pdf']:fig.savefig('figures/effects.'+ext,dpi=175)
