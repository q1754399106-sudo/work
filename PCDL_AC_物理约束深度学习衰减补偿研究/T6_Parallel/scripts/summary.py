from pathlib import Path
import csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False})
raw=[json.loads(f.read_text()) for f in sorted(Path('audit').glob('*.json'))]
hs=[h for h in [0,30,60] if sum(a['h']==h for a in raw)==3]
arms=['X0on','X1on','X3','AP','AT','AS','ATS']
def v(h,a,k):return np.array([r['rows'][a][k] for r in raw if r['h']==h],float)
def export(path,rows):
    with open(path,'w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader();w.writerows(rows)
export('scores.csv',[dict(seed=r['seed'],throw=r['h'],arm=a,**r['rows'][a]) for r in raw for a in arms])
lines=['# T4 轴向消融结果','', '每行是三个配对种子的均值。SNR 单位为 dB，断距误差单位为 ms。E 和 D 均按真事件窗归一化。D 仅表示敏感性。','']
pairs=[]
for h in hs:
    lines += [f'## 断距 {h} ms','','|组别|参数|SNR ↑|峰值相对误差 ↓|断距误差 ↓|E ↓|D|替换后 E|无噪 E|无噪替换后 E|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for a in arms:
        avg=lambda k:v(h,a,k).mean()
        line=f'|{a}|{avg("params"):.0f}|{avg("snr_full"):.4f}|{avg("peak_rel_amp_err"):.3%}|{avg("throw_abs_err_ms"):.4f}|'
        line+=''.join(f'{avg(k):.6f}|' for k in ['E_both','D','Ecf','clean_E','clean_Ecf']) if h else '—|'*5
        lines.append(line)
        assert not v(h,a,'peak_pick_failed').any()
    lines+=['','|配对 SNR 差值|61001|61002|61003|平均|','|---|---:|---:|---:|---:|']
    for k in ['snr_full','peak_rel_amp_err','throw_abs_err_ms']+(['E_both','D','clean_E','clean_Ecf'] if h else []):
        y=lambda a:v(h,a,k)
        effects={a+' − '+b:y(a)-y(b) for a,b in [('AT','AP'),('AS','AP'),('ATS','AT'),('ATS','AS'),('ATS','AP'),('ATS','X1on'),('ATS','X3'),('ATS','X0on')]}
        effects['交互项']=y('ATS')-y('AT')-y('AS')+y('AP')
        for label,u in effects.items():
            pairs.append(dict(throw=h,metric=k,contrast=label,mean=u.mean(),s61001=u[0],s61002=u[1],s61003=u[2]))
            if k=='snr_full':lines.append('|'+label+'|'+'|'.join(f'{s:+.4f}' for s in [*u,u.mean()])+'|')
    lines.append('')
export('paired.csv',pairs)
Path('TABLES.md').write_text('\n'.join(lines),encoding='utf8')
if len(hs)==3:
    fig,axs=plt.subplots(1,3,figsize=(12.5,5),sharey=True)
    colors=['#52677a','#13695b','#b86b28']
    for ax,(k,label,mul) in zip(axs,[('snr_full','整窗 SNR（dB）↑',1),('peak_rel_amp_err','峰值相对误差（%）↓',100),('D','对盘敏感性 D（乘 1000）',1000)]):
        ax.axhspan(5.55,6.45,color='#e1eff6')
        for j,h in enumerate(hs):
            if h==0 and k=='D':continue
            ax.scatter([mul*v(h,a,k).mean() for a in arms],np.arange(7)+(j-1)*.2,label=f'{h} ms',s=36,color=colors[j])
        ax.set_title(label,pad=12);ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
        ax.spines[['top','right','left']].set_visible(False)
    axs[0].set_yticks(range(7),['X0 逐道','X1 卷积','X3 局部注意力','AP 逐位置','AT 时间轴','AS 空间轴','ATS 双轴'])
    axs[0].invert_yaxis()
    fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False)
    fig.suptitle('T4 横向模块与轴向 Transformer   /   三个种子均值',fontsize=15)
    fig.tight_layout(rect=(0,.08,1,.98),pad=1.5);fig.savefig('comparison.png',dpi=160)
