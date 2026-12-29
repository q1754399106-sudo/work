from pathlib import Path
import json,csv,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False})
d=[json.loads(p.read_text()) for p in sorted(Path('audit').glob('*.json'))]
hs=[h for h in (0,30,60) if sum(r['h']==h for r in d)==3]
arms=['X1on','X3','ATS','B4P','B4L','B4']
def v(h,a,k='snr_full'):
    return np.array([r['rows'][a][k] for r in d if r['h']==h],float)
def export(name,rows):
    with open(name+'.csv','w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader();w.writerows(rows)
export('scores',[dict(seed=r['seed'],throw=r['h'],arm=a,**r['rows'][a]) for r in d for a in arms])
lines=['# B4 配对消融','', '每组为三个种子均值。E 与 D 按本盘真事件窗口范数归一化。D 表示敏感性。无噪输入与替换对盘仅作事后诊断。','']
paired=[]
for h in hs:
    lines += [f'## {h} ms','','|组别|参数|SNR dB ↑|峰值误差 ↓|断距误差 ms ↓|E ↓|D|替换 E|无噪 E|无噪替换 E|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for a in arms:
        avg=lambda k:v(h,a,k).mean()
        r=f'|{a}|{avg("params"):.0f}|{avg("snr_full"):.5f}|{avg("peak_rel_amp_err"):.3%}|{avg("throw_abs_err_ms"):.4f}|'
        r+=''.join(f'{avg(k):.6f}|' for k in ('E_both','D','Ecf','clean_E','clean_Ecf')) if h else '—|'*5
        lines.append(r)
        assert not v(h,a,'peak_pick_failed').any()
    lines+=['','|B4 减参照的 SNR 差值|61001|61002|61003|均值|','|---|---:|---:|---:|---:|']
    for k in ['snr_full','peak_rel_amp_err','throw_abs_err_ms']+(['E_both','D','clean_E','clean_D'] if h else []):
        refs={a:v(h,a,k) for a in arms[:-1]}
        if k=='snr_full':refs.update({'冻结后旁路新增分支':v(h,'B4','bypass_snr'),'冻结后只取自身 V':v(h,'B4','self_snr')})
        for ref,b in refs.items():
            u=v(h,'B4',k)-b
            paired.append(dict(throw=h,metric=k,ref=ref,mean=u.mean(),s61001=u[0],s61002=u[1],s61003=u[2]))
            if k=='snr_full':lines.append('|'+ref+'|'+'|'.join(f'{s:+.5f}' for s in [*u,u.mean()])+'|')
    lines+=['',f'B4 平均标量门控 {v(h,"B4","gate_mean").mean():.4f}。旁路分支后预测相对变化 {v(h,"B4","update_norm").mean():.3%}，只取自身 V 时变化 {v(h,"B4","self_delta_norm").mean():.3%}。','']
export('paired',paired)
Path('TABLES.md').write_text('\n'.join(lines),encoding='utf8')
if len(hs)==3:
    fig,axs=plt.subplots(1,3,figsize=(12,4.9))
    for ax,(k,label,mul) in zip(axs,[('snr_full','整窗 SNR（dB）',1),('peak_rel_amp_err','峰值相对误差（%）',100),('D','对盘敏感性 D（乘 1000）',1000)]):
        ax.axhspan(4.55,5.45,color='#e2f3ee')
        for j,h in enumerate(hs):
            if h==0 and k=='D':continue
            ax.scatter([mul*v(h,a,k).mean() for a in arms],np.arange(6)+(j-1)*.2,label=f'{h} ms',s=36,color=['#556987','#0c7866','#b66424'][j])
        ax.set_title(label,pad=12);ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
        ax.spines[['top','right','left']].set_visible(False)
        ax.set_yticks(range(6),['X1 卷积','X3 局部注意力','ATS 双轴','B4P 逐位置','B4L 局部混合','B4 全局混合'] if ax==axs[0] else ['']*6)
        ax.invert_yaxis()
    fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False)
    fig.suptitle('CNN 与空间轴注意力消融   /   三个种子均值',fontsize=15)
    fig.tight_layout(rect=(0,.08,1,.98),pad=1.5);fig.savefig('comparison.png',dpi=160)
