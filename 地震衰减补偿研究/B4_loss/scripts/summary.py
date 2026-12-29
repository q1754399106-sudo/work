from pathlib import Path
import json,csv,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False})
names={'B4':'完整 B4','noData':'去正演残差','noL1':'去 L1','noL2':'去 L2','noLat':'去横向约束','noOOB':'去带外约束','onlyData':'仅正演残差'}
raw=[json.loads(f.read_text()) for f in sorted(Path('audit').glob('*.json'))]
hs=[h for h in (0,30,60) if sum(b['h']==h for b in raw)==3]
def export(name,rows):
    with open(name+'.csv','w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader();w.writerows(rows)
records=[dict(seed=r['seed'],throw=r['h'],arm=a,**r['rows'][a]) for r in raw for a in names]
export('scores',records)
def v(a,k='snr_full',h=None):
    return np.array([r[k] for r in records if r['arm']==a and (h is None or r['throw']==h) and r.get(k)!=None],float)
def avg(a,k='snr_full',h=None):return np.mean(v(a,k,h))
lines=['# B4 损失消融数表','', '整窗 SNR 与振幅取全部已复算场景均值。E、D 仅取非零断距。差值为变体减完整 B4。峰值拾取失败时不纳入峰值和断距误差。','']
pairs=[]
for h in [None]+hs:
    lines+=['## '+('全部条件' if h is None else str(h)+' ms'),'','|配置|SNR dB|差值|峰值相对误差|断距误差 ms|E|D|带外能量|45–85 Hz 相对误差|','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for a,name in names.items():
        m=lambda k:avg(a,k,h)
        delta=v(a,'snr_full',h)-v('B4','snr_full',h)
        s=f'|{name}|{m("snr_full"):.5f}|{delta.mean():+.5f}|{m("peak_rel_amp_err"):.3%}|{m("throw_abs_err_ms"):.4f}|'
        s+=f'{m("E_both"):.6f}|{m("D"):.6f}|' if h!=0 else '—|—|'
        lines.append(s+f'{m("OOB"):.5f}|{m("hf_error"):.4f}|')
        if h is not None:
            for k in ['snr_full','peak_rel_amp_err','hf_error','OOB','data','quiet_rms','rms_gain','Lat']+(['E_both','D','clean_E'] if h else []):
                u=v(a,k,h)-v('B4',k,h)
                pairs.append(dict(throw=h,arm=a,metric=k,mean=u.mean(),**dict(zip(['s61001','s61002','s61003'],u))))
    lines+=['','|配置|正演残差|L1|L2|横向代价|安静区 RMS|输出/真值 RMS|45–85 Hz 幅度比|','|---|---:|---:|---:|---:|---:|---:|---:|']
    for a,name in names.items():
        lines.append('|'+name+'|'+'|'.join(f'{avg(a,k,h):.6f}' for k in ['data','L1','L2','Lat','quiet_rms','rms_gain','hf_gain'])+'|')
    lines.append('')
export('paired',pairs)
Path('TABLES.md').write_text('\n'.join(lines),encoding='utf8')
print(hs,len(records),'failed picks',sum(r['peak_pick_failed'] for r in records))
for a in names:print(a,'wins',sum(v(a)>v('B4')),[round(avg(a,h=h),4) for h in hs])
if len(hs)==3:
    fig,axs=plt.subplots(1,3,figsize=(12,4.9))
    for ax,(k,label,mul) in zip(axs,[('snr_full','整窗 SNR（dB）↑',1),('peak_rel_amp_err','峰值相对误差（%）↓',100),('E_both','错时窗残差 E（乘 1000）↓',1000)]):
        ax.axhspan(-.45,.45,color='#e2f3ee')
        for j,h in enumerate(hs):
            if h==0 and k=='E_both':continue
            ax.scatter([mul*avg(a,k,h) for a in names],np.arange(7)+(j-1)*.2,label=f'{h} ms',s=36,color=['#556987','#0c7866','#b66424'][j])
        ax.set_title(label,pad=12);ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
        ax.spines[['top','right','left']].set_visible(False)
        ax.set_yticks(range(7),list(names.values()) if ax==axs[0] else ['']*7)
        ax.invert_yaxis()
    fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False)
    fig.suptitle('固定 B4 的损失消融   /   三个种子均值',fontsize=15)
    fig.tight_layout(rect=(0,.08,1,.98),pad=1.5);fig.savefig('comparison.png',dpi=160)
