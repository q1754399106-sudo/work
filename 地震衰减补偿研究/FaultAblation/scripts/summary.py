from pathlib import Path
import json,csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False})
d=[json.loads(p.read_text()) for p in sorted(Path('audit').glob('*.json'))]
hs=[h for h in [30,60,0] if sum(r['h']==h for r in d)==3]
def v(h,m,k='E_both'):
    return np.array([r['rows'][m][k] for r in d if r['h']==h],float)
def table(name,rows):
    with open(name+'.csv','w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader();w.writerows(rows)
table('metrics',[dict(seed=r['seed'],throw=r['h'],arm=m,mu=r['mu'],**a) for r in d for m,a in r['rows'].items()])
arms=['input','ACIclean','ACI','X0clean','X0off','X0on','X1off','X1on','X1cut','X3']
lines=['# 断层误差消融结果','', '均值来自三个配对种子。E 是错误到时窗口的归一化残差，D 是替换对盘引起的同窗预测变化。CF 表示已知构造的推理诊断。clean 表示用固定有噪参数求解无噪数据。两者均不作为实际补偿成绩。','']
pairs=[]
for h in hs:
    lines+= [f'## 断距 {h} ms','','|组别|E ↓|远区 E|整窗 SNR dB ↑|峰值相对误差 ↓|断距误差 ms ↓|D|','|---|---:|---:|---:|---:|---:|---:|']
    for m in arms:
        fmt=lambda k: f'{v(h,m,k).mean():.6f}' if k in d[0]['rows'][m] and np.isfinite(v(h,m,k)).all() else '—'
        lines.append('|'+m+'|'+'|'.join(map(fmt,['E_both','E_far','snr_full','peak_rel_amp_err','throw_abs_err_ms','D']))+'|')
    if not h:continue
    lines+=['','各差值均按后者从前者中扣除。负值表示前者 E 更小。','','|比较|61001|61002|61003|平均差|','|---|---:|---:|---:|---:|']
    effects={}
    for a,b in [('X0on','X0off'),('X1on','X1off'),('X1off','X0off'),('X1on','X0on'),('X1on','X0off'),('X1cut','X1on'),('X1onCF','X1on'),('X1offCF','X1off'),('X3CF','X3'),('ACIclean','ACI'),('X0clean','X0off')]:
        effects[a+' − '+b]=v(h,a)-v(h,b)
    effects['交互项（X1 损失效应减 X0 损失效应）']=effects['X1on − X1off']-effects['X0on − X0off']
    for label,u in effects.items():
        lines.append('|'+label+'|'+'|'.join(f'{z:+.7f}' for z in [*u,u.mean()])+'|')
        pairs.append(dict(throw=h,contrast=label,mean=u.mean(),**dict(zip(['s61001','s61002','s61003'],u))))
    lines.append('')
table('paired',pairs)
Path('TABLES.md').write_text('\n'.join(lines),encoding='utf8')
if 60 in hs:
    fig,axs=plt.subplots(1,2,figsize=(12,4.9))
    for ax,h in zip(axs,[30,60]):
        labels=['逐道 ACI · 无噪','逐道 ACI · 有噪','X0 无损失 · 无噪','X0 无横向损失','X0 加横向损失','X1 无横向损失','X1 加横向损失','X1 去断面损失边','X1 替换对盘']
        methods=['ACIclean','ACI','X0clean','X0off','X0on','X1off','X1on','X1cut','X1onCF']
        a=[v(h,k).mean() for k in methods]
        bars=ax.barh(range(9),a,color=['#9eb2c6','#375779','#9eb2c6','#375779','#375779','#168477','#168477','#ad702d','#ad702d'],height=.64)
        ax.bar_label(bars,fmt='%.5f',padding=4,fontsize=9)
        ax.set_yticks(range(9),labels);ax.invert_yaxis();ax.set_xlim(0,.071)
        ax.set_title(f'断距 {h} ms',loc='left',pad=10)
        ax.spines[['top','right','left']].set_visible(False)
    fig.suptitle('错误到时窗口残差 E    /    越低越好，三个种子均值',fontsize=15)
    fig.tight_layout(pad=1.6);fig.savefig('E.png',dpi=160)
print(hs)
