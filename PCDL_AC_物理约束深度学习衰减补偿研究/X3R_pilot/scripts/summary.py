import json,csv
from pathlib import Path
from statistics import mean
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False})
data=[r for path in sorted(Path('replay').glob('*.json')) for r in json.loads(path.read_text())]
assert len(data)==36
for h in [0,30,60]:
    for seed in range(61001,61004):
        a=[json.loads(p.read_text()) for p in Path('out').glob(f'{seed}_5_{h}_*.json')]
        assert len(a)==3 and len({(j['hash'],j['lat'],j['F']) for j in a})==1
        assert all(not j['metrics']['peak_pick_failed'] for j in a)
        for j in a:
            b=next(r for r in data if (r['h'],r['seed'],r['arm'])==(h,seed,j['arm']))
            assert abs(j['metrics']['snr_full']-b['snr_full'])<1e-6
with open('scores.csv','w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=data[0].keys());w.writeheader();w.writerows(data)
def vals(h,a,k):return [r[k] for r in data if r['h']==h and r['arm']==a]
def avg(h,a,k):return mean(vals(h,a,k))
def diff(h,k):return [b-a for a,b in zip(vals(h,'X3',k),vals(h,'R',k))]
lines=['# X3-R 先导实验结果','', '三个种子均值。R 为从头训练的改进模型。Frozen 为事后诊断，固定原 X3 检查点仅在推理时加偏置，无额外拟合。跨侧权重统计在真实到时附近，门控后权重为逐点乘积的均值，不能直接解释为输出能量占比。','',
'|断距 ms|方法|整窗 SNR dB ↑|错误延拓 E ↓|远区 E|峰值相对误差 ↓|断距误差 ms ↓|跨侧权重|门控后跨侧权重|','|---:|---|---:|---:|---:|---:|---:|---:|---:|']
for h in (0,30,60):
    for a in ('X1','X3','R','frozen'):
        s=f'|{h}|{a}|'
        for k in ['snr_full','E_both','E_far','peak_rel_amp_err','throw_abs_err_ms','cross','effective']:
            if not any(v is not None for v in [r.get(k) for r in data if r['h']==h and r['arm']==a]):s+='—|'
            elif k in ('cross','effective'):s+=f'{avg(h,a,k):.3%}|'
            else:s+=f'{avg(h,a,k):.6f}|'
        lines.append(s)
lines+=['','## 配对差值','', '按 61001、61002、61003 顺序列出 R 减 X3。E 差值小于零才表示改善。','']
for h in (30,60):
    d=diff(h,'E_both')
    lines.append(f'- {h} ms 的 E 差值为 '+ '、'.join(f'{x:+.6f}' for x in d)+f'，改善 {sum(x<0 for x in d)}/3。相对均值变化 {mean(d)/avg(h,"X3","E_both"):+.2%}。')
lines+=['','![配对结果](paired.png)','', '27 个检查点全部重新加载，逐个通过预测一致性、同组输入哈希及损失权重核对。所有训练组峰值拾取成功。原始输出位于 out，复算结果位于 replay，逐种子数据见 [scores.csv](scores.csv)。']
Path('RESULTS.md').write_text('\n'.join(lines),encoding='utf8')
print('\n'.join(lines))
fig,ax=plt.subplots(1,3,figsize=(12,4.3))
for i,(k,title,factor) in enumerate([('cross','跨侧注意力权重（%）',100),('effective','门控后跨侧权重（%）',100),('E_both','错误延拓 E 的配对差（乘 1000）',1000)]):
    t=ax[i]
    if i<2:
        for a,off,color in [('X3',-.18,'#375779'),('R',.18,'#118177')]:
            xs=[v+off for v in range(3)]
            bars=t.bar(xs,[avg(h,a,k)*factor for h in (0,30,60)],.34,color=color,label=a)
            t.bar_label(bars,fmt='%.2f',fontsize=9)
        t.set_xticks(range(3),['0 ms','30 ms','60 ms']);t.set_ylim(0,t.get_ylim()[1]*1.32)
        if i==0:t.legend(frameon=False,ncol=2,loc='upper right')
    else:
        t.axhline(0,color='grey',lw=1)
        for j,h in enumerate([30,60]):
            for offset,v in zip([-.12,0,.12],diff(h,k)):
                t.scatter(j+offset,v*factor,color='#b64c27' if v>0 else '#118177',s=45)
        t.set_xticks([0,1],['30 ms','60 ms']);t.set_xlim(-.5,1.5)
        t.set_xlabel('R − X3，每点一个种子，负值更好')
    t.set_title(title,fontsize=12,pad=14)
    t.spines[['top','right']].set_visible(False)
fig.suptitle('逐邻道可靠性试验   /   5 dB，48 道，30 轮',fontsize=16)
fig.tight_layout(pad=1.6)
fig.savefig('paired.png',dpi=160)

with open('RESULTS.md','a',encoding='utf8') as f: f.write(chr(10)+Path('conclusion.md').read_text(encoding='utf-8-sig'))
