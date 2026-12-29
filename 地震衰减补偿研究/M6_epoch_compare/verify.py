from pathlib import Path
import csv,statistics as st,os
os.chdir(Path(__file__).resolve().parent)
rows=list(csv.DictReader(open('comparison.csv',encoding='utf-8-sig')))
assert len(rows)==12
ms=['snr_full','SSIM','beta_rmse','q_mape_pct','tstar_rmse_ms','snr_deep','phase','rel','hf_rel','noise','physics']
for r in rows:
    n='dev_'+r['model']+'_dev.csv'
    a=list(csv.DictReader(open('../M6_PhysicsCoupled/results/'+n)))
    b=list(csv.DictReader(open('results/'+n)))
    assert len(a)==len(b)==240 and all(x['idx']==y['idx'] and x['parent']==y['parent'] for x,y in zip(a,b))
    for m in ms:
        r['original_best_'+m]=st.mean(float(x[m]) for x in a)
        if r['original_epoch']=='22':assert abs(float(r['best_'+m])-r['original_best_'+m])<1e-5
def write(name,rr):
    with open(name+'.csv','w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rr[0]))
        w.writeheader();w.writerows(rr)
write('verified',rows)
s=['# M6 选轮对开发集表现的影响','','每组 3 个种子，每个种子 240 张剖面。先对剖面求均值，再对种子等权平均。差值为末轮减去验证损失最低轮。SNR 越高越好，β RMSE 越低越好。','','| 模型 | 配对最优 SNR | 末轮 SNR | ΔSNR (dB) | ΔSSIM | Δβ RMSE | ΔQ MAPE (百分点) |','|---|---:|---:|---:|---:|---:|---:|']
groups=[]
for model in sorted(set(r['model'][:-6] for r in rows)):
    rr=[r for r in rows if r['model'].startswith(model)]
    assert len(rr)==3
    g=dict(model=model)
    for k in rr[0]:
        if k.startswith(('original_best_','best_','last_','delta_')) and not k.endswith('epoch'):g[k]=st.mean(float(r[k]) for r in rr)
    groups.append(g)
    s.append('| {model} | {best_snr_full:.5f} | {last_snr_full:.5f} | {delta_snr_full:+.5f} | {delta_SSIM:+.6f} | {delta_beta_rmse:+.6f} | {delta_q_mape_pct:+.5f} |'.format(**g))
write('means',groups)
s+=['','## 原始记录与复跑','','原训练有 8 组在第 22 轮取得最低验证损失，直接复用该权重。其余 4 组没有保存末轮权重，按原配置和种子重跑。下表的差值仅在同一次重跑内计算。原始最优 SNR 用于检查复现偏差，不能与复跑末轮直接配对。所有 SNR 单位均为 dB。','','| 模型与种子 | 原最优轮 | 原最优 SNR | 复跑最优轮 | 复跑最优 SNR | 复跑末轮 SNR | ΔSNR |','|---|---:|---:|---:|---:|---:|---:|']
for r in rows:
    if r['original_epoch']!='22':
        s.append('| {} | {} | {:.5f} | {} | {:.5f} | {:.5f} | {:+.5f} |'.format(r['model'],r['original_epoch'],r['original_best_snr_full'],r['best_epoch'],float(r['best_snr_full']),float(r['last_snr_full']),float(r['delta_snr_full'])))
s+=['','本表使用 dev 开发集，未使用独立确认集。正式汇报沿用验证损失最低轮，末轮用于检查结果对选轮的敏感性。']
Path('report.md').write_text('\n'.join(s),encoding='utf8')
print('\n'.join(s))
