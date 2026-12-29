from pathlib import Path
import csv,json,statistics,os
os.chdir(Path(__file__).resolve().parent)
orig=Path('../M6_PhysicsCoupled/results')
def hist(p):return json.loads(p.read_text())['history']
def best(h):return min(h,key=lambda r:r['val'])
def read(name):
    with open('results/'+name+'_dev.csv') as f:return list(csv.DictReader(f))
metrics='snr_full snr_deep SSIM beta_rmse q_mape_pct tstar_rmse_ms phase rel hf_rel noise physics'.split()
rows=[]
lines=['# M6 最优轮与末轮对比','','在 dev 开发集上逐剖面配对，差值为第 22 轮减去验证集联合损失最低轮。SNR、SSIM 越大越好，β RMSE 越小越好。原训练仅保存最佳权重。若两轮不同，表中测试值均取自同一次重跑，原轮次另列。相同轮次直接复用同一权重。','','| 模型与种子 | 原最优轮 | 评估最优轮 | 最优 SNR (dB) | 末轮 SNR (dB) | ΔSNR (dB) | ΔSSIM | Δβ RMSE |','|---|---:|---:|---:|---:|---:|---:|---:|']
for p in sorted(orig.glob('dev_M*.json')):
    n=p.stem
    h=hist(p)
    b=best(h)['epoch']
    if not Path('results/'+n+'_dev.csv').exists():
        lines.append(f'| {n[4:]} | {b} | 待评估 | — | — | — | — | — |')
        continue
    r=hist(Path('results')/p.name) if b!=22 else h
    a=read(n)
    z=read(n.replace('dev_','last_')) if b!=22 else a
    assert [x['idx'] for x in a]==[x['idx'] for x in z] and len(a)==len(json.loads(Path('../M6_PhysicsCoupled/data/dev_meta.json').read_text()))
    row=dict(model=n[4:],original_epoch=b,best_epoch=best(r)['epoch'],last_epoch=22,N=len(a),max_val_curve_diff=max(abs(x['val']-y['val']) for x,y in zip(h,r)))
    for m in metrics:
        x,y=[statistics.mean(float(t[m]) for t in data) for data in [a,z]]
        row['best_'+m]=x
        row['last_'+m]=y
        row['delta_'+m]=y-x
    rows.append(row)
    lines.append('| {model} | {original_epoch} | {best_epoch} | {best_snr_full:.5f} | {last_snr_full:.5f} | {delta_snr_full:+.5f} | {delta_SSIM:+.6f} | {delta_beta_rmse:+.6f} |'.format(**row))
lines+=['',f'已评估 {len(rows)}/12 组。每组按剖面等权平均。CSV 中 max_val_curve_diff 为重跑与原训练各轮验证损失的最大绝对差。','']
for model in ['M2_base','M2_full','M4_base','M4_full']:
    g=[r for r in rows if r['model'].startswith(model)]
    if len(g)==3:
        lines.append(f"- {model} 三种子平均 ΔSNR 为 {statistics.mean(x['delta_snr_full'] for x in g):+.5f} dB，平均 ΔSSIM 为 {statistics.mean(x['delta_SSIM'] for x in g):+.6f}。")
if rows:
    with open('comparison.csv','w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
Path('comparison.md').write_text('\n'.join(lines),encoding='utf8')
