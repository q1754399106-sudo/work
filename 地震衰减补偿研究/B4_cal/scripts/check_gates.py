"""Run after python scripts/eval.py --verify from B4_tuned."""
import csv, json
from pathlib import Path
from statistics import mean

weights = dict(B4=4, noOOB=0, W25=.25, W50=.5, W100=1, W200=2, S100=1)
groups = [(61001,60,'B4 W200 W100 W50 W25 noOOB'), (61011,30,'B4 W100 S100'), (61011,60,'B4 W100 S100')]
with open('scores.csv',encoding='utf-8-sig') as f:
    rows = list(csv.DictReader(f))
index = {(int(r['seed']),int(r['h']),r['arm']):r for r in rows}
assert len(index)==len(rows)==36
lines=['# B4 带外系数筛选与独立复核','',
       '各行是三个种子的均值。变化量均相对同组原版 B4，百分比按均值之比计算。筛选和复核分开统计，判定使用未舍入数值。','']
pairs=[]
passed={}
for start,h,arms in groups:
    seeds=range(start,start+3)
    lines += [f'## {start}–{start+2}，断距 {h} ms','',
        '|配置|系数|SNR (dB)|ΔSNR (dB)|峰值误差|Δ峰值 (百分点)|Δ安静区 RMS|Δ错时窗 E|Δ带外能量|未通过项|',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---|']
    base={}
    for arm in arms.split():
        for s in seeds:
            r=index[s,h,arm]
            meta=json.loads(Path(f'out/{s}_5_{h}_{arm}_30_48.json').read_text())
            assert (meta['seed'],meta['h'],meta['arm'],meta['epochs'],meta['width'],meta['snr'])==(s,h,arm,30,48,5)
            assert base.setdefault(s,(meta['hash'],meta['init'],meta['lat']))==(meta['hash'],meta['init'],meta['lat'])
            assert r['init']==meta['init'] and float(r['lat'])==meta['lat']
            if 'weights' in meta:
                assert meta['weights']==dict(data_weight=1,lam_l1=0 if arm=='S100' else .005,mu_l2=0 if arm=='S100' else .01,mu_oob=weights[arm])
            else:
                assert arm=='B4' and s<61010
            if arm!='B4':
                b=index[s,h,'B4']
                pairs.append(dict(seed=s,h=h,arm=arm,**{'delta_'+k:float(r[k])-float(b[k]) for k in ('snr','amp','quiet','E','oob')}))
        sn,amp,q,e,o=[mean(float(index[s,h,arm][k]) for s in seeds) for k in ('snr','amp','quiet','E','oob')]
        if arm=='B4': bs,ba,bq,be,bo=sn,amp,q,e,o
        fail=[name for name,bad in [('峰值',amp>ba),('RMS',q>1.05*bq),('E',e>1.05*be),('带外',o>1.5*bo),('SNR',start==61011 and sn<=bs)] if bad]
        passed[start,h,arm]=(not fail,sn,amp)
        status='基准' if arm=='B4' else '、'.join(fail) or '通过'
        lines.append(f'|{arm}|{weights[arm]}|{sn:.4f}|{sn-bs:+.4f}|{amp:.3%}|{100*(amp-ba):+.3f}|{q/bq-1:+.3%}|{e/be-1:+.3%}|{o/bo-1:+.3%}|{status}|')
    lines.append('')
assert max((v[1],a) for (s,h,a),v in passed.items() if s==61001 and v[0])[1]=='W100'
for a in ['W100','S100']:
    print(a,all(passed[61011,h,a][0] for h in (30,60)))
with open('seed_deltas.csv','w',newline='',encoding='utf-8-sig') as f:
    w=csv.DictWriter(f,fieldnames=pairs[0])
    w.writeheader()
    w.writerows(pairs)
Path('GATES.md').write_text('\n'.join(lines),encoding='utf-8')
