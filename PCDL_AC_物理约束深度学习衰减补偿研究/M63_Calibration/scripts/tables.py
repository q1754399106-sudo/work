import csv,numpy as np
from pathlib import Path
def read(n):return list(csv.DictReader(open('results/'+n+'.csv')))
def table(rows,metrics):
    keys=list(rows[0])
    def fmt(x):
        try:return str(round(float(x),5))
        except ValueError:return x
    def line(a):return '|'+'|'.join(a)+'|'
    print(line(keys));print(line(['---']*len(keys)))
    for r in rows:print(line([fmt(r[k]) for k in keys]))
    c=next(r for r in rows if r['arm']=='cal')
    print()
    print('**反超主推 / 恶化项核查**　', '，'.join(k+' 优于 cal 的有 '+'、'.join(r['arm'] for r in rows if float(r[k])*sign>float(c[k])*sign+1e-7) for k,sign in metrics.items() if any(float(r[k])*sign>float(c[k])*sign+1e-7 for r in rows)) or '指定指标无反超', '\n')
print('# M6.3 全量主表\n\n按原始列名列出。反超为点估计，不代表统计显著。门控、变化量、交叉项、谱指标和时延仅描述。\n')
for model in ['E','F52']:
    for g in ['0','128','192','256','384','strong']:
        print('##',model,g,'\n')
        rows=[r for r in read('means') if r['model']==model and r['group']==g]
        table(rows,dict(snr=1,deep=1,tail=1,phase=-1,noise=-1,beta=-1,prefix_ms=-1))
        v={r['arm']:float(r['snr']) for r in rows}
        a=np.diff([v[k] for k in ['raw','fixed','time','adaptive','cal']])
        print('SNR 逐级变化 raw → fixed → time → adaptive → cal（dB）',np.round(a,5),'。占净变化百分比',np.round(100*a/a.sum(),2) if abs(a.sum())>1e-6 else '净变化为零，不适用','\n')
    for seed in range(61001,61004):
        print('## F11',model,seed,'\n')
        table([r for r in read('field') if r['model']==model and int(r['seed'])==seed],dict(well_L0=1,well_max_r=1,noise_proxy=-1,lat_coh_deep=1))
