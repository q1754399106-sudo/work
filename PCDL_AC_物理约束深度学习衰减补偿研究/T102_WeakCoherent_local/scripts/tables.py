from blind_data import injections
from model102 import *
from assess101 import norm,spectrum
from collections import defaultdict
import csv,json
from scipy.stats import wilcoxon
MODELS=('T10','T101','pruned','no_asym','full','no_hardguard')
def read(file):
    with file.open() as fp:return list(csv.DictReader(fp))
def write(file,rows):
    with file.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=dict.fromkeys(k for r in rows for k in r))
        w.writeheader()
        w.writerows(rows)
def run():
    data=[row for s in SEEDS for row in read(R/f'eval_{s}.csv')]
    dims=['section','case','seed','model']
    assert len(data)==len({tuple(r[k] for k in dims) for r in data})
    rows=[]
    gain={}
    for i in range(12):
        t,d=injections(i)
        gain[i]=norm(spectrum(t))/norm(spectrum(d))
    for r in data:
        a={k:float(v) for k,v in r.items() if v and k not in dims}
        assert np.isfinite(list(a.values())).all()
        if r['section'].startswith('new_ar_'):
            a['false_vs_event']=a['null_error']*gain[int(r['case'])]/float(r['section'].split('_')[-1])
        rows.append((r['section'],r['model'],r['case'],r['seed'],a))
        if r['section'].startswith('fault_'):rows.append(('BlindFault',r['model'],r['case'],r['seed']+r['section'],a))
    grouped=defaultdict(lambda:defaultdict(list))
    for sec,m,i,s,v in rows:
        for k,x in v.items():grouped[sec,m,k][i].append(x)
    mid={k:np.array([np.mean(x) for _,x in sorted(d.items(),key=lambda v:int(v[0]))]) for k,d in grouped.items()}
    packed=[]
    comp=[]
    for sec,m,k in sorted(mid):
        x=mid[sec,m,k]
        packed.append(dict(section=sec,model=m,metric=k,n=len(x),mean=x.mean(),sd_cases=x.std(ddof=1) if len(x)>1 else ''))
        if m in ('full','no_hardguard'):
            for b in MODELS:
                if b==m:continue
                d=x-mid[sec,b,k]
                p=wilcoxon(d).pvalue if len(d)>1 and d.any() else ''
                comp.append(dict(section=sec,model=m,vs=b,metric=k,delta=d.mean(),positive=int((d>0).sum()),n=len(d),p=p))
    write(R/'summary.csv',packed)
    write(R/'paired.csv',comp)
    write(R/'event_pairs.csv',[dict(event=i,model=m,**{k:mid['new_ar_0.5',m,k][i] for k in ['response','null_ratio','false_vs_event','response_error']}) for i in range(12) for m in MODELS])
    txt=['# T10.2 全量指标均值','', '先在同一案例内平均种子，再对案例等权平均。BlindFault 按地质模型合并三种噪声。逐种子记录见 results/eval_*.csv，配对差见 results/paired.csv。','']
    for sec in sorted(set(k[0] for k in mid)):
        txt.extend([f'## {sec}','','|指标|'+'|'.join(MODELS)+'|','|---|'+'---:|'*6])
        for k in sorted(t for s,m,t in mid if m=='T101' and s==sec):
            txt.append('|'+k+'|'+'|'.join(f'{mid[sec,m,k].mean():.6g}' for m in MODELS)+'|')
        txt.append('')
    (ROOT/'TABLES.md').write_text('\n'.join(txt),encoding='utf8')
    return mid
if __name__=='__main__':run()

