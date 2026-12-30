import csv,numpy as np
from pathlib import Path
p=Path(__file__).resolve().parent
def save(name,v):
    with open(p/name,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=v[0]);w.writeheader();w.writerows(v)
data={}
for r in csv.DictReader(open(p/'scores.csv')):
    data[r['case'],r['model'],int(r['f'])]={k:float(v) for k,v in r.items() if k not in ['case','model']}
groups={g:[g+str(j) for j in range(10)] for g in ['Q','N','W','PI','PLag']}
groups.update(control=['control'],marmousi=['marmousi'],QN=groups['Q']+groups['N'],all30=groups['Q']+groups['N']+groups['W'])
def get(g,m,f,k):
    return np.array([data[tag,m,int(data[tag,m,30]['truef']) if f=='matched' else f][k] for tag in groups[g]])
def ci(v):
    a=np.random.default_rng(926).choice(v,(20000,len(v))).mean(1)
    return np.percentile(a,[2.5,97.5])
models=['I','D','Full','Lag']
def main():
    assert len(data)==452
    result=[];pairs=[]
    for g in groups:
        for m in (['I','Lag'] if g.startswith('P') else models):
            for f in ([30] if g.startswith('P') else [27,30,33,'matched']):
                row=dict(group=g,model=m,f=f,n=len(groups[g]))
                for k in ['Q','bias','mae','SNR','deep','phase']:
                    row[k]=get(g,m,f,k).mean()
                row['upper']=sum(get(g,m,f,'Q')>149.99)
                result.append(row)
                if len(groups[g])==1:continue
                for base,bf in ([('I',30)]+([('D',30)] if m=='Full' else []) if f==30 else [(m,30)]):
                    pair=dict(group=g,model=m,f=f,base=base,base_f=bf)
                    for k in ['mae','SNR']:
                        v=get(g,m,f,k)-get(g,base,bf,k)
                        pair[k]=v.mean();pair[k+'lo'],pair[k+'hi']=ci(v)
                        pair[k+'wins']=int(sum(v>1e-5 if k=='SNR' else v< -1e-5))
                    pairs.append(pair)
    save('summary.csv',result);save('paired.csv',pairs)
    for r in result:
        if r['group'] in ('Q','N','W','all30','PLag','PI','QN') and (r['f']==30 or r['group']=='QN' and r['model']=='I' or r['f']=='matched' and r['group']=='W'):
            print(r['group'],r['model'],r['f'],*(round(r[k],3) for k in ['mae','SNR','bias','upper']))
if __name__=='__main__':main()
