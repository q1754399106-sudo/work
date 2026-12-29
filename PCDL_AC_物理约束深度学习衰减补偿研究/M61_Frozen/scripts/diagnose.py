import csv,numpy as np,json
from pathlib import Path
r=Path('results')
out=[]
for s in [61001,61002,61003]:
    rows=list(csv.DictReader(open(r/f'{s}.csv')))
    for k in ['raw','equiv']:
        L=[v for v in rows if v['model']=='E' and v['arm']==k and v['start']=='64']
        print(s,k,[a['parent'] for a in sorted(L,key=lambda u:float(u['snr']))[:3]])
    for g in range(4):
        for k in ['raw','constant','first','equiv','history','outside']:
            a=[v for v in rows if v['model']=='E' and v['arm']==k and v['start']=='64' and int(v['regime'])==g]
            out.append([s,g,k,*np.mean([[float(v[j]) for j in ('snr','noise','phase')] for v in a],axis=0)])
with open(r/'regimes.csv','w',newline='') as f:
    w=csv.writer(f);w.writerow(['seed','regime','arm','snr','noise','phase']);w.writerows(out)
for g in range(4):
    for k in ['raw','equiv']:
        print(g,k,np.mean([v[3:] for v in out if v[1:3]==[g,k]],axis=0))
