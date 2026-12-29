import csv,numpy as np
rows=list(csv.DictReader(open('stages.csv')))
assert len(rows)==432
with open('stage_summary.csv','w',newline='') as f:
    out=csv.writer(f)
    names=list(rows[0])[4:]
    out.writerow(['kind','stage']+names)
    for kind in ['A2','A4']:
        for k in ['1','2','3']:
            group=[r for r in rows if r['kind']==kind and r['stage']==k]
            vals=[np.mean([float(r[n]) for r in group if r[n]]) for n in names]
            out.writerow([kind,k,*vals])
            print(kind,k,np.round(vals,4))
