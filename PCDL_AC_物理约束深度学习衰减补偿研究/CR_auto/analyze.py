import numpy as np,csv
from pathlib import Path
p=Path(__file__).resolve().parent
def read(name):
    return [{k:v if k in ['case','model'] or v=='' else float(v) for k,v in r.items()} for r in csv.DictReader(open(p/name))]
def save(name,rs):
    with open(p/name,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
rows=read('results.csv')
def vals(g,m,key):
    return np.array([r[key] for r in rows if r['model']==m and (r['case'].startswith(g) or g=='all' and len(r['case'])==2)])
def main():
    assert len(rows)==232
    out=[];pairs=[]
    for g in ['Q','N','W','all','rep']:
        for m in ['I','AutoLag','AutoFull','Known']+([] if g=='rep' else ['Full','Lag']):
            out.append(dict(group=g,model=m,**{k:vals(g,m,k).mean() for k in ['Q','bias','mae','SNR','deep','phase']}))
            if m=='AutoFull':continue
            d=dict(group=g,vs=m)
            for key in ['mae','SNR']:
                v=vals(g,'AutoFull',key)-vals(g,m,key)
                lo,hi=np.percentile(np.random.default_rng(711).choice(v,(20000,len(v))).mean(1),[2.5,97.5])
                d.update({key:v.mean(),key+'lo':lo,key+'hi':hi,key+'wins':int(sum(v<-.001 if key=='mae' else v>.001))})
            pairs.append(d)
    save('summary.csv',out);save('paired.csv',pairs)
    for r in out:
        if r['group']=='all' or r['model'] in ('AutoFull','I'):print(r['group'],r['model'],*[round(r[k],3) for k in ['mae','SNR','deep','phase']])
    for r in pairs:
        if r['group']=='all' and r['vs'] in ('I','Full'):print(r)
    for key in ['Q','SNR','I']:
        v=vals('rep','AutoFull',key);print(key,v.mean(),v.std(ddof=1),v.min(),v.max())
    for r in rows+read('sweep.csv'):
        case=r.get('case','sweep'+str(int(r['true'])))
        x=np.load(p.parent/'A81_QBias/data'/f'{case}.npz')['x'] if len(case)==2 else np.load(p.parent/'Section_v1'/('control' if case=='control' else 'marmousi')/'section.npz')['reference']
        z=np.load(p/'out'/f"{case}_{r['model']}.npy")
        assert abs(20*np.log10(np.linalg.norm(x)/np.linalg.norm(x-z))-r['SNR'])<1e-6
        if r['model'].startswith('Auto'):
            assert abs(sum(r[k] for k in ['I','Lag','Full'])-1)<1e-8
    print('audit passed')
if __name__=='__main__':main()
