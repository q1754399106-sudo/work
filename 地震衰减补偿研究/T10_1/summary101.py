from assess101 import *
def seeds(prefix):
    return sum([read(OUT/f'{prefix}_{i}.csv') for i in SEEDS],[])
def export(name,rows,keys=('section','model')):
    assert all(np.isfinite(v) for r in rows for v in r.values() if not isinstance(v,str))
    assert len(rows)==len({tuple(r.get(k) for k in (*keys,'seed','trial')) for r in rows})
    save(name,rows)
    save(name+'_summary',summarize(rows,list(keys)))
def old(name):
    return [r for r in read(VAL/(name+'.csv')) if r['model']=='T10']
def table():
    std=old('standard')+[r for r in old('external') if r['section'].startswith('viking')]
    std+=seeds('sections_T101')+seeds('sections_no_weak')
    assert len(std)==42
    export('scores',std)
    ref=read(VAL/'field.csv')
    for r in ref:r['section'],r['model']=r['model'],'T10'
    export('field',ref+seeds('field'))
    export('repeat',[r for r in read(VAL/'repeat.csv') if r['model'] in ('input','T10')]+seeds('repeat'))
    export('noise',seeds('noise'))
    probe_rows=[r for r in read(OUT.parent/'T10/probe.csv') if r['model']=='T10']+seeds('packet_T101')+seeds('packet_no_weak')
    export('packets',probe_rows,['model'])
    def mat(model):
        return np.array([r['weak_db'] for r in sorted(probe_rows,key=lambda r:(r['seed'],r['trial'])) if r['model']==model]).reshape(3,24)
    ci=[]
    for k in ['T10','no_weak']:
        delta=(mat('T101')-mat(k)).mean(0)
        lo,hi=np.quantile(np.random.default_rng(928).choice(delta,(10000,24)).mean(1),[.025,.975])
        ci.append(dict(baseline=k,mean=delta.mean(),low=lo,high=hi,wins=int((delta>0).sum())))
    save('weak_ci',ci)
    if (OUT/'paired_93.csv').exists() and (OUT/'paired_92.csv').exists() and (OUT/'paired_91.csv').exists():
        paired=[r for r in read(OUT.parent/'T10/paired.csv') if r['model']=='T10']+seeds('paired')
        # Noise category is another grouping variable.
        for r in paired:r['section']+='_'+r.pop('noise')
        export('paired',paired)
if __name__=='__main__':table()
