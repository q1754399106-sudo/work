from tables import *
import hashlib
def check():
    for seed in SEEDS:
        rows=read(R/f'eval_{seed}.csv')
        assert len(rows)==654 and all(int(r['seed'])==seed for r in rows)
        for m in MODELS:
            assert sum(row['model']==m for row in rows)==109
        train=read(R/f'curve_{seed}.csv')
        assert len(train)==15
        for m in ('full','no_asym','pruned'):
            assert [int(x['step']) for x in train if x['variant']==m]==[1,60,120,180,240]
            assert load(seed,m)
    checks=json.loads((R/'checks.json').read_text())
    assert checks['prune_maxerr']<2e-5 and max(checks[k] for k in checks if 'nrmse' in k)<.001
    assert json.loads((R/'field_meta.json').read_text())['raw_inline_data_sha256']==json.loads((BASE/'T10_1/field_meta.json').read_text())['raw_inline_data_sha256']
    targets=[R/'summary.csv',R/'paired.csv',R/'event_pairs.csv',ROOT/'TABLES.md',ROOT/'RESULTS_ZH.md']
    before=[p.read_bytes() for p in targets]
    from report import render
    d=run()
    render(d)
    assert before==[p.read_bytes() for p in targets]
    metrics=[]
    for row in read(BASE/'T10_1/scores.csv'):
        if row['model']!='T101':continue
        r=next(v for v in read(R/f"eval_{int(float(row['seed']))}.csv") if v['section']==row['section'] and v['model']=='T101')
        for k in ['all_db','hf_db','weak_db']:
            metrics.append(abs(float(row[k])-float(r[k])))
    assert max(metrics)<.03, max(metrics)
    out={'rows':1962,'baseline_max_db_difference':max(metrics),'recomputed':True,'sha256':{}}
    for pat in ['scripts/*.py','weights/*.pt','results/*.csv','*.md','*.png']:
        for p in sorted(ROOT.glob(pat)):
            out['sha256'][p.relative_to(ROOT).as_posix()]=hashlib.sha256(p.read_bytes()).hexdigest()
    (R/'audit.json').write_text(json.dumps(out,indent=2))
    print('PASS',max(metrics))
if __name__=='__main__':check()

