from report103 import *
import json,hashlib
def verify():
    raw=read(R/'paired_raw.csv')
    assert len(raw)==636 and len(set((r['section'],r['case'],r['seed'],r['model']) for r in raw))==636
    decisions=read(R/'decisions.csv')
    assert len(decisions)==67
    for file,count in [('independent',480),('stress',60),('coverage',480)]:
        assert len(read(R/(file+'.csv')))==count
    assert all(int(x['active']) for x in read(R/'coverage.csv'))
    old=read(PREV/'summary.csv')
    targets=[HOME/'RESULTS_ZH.md',R/'summary.csv',R/'rates.csv',R/'events.csv']
    check=[p.read_bytes() for p in targets]
    d=build()
    assert check==[p.read_bytes() for p in targets]
    delta=[]
    for item in old:
        key=(item['section'],'T101',item['metric'])
        if item['model']=='T101' and key in d and key[2].endswith('_db'):
            delta.append(abs(d[key].mean()-float(item['mean'])))
    assert max(delta)<.03
    for s in ('control','marmousi','viking_white','viking_ar','repeat_white','repeat_native','field_50'):
        for key in d:
            if key[:2]==(s,'full'):
                assert np.array_equal(d[key],d[s,'T101',key[2]])
    assert json.loads((R/'field_meta.json').read_text())['raw_inline_data_sha256']==json.loads((HOME.parent/'baseline/T10_1/field_meta.json').read_text())['raw_inline_data_sha256']
    files=[p for folder in [HOME/'scripts',R,HOME] for p in folder.glob('*') if p.suffix in ['.py','.csv','.png','.md']]
    audit=dict(rows=len(raw),max_baseline_db_difference=max(delta),sha256={p.relative_to(HOME).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    (R/'audit.json').write_text(json.dumps(audit,indent=2))
    print('PASS',len(raw),max(delta))
if __name__=='__main__':verify()
