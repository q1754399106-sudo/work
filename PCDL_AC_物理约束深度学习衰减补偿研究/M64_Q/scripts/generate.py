from m53_models import build_m53_model
import datasets_multisurvey as ds
import numpy as np,json,hashlib
from pathlib import Path
def h(x):return hashlib.sha256(str(x.shape).encode()+str(x.dtype).encode()+x.tobytes()).hexdigest()
old=set()
for root in ['M53_run27','M54_run','M55_run','M56_run']:
    for p in Path('D:/'+root).rglob('*_meta.json'):
        for a in json.loads(p.read_text(encoding='utf-8-sig')):
            if 'refl_sha256' in a:old.add(a['refl_sha256'])
old.update(r['refl_sha256'] for r in json.load(open('../M61_Frozen/data/test_meta.json')))
old.update(r['refl_sha256'] for r in json.load(open('../M62_Adaptive/data/test_meta.json')))
old.update(r['refl_sha256'] for r in json.load(open('../M63_Calibration/data/test_meta.json')))
Path('data/history.json').write_text(json.dumps(sorted(old)))
print('prior hashes',len(old))
rng=np.random.default_rng(64291201)
rows=[];seen=set()
for start in [0,64,96]:
    for regime in range(4):
        for j,f in enumerate(ds.SURVEY_FAMILIES*2):
            q='GasChimneyAnomaly' if regime==2 else str(rng.choice(ds.Q_ARCHETYPES,p=[.22,.28,.18,.17,.15]))
            noise='white' if not regime else ('colored_coherent' if j%3==0 else 'colored_corr')
            snr=rng.uniform(*[(5,15),(5,15),(5,14),(0,5)][regime])
            ref=ds.generate_geological_reflectivity(f,416,128,rng).astype(np.float64)
            key=h(ref)
            assert key not in old|seen
            seen.add(key)
            r=ds.synthesize_section(f,q,noise,snr,416,128,.004,125.,rng,custom_refl=ref)
            r['meta'].update(start=start,regime=regime,parent=len(rows),refl_sha256=key)
            rows.append(r)
    print('offset',start,len(rows))
ds._pack_samples(rows,Path('data'),'test')



