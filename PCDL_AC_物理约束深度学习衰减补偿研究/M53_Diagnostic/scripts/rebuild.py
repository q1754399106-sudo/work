from pathlib import Path
import numpy as np, json, sys
from m53_datasets import array_sha256, generate_time_ood_probe_72
import datasets_multisurvey as ds
base = Path(sys.argv[1])
base.mkdir(exist_ok=True,parents=True)
cfg=json.loads(Path("config.json").read_text(encoding="utf8"))
for name,n,seed,hi in [('train',1200,2026122601,20),('val',120,2026122602,18)]:
    if (base/f"{name}_meta.json").exists(): continue
    rng=np.random.default_rng(seed)
    samples=[]
    for i in range(n):
        family=ds.SURVEY_FAMILIES[i%6]
        qa=str(rng.choice(ds.Q_ARCHETYPES,p=[.22,.28,.18,.17,.15]))
        nr=str(rng.choice(['white','colored_corr','colored_coherent'],p=[.35,.45,.20]))
        snr=float(rng.uniform(2,hi))
        refl=ds.generate_geological_reflectivity(family,nt=256,nx=128,rng=rng)
        s=ds.synthesize_section(family,qa,nr,snr,256,128,.004,125.,rng,custom_refl=refl)
        s['meta']['refl_sha256']=array_sha256(refl.astype(np.float64))
        samples.append(s)
        if i%50==0: print(name,i,flush=True)
    ds._pack_samples(samples,base,name)
    del samples
cfg.update(resolved_cache_dir=str(base),resolved_shared_data_dir=str(base),resolved_m52_cache_dir=str(base))
print(generate_time_ood_probe_72(cfg))
