"""Amplitude and correlation of the original weak masks. Audit each output against saved metrics."""
from pathlib import Path
import csv
import numpy as np
from scipy.ndimage import uniform_filter1d
here=Path(__file__).resolve().parent
rows=[]
for section in ['control','marmousi']:
    d=np.load(here.parent/'Section_v1'/section/'section.npz')
    ref=d['reference']
    rms=np.sqrt(np.maximum(0,uniform_filter1d(ref**2,21,axis=0,mode='reflect')))
    active=(d['time_s'][:,None]>=.7)&(rms>=.1*np.sqrt(np.mean(ref[350:]**2)))
    mask=active&(rms<=np.median(rms[active]))
    with (here/section/'scores.csv').open() as f:
        for row in csv.DictReader(f):
            k=row['model']
            if k not in ('T93','T10'):
                continue
            path=here if k=='T10' else here.parent/'T9_3'
            z=np.load(path/section/(k+'_'+row['seed']+'.npy'))
            u,v=ref[mask],z[mask].astype(float)
            db=20*np.log10(np.linalg.norm(u)/np.linalg.norm(v-u))
            assert abs(db-float(row['weak_db']))<.0001
            rows.append([section,k,row['seed'],db,np.linalg.norm(v)/np.linalg.norm(u),np.corrcoef(u,v)[0,1]])
    for key in ['T93','T10']:
        print(section,key,np.mean([r[3:] for r in rows if r[:2]==[section,key]],0))
with (here/'weak_amplitude.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['section','model','seed','weak_db','weak_norm','weak_cc'])
    w.writerows(rows)
