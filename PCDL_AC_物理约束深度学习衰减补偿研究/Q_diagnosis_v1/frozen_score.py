"""Standalone scoring against frozen v1 sections. Only NumPy is required."""
from pathlib import Path
import csv
import hashlib
import argparse
import numpy as np

ROOT=Path(__file__).resolve().parent


def load_case(name):
    d=np.load(ROOT/name/'section.npz')
    with (ROOT/'sha256.csv').open() as f:
        for r in csv.DictReader(f):
            if r['section']==name:
                digest=hashlib.sha256(d[r['field']].tobytes()).hexdigest()
                if digest!=r['sha256_raw_float64']:
                    raise ValueError('Section checksum failed')
    return d


def masks(d):
    t,x=d['time_s'],d['distance_km']
    regions={'all':np.ones_like(d['reference'],dtype=bool)}
    for label,sel in [('shallow',t<.3),('middle',(t>=.3)&(t<.7)),('deep',t>=.7)]:
        regions[label]=np.broadcast_to(sel[:,None],regions['all'].shape)
    if 'horizon_s' in d:
        regions['wedge']=(x[None,:]<3.2)&(abs(t[:,None]-d['horizon_s'][5])<.043)
        fault=np.zeros_like(d['reference'],dtype=bool)
        for h,xf in zip(d['horizon_s'],d['fault_x_km']):
            if np.isfinite(xf):
                fault|=(abs(x[None]-xf)<=.075)&(abs(t[:,None]-h)<.028)
        regions['fault']=fault
    return regions


def assess(d,prediction):
    ref=d['reference']
    if prediction.shape!=ref.shape or not np.isfinite(prediction).all() or np.iscomplexobj(prediction):
        raise ValueError('Expected finite real array [501,481]')
    for region,mask in masks(d).items():
        a,b=ref[mask],prediction[mask].astype(float)
        err=np.linalg.norm(a-b)
        yield region,20*np.log10(np.linalg.norm(a)/err) if err else np.inf, np.corrcoef(a,b)[0,1] if b.std() else np.nan,np.linalg.norm(b)/np.linalg.norm(a)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('section',choices=['control','marmousi'])
    p.add_argument('prediction',help='Full unscaled output .npy file')
    args=p.parse_args()
    print('region,snr_db,correlation,norm_ratio')
    for row in assess(load_case(args.section),np.load(args.prediction)):
        print(*row,sep=',')
