from model103 import *
from itertools import chain
def read(p):
    with p.open() as fp:return list(csv.DictReader(fp))
def evaluate(synthetic=False):
    index={(r['section'],int(r['case']),int(r['seed'])):r for r in read(CACHE/'index.csv')}
    rows=[]
    diag=[]
    mid={}
    null={}
    for name,i,y,t,d,q in chain(cases(),[] if synthetic else volve()):
        support=float(index[name,i,91]['support'])
        proposal,meta=plan(y,q,support)
        diag.append(dict(section=name,case=i,support=support,**meta))
        if d is None and t is not None and not name.startswith('repeat'):
            reg=(*edge_masks(t),*weak_areas(t))
        for s in SEEDS:
            check=index[name,i,s]
            b=np.load(cache_path(name,i,s))
            assert input_hash(b)==check['pred_hash'] and input_hash(y)==check['obs_hash']
            assert abs(float(check['support'])-support)<1.e-5
            for m in ['T101','reject','direct','full']:
                z=b if m=='T101' else correct(b,proposal,meta,m)
                assert np.isfinite(z).all()
                key=dict(section=name,case=i,seed=s,model=m)
                if d is not None:
                    tag=name.rsplit('_',1)[0]
                    if not np.any(d):
                        null[tag,i,s,m]=z
                        continue
                    base=null[tag,i,s,m]
                    sig=spectrum(d)
                    diff=spectrum(z-base)
                    metrics=dict(response=np.vdot(sig,diff).real/norm(sig)**2,
                        response_error=norm(diff-sig)/norm(sig),null_ratio=norm(spectrum(base))/norm(spectrum(t)),
                        false_vs_event=norm(spectrum(base-t))/norm(sig),**scores(t+d,z))
                    if name=='held_ar_0.65' and s==91 and m in ['T101','full']:
                        np.savez(RESULT/(m+'_example.npz'),event=d,diff=z-base,background=base-t)
                elif name.startswith('field_'):
                    if q[0]==50:mid[m,s]=z
                    metrics=dict(rms_gain=norm(z)/norm(y),late_hf_gain=norm(spectrum(z))/norm(spectrum(y)),
                        residual=norm(op(q)@z-y)/norm(y),relative_to_Q50=norm(z-mid[m,s])/norm(mid[m,s]))
                elif name.startswith('repeat'):
                    metrics=scores(t,z)
                else:
                    metrics=score_one(name,t,s,m,z,reg)
                    for col in ['section','model','seed']:metrics.pop(col)
                assert np.isfinite(list(metrics.values())).all()
                rows.append(dict(**key,**metrics))
        if not name.startswith('new'):print(name,meta,flush=True)
    save(RESULT/'paired_raw.csv',rows)
    save(RESULT/'decisions.csv',diag)
if __name__=='__main__':evaluate('--synthetic' in sys.argv)

