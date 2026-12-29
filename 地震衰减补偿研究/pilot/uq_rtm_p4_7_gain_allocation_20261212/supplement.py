"""Descriptive replay only; no alteration of frozen endpoints."""
from run import *
D=Path(sys.argv[1])
rng=np.random.default_rng(471202)
out=[]
for spec in E.spec_rows(False):
 d,p,o=simulate(spec,1600,rng)
 for sc in (M.SCENARIOS if spec[0]=='main' else []):M.external(d,sc,rng)
for kind in ['mix','drift','jump']:
 parts,ix=data_mix(4000 if kind=='mix' else 800,kind,rng)
 check=np.load(D/('design_'+kind+'.npz'))
 np.testing.assert_array_equal(ix,check['ix'])
 X=np.vstack([extract(p,o)[0] for d,p,o in parts])[ix]
 np.testing.assert_array_equal(X,check['features'])
 A=allocate(X,20,.25,np.random.default_rng(471299))
 stored=np.load(D/(kind+'.npz'))
 for k in ['batch','adapt','replay']:np.testing.assert_array_equal(A[k],stored[k][:,3])
 methods=[M.evaluate(d,p,o,False,False)[0] for d,p,o in parts]
 Z={k:np.vstack([m[k] for m in methods])[ix] for k in methods[0]}
 np.testing.assert_allclose(Z['risk_partial'][:,0],stored['risk'][:,0],rtol=0,atol=1e-12)
 for k in ['batch','adapt','noise','spread','shuffle']:
  z=Z['risk_partial'].copy();a=stored[k]
  z[:,0]=a[:,0];z[:,1]=a[:,3]>0;z[:,3]=a[:,1];z[:,6]=a[:,3]
  w=X[:,12:];z[:,7]=10*np.log10((w*np.exp(2*X[:,3:12]*a[:,3,None])).sum(1)/w.sum(1))
  Z[k]=z
 np.savez_compressed(D/('supp_'+kind+'.npz'),**Z)
 for r in E.summary_rows(dict(case=kind),Z):
  r={k:v for k,v in r.items() if not k.endswith(('_low','_high','_se'))}
  r['severe_ids']=' '.join(map(str,np.where(Z[r['method']][:,0]-Z['R0'][:,0]>.1)[0]))
  out.append(r)
 print(kind,'matched',len(ix),flush=True)
E.csv_rows(D/'supplement.csv',out)
