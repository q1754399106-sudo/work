from pathlib import Path
import numpy as np, csv,json,hashlib,sys
D=Path(sys.argv[1])
def read(name):
 return list(csv.DictReader((D/(name+'.csv')).open()))
def write(name,rows):
 with (D/(name+'.csv')).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def close(a,b):np.testing.assert_allclose(a,float(b),atol=1e-11,rtol=0)
def tail(a):return np.sort(a)[-int(np.ceil(len(a)/10)):].mean()
F=json.load(open('freeze.json'))
for k,v in F['local'].items():assert hashlib.sha256(Path(k).read_bytes()).hexdigest()==v
S=read('summary');Q=read('diagnostics');P=read('paired')
fail={(r['case'],r['method']):list(map(int,r['ids'].split())) for r in read('failures')}
src=[];maxdiff=0;replay=0;records=0
for case in sorted({r['case'] for r in S}):
 with np.load(D/('raw_'+case+'.npz')) as z:
  base=z['R0'][:,0]
  assert len(base)==1600
  for r in [r for r in S if r['case']==case]:
   k=r['method'];a=z[k];d=a[:,0]-base
   assert np.isfinite(a[:,:4]).all()
   close(a[:,0].mean(),r['mean_l2']);close(tail(d),r['tail10_delta_r0'])
   assert np.where(d>.1)[0].tolist()==fail.get((case,k),[])
   records+=len(a)
  for k in ['batch','adapt']:
   diff=(z[k][:,7]-z['risk_partial'][:,7]).reshape(-1,20).mean(1)
   maxdiff=max(maxdiff,abs(diff).max())
  if '__' in case:
   np.testing.assert_array_equal(base,np.load(D/('raw_'+case.split('__')[0]+'.npz'))['R0'][:,0])
   with np.load(D/('register_'+case+'.npz')) as t:
    src.append(dict(case=case,attested=t['anchor'].sum(),conflict=t['conflict'].sum(),injected=t['altered'].sum(),missing=(~np.isfinite(t['values'])).sum(),opens=z['adapt'][:,1].sum(),observed_loss_if_blocked=(base-z['adapt'][:,0]).mean(),foregone_improvements=np.maximum(base-z['adapt'][:,0],0).mean(),avoided_damage=np.maximum(z['adapt'][:,0]-base,0).mean()))
   for k in ['inconsistent','missing']:np.testing.assert_array_equal(z[k][:,0],base)
assert len(src)==98 and maxdiff<1e-8
write('source_audit',src)
for case in sorted({r['case'] for r in Q}):
 with np.load(D/(case+'.npz')) as z:
  replay=max(replay,np.max(abs(z['replay'][:,3]-z['risk'][:,3])))
  for r in [r for r in Q if r['case']==case]:
   a=z[r['method']];a=a[np.isfinite(a[:,0])]
   close(len(a),r['n'])
   if len(a):close(a[:,0].mean(),r['mean']);close(tail(a[:,0]-a[:,2]),r['tail'])
  def stat(a):
   l,g,b=a[:,:3].T
   return dict(loss=l.mean(),gain=g.mean(),tail=tail(l-b),severe=((l-b)>.1).mean(),worse=((l-b)>1e-12).mean())
  for r in [r for r in P if r['case']==case]:
   k=r['metric'];close(stat(z[r['method']])[k]-stat(z[r['ref']])[k],r['delta'])
assert len(P)==160
p=[r for r in P if r['method']=='adapt' and r['ref'] in ('risk','batch')]
violations=[]
for r in p:
 key=r['metric']; h=float(r['high'])
 if (key=='gain' and (float(r['low'])<-.1 or h>.1 or r['same']!='True')) or (key=='loss' and r['case']=='delay' and h>.001) or (key in ['tail','severe'] and h>.005):violations.append(r)
print('summary',len(S),'records',records,'source',len(src),'diagnostics',len(Q),'paired',len(P),'max budget error',maxdiff,'max replay alpha error',replay)
for r in violations:print('FAIL',r)
print('mix',[r for r in p if r['case']=='mix' and r['metric']=='loss'])
for r in Q:
 if r['method'] in ['adapt','batch','risk'] and r['case'] in ['delay','mix','wide','high_noise','wide_spread','jump','drift']:print(*(r[k] for k in ['case','method','mean','tail','worse','severe','worst']))

