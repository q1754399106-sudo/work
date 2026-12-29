from core import *
import hashlib,platform,ast
P=Path
def hashes():
 h=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
 return dict(local={k:h(P(k)) for k in ['core.py','run.py','dev.log','PLAN.md','audit.log','fixtures.py','check47.m']},deps=E.files_to_freeze(),python=sys.version,numpy=np.__version__,os=platform.platform(),binary=h(P(sys.executable)))
def audit():
 rng=np.random.default_rng(471203)
 d,p,o=simulate(E.spec_rows(False)[5],40,rng)
 x=extract(p,o)[0]
 assert E.hidden_check(d,p,o)
 alt=dict(d,truth=d['truth']*0,obs=d['obs']*5,case=rng.permutation(40),center=d['center']+1)
 np.testing.assert_array_equal(extract(prep(alt,p.grid),o)[0],x)
 ix=rng.permutation(40)
 f=lambda y:allocate(y,40,.25,rng)
 np.testing.assert_allclose(f(x)['adapt'][ix],f(x[ix])['adapt'],atol=1e-9,rtol=0)
 for fn in [extract,allocate,M.decide,M.fraction]:
  code=inspect.getsource(fn)
  assert not any(t in code for t in ['truth','holdout','case','regime','obs[','sensor_noise','filename'])
  print(fn.__name__,sorted({n.id for n in ast.walk(ast.parse(code)) if isinstance(n,ast.Name)}))
 print('hidden, labels, within-batch permutation PASS',E.counterexample())
def data_mix(n,kind,rng):
 parts=[];order=[]
 for j in range(n//20):
  for k in range(4):
   u=rng.random() if kind=='mix' else ((j+.5)/(n//20) if kind=='drift' else float(k>=2))
   g=M.Grid(int(rng.choice([9,11,12,13])),34)
   parts.append(simulate((0,0,'delay',g,rng.uniform(-.003,.003),.035+.15*u**2,rng.uniform(.05,.59),0),5,rng))
  order.extend(20*j+(rng.permutation(20) if kind!='jump' else np.arange(20)))
 return parts,np.array(order)
def detail(case,S,b,test):
 np.savez_compressed(dst/(case+'.npz'),**S)
 for k,a in S.items():
  valid=np.isfinite(a[:,0]);m=a[valid];d=m[:,0]-m[:,2]
  row=dict(case=case,method=k,n=len(m),unreachable=len(a)-len(m),changed=int(((a[:,3]>0)!=(S['risk'][:,3]>0))[valid].sum()))
  for name,v in zip(['mean','tail','gain','p05','p50','p95','phase','worse','severe','worst']+['hz'+str(30+i/2) for i in range(9)], [m[:,0].mean(),E.top_loss(d),m[:,1].mean(),*np.quantile(m[:,1],[.05,.5,.95]),m[:,4].mean(),sum(d>1e-12),sum(d>.1),max(d),*m[:,5:].mean(0)] if len(m) else [None]*19):row[name]=v
  diag.append(row)
  for i in np.where(a[:,0]-a[:,2]>.1)[0]:fails.append(dict(case=case,method=k,id=i,delta=a[i,0]-a[i,2]))
 if not test:return
 n=len(S['risk'])
 pairs=[('adapt','risk'),('adapt','batch'),('batch','risk'),('adapt','shuffle')]
 res={p:[] for p in pairs}
 for _ in range(20):
  I=indices(n,b,bs,100)
  for p in pairs:res[p].append(boot(S[p[0]],S[p[1]],b,I))
 for a,c in pairs:
  vals=np.vstack(res[a,c])
  for name,t,(lo,hi) in zip(['loss','gain','tail','severe','worse'],boot(S[a],S[c],b,np.arange(n)[None])[0],np.quantile(vals,[.025,.975],axis=0).T):
   ci.append(dict(case=case,method=a,ref=c,metric=name,delta=t,low=lo,high=hi,same=bool(np.array_equal(S[a][:,3]>0,S[c][:,3]>0))))
def standard(spec,rng,N):
 family,case,reg,g,*_=spec
 d,p,o=simulate(spec,N,rng)
 for sc in ['main']+list(M.SCENARIOS if family=='main' else []):
  line=sc!='main'; who=case+'__'+sc if line else case
  if line:o,alter=M.external(d,sc,rng)
  x,e,r=extract(p,o,line)
  A=allocate(x,20,.25,perm,not line)
  if not line:
   A['known']=allocate(x,N,.25,perm)['batch']
   A['risk']=x[:,0]
   S={k:score(d,p,e,v) for k,v in A.items()}
   detail(who,S,20,case in tests)
  methods,conf,_=M.evaluate(d,p,o,line,False)
  base=methods['risk_partial']
  for name in ['adapt','batch']:
   z=M.evaluate_operator(d,p,e,A[name],r,base[:,5].astype(bool))
   z[:,4:6]=base[:,4:6];methods[name]=z
  if line:
   for status in ['verified','inconsistent','missing']:
    z=methods['adapt'].copy()
    if status!='verified':
     z[:,0]=methods['R0'][:,0];z[:,[1,3,6,7]]=0;z[:,2]=1
    methods[status]=z
   np.savez_compressed(dst/('register_'+who+'.npz'),values=o[0],sigma=o[1],groups=o[2],anchor=o[3],altered=alter,conflict=conf)
  np.savez_compressed(dst/('raw_'+who+'.npz'),**methods)
  meta=dict(family='source' if line else family,case=who)
  for row in E.summary_rows(meta,methods):
   m=methods[row['method']];idx=np.where(m[:,0]-methods['R0'][:,0]>.1)[0]
   if len(idx):bad.append(dict(case=who,method=row['method'],ids=' '.join(map(str,idx))))
   for key,ref in [('r0','R0'),('p45','P45_fixed'),('p44','fused_new'),('m6','P43_6'),('anchor','anchor_only'),('vsp','vsp'),('p46','risk_partial')]:
    for field in ('mean','low','high'):row['cluster_'+key+'_'+field]=None
    if ref in methods:
     v=(m[:,0]-methods[ref][:,0]).reshape(-1,20).mean(1)
     for field,value in zip(('mean','se','low','high'),E.mean_ci(v)):
      row['cluster_'+key+'_'+field]=value
      if field=='high':row[key+'_high']=value
    else:row['cluster_'+key+'_se']=None
   rows.append(row)
  if not line and case in ['delay','narrow','high_noise','wide_spread']:
   for name in ['adapt','batch','risk_partial']:
    a=methods[name][:,[0,3,0]].copy();c=methods['P45_fixed'][:,[0,3,0]].copy()
    a[:,2]=c[:,2]=methods['R0'][:,0]
    v=np.concatenate([boot(a,c,20,indices(N,20,bs,100))[:,2] for _ in range(20)])
    tails.append(dict(**meta,method=name,tail_ci_high=np.quantile(v,.975),tail_ci_low=np.quantile(v,.025)))
def verdict():
 checks={}
 for method in ['adapt','batch','risk_partial']:
  def alias(z):return [dict(r,method='risk_partial') for r in z if r['method']==method]+[r for r in z if r['method']!='risk_partial']
  checks[method]=E.checks_for(alias(rows),alias(tails),E.counterexample(),True)
 subset=[r for r in ci if r['method']=='adapt' and r['ref'] in ['risk','batch']]
 def passed(key,q,cases):return all(r['high']<=q for r in subset if r['metric']==key and r['case'] in cases)
 e1=all(r['same'] and r['low']>=-.1 and r['high']<=.1 for r in subset if r['metric']=='gain')
 e2=passed('loss',.001,['delay'])
 e3=passed('tail',.005,tests) and passed('severe',.005,tests)
 e4=e1 and e3 and next(r['high'] for r in subset if r['metric']=='loss' and r['case']=='mix' and r['ref']=='batch')<0
 checks.update(E1=e1,E2=e2,E3=e3,E4=e4,C9='pending')
 print(checks)
 (dst/'checks.json').write_text(json.dumps(checks,default=bool,indent=2))
if __name__=='__main__':
 mode=sys.argv[1]
 if mode=='audit':audit();quit()
 if mode=='freeze':
  with open('freeze.json','x') as f:json.dump(hashes(),f,indent=2)
  quit()
 real=mode=='formal'
 if real:assert hashes()==json.load(open('freeze.json'))
 dst=P(sys.argv[2]);dst.mkdir()
 rng,perm,bs=[np.random.default_rng(i if real else i+100) for i in (471202,471204,471212)]
 rows=[];tails=[];diag=[];ci=[];fails=[];bad=[]
 tests=['wide','delay','alias','narrow','high_noise','wide_spread','narrow_high_noise','mix']
 for spec in E.spec_rows(False):
  print(spec[1],flush=True)
  standard(spec,rng,1600 if real else 40)
 for kind in ['mix','drift','jump']:
  print(kind,flush=True)
  parts,ix=data_mix((4000 if kind=='mix' else 800) if real else 40,kind,rng)
  np.savez_compressed(dst/('design_'+kind+'.npz'),ix=ix,features=np.vstack([extract(p,o)[0] for d,p,o in parts])[ix])
  for b in ([20,1,5,40] if kind=='mix' else [20]):
   detail(kind if b==20 else kind+str(b),mixscore(parts,ix,b,.25,perm,b==20),b,kind=='mix' and b==20)
 for k,v in dict(summary=rows,tails=tails,diagnostics=diag,paired=ci,severe=fails,failures=bad).items():E.csv_rows(dst/(k+'.csv'),v)
 verdict()
