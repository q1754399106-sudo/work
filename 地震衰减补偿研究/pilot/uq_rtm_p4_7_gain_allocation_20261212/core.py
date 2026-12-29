import numpy as np, model as M, experiment as E
from pathlib import Path
import json,sys,inspect
C=M.CFG
def prep(d,g):
 return M.prepare(d['powers'],d['cross'],d['floor'],d['smooth'],g)
def extract(p,o,line=False):
 e,A,r,*_=M.decide(p,o,line,C['profiles'][C['primary']],C['uniform_alpha'])
 a=A['risk_partial']; g=p.grid
 h=(g.f>=30)&(g.f<=34)
 z=np.log(abs(M.transfer(e,np.ones(len(a)),p.floor,p.smooth,g))[:,h])
 w=p.smooth[:,h]
 return np.column_stack([a,p.features['noise_ratio'],p.features['spread'],z,w]),e,r
def allocate(x,b,L,rng,extra=False):
 a,n,s=x[:,:3].T
 z=x[:,3:12]; w=x[:,12:]
 on=a>0; s=np.nan_to_num(s,nan=.007); n=np.nan_to_num(n,nan=.53)
 def avg(y):return y.reshape(-1,b).mean(1).repeat(b)
 def center(y):return (y-avg(y*on)/np.maximum(avg(on),1/b))*on
 def gain(t):
  den=w.sum(1)
  return 10*np.log10(np.divide((w*np.exp(2*z*t[:,None])).sum(1),den,out=np.ones(len(a)),where=den>0))
 target=avg(gain(a))
 def solve(v,T=target):
  lo=-np.ones(len(a));hi=-2*lo
  def dose(c):return np.clip(c+v,0,1)*on
  for _ in range(36):
   mid=(lo+hi)/2
   small=avg(gain(dose(mid)))<T
   lo=np.where(small,mid,lo);hi=np.where(small,hi,mid)
  return np.where(T==0,0,dose(hi))
 v=center(a)
 out={'batch':solve(0),'adapt':solve(L*v),'replay':solve(v)}
 if extra:
  q=a.copy()
  for row in q.reshape(-1,b):
   row[row>0]=rng.permutation(row[row>0])
  out.update(shuffle=solve(center(q)),noise=solve(center(-np.clip((n-.21)/.32,0,1))*L),spread=solve(center(-np.clip((s-.003)/.004,0,1))*L))
  cap=avg(gain(on))
  for t in (1,2,3,4):
   for name,u in [('flat',0),('vary',L*v)]:
    out[name+str(t)]=np.where(cap>=t,solve(u,t),np.nan)
 for k in ['batch','adapt','replay','shuffle','noise','spread']:
  if k in out:assert np.max(abs(avg(gain(out[k]))-target))<1e-8
 return out
def simulate(spec,N,rng):
 _,case,reg,g,t,noise,sd,_=spec
 d=M.old.simulate(rng,N,reg,g,t,noise,sd)
 p=prep(d,g);o,_=M.external(d,'main',rng)
 return d,p,o
def mixed(N,rng,kind='mix'):
 parts=[]
 for j in range(N//10):
  u=rng.random()
  if kind=='drift':u=(j+.5)/(N//10)
  if kind=='jump':u=float(j%2)
  g=M.Grid(int(rng.choice([9,11,12,13])),34)
  parts.append(simulate((0,0,'delay',g,rng.uniform(-.003,.003),.035+.15*u**2,rng.uniform(.05,.59),0),10,rng))
 ix=rng.permutation(N) if kind=='mix' else np.arange(N)
 return parts,ix
def score(d,p,e,a):
 g=p.grid;h=(g.f>=30)&(g.f<=34)
 y=M.transfer(e,a,p.floor,p.smooth,g)*d['obs'];truth=d['truth']
 norm=lambda u:np.linalg.norm(u,axis=1)
 return np.column_stack([norm(y-truth)/norm(truth),20*np.log10(norm(y[:,h])/norm(d['obs'][:,h])),norm(d['obs']-truth)/norm(truth),a,np.mean(abs(np.angle(y*truth.conj())),1),20*np.log10(abs(y[:,h]/d['obs'][:,h]))])
def mixscore(parts,ix,b,L,rng,extra):
 X,Eta,_=zip(*(extract(p,o) for d,p,o in parts))
 x=np.vstack(X)[ix];A=allocate(x,b,L,rng,extra)
 A['risk']=x[:,0];A['global']=C['uniform_alpha']*(x[:,0]>0)
 ans={}
 for k,v in A.items():
  V=v[np.argsort(ix)].reshape(len(parts),-1)
  ans[k]=np.vstack([score(d,p,e,a) for (d,p,o),e,a in zip(parts,Eta,V)])[ix]
 return ans
def boot(A,B,b,I):
 n=len(A); k=n//10
 def stat(m):
  l,g,r=m[:,:3].T;d=l-r
  return np.stack([l[I].mean(1),g[I].mean(1),np.partition(d[I],n-k,axis=1)[:,-k:].mean(1),(d[I]>.1).mean(1),(d[I]>1e-12).mean(1)],1)
 return stat(A)-stat(B)
def indices(n,b,rng,reps):
 return (rng.integers(n//b,size=(reps,n//b,1))*b+np.arange(b)).reshape(reps,n)
if __name__=='__main__':
 rng=np.random.default_rng(471201);R=np.random.default_rng(471211)
 for spec in [None]+[x for x in E.spec_rows(False) if x[1] in ('delay','wide','narrow','wide_spread','high_noise','narrow_high_noise')]:
  n=600;b=20
  if spec is None:parts,ix=mixed(n,rng)
  else:
   d,p,o=simulate(spec,n,rng);x,e,_=extract(p,o)
  I=indices(n,b,R,500)
  for L in (0,.25,.5,1):
   if spec is None:S=mixscore(parts,ix,b,L,R,False)
   else:
    A=allocate(x,b,L,R);A['risk']=x[:,0];S={k:score(d,p,e,v) for k,v in A.items()}
   print(spec[1] if spec else 'mix',L,*[np.round(np.array([z.mean(0),z.std(0)]),7).tolist() for z in [boot(S['adapt'],S[k],b,I) for k in ('batch','risk')]],flush=True)



