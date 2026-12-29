from core import *
import matlab.engine as me,matlab
rng=np.random.default_rng(471203)
cases={}
for name in ('closed','open','uniform','shrink','boundary','zero','mix','reject'):
 x=rng.random((20,21));x[:,0]=rng.uniform(.18,1,20)
 if name=='closed':x[:,0]=0
 if name=='boundary':x[:,0]=1
 if name=='zero':x[:,12:]=0
 if name=='mix':x[::2,0]=0
 ok=name!='reject';L=0. if name=='uniform' else .25
 t=x.copy();t[:,0]*=ok
 a=allocate(t,20,L,rng)['adapt']
 cases[name]=(x.tolist(),L,ok,a.tolist())
Path('fixed.json').write_text(json.dumps(cases))
print(me.find_matlab())
if 'P4Research' not in me.find_matlab():print('C9 pending');quit()
eng=me.connect_matlab('P4Research',background=True).result(timeout=30)
path=eng.path()
try:
 eng.addpath(str(Path.cwd()),'-begin',nargout=0)
 for name,(x,L,ok,a) in cases.items():
  y=np.array(eng.check47(matlab.double(x),L,ok,background=True).result())
  print(name,np.max(abs(y[:,0]-a)),np.array_equal(y[:,1],np.array(a)>0))
finally:eng.path(path,nargout=0)
