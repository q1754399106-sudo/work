import numpy as np, sys
sys.path.insert(0,sys.argv[1])
import ddkz_check as C
TH=C.TH;FT=C.FT
def run(tag):
  for r in('res1','res2'):
    zr=np.mean(C.WIN[r]); za=550.
    one=C.Aunif(r); a0=one[0]
    Aint=np.array([(C.at(C.aint(np.sin(t)/C.v(zr)),zr)-C.at(C.aint(np.sin(t)/C.v(zr)),za))/np.cos(t) for t in TH])
    dA=one-Aint
    pr=lambda A:C.est(-np.pi*np.outer(FT,A),r)
    print(tag,r,'a0 %.4f | range A_int %.4f (%.3f a0) | range A_unif (used by estimator) %.4f (%.3f a0)'%(a0,np.ptp(Aint),np.ptp(Aint)/a0,np.ptp(one),np.ptp(one)/a0))
    print('    proposal formula (only dA_ovb*25/1000): %.2f'%pr(.025*dA))
    for zb in(400,550,700,750):
      e=lambda z,zb=zb:np.where(z<=zb,.025,0.)
      A=C.Aunif(r,TH,e); print('    Q=40 above %d m: exact DD %.2f  vertical(B0) %.2f'%(zb,pr(A),1e3*A[0]/a0))
    for q in(4,10):
      e=lambda z,q=q:np.where(z<=400,.025,q/1e3); print('    Q=40 above 400 + deep eta=%d: DD %.2f vertical %.2f'%(q,pr(C.Aunif(r,TH,e)),1e3*C.Aunif(r,TH,e)[0]/a0))
run('gradient')
C.v=lambda z:2400.+0*np.asarray(z,float)
run('const2400')
