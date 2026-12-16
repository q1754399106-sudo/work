import numpy as np
rng=np.random.default_rng(20261216)
v=lambda z:1800+.5*z
dz=5.; zg=np.arange(0,2200+dz,dz); zm=zg[:-1]+dz/2
WIN={'anc':(400,700),'res1':(1100,1500),'res2':(1700,2100)}
TH=np.deg2rad([0,12,20,26,32,38.]); FT=np.arange(12,24.01,.5)
def cum(fn): return np.concatenate([[0],np.cumsum(fn(zm)*dz)])
def tau(p): return cum(lambda z:2*np.sqrt(np.maximum(v(z)**-2-p*p,1e-12)))
def aint(p,eta=lambda z:np.ones_like(z)): return cum(lambda z:2*eta(z)/v(z)/np.sqrt(np.maximum(1-(p*v(z))**2,1e-3)))
def at(arr,z): return np.interp(z,zg,arr)
def Aunif(r,th=TH,eta=lambda z:np.ones_like(z)):
    za,zr=550.,np.mean(WIN[r])
    return np.array([(at(aint(np.sin(t)/v(zr),eta),zr)-at(aint(np.sin(t)/v(za),eta),za))/np.cos(t) for t in th])
ovb=lambda z:np.where(z<=750,.025,0.)
def dm2(M): return M-M.mean(0,keepdims=True)-M.mean(1,keepdims=True)+M.mean()
def X(r): A=Aunif(r); return -np.pi*np.outer(FT-FT.mean(),A-A.mean())
def est(D,r): x=X(r); return 1e3*(x*dm2(D)).sum()/(x*x).sum()
if __name__=='__main__':
  for r in('res1','res2'):
    a0=Aunif(r,[0.])[0]; A=Aunif(r)
    f=np.arange(14,30.01,.5); g=np.polyfit(f,np.log(f),1)[0]
    print(r,'a0 %.4f'%a0,'colour bias/unit %.2f'%(-1e3*g/np.pi/a0),'A_unif-A(0)',np.round(A-A[0],4),
      'ovb pred',round(est(-np.pi*np.outer(FT,Aunif(r,TH,ovb)),r),2))
    # vertical slope leverage vs DD leverage (white per-cell noise)
    xv=-np.pi*(FT-FT.mean())*a0
    print('  sd ratio DD/vertical(theta=0 only), equal white cell noise: %.2f ; vertical using all 6 angles as stack: %.2f'%(
      np.sqrt((xv**2).sum()/(X(r)**2).sum()),np.sqrt(6*(xv**2).sum()/(X(r)**2).sum())))
    # elastic-type reflectivity A(f)+B(f)sin^2: B/A ratio rho(f)=rho0*(f/18)^gam in reservoir, rho0 const in anchor
    for rho0 in(-1.,-.5,.5):
      print('  rho0',rho0,'bias for gam -.8 -.4 -.2 .2 .4 .8:',[round(est(np.log(np.abs(1+rho0*(FT[:,None]/18)**g_*np.sin(TH)**2)),r),2) for g_ in(-.8,-.4,-.2,.2,.4,.8)])
    # time-domain max traveltime etc
  for n,(a,b) in WIN.items():
    T=at(tau(0.),b)-at(tau(0.),a); print(n,'T win %.3f s, Hann -3dB %.1f Hz, -6dB %.1f Hz, p(38deg)=%.3f ms/m'%(T,1.44/T,2/T,1e3*np.sin(TH[-1])/v((a+b)/2)))
