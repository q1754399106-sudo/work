# kinematic v(z) common-angle model: data d(f,p) -> migrated I(z,h) -> proposal 3.1 transform -> DD; no Helmholtz
import numpy as np, sys
sys.path.insert(0,sys.argv[1])
import ddkz_check as C
TH,FT=C.TH,C.FT; rng=np.random.default_rng(7)
f=np.arange(10,34.01,.4); p=np.arange(-.40,.4001,.0025)*1e-3
z=np.arange(150,2180.1,5.); nt=2048; dt=.002
tw=4*np.log((1800+.5*z)/1800); fa=np.abs(np.fft.fftfreq(nt,dt))
tap=np.clip((.40e-3-np.abs(p))/.05e-3,0,1); tap=.5-.5*np.cos(np.pi*tap)
MSK=np.clip((.97-np.abs(p)[:,None]*C.v(z)[None])/.06,0,1)
TAU=np.array([C.at(C.tau(q),z) for q in p]); 
def AA(eta): return np.array([C.at(C.aint(q,eta),z) for q in p])
h=np.arange(-400,401,10.); wh=np.where(np.abs(h)<=300,1,.5+.5*np.cos(np.pi*(np.abs(h)-300)/100))
Wh=lambda k:(wh[None]*np.cos(np.outer(k.ravel(),h))).sum(1).reshape(k.shape)
F,P=np.meshgrid(f,p,indexing='ij')
def fwd(eta,S): # (nf*np, nz)
    A=AA(eta); return np.array([S(x)*tap[:,None]*MSK*np.exp(-2j*np.pi*x*TAU-np.pi*x*A) for x in f]).reshape(-1,z.size)
def mig(w):
    a,b=C.WIN[w]; i=np.where((z>=a)&(z<=b))[0]; zc=(a+b)/2; hw=.5-.5*np.cos(2*np.pi*(z[i]-a)/(b-a)); K=[];K2=[]
    for ft in FT:
      for t in TH:
        fr=ft/np.cos(t); ps=np.sin(t)/C.v(zc); tt=C.at(C.tau(ps),z[i])-C.at(C.tau(ps),zc)
        ph=hw*np.exp(-2j*np.pi*fr*tt); kh=4*np.pi*ft*np.tan(t)/C.v(zc)
        E=np.exp(2j*np.pi*F[...,None]*TAU[None][:,:,i]) if False else None
        W=Wh(4*np.pi*F*P-kh)
        row=np.zeros(F.shape,complex); row2=row.copy()
        for jf,x in enumerate(f):
            e=MSK[:,i]*np.exp(2j*np.pi*x*TAU[:,i]); row[jf]=W[jf]*(e@ph); row2[jf]=Wh(-4*np.pi*x*p-kh)*(e.conj()@ph)
        K.append(row.ravel());K2.append(row2.ravel())
    return np.array(K),np.array(K2)
KK={w:mig(w) for w in C.WIN}
bp=np.clip((fa-2)/3,0,1)*np.clip((60-fa)/12,0,1); blend=np.clip((z-850)/100,0,1)
def refl(n,dbc,seed):
    R=np.fft.fft(np.random.default_rng(seed).standard_normal((nt,n)),axis=0)*bp[:,None]
    g=lambda c:np.array([np.interp(tw,np.arange(nt)*dt,q) for q in np.fft.ifft(R*((np.maximum(fa,1)/20)**c)[:,None],axis=0).real.T]).T
    return (1-blend)[:,None]*g(0)+blend[:,None]*g(dbc)
def L(w,d): K,K2=KK[w]; return .5*np.log(np.mean(np.abs(K@d+K2@d.conj())**2,axis=1)).reshape(FT.size,TH.size)
def vert(D,r): a0=C.Aunif(r,[0.])[0]; return -1e3*np.polyfit(FT,D[:,0],1)[0]/np.pi/a0
cst=lambda e:(lambda z:e+0*z)
flat=lambda x:1.; rick=lambda x:(x/20)**2*np.exp(1-(x/20)**2)
G={(e,s):fwd(cst(e),S) for e in(0,.004,.01) for s,S in(('flat',flat),('rick',rick))}
Gov={zb:fwd(lambda z,zb=zb:np.where(z<=zb,.025,0.),flat) for zb in(400,750)}
N=40; ntr=5
def stat(name,fn):
    o={r:[] for r in('res1','res2')}
    for s in range(N):
        d=fn(s); La=L('anc',d)
        for r in o: D=L(r,d)-La; o[r].append((C.est(D,r),vert(D,r)))
    o={r:np.array(o[r]) for r in o}
    print('%-30s'%name,' | '.join('%s DD %6.2f+-%5.2f  loc %6.2f+-%5.2f'%(r,*[q for k in(0,1) for q in(o[r][:,k].mean(),o[r][:,k].std(ddof=1))]) for r in o),flush=True)
    return o
R={}
for s in('flat','rick'):
  for e in(0,.004,.01):
    for c in(0,-.8,-.4,.4): R[s,e,c]=stat('%s eta=%g dbc=%g'%(s,1e3*e,c),lambda k:G[e,s]@refl(ntr,c,k))
for s in('flat','rick'):
  for r in('res1','res2'):
    b=R[s,0,0][r]
    for c in(-.8,-.4,.4):
      q=R[s,0,c][r]-b; print(s,r,'dbc',c,'paired shift DD %.2f+-%.2f loc %.2f ; suppression mean %.2f, P(>=0.8) %.2f ; P(|DD|<=2) %.2f'%(q[:,0].mean(),q[:,0].std(),q[:,1].mean(),1-np.abs(q[:,0]).mean()/np.abs(q[:,1]).mean(),np.mean(np.abs(q[:,0])<=.2*np.abs(q[:,1])),np.mean(np.abs(R[s,0,c][r][:,0])<=2)))
    print(s,r,'P(|DD null|<=1.5) %.2f ; response eta=4: DD %.2f+-%.2f loc %.2f ; eta=10: DD %.2f+-%.2f loc %.2f ; raw ratio in band P eta4 %.2f eta10 %.2f'%(np.mean(np.abs(b[:,0])<=1.5),*sum([[((R[s,e,0][r]-b)[:,0]/e/1e3).mean(),((R[s,e,0][r]-b)[:,0]/e/1e3).std(),((R[s,e,0][r]-b)[:,1]/e/1e3).mean()] for e in(.004,.01)],[]),*[np.mean(np.abs(R[s,e,0][r][:,0]/e/1e3-1)<=.25) for e in(.004,.01)]))
for zb in Gov: stat('Q40 above %d, deep inf'%zb,lambda k,zb=zb:Gov[zb]@refl(ntr,0,k))
for snr in(15,6):
  def fn(k,snr=snr):
    d=G[0,'flat']@refl(ntr,0,k); n=np.random.default_rng(900+k); e=n.standard_normal(d.shape)+1j*n.standard_normal(d.shape)
    return d+e*np.sqrt(np.mean(np.abs(d)**2)/2)*10**(-snr/20)
  o=stat('noise %d dB (per f-p sample)'%snr,fn)
  for r in o: q=o[r]-R['flat',0,0][r]; print('   noise-only sd',r,'DD %.2f loc %.2f ratio %.2f'%(q[:,0].std(),q[:,1].std(),q[:,0].std()/q[:,1].std()))
