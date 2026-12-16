"""Operating characteristic of the frozen tier-A rule (D1-B, D2-B): flat spectrum, res1/res2 judged separately, n=1000 each, t_cal target 0.04 per window."""
import numpy as np,os,sys,time
from multiprocessing import Pool
import pk,pk3,bridge_theory as BT
ETA={0:pk.cst(0.),4:pk.cst(.004),10:pk.cst(.01)}; CS=(0,-.8,-.4,.4)
def init():
    global M,G; M=pk3.mats(ETA,1); G={r:np.array(pk.design(pk3.W,r)[:2]) for r in pk3.RES}
def job(s):
    o=np.zeros((4,3,2,2,2))
    for ic,c in enumerate(CS):
        d=pk.refl(s,c)
        for ie,e in enumerate(ETA):
            A=pk3.EBx(M['anc'][e,0]@d)
            for ir,r in enumerate(pk3.RES): y,se=pk.reads(pk3.EBx(M[r][e,0]@d),A,G[r]); o[ic,ie,ir,:,0]=y; o[ic,ie,ir,:,1]=se
    return o
on=lambda y,s,t:(y>1e3/600)&(y<1e3/30)&(y>t*s)
def wil(k,n): p=k/n; z=1.96; d=1+z*z/n; c=p+z*z/2/n; q=z*np.sqrt(p*(1-p)/n+z*z/4/n/n); return (c-q)/d,(c+q)/d
if __name__=='__main__':
    N=int(sys.argv[1]); T=time.time()
    with Pool(7,init) as P: R=np.array(P.map(job,range(7500001,7500001+N),chunksize=10))
    np.save(os.path.join(os.environ['TMPOUT'],'oc.npy'),R); print('N',N,'sec %.0f'%(time.time()-T))
    F=np.arange(10,34.01,.4); H=np.linspace(0,1/30,601); n=1000; rng=np.random.default_rng(7599999)
    for ir,r in enumerate(pk3.RES):
        Z=R[:,:,:,ir]; a0=pk.design(pk3.W,r)[3]; LT={(op,e):BT.loss_band(a0,e/1e3,H,F,op) for op in('W1b20','UQWSym20') for e in(0,10)}
        dl=lambda y,o,op,e:np.where(o,np.interp(y/1e3,H,LT[op,e])-LT[op,e][0],0.)
        for al in(.05,.04,.03):
            acc={}; ts=[]; K=1000; po=[]; nu=[]
            for _ in range(K):
                ix=rng.permutation(N); D,C=Z[ix[:n]],Z[ix[n:2*n]]; t=BT.T975_7
                for c in range(4): y,s=D[:,c,0,0,0],D[:,c,0,0,1]; q=np.sort(np.where((y>1e3/600)&(y<1e3/30),y/s,-9))[::-1]; t=max(t,q[int(np.floor(al*n))])
                ts.append(t); d0=C[:,0,0,0,0]; m=d0.mean(); ci=1.96*d0.std(ddof=1)/n**.5; o={'A1':abs(m)<=1 and abs(m)+ci<=1.5,'A2':True,'A3':True,'A4a':True,'A4aL':True,'A4b':True,'A4c':True}
                for c in(1,2,3): x=C[:,c,0,0,0]-d0; l=C[:,c,0,1,0]-C[:,0,0,1,0]; o['A2']&=1-abs(x).mean()/abs(l).mean()>=.85 and abs(x.mean())<=1.5
                for c in(0,1):
                    for e,h in((1,4),(2,10)): q=(C[:,c,e,0,0]-C[:,c,0,0,0])/h; w=1.96*q.std()/n**.5; o['A3']&=.85<=q.mean()<=1.15 and q.mean()-w>=.8 and q.mean()+w<=1.2
                    y,s=C[:,c,2,0,0],C[:,c,2,0,1]; k=on(y,s,t); o['A4b']&=k.mean()>=.5 and wil(k.sum(),n)[0]>=.44; po.append(k.mean())
                    for op in('W1b20','UQWSym20'): x=dl(y,k,op,10); o['A4c']&=x.mean()<=-.15*LT[op,10][0] and x.mean()+1.96*x.std()/n**.5<0
                for c in range(4):
                    y,s=C[:,c,0,0,0],C[:,c,0,0,1]; k=on(y,s,t); o['A4a']&=k.mean()<=.05 and wil(k.sum(),n)[1]<=.085; nu.append(k.mean())
                    for op in('W1b20','UQWSym20'): o['A4aL']&=dl(y,k,op,0).mean()<=.025
                o['ALL']=all(o.values())
                for a,b in o.items(): acc[a]=acc.get(a,0)+b
            print(r,'target %.2f t_cal %.2f+-%.2f P_ON10 %.3f null %.3f |'%(al,np.mean(ts),np.std(ts),np.mean(po),np.mean(nu)),' '.join('%s %.2f'%(a,b/K) for a,b in acc.items()),flush=True)
