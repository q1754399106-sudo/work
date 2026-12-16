import numpy as np,os,sys
from multiprocessing import Pool
import pk
def gates():
    import gate_a as GA
    R=GA.R; N=len(R); rng=np.random.default_rng(7399999)
    print('alternative: DEV/CONFIRM n each, t_cal target on all 4 colours, wide 8-38t3, bootstrap with replacement from the 1200 pool (correlated pool, optimistic)')
    for wavs,nm in(((0,),'flat'),((0,1),'flat+Ricker')):
        for n in(300,1000):
            for al in(.05,.04,.035):
                acc={}; K=400; tot=0; ts=[]; po=[]
                for _ in range(K):
                    D=rng.integers(0,N//2,n); C=rng.integers(N//2,N,n); X=R[D][:,2,2]; t=GA.tcal(X,wavs,al,(0,1,2,3)); ts.append(t); Y=R[C][:,2,2]
                    o=GA.confirm(Y,2,t,wavs); tot+=all(o.values()); po.append(min(GA.on(Y[:,iv,ir,c,2,0,0],Y[:,iv,ir,c,2,0,1],t).mean() for iv in wavs for ir in(0,1) for c in(0,1)))
                    for k,v in o.items(): acc[k]=acc.get(k,0)+v
                print(' %-11s n %4d target %.3f t_cal %.2f min P_ON %.2f |'%(nm,n,al,np.mean(ts),np.mean(po)),' '.join('%s %.2f'%(k,v/K) for k,v in acc.items()),'| ALL %.2f'%(tot/K),flush=True)
    for win,iw in(('mid',1),('wide',2)):
        for ns in(4,8):
            for wv,nm in(((0,),'flat'),((0,1),'both')):
                c=np.zeros(3)
                for _ in range(4000):
                    d=R[rng.choice(N,ns,replace=False)][:,iw,2][:,wv][...,0,0,0,0]; a=np.all(abs(d.mean(0))<=2.5); b=np.all(d.std(0,ddof=1)<=1.5*R[:,iw,2][:,wv][...,0,0,0,0].std(0)); c+=[a,b,a&b]
                print('B3',win,nm,'seeds',ns,'mean gate %.2f sd gate %.2f both %.2f'%tuple(c/4000))
RH=(1.,.99,.97,.95,.9,.8,.7)
def init():
    global M,G; M=pk.build('wide',{0:pk.cst(0.),10:pk.cst(.01)})['8-38t3','flat']; G={r:pk.design(pk.WINS['wide'],r)[0][None] for r in('res1','res2')}
def job(s):
    RA=pk.noise_tr(s); RB=pk.noise_tr(s+500000); a=pk.synth(RA,pk.ones); b0=pk.synth(RB,pk.ones); ps=np.tile(np.sin(pk.TH)**2,25)[:,None]; o=np.zeros((len(RH),2,2,2))
    for i,q in enumerate(RH):
        b=-.5*(q*a+np.sqrt(1-q*q)*b0)
        for j,e in enumerate((0,10)):
            E={w:(lambda P:P.reshape(150,pk.B,-1).sum(2))(np.abs(M[w][e]@a+ps*(M[w][e]@b))**2) for w in pk.WINS['wide']}
            for k,r in enumerate(('res1','res2')): y,se=pk.reads(E[r],E['anc'],G[r]); o[i,j,k]=y[0],se[0]
    return o
if __name__=='__main__':
    gates(); n=500
    with Pool(6,init) as P: O=np.array(P.map(job,range(7400001,7400001+n),chunksize=10))
    for i,q in enumerate(RH):
        y,se=O[:,i,:,:,0],O[:,i,:,:,1]; on=(y>1e3/600)&(y<1e3/30)&(y>2.6*se)
        print('rho_AB %.2f (B/A=-0.5, sin2, flat, wide, t=2.6): sd res1 %.2f res2 %.2f | P_ON eta10 %.2f %.2f | false open %.3f %.3f'%(q,*y[:,0].std(0,ddof=1),*on[:,1].mean(0),*on[:,0].mean(0)))
