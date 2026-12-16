import numpy as np,sys,os,time,itertools
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from multiprocessing import Pool
import pk
ETA={0:pk.cst(0.),4:pk.cst(.004),10:pk.cst(.01)}; CS=(0,-.8,-.4,.4)
def init():
    global MM,GG
    MM={w:pk.build(w,ETA,tuple(pk.BANDS)) for w in pk.WINS}; GG={w:{r:np.array(pk.design(pk.WINS[w],r)[:2]) for r in('res1','res2')} for w in pk.WINS}
def job(s):
    o=np.zeros((3,3,2,2,4,3,2,2))   # win,band,wav,res,colour,eta,(DD,loc),(est,se)
    for ic,c in enumerate(CS):
        d=pk.refl(s,c)
        for iw,w in enumerate(pk.WINS):
            for ib,b in enumerate(pk.BANDS):
                for iv,v in enumerate(('flat','rick')):
                    M=MM[w][b,v]
                    for ie,e in enumerate(ETA):
                        Ea=pk.EB(M['anc'][e],d)
                        for ir,r in enumerate(('res1','res2')):
                            y,se=pk.reads(pk.EB(M[r][e],d),Ea,GG[w][r]); o[iw,ib,iv,ir,ic,ie,:,0]=y; o[iw,ib,iv,ir,ic,ie,:,1]=se
    return o
if __name__=='__main__':
    N=int(sys.argv[1]); t=time.time()
    with Pool(7,init) as P: R=np.array(P.map(job,range(7100001,7100001+N),chunksize=8))
    np.save(os.path.join(os.environ['TMPOUT'],'a.npy'),R); print('N',N,'sec %.0f'%(time.time()-t))
    for iw,w in enumerate(pk.WINS):
        print(w,'lever',[ '%.4f'%np.ptp(pk.design(pk.WINS[w],r)[2]) for r in('res1','res2')],'a0',['%.4f'%pk.design(pk.WINS[w],r)[3] for r in('res1','res2')])
        for ib,b in enumerate(pk.BANDS):
            for iv,v in enumerate(('flat','rick')):
                for ir in(0,1):
                    X=R[:,iw,ib,iv,ir]; d0=X[:,0,0,0,0]; sup=[1-np.abs(X[:,c,0,0,0]-d0).mean()/np.abs(X[:,c,0,1,0]-X[:,0,0,1,0]).mean() for c in(1,2,3)]
                    rs=[((X[:,c,e,0,0]-X[:,c,0,0,0])/h).mean() for c in(0,1) for e,h in((1,4),(2,10))]
                    print('%-4s %-8s %s res%d mean %5.2f+-%.2f sd %.2f (loc %.2f) jk/sd %.2f | sup %s | resp %s'%(w,b,v,ir+1,d0.mean(),d0.std()/N**.5,d0.std(ddof=1),X[:,0,0,1,0].std(ddof=1),np.sqrt((X[:,0,0,0,1]**2).mean())/d0.std(),' '.join('%.3f'%q for q in sup),' '.join('%.3f'%q for q in rs)))
