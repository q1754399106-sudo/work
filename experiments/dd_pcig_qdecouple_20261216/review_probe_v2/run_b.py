"""Wide window, 8-38 Hz t3: permutation ranks, overburden / velocity cases, A/B two-spectrum reflectivity. Seeds 72xxxxx."""
import numpy as np,os,sys,itertools,time
from multiprocessing import Pool
import pk
W=pk.WINS['wide']; RES=('res1','res2'); PM=np.array(list(itertools.permutations(range(6)))); BD='8-38t3'
def init():
    global M,G,GP
    M={'g':pk.build('wide',{'0':pk.cst(0.),'10':pk.cst(.01),'o0':pk.ovb(0.),'o4':pk.ovb(.004),'o10':pk.ovb(.01)}),
       'c':pk.build('wide',{'0':pk.cst(0.),'o0':pk.ovb(0.)},v=pk.VC),'r':pk.build('wide',{'0':pk.cst(0.),'o0':pk.ovb(0.)},v=pk.VR),
       'h3':pk.build('wide',{'0':pk.cst(0.)},hmax=300),'h6':pk.build('wide',{'0':pk.cst(0.)},hmax=600)}
    V={'g':pk.VG,'c':pk.VC,'r':pk.VR,'h3':pk.VG,'h6':pk.VG}
    G={(k,r):pk.design(W,r,V[k])[0][None] for k in V for r in RES}
    GP={r:pk.design(W,r)[0].reshape(25,6)[:,PM].transpose(1,0,2).reshape(720,-1) for r in RES}
ABC=[(r0,psi,g,rho) for r0 in(-1.,-.5) for psi in('sin2','tan2') for g,rho in((0,1.),(.4,1.),(-.4,1.),(0,.7),(0,0.))]
def job(s):
    o={}; vel={k:pk.refl(s,0,v) for k,v in(('g',pk.VG),('c',pk.VC),('r',pk.VR))}
    for k in M:
        d=vel.get(k,vel['g'])
        for wv in('flat','rick'):
            mm=M[k][BD,wv]
            for e in mm['anc']:
                A=pk.EB(mm['anc'][e],d)
                for r in RES:
                    Er=pk.EB(mm[r][e],d); o[k,wv,e,r]=pk.reads(Er,A,G[k,r])[0][0]
                    if k=='g' and wv=='flat' and e in('0','10'):
                        L=.5*np.log(Er.sum(1)/A.sum(1)); q=1e3*GP[r]@L; o['rank',e,r]=np.mean(q>=q[0]-1e-12)
    # A/B: amplitude A + B*psi applied per angle row, in the linear model by angle-dependent reflectivity (local angle)
    RA=pk.noise_tr(s); RB=pk.noise_tr(s+500000); mm=M['g'][BD,'flat']; a=pk.synth(RA,pk.ones)
    for r0,psi,g,rho in ABC:
        F=rho*RA+np.sqrt(1-rho*rho)*RB; b=r0*pk.synth(F,pk.ones); bd=r0*pk.synth(F,(np.maximum(pk.fa,1)/18)**g); b=(1-pk.bl)*b+pk.bl*bd
        ps=np.tile(np.sin(pk.TH)**2 if psi=='sin2' else np.tan(pk.TH)**2,25)[:,None]
        def E(w): P=np.abs(mm[w]['0']@a+ps*(mm[w]['0']@b))**2; return P.reshape(150,pk.B,-1).sum(2)
        A=E('anc')
        for r in RES: o['ab',r0,psi,g,rho,r]=pk.reads(E(r),A,G['g',r])[0][0]
    return o
if __name__=='__main__':
    N=400
    with Pool(6,init) as P: O=P.map(job,range(7200001,7200001+N),chunksize=10)
    S=lambda k:np.array([x[k] for x in O]); f=lambda x:'%6.2f+-%.2f sd %.2f'%(x.mean(),x.std()/N**.5,x.std(ddof=1))
    for r in RES:
        for e in('0','10'):
            q=S(('rank',e,r)); print('rank eta',e,r,'mean %.3f sd %.3f P<=.05 %.3f P<=.1 %.3f P>=.9 %.3f med %.4f'%(q.mean(),q.std(),np.mean(q<=.05),np.mean(q<=.1),np.mean(q>=.9),np.median(q)))
        q=S(('rank','0',r)); y=S(('g','flat','0',r)); rng=np.random.default_rng(1)
        ok=[(.4<=x.mean()<=.6) and abs(np.mean(x<=.1)-np.mean(x>=.9))<=.12 for x in(q[rng.integers(0,N,300)] for _ in range(2000))]; print('   eta=0 symmetry gate pass prob (N=300) %.3f ; corr(rank,est) %.2f'%(np.mean(ok),np.corrcoef(q,y)[0,1]))
        for k in('h3','h6'): print('   hmax',k,f(S((k,'flat','0',r))-y),'(paired vs 400)')
    for k,v in(('g',pk.VG),('c',pk.VC),('r',pk.VR)):
        for e,dp in(('o0',0.),('o4',.004),('o10',.01)):
            if (k,'flat',e,'res1') not in O[0]: continue
            for wv in('flat','rick'):
                print('ovb',k,e,wv,' | '.join('%s %s pred %.2f paired-null %s'%(r,f(S((k,wv,e,r))),1e3*pk.pred(W,r,pk.ovb(dp),v),f(S((k,wv,e,r))-S((k,wv,'0',r)))) for r in RES))
    for q in ABC:
        rr=lambda g:q[0]*((pk.FT[:,None]/18)**g)*(np.sin(pk.TH)**2 if q[1]=='sin2' else np.tan(pk.TH)**2)
        print('AB rho0 %.1f %s gam %+.1f rhoAB %.1f'%q,' | '.join('%s %s paired %s closed %.2f'%(r,f(S(('ab',)+q+(r,))),f(S(('ab',)+q+(r,))-S(('g','flat','0',r))),1e3*float(pk.design(W,r)[0]@np.log(np.abs(1+rr(q[2]))).ravel())) for r in RES))
