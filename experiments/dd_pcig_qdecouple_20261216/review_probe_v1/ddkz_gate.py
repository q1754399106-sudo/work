import numpy as np, sys, time
sys.path.insert(0,sys.argv[1])
import ddkz_check as C
TH,FT=C.TH,C.FT
z=np.arange(150,2180.1,5.); nt=2048; dt=.002
tw=4*np.log((1800+.5*z)/1800); fa=np.abs(np.fft.fftfreq(nt,dt))
bp=np.clip((fa-2)/3,0,1)*np.clip((60-fa)/12,0,1); blend=np.clip((z-850)/100,0,1)
WT={'anc':550.,'res1':1300.,'res2':1900.}
def build(fl=10,fh=34,df=.4,zh=None,hflat=300,hmax=400,S=lambda x:1.,etas=(0,.01),ovb=None):
    f=np.arange(fl,fh+.01,df); p=np.arange(-.36,.3601,.004)*1e-3
    MSK=np.clip((.97-np.abs(p)[:,None]*C.v(z)[None])/.06,0,1)
    TAU=np.array([C.at(C.tau(q),z) for q in p]); h=np.arange(-hmax,hmax+1,10.)
    wh=np.where(np.abs(h)<=hflat,1,.5+.5*np.cos(np.pi*(np.abs(h)-hflat)/max(hmax-hflat,1)))
    Wh=lambda k:np.cos(np.outer(k,h))@wh
    out={}
    for w,zc in WT.items():
        a,b=C.WIN[w] if zh is None else (zc-zh[w],zc+zh[w])
        i=np.where((z>=a)&(z<=b))[0]; hw=.5-.5*np.cos(2*np.pi*(z[i]-a)/(b-a))
        Ms={e:[np.zeros((FT.size*TH.size,z.size),complex) for _ in(0,1)] for e in etas}
        ph=np.array([hw*np.exp(-2j*np.pi*ft/np.cos(t)*(C.at(C.tau(np.sin(t)/C.v(zc)),z[i])-C.at(C.tau(np.sin(t)/C.v(zc)),zc))) for ft in FT for t in TH])
        kh=np.array([4*np.pi*ft*np.tan(t)/C.v(zc) for ft in FT for t in TH])
        AT={e:np.array([C.at(C.aint(q,(lambda x,e=e:e+0*x)),z) for q in p]) for e in etas}
        for x in f:
            E=MSK[:,i]*np.exp(2j*np.pi*x*TAU[:,i])
            W1=np.array([Wh(4*np.pi*x*p-k) for k in kh]); W2=np.array([Wh(4*np.pi*x*p+k) for k in kh])
            K1=W1*(ph@E.T); K2=W2*(ph@E.conj().T)
            for e in etas:
                D=S(x)*MSK*np.exp(-2j*np.pi*x*TAU-np.pi*x*AT[e]); Ms[e][0]+=K1@D; Ms[e][1]+=K2@D.conj()
        out[w]={e:Ms[e][0]+Ms[e][1] for e in etas}   # reflectivity is real
    return out
def refl(nx,dbc,seed,dx=50.,sx=150.):
    r=np.random.default_rng(seed); m=int(4*sx/dx); g=np.exp(-.5*(np.arange(-m,m+1)*dx/sx)**2)
    R=r.standard_normal((nt,nx+2*m)); R=np.array([np.convolve(q,g,'valid') for q in R])
    R=np.fft.fft(R,axis=0)*bp[:,None]; T=np.arange(nt)*dt
    g_=lambda c:np.array([np.interp(tw,T,q) for q in np.fft.ifft(R*((np.maximum(fa,1)/20)**c)[:,None],axis=0).real.T]).T
    b=g_(0); return (1-blend)[:,None]*b+blend[:,None]*(b if dbc==0 else g_(dbc))
nx=40; B=8; blk=np.repeat(np.arange(B),nx//B)
def ests(M,e,d):
    E={w:np.abs(M[w][e]@d)**2 for w in WT}; o={}
    for r in('res1','res2'):
        a0=C.Aunif(r,[0.])[0]
        def one(m): 
            D=(.5*np.log(E[r][:,m].mean(1)/E['anc'][:,m].mean(1))).reshape(FT.size,TH.size)
            return C.est(D,r),-1e3*np.polyfit(FT,D[:,0],1)[0]/np.pi/a0
        full=np.array(one(np.ones(nx,bool))); J=np.array([one(blk!=b) for b in range(B)])
        Cv=(B-1)/B*(J-J.mean(0)).T@(J-J.mean(0))
        sd2,sv2,svd=Cv[0,0],Cv[1,1],Cv[0,1]; s2=max(sd2+sv2-2*svd,1e-12); dl=full[1]-full[0]
        wv=np.clip((sd2-svd)/(s2+max(dl*dl-s2,0)),0,1); r2=wv*full[1]+(1-wv)*full[0]
        se2=np.sqrt(max(wv*wv*sv2+(1-wv)**2*sd2+2*wv*(1-wv)*svd,0))
        o[r]=(full[0],np.sqrt(sd2),full[1],np.sqrt(sv2),r2,se2,wv)
    return o
opn=lambda e,s,t=2.3646:(e>1e3/600)&(e<1e3/30)&(e/s>t)
if __name__=='__main__':
    rick=lambda x:(x/20)**2*np.exp(1-(x/20)**2)
    cfg={'proposal (10-34 Hz, h 300/400)':{}, 'proposal + Ricker20':dict(S=rick), 'band 4-50 Hz':dict(fl=4,fh=50),
         'band 4-50, h 800/1000':dict(fl=4,fh=50,hflat=800,hmax=1000),'band 4-50, h 800/1000, half-win x1.5':dict(fl=4,fh=50,hflat=800,hmax=1000,zh={'anc':225,'res1':300,'res2':300})}
    N=150
    for n,k in cfg.items():
        t=time.time(); M=build(**k); q={e:[ests(M,e,refl(nx,0,s)) for s in range(N)] for e in(0,.01)}
        for r in('res1','res2'):
            a=np.array([x[r] for x in q[0]]); b=np.array([x[r] for x in q[.01]])
            print('%-38s %s DD mean %.2f sd %.2f (jk se med %.2f) | loc mean %.2f sd %.2f (jk %.2f) | P(|DD0|<=1.5) %.2f | P(ratio10 in .75-1.25) %.2f | paired resp %.2f+-%.2f'%(n,r,a[:,0].mean(),a[:,0].std(ddof=1),np.median(a[:,1]),a[:,2].mean(),a[:,2].std(ddof=1),np.median(a[:,3]),np.mean(abs(a[:,0])<=1.5),np.mean(abs(b[:,0]/10-1)<=.25),(b-a)[:,0].mean()/10,(b-a)[:,0].std()/10),flush=True)
    M=build(etas=(0,.004,.01)); N=400
    AQ={}
    print('gate open rate, proposal config, noise-free, N=%d'%N)
    for c in(0,-.2,-.4,-.8,.4):
        ds=[refl(nx,c,5000+s) for s in range(N)]
        for e in(0,.004,.01):
            Q=[ests(M,e,d) for d in ds]
            AQ[c,e]={r:np.array([x[r] for x in Q]) for r in('res1','res2')}
            for r in('res1','res2'):
                a=np.array([x[r] for x in Q])
                print('dbc %.1f eta %4.1f %s open: R1 %.3f loc %.3f R2 %.3f | RMSE R1 %.1f loc %.1f R2 %.1f | median wV %.2f'%(c,1e3*e,r,*[opn(a[:,j],a[:,j+1]).mean() for j in(0,2,4)],*[np.sqrt(np.mean((a[:,j]-1e3*e)**2)) for j in(0,2,4)],np.median(a[:,6])),flush=True)

    R=('res1','res2'); g=lambda c,e,r,j=0:AQ[c,e][r][:,j]
    nul=np.all([abs(g(0,0,r))<=1.5 for r in R],0)
    tru=np.all([abs(g(c,e,r)/(1e3*e)-1)<=.25 for r in R for e in(.004,.01) for c in(0,-.8)],0)
    tru_p=np.all([abs((g(c,e,r)-g(c,0,r))/(1e3*e)-1)<=.25 for r in R for e in(.004,.01) for c in(0,-.8)],0)
    sup=np.all([abs(g(c,0,r)-g(0,0,r))<=.2*abs(g(c,0,r,2)-g(0,0,r,2)) for r in R for c in(-.8,-.4,.4)],0)
    ab=np.all([abs(g(c,0,r))<=2 for r in R for c in(-.8,-.4,.4)],0)
    for n,x in(('G0_NULL dbc=0 |DD|<=1.5',nul),('G0_TRUTH raw ratio',tru),('G0_TRUTH if paired difference',tru_p),('G0_COLOR paired suppression>=80%',sup),('G0_COLOR |DD|<=2.0',ab),('NULL+TRUTH raw+COLOR all',nul&tru&sup&ab)):
        print('joint pass, one seed (both windows, all cells): %-36s %.4f ; two independent seeds %.5f'%(n,x.mean(),x.mean()**2))
