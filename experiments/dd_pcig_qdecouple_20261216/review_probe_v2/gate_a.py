"""Operating characteristics of v2 gates A1-A4 from the 1200-realisation pool of run_a.py (resampled DEV=150 + CONFIRM=300)."""
import numpy as np,os,sys
import pk,bridge_theory as BT
R=np.load(os.path.join(os.environ['TMPOUT'],'a.npy')); N=len(R); rng=np.random.default_rng(7199999)
F=np.arange(10,34.01,.4); WN=list(pk.WINS); BN=list(pk.BANDS); H=np.linspace(0,1/30,601); RES=('res1','res2'); CS=(0,-.8,-.4,.4)
LT={}
for w in WN:
    for r in RES:
        a=pk.design(pk.WINS[w],r)[3]
        for op in('W1b20','UQWSym20'):
            for e in(0,10): LT[w,r,op,e]=BT.loss_band(a,e/1e3,H,F,op)
on=lambda y,s,t:(y>1e3/600)&(y<1e3/30)&(y>t*s)
def wil(k,n): p=k/n; z=1.96; d=1+z*z/n; c=p+z*z/2/n; q=z*np.sqrt(p*(1-p)/n+z*z/4/n/n); return (c-q)/d,(c+q)/d
def tcal(X,wavs,al,cols=(0,)):  # smallest t>=t_nom with empirical open rate<=al in EVERY calibration cell
    t=BT.T975_7
    for iv in wavs:
        for ir in(0,1):
            for c in cols:
                y,s=X[:,iv,ir,c,0,0,0],X[:,iv,ir,c,0,0,1]; q=np.sort(np.where((y>1e3/600)&(y<1e3/30),y/s,-9))[::-1]; k=int(np.floor(al*len(y))); t=max(t,q[k])
    return t
def dL(w,r,op,e,y,o): L=LT[w,r,op,e]; return np.where(o,np.interp(y/1e3,H,L)-L[0],0.),L[0]
def confirm(X,w,t,wavs,al0=.05,uw=.085):
    ok={k:True for k in('A1','A2','A3','A4a_null_open','A4b_open','A4c_loss','A4a_null_loss')}
    n=len(X)
    for iv in wavs:
        for ir,r in enumerate(RES):
            Z=X[:,iv,ir]; d0=Z[:,0,0,0,0]; m=d0.mean(); ci=1.96*d0.std(ddof=1)/n**.5
            ok['A1']&=abs(m)<=1 and abs(m)+ci<=1.5
            for c in(1,2,3):
                x=Z[:,c,0,0,0]-d0; l=Z[:,c,0,1,0]-Z[:,0,0,1,0]; ok['A2']&=1-abs(x).mean()/abs(l).mean()>=.85 and abs(x.mean())<=1.5
            for c in(0,1):
                for e,h in((1,4),(2,10)): q=(Z[:,c,e,0,0]-Z[:,c,0,0,0])/h; ok['A3']&=.85<=q.mean()<=1.15
                y,s=Z[:,c,2,0,0],Z[:,c,2,0,1]; o=on(y,s,t); ok['A4b_open']&=o.mean()>=.5 and wil(o.sum(),n)[0]>=.44
                for op in('W1b20','UQWSym20'): x,L0=dL(WN[w],r,op,10,y,o); ok['A4c_loss']&=x.mean()<=-.15*L0 and x.mean()+1.96*x.std()/n**.5<0
            for c in range(4):
                y,s=Z[:,c,0,0,0],Z[:,c,0,0,1]; o=on(y,s,t); ok['A4a_null_open']&=o.mean()<=al0 and wil(o.sum(),n)[1]<=uw
                for op in('W1b20','UQWSym20'): ok['A4a_null_loss']&=dL(WN[w],r,op,0,y,o)[0].mean()<=.025
    return ok
if __name__=='__main__':
    for wavs,nm in(((0,),'flat only'),((0,1),'flat+Ricker (as written)')):
        for al,cols in((.05,(0,)),(.025,(0,1,2,3))):
            print('== population (N=%d), gate wavelets: %s, t_cal target %.3f on colours %s'%(N,nm,al,cols))
            for iw,w in enumerate(WN):
                for ib,b in enumerate(BN):
                    if b=='10-34t2': continue
                    X=R[:,iw,ib]; t=tcal(X,wavs,al,cols); s=[]
                    for iv in wavs:
                        for ir,r in enumerate(RES):
                            p=[on(X[:,iv,ir,c,2,0,0],X[:,iv,ir,c,2,0,1],t).mean() for c in(0,1)]; q=[on(X[:,iv,ir,c,0,0,0],X[:,iv,ir,c,0,0,1],t).mean() for c in range(4)]
                            y,se=X[:,iv,ir,0,2,0,0],X[:,iv,ir,0,2,0,1]; g=[dL(w,r,op,10,y,on(y,se,t)) for op in('W1b20','UQWSym20')]
                            s.append('%s/%s Pon10 %.2f %.2f null max %.3f gain %s'%(('flat','rick')[iv],r,*p,max(q),' '.join('%+.0f%%'%(100*x.mean()/L) for x,L in g)))
                    print(' %-4s %-6s t_cal %.2f | '%(w,b,t)+' | '.join(s))
    print('== simulated studies: DEV 150 picks config+t_cal, CONFIRM 300; pass probability of each gate')
    for nm,wavs,al,cols in(('v2 as written, flat+Ricker',(0,1),.05,(0,)),('v2 rules but flat only',(0,),.05,(0,)),('flat only, t_cal target 0.025 on 4 colours',(0,),.025,(0,1,2,3)),('flat+Ricker, t_cal 0.025 on 4 colours',(0,1),.025,(0,1,2,3))):
        acc={};pick={};n=600; allp=0
        for _ in range(n):
            ix=rng.permutation(N); D,Cn=ix[:150],ix[150:450]; best=(-1,None,None)
            for iw in range(3):
                for ib in range(3):
                    X=R[D][:,iw,ib]; t=tcal(X,wavs,al,cols); good=True; p=1
                    for iv in wavs:
                        for ir in(0,1):
                            Z=X[:,iv,ir]; good&=abs(Z[:,0,0,0,0].mean())<=1 and all(1-abs(Z[:,c,0,0,0]-Z[:,0,0,0,0]).mean()/abs(Z[:,c,0,1,0]-Z[:,0,0,1,0]).mean()>=.9 for c in(1,2,3))
                            p=min(p,on(Z[:,0,2,0,0],Z[:,0,2,0,1],t).mean())
                    if good and p>best[0]: best=(p,(iw,ib),t)
            if best[1] is None: pick['none']=pick.get('none',0)+1; continue
            k=WN[best[1][0]]+' '+BN[best[1][1]]; pick[k]=pick.get(k,0)+1
            o=confirm(R[Cn][:,best[1][0],best[1][1]],best[1][0],best[2],wavs); allp+=all(o.values())
            for a,b in o.items(): acc[a]=acc.get(a,0)+b
        print(nm,'| picks',pick,'|',' '.join('%s %.2f'%(a,b/n) for a,b in acc.items()),'| ALL A1-A4 %.3f'%(allp/n),flush=True)
