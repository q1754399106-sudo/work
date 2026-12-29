# Auditor's own recomputation from per_seed.npz. No import of executor code.
import numpy as np, json, sys
T95=1.9623414611334487 # t(0.975,999)
R=sys.argv[1]; sys.path.insert(0,R+'/review_probe_v3'); import importlib.util
sp=importlib.util.spec_from_file_location('bt',sys.argv[2]); bt=importlib.util.module_from_spec(sp); sp.loader.exec_module(bt)
import pk
z=np.load(R+'/results/per_seed.npz'); J=json.load(open(R+'/results/raw_results.json',encoding='utf8')); FZ=json.load(open(R+'/results/freeze_params.json'))
RES=('res1','res2'); TN=2.3646242510102993; LO,HI=1000/600,1000/30
print('## t_cal')
tc={}
for w in('wide','mid','std'):
    for m,nm in((0,'t_cal'),(1,'t_cal_loc')):
        x=z[w][:,:,m]; 
        for r in(0,1):
            v=[]
            for c in range(4):
                e,s=x[:,c,r,0],x[:,c,r,1]; u=np.where((e>LO)&(e<HI),e/s,-np.inf); v.append(np.sort(u)[::-1][int(np.floor(.04*1000))])
            t=max(TN,max(v)); tc[w,nm,r]=t
            print(w,nm,RES[r],[round(float(q),4) for q in v],'t=%.6f json diff %.1e'%(t,t-FZ[nm][w][RES[r]]))
# case list: order is claimed = tier_a.specs(); rebuild from JSON cells order (unique, main method)
cs=[c for c in J['cells'] if c['res']=='res1' and c['method']=='R1@t_cal']; print('cases',len(cs))
def find(**k):
    q=[i for i,c in enumerate(cs) if all((c['AB'][a[3:]] if a.startswith('AB_') else c[a])==b for a,b in k.items())]; assert len(q)==1,(k,q); return q[0]
def g1(e,c): return find(group='G1',eta=e,colour=c)
dd=z['dd']; cm=z['comparators']; prim=[i for i,c in enumerate(cs) if c['group'] in('G1','G5','G6','G7','G8')]; pi={i:k for k,i in enumerate(prim)}; print('primary',len(prim))
def ci(x): h=T95*x.std(ddof=1)/x.size**.5; return x.mean()-h,x.mean()+h
def wil(k,n=1000,q=1.959963984540054):
    p=k/n; d=1+q*q/n; c=(p+q*q/2/n)/d; h=q*np.sqrt(p*(1-p)/n+q*q/4/n/n)/d; return c-h,c+h
gate=lambda e,s,t:(e>LO)&(e<HI)&(e/s>t)
a0=[pk.design(pk.WINS['wide'],r)[3] for r in RES]; fb=np.arange(10,34.01,.4); print('a0',a0,len(fb))
rng=np.random.default_rng(490001); BI=rng.integers(0,1000,(2000,1000))
G={}
for r in(0,1):
    t=tc['wide','t_cal',r]; print('\n#####',RES[r],'t',t)
    H=lambda e,c:dd[:,g1(e,c),r,0]; S=lambda e,c:dd[:,g1(e,c),r,1]; L0=lambda e,c:cm[:,pi[g1(e,c)],0,r,0]
    h=H(0,0); A1=(h.mean(),ci(h),h.std(ddof=1),L0(0,0).std(ddof=1)); G[r,'A1']=abs(A1[0])<=1 and min(A1[1])>=-1.5 and max(A1[1])<=1.5 and A1[2]<A1[3]; print('A1',A1,G[r,'A1'])
    ok=True
    for c in(-.8,-.4,.4):
        d=H(0,c)-H(0,0); l=L0(0,c)-L0(0,0); s=1-abs(d).mean()/abs(l).mean(); b=1-abs(d)[BI].mean(1)/abs(l)[BI].mean(1); lo=np.percentile(b,2.5); o=s>=.85 and lo>=.8 and abs(d.mean())<=1.5; ok&=o; print('A2',c,s,lo,d.mean(),'loc shift',l.mean(),o)
    G[r,'A2']=ok; ok=True
    for e in(4,10):
        for c in(0,-.8):
            q=(H(e,c)-H(0,c))/e; i=ci(q); o=.85<=q.mean()<=1.15 and i[0]>=.8 and i[1]<=1.2; ok&=o; print('A3',e,c,q.mean(),i,o)
    G[r,'A3']=ok; ok=True
    def dl(e,c,op):
        on=gate(H(e,c),S(e,c),t); u=np.where(on,H(e,c),0); L=lambda q:np.asarray(bt.loss_band(a0[r],e/1000,np.asarray(q,float)/1000,fb,op)); return on,L(u)-L(np.zeros(1))[0],L(np.zeros(1))[0]
    for c in(0,-.8,-.4,.4):
        on,d1,_=dl(0,c,'W1b20'); _,d2,_=dl(0,c,'UQWSym20'); k=on.sum(); o=k/1000<=.05 and wil(k)[1]<=.085 and d1.mean()<=.025 and d2.mean()<=.025; ok&=o; print('A4a',c,k/1000,wil(k)[1],d1.mean(),d2.mean(),o)
    G[r,'A4a']=ok; ok=True; okc=True
    for c in(0,-.8):
        on,_,_=dl(10,c,'W1b20'); k=on.sum(); o=k/1000>=.5 and wil(k)[0]>=.44; ok&=o; print('A4b',c,k/1000,wil(k),o)
        for op in('W1b20','UQWSym20','ideal'):
            _,d,L=dl(10,c,op); o=d.mean()<=-.15*L and ci(d)[1]<0; print('A4c',c,op,d.mean(),'Loff',L,'rel',d.mean()/L,ci(d)[1],o)
            if op!='ideal': okc&=o
    G[r,'A4b']=ok; G[r,'A4c']=okc; ok=True
    for v,e in(('VG',0),('VG',4),('VG',10),('VC',0),('VR',0)):
        i=find(group='G2',velocity=v,eta=e,overburden=True); j=find(group='G2',velocity=v,eta=0,overburden=False); p=1000*pk.pred(pk.WINS['wide'],RES[r],pk.ovb(e/1000),getattr(pk,v)); q=(dd[:,i,r,0]-dd[:,j,r,0]).mean(); o=abs(q-p)<=.5; ok&=o; print('A5a',v,e,'paired',q,'pred',p,'diff',q-p,o)
    G[r,'A5a']=ok; ok=True
    for r0 in(-.5,.5):
        for psi in('sin','tan'):
            i=find(group='G4',eta=0,AB_rho0=r0,AB_psi=psi,AB_gamma=0,AB_rho=1); m=dd[:,i,r,0].mean(); o=abs(m)<=1; ok&=o; print('A5b',r0,psi,m,o)
    G[r,'A5b']=ok; ok=True
    for hm in(300,600):
        i=find(group='G3',hmax=hm); m=(dd[:,i,r,0]-H(0,0)).mean(); o=abs(m)<=1; ok&=o; print('A5c',hm,m,o)
    G[r,'A5c']=ok
print(); bad=0
for (r,k),v in G.items(): j=J['gates'][RES[r]][k]['pass']; bad+=j!=bool(v); print(RES[r],k,'mine',bool(v),'json',j)
print('gate mismatches',bad)
for r in RES: print(r,'W',J['gates'][r]['W'])
# every G-cell: recompute basic stats for all methods
IX={0:None}; n=mx=0; worst={}
from itertools import groupby
MI={'B0_loc_θ0@t_nom':(0,TN),'B0_loc_θ0@t_cal':(0,None),'Abl_DD_f':(1,TN),'R2_Hausman':(2,TN)}
idx=-1; last=None
for c in J['cells']:
    key=json.dumps([c[k] for k in('group','window_set','wavelet','whitened','snr_db','hmax','velocity','overburden','eta','colour','AB')]);
    if key!=last: idx+=1; last=key
    r=RES.index(c['res']); m=c['method']; w=c['window_set']
    if m=='Always-OFF': e=np.zeros(1000); on=np.zeros(1000,bool); use=e
    elif m=='Oracle': e=np.full(1000,float(c['eta'])); on=np.ones(1000,bool); use=e
    elif m in MI:
        k,t=MI[m]; t=t or tc[w,'t_cal_loc',r]; e,s=cm[:,pi[idx],k,r].T; on=gate(e,s,t); use=np.where(on,e,0)
    else:
        e,s=dd[:,idx,r].T; on=np.ones(1000,bool) if m=='R1_Always-ON' else gate(e,s,TN if m=='R1@t_nom' else tc[w,'t_cal',r]); use=np.clip(e,0,HI) if m=='R1_Always-ON' else np.where(on,e,0)
    v=dict(WINS=0); a=pk.design(pk.WINS[w],c['res'],getattr(pk,c['velocity']))[3]
    chk={'mean':e.mean()-c['mean'],'sd':e.std(ddof=1)-c['sd'],'p':on.mean()-c['p_on'],'q':np.max(abs(np.percentile(e,[2.5,16,50,84,97.5])-list(c['quantiles'].values())))}
    for op in('W1b20','UQWSym20','ideal'): 
        L=lambda q:np.asarray(bt.loss_band(a,c['eta']/1000,np.asarray(q,float)/1000,fb,op)); chk['L_'+op]=L(use).mean()-c['loss'][op]['mean']
    for k,v in chk.items(): worst[k]=max(worst.get(k,0),abs(v))
    n+=1
print('cells rows checked',n,'cases',idx+1,'max abs diff',worst)
