# Does doubling +p (dropping -p) alone reproduce the archived failed S5 readings?  Auditor code.
import numpy as np, json, sys
R=sys.argv[1]; sys.path.insert(0,R+'/review_probe_v3'); import pk, pk3
et={0:pk.cst(0.),10:pk.cst(.01)}; M,KK,MSK,TAU=pk3.mats(et,basis=1,keepK=True); P=pk3.PG; w=np.where(abs(P)<1e-12,float(sys.argv[2]),np.where(P>0,2.,0.))
AT={e:np.array([pk.att(q,pk.VG,et[e]) for q in P]) for e in et}; MF={}
for q in KK:
    MF[q]={}
    for e in et:
        m=0
        for x,k in zip(pk3.FS,KK[q]):
            if k is None: continue
            D=MSK*np.exp(-2j*np.pi*x*TAU-np.pi*x*AT[e]); m=m+(k[0]*w)@D+(k[1]*w)@D.conj()
        MF[q][e]=m
F=json.load(open(R+'/results/selfcheck/failed/selftests.json')); P0=json.load(open(R+'/results/selfcheck/repaired/pre.json',encoding='utf8'))
a=[];b=[]
for s in range(300001,300011):
    r=pk.refl(s)
    for e in(0,10):
        for tag,X,o in(('f',{q:MF[q][e] for q in MF},a),('g',{q:M[q][e,0] for q in M},b)):
            E={q:pk.EB(X[q],r) for q in X}
            for q in pk3.RES: h,se=pk.reads(E[q],E['anc'],pk.design(pk3.W,q)[0][None]); o.append((h[0],se[0]))
f=np.array([x[3:] for x in F['S5']['independent']],float); g=np.array([x[3:] for x in P0['selftests']['S5']['independent']],float)
print('failed version reproduced by the +p doubling alone: max diff',abs(np.array(a)-f).max()); print('repaired vs auditor: max diff',abs(np.array(b)-g).max()); d=f-g; print('mean shift caused by bug  res1 %.3f res2 %.3f'%(d[0::2,0].mean(),d[1::2,0].mean()))
print({k:(v['value'],v['pass']) for k,v in P0['selftests'].items()})
