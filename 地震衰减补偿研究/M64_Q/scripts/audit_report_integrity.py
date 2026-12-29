from core import check
from analyze import read,R,json,np
check()
hist=set(json.load(open('data/history.json')))
meta=json.load(open('data/test_meta.json'))
assert len(hist)==3144 and len(meta)==len(set(r['refl_sha256'] for r in meta)-hist)==144
D={}
for s in range(61001,61004):
    for r in read(s):
        i=int(r['parent']);k=r['arm']
        assert s==int(r['seed']) and int(r['ms'])==meta[i]['start']*4==[0,256,384][i//48]
        assert int(r['regime'])==meta[i]['regime']==i%48//12
        assert (s,i,k) not in D
        D[s,i,k]=v={k:float(x) for k,x in r.items() if k!='arm'}
        assert np.isfinite(list(v.values())).all()
        if k in ('full','noNoise'):assert v['misfit']<1e-4
        if k in ('full','both','trueQ','qe','noNoise'):assert v['beta']<1e-5
assert len(D)==7776
for s in range(61001,61004):
    for i in range(144):
        assert D[s,i,'raw']['change']==0 and D[s,i,'pred']['change']>0
        assert abs(D[s,i,'full']['cleanSNR']-D[s,i,'noNoise']['cleanSNR'])<1e-5
        if i<48:
            for a,b in [('q60','constant'),('hist','pred'),('both','trueQ'),('edge','he'),('full','qe')]:
                assert abs(D[s,i,a]['snr']-D[s,i,b]['snr'])<1e-5
files=list(R.glob('case*.npz'));assert len(files)==6
for f in files:
    p=int(f.stem[4:]);z=np.load(f)
    for k in z.files[4:]:
        sn=20*np.log10(np.linalg.norm(z['truth'])/np.linalg.norm(z[k]-z['truth']))
        assert abs(sn-D[61001,p,k]['snr'])<1e-4
print('metadata, hashes, 7776 rows, full reconstruction, 6 x 18 cases OK')
rng=np.random.default_rng(64291202);T={}
for g,ids in [('0',range(48)),('256',range(48,96)),('384',range(96,144)),('late',range(48,144)),('strong',list(range(84,96))+list(range(132,144)))]:
    ix=np.hstack([rng.integers(i,i+6,(10000,6)) for i in range(0,len(ids)//2,6)])
    for k in ('snr','noise','phase','deep','cleanSNR','change'):
        A={r['arm']:np.array([[D[s,i,r['arm']][k] for i in ids] for s in range(61001,61004)]) for r in read('means') if r['group']==g}
        for r in read('means'):
            if r['group']==g:assert np.isclose(float(r[k]),A[r['arm']].mean())
        shap=[]
        for r in read('paired'):
            if r['group']!=g or r['metric']!=k:continue
            c=r['contrast']
            if c.startswith('Shapley'):
                a,b,d,e,f,h,j,l=[A[x] for x in ['pred','trueQ','hist','both','edge','qe','he','full']]
                vals={'Shapley_Q':(b-a,h-f,e-d,l-j),'Shapley_history':(d-a,e-b,j-f,l-h),'Shapley_boundary':(f-a,j-d,h-b,l-e)}[c]
                x=sum(w*v for w,v in zip([2,1,1,2],vals))/6
                shap.append(x)
            else:
                a,b=c.split('-');x=A[a]-A[b]
            assert np.allclose(x.mean(1),[float(r[j]) for j in ('s1','s2','s3')])
            T[c,g,k]=v=[x.mean(),*np.quantile(x.reshape(3,-1,2).mean((0,2))[ix].mean(1),[.025,.975])]
            assert np.allclose(v,[float(r[j]) for j in ('mean','lo','hi')],atol=1e-9)
        assert np.allclose(sum(shap),A['full']-A['pred'])
def u(a,g='late',k='snr'):return T[a,g,k]
c='trueQ-pred'
gate=json.load(open(R/'gate.json'))
tests=[u(c)[0]>=.2,u(c,'256')[1]>0,u(c,'384')[1]>0,u(c,'strong')[1]>=-.05,u(c,'strong','noise')[2]<=.02]
assert tests==list(gate['train'].values()) and all(tests)==gate['proceed']
assert all(u('pred-'+k)[1]>0 for k in ['q60','mean','swap'])==gate['spatial']
for k in ('hist','edge'):
    x=u(k+'-pred');assert (x[0]>=.2 and x[1]>0)==gate['redesign'][k]
assert len(read('field'))==30
print('PASS audit independent paired CIs, Shapley additivity and gate',gate)
