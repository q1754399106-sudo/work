import numpy as np, json, sys, itertools, importlib.util
R=sys.argv[1]; sys.path.insert(0,R+'/review_probe_v3'); import pk, pk3
sp=importlib.util.spec_from_file_location('bt',sys.argv[2]); bt=importlib.util.module_from_spec(sp); sp.loader.exec_module(bt)
Z=np.load(R+'/results/per_seed.npz'); J=json.load(open(R+'/results/raw_results.json',encoding='utf8')); T=[2.7271338552087494,2.8945547647428027]; fb=np.arange(10,34.01,.4)
M=pk.build('wide',{0:pk.cst(0.),10:pk.cst(.01)})['8-38t3','flat']; PM=list(itertools.permutations(range(6))); mx=0
for i in np.random.default_rng(3).choice(1000,40,replace=False):
    r=pk.refl(410001+i)
    for j,e in enumerate((0,10)):
        L={q:.5*np.log((abs(M[q][e]@r)**2).sum(1)).reshape(25,6) for q in M}
        for a,q in enumerate(('res1','res2')):
            g=pk.design(pk.WINS['wide'],q)[0].reshape(25,6); d=L[q]-L['anc']; v=np.array([(g[:,list(p)]*d).sum() for p in PM]); mx=max(mx,abs((v>=v[0]-1e-12).mean()-Z['rank'][i,j,a]))
print('G9 rank 40 seeds max diff',mx)
for p in J['perm']:
    u=Z['rank'][:,(0,10).index(p['eta']),('res1','res2').index(p['res'])]; print('perm summary diff',abs(u.mean()-p['rank_mean']),abs((u<=.05).mean()-p['p_le_005']),abs((u>=.95).mean()-p['p_ge_095']))
for wi,nm in enumerate(('F-11 A','F-1 A')):
    for r in(0,1):
        a=pk.design(pk.WINS['wide'],('res1','res2')[r])[3]; D=J['well'][nm]['descriptive']; on=lambda x:(x[...,0]>1000/600)&(x[...,0]<1000/30)&(x[...,0]/x[...,1]>T[r])
        h0=Z['h0'][:,wi,r]; h=Z['h10'][:,204*wi,r]; u=np.where(on(h),h[:,0],0)/1000
        out={op:1-np.mean(bt.loss_band(a,.01,u,fb,op))/bt.loss_band(a,.01,np.zeros(1),fb,op)[0] for op in('W1b20','UQWSym20','ideal')}
        print(nm,'res',r+1,'false_on',on(h0).mean(),D['false_on'][r],'loss reduction',{k:(round(float(v),4),round(D['loss_reduction'][k][r],4)) for k,v in out.items()})
