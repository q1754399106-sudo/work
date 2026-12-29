from eval import *
from collections import defaultdict
root=Path('reference56') if Path('reference56').is_dir() else Path('D:/M56_run')
old=list(csv.DictReader(open(root/'sections.csv' if root.name=='reference56' else '../M56/results/sections.csv',encoding='utf-8-sig')))
rows=[];result=[]
@t.no_grad()
def test(split):
    if split=='standard':
        data=np.load(root/'standard120.npz')
        y,d,b=[data[k] for k in ('D_obs','D_sta','beta_true')]
        fn='standard120';off=0.
    else:
        y,d,b=[np.load(root/f'history_{k}.npy')[:,64:320] for k in ('D_obs','D_sta','beta_true')]
        s=np.maximum(np.sqrt(np.mean(y*y,axis=(1,2),keepdims=True)),1e-8)
        y,d=y/s,d/s
        fn='history';off=.256
    meta=json.load(open(root/(fn+'_meta.json')))
    ids=[r['mother_model_id'] for r in meta]
    ref=defaultdict(list)
    for r in old:
        if r['split']==split and r['arm']=='E':
            ref[r['id']].append([float(r['snr']),float(r['beta'])])
    assert set(ids)==set(ref) and all(len(a)==3 for a in ref.values())
    E=np.array([np.mean(ref[k],0) for k in ids])
    print(split,'E',E.mean(0),flush=True)
    x=t.cat([features(a.cuda()) for a in t.from_numpy(y).float().split(8)])
    for arm in ['full','base']:
        for arch in ['M2','M4']:
            scores=[]
            for seed in cfg['dev']:
                name=f'dev_{arch}_{arm}_{seed}'
                p=Path('checkpoints',name+'.pt')
                if not p.exists():continue
                net=loadnet(name)
                o=[net(a,offset=off,amp=True) for a in x.split(4)]
                z,be=[t.cat([r[k] for r in o]).cpu().numpy().astype(float) for k in ('d_hat','beta_hat')]
                norm=lambda v:np.sqrt(np.mean(v**2,(1,2)))
                a=np.column_stack([20*np.log10(norm(d.astype(float))/norm(z-d)),norm(be-b)])
                scores.append(a)
                for id,v,w in zip(ids,a,E):rows.append(dict(split=split,id=id,name=name,snr=v[0],beta=v[1],E_snr=w[0],E_beta=w[1]))
            if not scores:continue
            D=np.mean(scores,0)-E
            rng=np.random.default_rng(6056)
            ix=np.column_stack([rng.choice(g,(10000,len(g))) for g in np.array_split(np.arange(len(y)),4 if not off else 1)])
            lo,hi=np.quantile(D[ix].mean(1),[.025,.975],axis=0)
            r=dict(split=split,model=arch+'_'+arm,seeds=len(scores),snr=np.mean(scores,(0,1))[0],beta=np.mean(scores,(0,1))[1],d_snr=D.mean(0)[0],lo=lo[0],hi=hi[0],d_beta=D.mean(0)[1],blo=lo[1],bhi=hi[1])
            result.append(r);print(r,flush=True)
for split in ['standard','H']:test(split)
save(Path('results/vs56.csv'),result);save(Path('results/vs56_sections.csv'),rows)


