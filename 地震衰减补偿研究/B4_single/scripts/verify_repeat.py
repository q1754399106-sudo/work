from single import *
from diagnose import write
rows=[];checks={}
@torch.no_grad()
def test():
    for seed in range(62001,62004):
        for src in ['-3','0','3']:
            tag=f'S_{src}_4_{seed}'
            dest=out if seed==62001 else Path('repeat')
            r=json.loads((dest/(tag+'.json')).read_text())
            a=r['history'][-1];u=a['u']
            m,Y,P,C,T,scale,lat,F,h=setup(src,'KJ',seed)
            assert h==r['hash']
            m.load_state_dict(torch.load(dest/(tag+'.pt'),weights_only=True,map_location=dev))
            m.eval()
            ctx=context(Operator('KJ'),tensor(u),Y,T)
            z=torch.cat([predict(m,Y,P,C,ctx,t) for t in tiles],1).cpu().numpy()*scale
            ref=np.load(dest/(tag+'.npy'))
            e=np.linalg.norm(z-ref)/np.linalg.norm(ref)
            assert e<1e-5 and abs(metrics(z)['snr']-a['snr'])<1e-5
            checks[tag]=float(e)
            rows.append(dict(seed=seed,target=int(src),estimate=u,err=abs(u-int(src)),snr=a['snr'],sha=h))
    write('seeds',rows)
    save(Path('verified_seeds.json'),checks)
    for t in [-3,0,3]:
        v=[r['estimate'] for r in rows if r['target']==t]
        print(t,v,np.mean(v),np.std(v,ddof=1))
    print('mae',np.mean([r['err'] for r in rows]),'replay',max(checks.values()))
test()
