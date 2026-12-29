from cal import *
from summary_cal import read
models.hqs_exact_solve=solve
@torch.no_grad()
def replay():
    rows,_=read()
    assert len(rows)==20
    res={}
    for r in rows:
        tag=r['tag']
        m,Y,P,C,T,scale,lat,F,h=setup(r['src'],r['k'],r['seed'])
        assert h==r['hash']
        m.load_state_dict(torch.load(out/(tag+'.pt'),map_location=dev,weights_only=True))
        m.eval()
        ctx=context(Operator(r['k']),tensor(r['u']),Y,T)
        z=torch.cat([predict(m,Y,P,C,ctx,t) for t in tiles],1).cpu().numpy()*scale
        ref=np.load(out/(tag+'.npy'))
        e=np.linalg.norm(z-ref)/np.linalg.norm(ref)
        assert e<1e-5
        res[tag]=float(e)
    save(Path('verified.json'),res)
    print(len(res),max(res.values()))
replay()
