from single import *
@torch.no_grad()
def replay():
    results={}
    for src in ['-3','0','3']:
        m,Y,P,C,T,scale,lat,F,h=setup(src,'KJ',62001)
        op=Operator('KJ')
        m.eval()
        for path in sorted(list(out.glob('*.json'))+list(Path('baseline').glob('*.json'))):
            r=json.loads(path.read_text())
            if r['src']!=src:continue
            assert h==r['hash']
            m.load_state_dict(torch.load(path.with_suffix('.pt'),weights_only=True,map_location=dev))
            ctx=context(op,tensor(r['history'][-1]['u']),Y,T)
            z=torch.cat([predict(m,Y,P,C,ctx,t) for t in tiles],1).cpu().numpy()*scale
            ref=np.load(path.with_suffix('.npy'))
            err=np.linalg.norm(ref-z)/np.linalg.norm(ref)
            assert err<1e-5
            results[path.stem]=float(err)
    assert len(results)==27
    print(len(results),max(results.values()))
    save(Path('verified.json'),results)
replay()
