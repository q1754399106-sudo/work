from study import *
from align import aligned
from functools import lru_cache
get=lru_cache(None)(aligned)
tiles=trainers._build_interior_tiles(nx=700,chunk_nx=128,margin=16)
assert [u for i,j,a,b in tiles for u in range(i+a,i+b)]==list(range(700))
results={}
@torch.no_grad()
def replay(path):
    cfg=json.loads(path.read_text())
    seed=cfg['seed']
    tag=path.stem[:-6]
    L=get(cfg['inv'])
    y=add_gaussian_noise_snr(get(cfg['source'])@x,5.,np.random.default_rng(seed))
    assert sha(y)==cfg['hash']
    scale=np.sqrt(np.mean(y*y))
    p,c=estimate_structure_tensor_dip(y)
    ctx=models.precompute_hqs_context(y/scale,tw,L_Q=L,device=torch.device(dev))
    Y,P,C=[torch.tensor(v,dtype=torch.float32,device=dev) for v in (y/scale,p,c)]
    m=models.build_combo_model('T4_UnrolledProx','B4')
    replace_padding(m)
    m.load_state_dict(torch.load(f'out/{tag}_30.pt',weights_only=True,map_location='cpu'))
    m.cuda().eval()
    z=torch.cat([m(Y[:,i:j],P[:,i:j],C[:,i:j],hqs_ctx=ctx,x_offset=i)[:,a:b] for i,j,a,b in tiles],1).cpu().numpy()*scale
    ref=np.load(f'out/{tag}_30.npy')
    e=np.linalg.norm(z-ref)/np.linalg.norm(ref)
    assert e<1e-5
    results[tag]=float(e)
if __name__=='__main__':
    for path in sorted(Path('out').glob('*_input.json')):replay(path)
    assert len(results)==17
    print(len(results),max(results.values()))
    save(Path('replay.json'),results)
