from fit import *
from trainers import set_deterministic_seed
torch.set_num_threads(2)
for key in models.AXES:
    set_deterministic_seed(161001,torch.device('cpu'))
    m=models.build_combo_model('T4_UnrolledProx',key)
    z=torch.randn(71,8)
    for layer in m.lats:
        layer.offset=0
        assert torch.equal(layer(z,z,z),z)
    for path in sorted(Path('out').glob(f'*_{key}_30_48.pt')):
        seed=int(path.name.split('_')[0])
        set_deterministic_seed(seed+100000,torch.device('cpu'))
        m=models.build_combo_model('T4_UnrolledProx',key)
        before={n:v.clone() for n,v in m.state_dict().items()}
        m.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
        for n,v in m.state_dict().items():
            if 'qkv.weight' in n:
                assert all((a-b).abs().max()>0 for a,b in zip(v.chunk(3),before[n].chunk(3)))
    for layer in m.lats:
        layer.offset=0
        assert torch.equal(layer(z,z,z*0),z)
        layer(z,z,torch.ones_like(z)).square().mean().backward()
        for mod in (layer.time,layer.space):
            assert all(torch.isfinite(q).all() and q.abs().max()>0 for q in mod.qkv.weight.grad.chunk(3))
    print(key,'passed',len(list(Path('out').glob(f'*_{key}_30_48.pt'))))
