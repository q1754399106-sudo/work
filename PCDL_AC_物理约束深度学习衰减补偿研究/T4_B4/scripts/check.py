from fit import *
from strict import replace_padding
from trainers import set_deterministic_seed
torch.set_num_threads(2)
def new(key,seed):
    set_deterministic_seed(seed+100000,torch.device('cpu'))
    model=models.build_combo_model('T4_UnrolledProx',key)
    replace_padding(model)
    return model
for seed in range(61001,61004):
    base=new('X1_CNN_NoLN',seed)
    for key in models.HYBRIDS:
        m=new(key,seed)
        for n,old in base.state_dict().items():
            k=n.split('.')
            if k[0]=='lats':k.insert(2,'cnn')
            assert torch.equal(m.state_dict()['.'.join(k)],old)
        for layer in m.lats:
            z=torch.randn(71,14)
            assert torch.equal(z,layer(z,z,torch.ones_like(z)))
print('PASS common X1 initialization and identity')
for key in models.HYBRIDS:
    files=sorted(Path('out').glob(f'*_{key}_30_48.pt'))
    for path in files:
        m=new(key,int(path.name.split('_')[0]))
        old={n:v.clone() for n,v in m.state_dict().items()}
        m.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
        for n,v in m.state_dict().items():
            if 'qkv.weight' in n:
                assert all((q-q0).abs().max()>0 for q,q0 in zip(v.chunk(3),old[n].chunk(3)))
    for layer in m.lats:
        x=torch.randn(72,15,requires_grad=True)
        s=torch.zeros_like(x)
        assert torch.equal(layer(x,s,s),x)
        c=torch.ones_like(x)
        # Isolate extra branch without cancellation from two CNN backward passes.
        layer.cnn.forward=lambda u,*args: torch.zeros_like(u)
        out=layer(x,s,c)
        layer.bypass=True
        residual=out-layer(x,s,c)
        residual[:,7].square().mean().backward()
        assert all(torch.isfinite(q).all() and q.abs().max()>0 for q in layer.qkv.weight.grad.chunk(3))
        reach=x.grad.abs().sum(0)>1e-12
        expected=(torch.arange(15)-7).abs()<={'B4P':0,'B4L':3,'B4':14}[key]
        assert torch.equal(reach,expected),(key,reach)
    print(key,len(files),'PASS QKV updates, gradients, branch reach and zero gate')

