from run_h import *
import models,trainers
from strict import replace_padding
torch.set_num_threads(3)
d=np.load('data.npz')
cfg=json.loads(Path('setup.json').read_text())
scale=d['scale'].item()
assert sha(d['y'])==cfg['hash']
tiles=cfg['tiles']
assert [k for i,j,a,b in tiles for k in range(i+a,i+b)]==list(range(1360))
ctx=models.precompute_hqs_context(d['y']/scale,d['tw'],L_Q=d['L'],device=torch.device('cuda'))
Y,P,C=[torch.Tensor(v).cuda() for v in (d['y']/scale,d['p'],d['c'])]
def infer(m,ts):
    with torch.no_grad():
        return torch.cat([m(Y[:,i:j],P[:,i:j],C[:,i:j],hqs_ctx=ctx,x_offset=i)[:,a:b] for i,j,a,b in ts],1).cpu().numpy()*scale
shifted=[(max(0,i-20),min(1360,j+20),i-max(0,i-20),j-max(0,i-20)) for i,j in zip([0]+list(range(40,1360,80)),list(range(40,1360,80))+[1360])]
out={}
for n,key in [('B4new','B4'),('B4','B4'),('X1','X1_CNN_NoLN'),('ATS','ATS'),('X3','X3_LocalAttn')]:
    ep=int(sys.argv[1])
    m=models.build_combo_model('T4_UnrolledProx',key)
    replace_padding(m)
    m.load_state_dict(torch.load(f'out/{n}_{ep}.pt',map_location='cpu',weights_only=True))
    m.cuda().eval()
    z=infer(m,tiles)
    ref=np.load(f'out/{n}_{ep}.npy')
    err=np.linalg.norm(z-ref)/np.linalg.norm(ref)
    assert err<1e-4
    zs=infer(m,shifted)
    x=d['x']
    out[n]=dict(replay_error=err,shift_difference=np.linalg.norm(zs-z)/np.linalg.norm(z),shift_snr=20*np.log10(np.linalg.norm(x)/np.linalg.norm(x-zs)))
    print(n,out[n],flush=True)
save(Path(f'verified_{ep}.json'),out)
