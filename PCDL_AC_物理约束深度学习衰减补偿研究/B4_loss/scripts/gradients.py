"""Weighted output gradients at the original full B4 solution, on normalized traces."""
from fit import *
import itertools
torch.set_num_threads(2)
rows=[]
for path in sorted(Path('out').glob('*_B4_*.json')):
    meta=json.loads(path.read_text())
    d=make_step_fault_benchmark(snr_db=5,seed=meta['seed'],throw_ms=meta['h'],q_const=50.)
    y=d['D_obs'][:,87:135].copy()
    assert sha(y)==meta['hash']
    p,c=map(torch.Tensor,estimate_structure_tensor_dip(y))
    scale=np.sqrt(np.mean(y*y))
    z=torch.tensor(np.load(path.with_suffix('.npy'))/scale,dtype=torch.float32,requires_grad=True)
    tw=torch.Tensor(build_time_weight(nt=1200,dt=.001,q_eff=50.,f_dom=30.,max_gain=4.))
    terms=dict(data=(((torch.Tensor(d['L_Q'])@z-torch.Tensor(y/scale))*tw[:,None])**2).sum(0).mean(),
       L1=.005*z.abs().sum(0).mean(),L2=.01*(z.square().sum(0)+1e-12).sqrt().mean(),
       Lat=meta['lat']*models.dip_steered_lateral_loss(z,p,c),OOB=4*models.oob_nullspace_loss(z,.001,85.))
    g={k:torch.autograd.grad(t,z)[0].flatten() for k,t in terms.items()}
    assert all(torch.isfinite(v).all() for v in g.values())
    row=dict(seed=meta['seed'],throw=meta['h'])
    for k in terms:
        row[k+'_weighted']=terms[k].item()
        row[k+'_grad']=g[k].norm().item()
    for a,b in itertools.combinations(g,2):
        row[a+'_'+b+'_cos']=torch.cosine_similarity(g[a],g[b],0).item()
    rows.append(row)
assert len(rows)==9
with open('gradients.csv','w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
for k in rows[0]:
    if k.endswith('_grad') or k.endswith('_weighted'):print(k,round(float(np.mean([r[k] for r in rows])),6))
