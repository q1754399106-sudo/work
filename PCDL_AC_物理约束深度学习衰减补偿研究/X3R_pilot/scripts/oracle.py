from pilot import *
from strict import replace_padding
from trainers import set_deterministic_seed
set_deterministic_seed(100,torch.device('cpu'))
torch.set_num_threads(3)
@torch.no_grad()
def replay(seed,h):
    d=make_step_fault_benchmark(snr_db=5,seed=seed,throw_ms=h,q_const=50.)
    for k in ('D_obs','D_sta'):d[k]=d[k][:,87:135].copy()
    l=d['fault_left_idx']=23
    y=d['D_obs']
    scale=np.sqrt(np.mean(y**2))
    p,c=map(torch.Tensor,estimate_structure_tensor_dip(y))
    tw=build_time_weight(nt=1200,dt=.001,q_eff=50.,f_dom=30.,max_gain=4.)
    ctx=models.precompute_hqs_context(y/scale,tw,L_Q=d['L_Q'])
    y=torch.Tensor(y/scale)
    bias=reliability(y,p)
    cols=torch.arange(48)[None,:]
    rows=torch.arange(1200)[:,None]
    mask=torch.stack([((cols<=l)!=(cols+j<=l)) for j in range(-3,4)])
    ev=(cols>=l-2)&(cols<=l+3)&((rows-(cols-l)*.3-(cols>l)*h-torch.tensor([300,600,900])[:,None,None]).abs().amin(0)<=12)
    out=[]
    for arm in ('frozen',):
        stem=Path('out')/f'{seed}_5_{h}_{"X3" if arm=="frozen" else arm}_30_48'
        m=models.build_combo_model('T4_UnrolledProx','X1_CNN_NoLN' if arm=='X1' else 'X3_LocalAttn')
        replace_padding(m)
        m.load_state_dict(torch.load(stem.with_suffix('.pt'),map_location='cpu',weights_only=True))
        m.eval()
        if arm in ('R','frozen'):
            for layer in m.lats:layer.bias_map=mask.expand_as(bias).float()*(-1e4)
        pred=m(y,p,c,hqs_ctx=ctx).numpy().astype(float)*scale
        if arm!='frozen':
            assert np.allclose(pred,np.load(stem.with_suffix('.npy')),atol=2e-6),stem
        score=fault_scores(pred,d)
        row=dict(seed=seed,h=h,arm=arm,**{k:score[k] for k in ('snr_full','E_both','E_far','peak_rel_amp_err','throw_abs_err_ms','near_err','oob_growth_vs_obs')})
        if arm!='X1':
            mass=torch.stack([(layer.last_weights*mask).sum(0)[ev] for layer in m.lats])
            g=torch.stack([c[ev].clamp(0,1).square()*torch.sigmoid(4*layer.raw_gate-3) for layer in m.lats])
            row.update(cross=mass.mean().item(),effective=(mass*g).mean().item(),gate=g.mean().item())
        out.append(row)
    return out
if __name__=='__main__':
    for h in (30,0,60):
        for seed in (61001,61002,61003):
            target=Path('out')/f'{seed}_5_{h}_X1_30_48.json'
            for n in range(240):
                if target.exists():break
                time.sleep(1)
            assert target.exists()
            save(Path('oracle')/f'{seed}_{h}.json',replay(seed,h))
            print('verified',seed,h,flush=True)

