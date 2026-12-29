from fit import *
from strict import replace_padding
from trainers import set_deterministic_seed
set_deterministic_seed(1,torch.device('cpu'))
torch.set_num_threads(4)
@torch.no_grad()
def check(seed,h):
    d=make_step_fault_benchmark(snr_db=5,seed=seed,throw_ms=h,q_const=50.)
    for k in ('D_obs','D_sta','D_clean_att'): d[k]=d[k][:,87:135].copy()
    d['fault_left_idx']=23
    y=d['D_obs'];scale=np.sqrt(np.mean(y*y))
    p,c=map(torch.Tensor,estimate_structure_tensor_dip(y))
    tw=build_time_weight(nt=1200,dt=.001,q_eff=50.,f_dom=30.,max_gain=4.)
    yc=d['D_clean_att']/scale
    ctx=models.precompute_hqs_context(yc,tw,L_Q=d['L_Q'])
    z0=ctx
    nets={}
    for arm in ('X1on','X1off','X1cut'):
        m=models.build_combo_model('T4_UnrolledProx','X1_CNN_NoLN')
        replace_padding(m)
        m.load_state_dict(torch.load(f'out/{seed}_5_{h}_{arm}_30_48.pt',weights_only=True,map_location='cpu'))
        nets[arm]=m.eval()
    result={arm:fault_scores(m(torch.Tensor(yc),p,c,hqs_ctx=z0).numpy().astype(float)*scale,d)['E_both'] for arm,m in nets.items()}
    alternatives={a:[] for a in nets}
    for side,shift in enumerate((0,h)):
        t=np.arange(1200)[:,None]
        i=np.arange(48)[None,:]
        sta=np.zeros_like(y)
        for t0,amp in d['events_ms_amp']:
            a=(np.pi*30*.001*(t-t0-.3*(i-23)-shift))**2
            sta+=amp*(1-2*a)*np.exp(-a)
        z=d['L_Q']@sta/scale
        keep=slice(24) if not side else slice(24,None)
        assert np.allclose(z[:,keep],yc[:,keep],atol=1e-10)
        z[:,keep]=yc[:,keep]
        ctx=models.precompute_hqs_context(z,tw,L_Q=d['L_Q'])
        for arm,m in nets.items():
            cf=m(torch.Tensor(z),p,c,hqs_ctx=ctx).numpy().astype(float)*scale
            alternatives[arm].append(cf[:,keep])
    for arm in nets:result[arm+'CF']=fault_scores(np.hstack(alternatives[arm]),d)['E_both']
    return result
scores={str(h):[check(s,h) for s in range(61001,61004)] for h in [30,60]}
save(Path('clean_all.json'),scores)
for k,v in scores.items():print(k,{a:np.mean([r[a] for r in v]).item() for a in v[0]})
