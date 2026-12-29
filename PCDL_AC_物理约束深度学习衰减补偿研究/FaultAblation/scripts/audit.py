from fit import *
from strict import replace_padding
from trainers import set_deterministic_seed
from baselines import aci_1d_tw_unsupervised,aci_1d_tw_solve
set_deterministic_seed(1,torch.device('cpu'))
torch.set_num_threads(4)
@torch.no_grad()
def run_case(seed,h):
    d=make_step_fault_benchmark(snr_db=5,seed=seed,throw_ms=h,q_const=50.)
    for k in ('D_obs','D_sta','D_clean_att'): d[k]=d[k][:,87:135].copy()
    d['fault_left_idx']=23
    y=d['D_obs']; clean_y=d['D_clean_att']; L=d['L_Q']
    scale=np.sqrt(np.mean(y*y))
    p,c=map(torch.Tensor,estimate_structure_tensor_dip(y))
    tw=build_time_weight(nt=1200,dt=.001,q_eff=50.,f_dom=30.,max_gain=4.)
    t=np.arange(1200)[:,None];i=np.arange(48)[None,:]
    near=(i>=20)&(i<=27)
    wrong=np.zeros_like(y,dtype=bool); true=wrong.copy()
    inputs=[y,clean_y]
    for shift in (0,h):
        sta=np.zeros_like(y)
        for t0,amp in d['events_ms_amp']:
            a=(np.pi*30*.001*(t-t0-.3*(i-23)-shift))**2
            sta+=amp*(1-2*a)*np.exp(-a)
            if shift==0:
                wrong |= near & (abs(t-t0-.3*(i-23)-h*(i<=23))<=6+1e-9)
                true |= near & (abs(t-t0-.3*(i-23)-h*(i>23))<=6+1e-9)
        z=L@sta+(y-clean_y)
        keep=slice(None,24) if len(inputs)==2 else slice(24,None)
        assert np.allclose(z[:,keep],y[:,keep],atol=1e-11)
        z[:,keep]=y[:,keep]
        inputs.append(z if h else y)
    den=np.linalg.norm(d['D_sta'][true])
    # Stack independent RHS columns once and split before any network operations.
    ctx=models.precompute_hqs_context(np.hstack(inputs)/scale,tw,L_Q=L)
    contexts=[dict(ctx,rhs_eig=v.contiguous()) for v in ctx['rhs_eig'].split(48,dim=1)]
    rows={}
    def score(name,pred):
        s=fault_scores(pred,d)
        if h:assert abs(s['E_both']-np.linalg.norm((pred-d['D_sta'])[wrong])/den)<1e-8
        rows[name]={k:s[k] for k in ('E_both','E_far','snr_full','peak_rel_amp_err','throw_abs_err_ms','near_err','peak_pick_failed')}
    a,mu=aci_1d_tw_unsupervised(y/scale,L,tw)
    score('ACI',a*scale)
    score('ACIclean',aci_1d_tw_solve(clean_y/scale,L,tw,mu)*scale)
    score('input',y)
    init={}
    for arm in ('X0off','X0on','X1off','X1on','X1cut','X3'):
        stem=Path('prior' if arm=='X3' else 'out')/f'{seed}_5_{h}_{arm}_30_48'
        meta=json.loads(stem.with_suffix('.json').read_text())
        assert sha(y)==meta['hash']
        if arm!='X3':
            assert init.setdefault(arm[:2],meta['init'])==meta['init']
            assert (meta['lat']==0)==arm.endswith('off')
        m=models.build_combo_model('T4_UnrolledProx',{'X0':'X0_None_1D','X1':'X1_CNN_NoLN','X3':'X3_LocalAttn'}[arm[:2]])
        replace_padding(m)
        m.load_state_dict(torch.load(stem.with_suffix('.pt'),weights_only=True,map_location='cpu'))
        m.eval()
        def predict(j):
            return m(torch.Tensor(inputs[j]/scale),p,c,hqs_ctx=contexts[j]).numpy().astype(float)*scale
        pred=predict(0)
        assert np.allclose(pred,np.load(stem.with_suffix('.npy')),atol=2e-6),stem
        score(arm,pred)
        if arm=='X0off':score('X0clean',predict(1))
        cf=np.hstack((predict(2)[:,:24],predict(3)[:,24:]))
        if arm.startswith('X0') or h==0:assert np.max(abs(pred-cf))<1e-6
        score(arm+'CF',cf)
        rows[arm]['D']=float(np.linalg.norm((pred-cf)[wrong])/den) if h else None
    save(Path('audit')/f'{seed}_{h}.json',dict(seed=seed,h=h,mu=mu,rows=rows))
    print(seed,h,'verified',flush=True)
if __name__=='__main__':
    for h in (30,60,0):
        for seed in range(61001,61004):
            for _ in range(240):
                if Path(f'out/{seed}_5_{h}_X1cut_30_48.json').exists():break
                time.sleep(1)
            run_case(seed,h)
