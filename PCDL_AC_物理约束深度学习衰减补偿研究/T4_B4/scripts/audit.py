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
    inputs.extend([z-(y-clean_y) for z in inputs[2:4]])
    den=np.linalg.norm(d['D_sta'][true])
    # Stack independent RHS columns once and split before any network operations.
    ctx=models.precompute_hqs_context(np.hstack(inputs)/scale,tw,L_Q=L)
    contexts=[dict(ctx,rhs_eig=v.contiguous()) for v in ctx['rhs_eig'].split(48,dim=1)]
    rows={}
    def score(name,pred):
        s=fault_scores(pred,d)
        if h:assert abs(s['E_both']-np.linalg.norm((pred-d['D_sta'])[wrong])/den)<1e-8
        rows[name]={k:s[k] for k in ('E_both','E_far','snr_full','peak_rel_amp_err','throw_abs_err_ms','near_err','peak_pick_failed')}
    score('input',y)
    init={}
    for arm in ('X1on','X3','ATS','B4','B4P','B4L'):
        stem=Path('out')/f'{seed}_5_{h}_{arm}_30_48'
        meta=json.loads(stem.with_suffix('.json').read_text())
        assert sha(y)==meta['hash']
        assert init.setdefault("weights",(meta["lat"],meta["F"]))==(meta["lat"],meta["F"])
        if arm in models.HYBRIDS: assert init.setdefault("axial",meta['init'])==meta['init']
        key={'X0on':'X0_None_1D','X1on':'X1_CNN_NoLN','X3':'X3_LocalAttn'}.get(arm,arm)
        m=models.build_combo_model('T4_UnrolledProx',key)
        replace_padding(m)
        m.load_state_dict(torch.load(stem.with_suffix('.pt'),weights_only=True,map_location='cpu'))
        m.eval()
        def predict(j):
            return m(torch.Tensor(inputs[j]/scale),p,c,hqs_ctx=contexts[j]).numpy().astype(float)*scale
        pred=predict(0)
        assert np.allclose(pred,np.load(stem.with_suffix('.npy')),atol=2e-6),stem
        score(arm,pred)
        r=rows[arm]
        assert abs(r['snr_full']-meta['metrics']['snr_full'])<1e-5
        r['params']=sum(a.numel() for a in m.parameters())
        r['seconds']=meta['seconds']
        if h:
            for j,a,b,label in [(0,2,3,''),(1,4,5,'clean_')]:
                base=pred if j==0 else predict(j)
                cf=np.hstack((predict(a)[:,:24],predict(b)[:,24:]))
                if arm in ('X0on','AP','AT'):assert np.max(abs(base-cf))<1e-6
                r[label+'D']=float(np.linalg.norm((base-cf)[wrong])/den)
                r[label+'Ecf']=float(np.linalg.norm((cf-d['D_sta'])[wrong])/den)
                if j==1:r['clean_E']=float(np.linalg.norm((base-d['D_sta'])[wrong])/den)
        if arm in models.HYBRIDS:
            r['gate_mean']=float(torch.stack([u.gate.sigmoid() for u in m.lats]).mean())
            # No retraining: isolate the extra branch at inference.
            for u in m.lats:u.bypass=True
            bypass=predict(0)
            r['bypass_snr']=fault_scores(bypass,d)['snr_full']
            r['update_norm']=float(np.linalg.norm(pred-bypass)/np.linalg.norm(pred))
            if arm=='B4':
                for u in m.lats:u.bypass=False
                saved=models.Hybrid.forward.__globals__['F'].scaled_dot_product_attention
                # For a self-only mask, attention equals V.
                try:
                    models.Hybrid.forward.__globals__['F'].scaled_dot_product_attention=lambda q,k,v,**kw:v
                    diagonal=predict(0)
                finally:
                    models.Hybrid.forward.__globals__['F'].scaled_dot_product_attention=saved
                r['self_snr']=fault_scores(diagonal,d)['snr_full']
                r['self_delta_norm']=float(np.linalg.norm(pred-diagonal)/np.linalg.norm(pred))
    save(Path('audit')/f'{seed}_{h}.json',dict(seed=seed,h=h,rows=rows))
    print(seed,h,'verified',flush=True)
if __name__=='__main__':
    for h in (60,30,0):
        for seed in range(61001,61004):
            for _ in range(600):
                if Path(f'out/{seed}_5_{h}_B4L_30_48.json').exists():break
                time.sleep(1)
            run_case(seed,h)
