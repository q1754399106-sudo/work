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
    x=d['D_sta']
    quiet=np.ones_like(x,dtype=bool)
    for t0,_ in d['events_ms_amp']:
        quiet &= abs(t-t0-.3*(i-23)-h*(i>23))>60
    f=np.fft.rfftfreq(1200,.001)
    band=(f>=45)&(f<=85)
    spec=lambda z:np.fft.rfft(z,axis=0)[band]
    for arm in ('B4','noData','noOOB','noLat','noL1','noL2','onlyData'):
        stem=Path('out')/f'{seed}_5_{h}_{arm}_30_48'
        meta=json.loads(stem.with_suffix('.json').read_text())
        assert sha(y)==meta['hash'] and meta['F']==85
        assert init.setdefault('init',meta['init'])==meta['init']
        assert meta['lat']==(0 if arm in ('noLat','onlyData') else init.setdefault('lat',meta['lat']))
        if arm!='B4':
            assert list(meta['weights'].values())==[float(arm!='noData'),0 if arm in ('noL1','onlyData') else .005,0 if arm in ('noL2','onlyData') else .01,0 if arm in ('noOOB','onlyData') else 4.]
        m=models.build_combo_model('T4_UnrolledProx','B4')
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
        z=torch.Tensor(pred/scale)
        r.update(data=np.mean(np.sum(((L@pred-y)*tw[:,None]/scale)**2,axis=0)),
            L1=z.abs().sum(0).mean().item(),L2=z.norm(dim=0).mean().item(),
            Lat=models.dip_steered_lateral_loss(z,p,c).item(),OOB=models.oob_nullspace_loss(z,.001,85.).item(),
            quiet_rms=np.sqrt(np.mean(pred[quiet]**2)),hf_error=np.linalg.norm(spec(pred-x))/np.linalg.norm(spec(x)),
            hf_gain=np.linalg.norm(spec(pred))/np.linalg.norm(spec(x)),rms_gain=np.linalg.norm(pred)/np.linalg.norm(x))
    save(Path('audit')/f'{seed}_{h}.json',dict(seed=seed,h=h,rows=rows))
    print(seed,h,'verified',flush=True)
if __name__=='__main__':
    for h in (60,30,0):
        for seed in range(61001,61004):
            for _ in range(800):
                if Path(f'out/{seed}_5_{h}_onlyData_30_48.json').exists():break
                time.sleep(1)
            run_case(seed,h)
