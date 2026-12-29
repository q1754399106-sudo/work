from fit import *
from strict import replace_padding
from trainers import set_deterministic_seed
set_deterministic_seed(1,torch.device('cpu'))
torch.set_num_threads(3)
rows=[]
cache={}
for f in sorted(Path('out').glob('*.json')):
    if '--screen' in sys.argv and not f.name.startswith('6100'):continue
    a=json.loads(f.read_text())
    seed,h,arm=a['seed'],a['h'],a['arm']
    if (seed,h) not in cache:
        d=make_step_fault_benchmark(snr_db=5,seed=seed,throw_ms=h,q_const=50.)
        for k in ['D_obs','D_sta']:d[k]=d[k][:,87:135].copy()
        cache[seed,h]=d
    d=cache[seed,h]
    d['fault_left_idx']=23
    y=d['D_obs'];scale=np.sqrt(np.mean(y*y))
    assert sha(y)==a['hash'] and a['F']==85
    pred=np.load(f.with_suffix('.npy')).astype(float)
    if '--verify' in sys.argv:
        tw=build_time_weight(nt=1200,dt=.001,q_eff=50.,f_dom=30.,max_gain=4.)
        if 'ctx' not in d:d['ctx']=models.precompute_hqs_context(y/scale,tw,L_Q=d['L_Q'])
        ctx=d['ctx']
        p,c=map(torch.Tensor,estimate_structure_tensor_dip(y))
        model=models.build_combo_model('T4_UnrolledProx','B4')
        replace_padding(model)
        model.load_state_dict(torch.load(f.with_suffix('.pt'),map_location='cpu',weights_only=True))
        model.eval()
        with torch.no_grad(): pr=model(torch.Tensor(y/scale),p,c,hqs_ctx=ctx).numpy()*scale
        assert np.allclose(pr,pred,atol=2e-6)
    t=np.arange(1200)[:,None];i=np.arange(48)[None,:]
    quiet=np.ones_like(y,bool)
    for t0,_ in d['events_ms_amp']:quiet &= abs(t-t0-.3*(i-23)-h*(i>23))>60
    r=fault_scores(pred,d)
    assert not r['peak_pick_failed'] and abs(r['snr_full']-a['metrics']['snr_full'])<1e-5
    rows.append(dict(seed=seed,h=h,arm=arm,snr=r['snr_full'],amp=r['peak_rel_amp_err'],E=r['E_both'],quiet=np.sqrt(np.mean(pred[quiet]**2)),oob=models.oob_nullspace_loss(torch.Tensor(pred/scale),.001,85.).item(),init=a['init'],lat=a['lat']))
with open('scores.csv','w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
print(len(rows))

