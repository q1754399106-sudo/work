from fit import *
from trainers import precompute_hqs_context
from strict import replace_padding
rows=[]
gates=[]
arms=['X1on','Local','Fixed','Bi']
for seed in range(61001,61004):
    d=make_step_fault_benchmark(snr_db=5,seed=seed,throw_ms=30,q_const=50.)
    y=d['D_obs'][:,87:135].copy()
    scale=np.sqrt(np.mean(y*y))
    tw=build_time_weight(nt=len(y),dt=.001,q_eff=50.,f_dom=30.,max_gain=4.)
    ctx=precompute_hqs_context(y/scale,tw,L_Q=d['L_Q'],L_blocks=None,device=torch.device('cpu'))
    args=[torch.tensor(t,dtype=torch.float32) for t in (y/scale,*estimate_structure_tensor_dip(y))]
    for arm in arms:
        path=Path('out')/f'{seed}_5_30_{arm}_30_48.json'
        r=json.loads(path.read_text())
        assert r['hash']==sha(y)
        if arm=='X1on': base=r
        assert all(r[k]==base[k] for k in ['lat','F','seed','h','width','epochs','snr'])
        m=r['metrics']
        assert not m['peak_pick_failed']
        rows.append([seed,arm,m['snr_full'],100*m['peak_rel_amp_err'],m['E_both'],m['throw_abs_err_ms']])
        if arm=='X1on':continue
        if arm=='Local': init=r['init']
        assert r['init']==init
        model=models.build_combo_model('T4_UnrolledProx',arm)
        replace_padding(model)
        model.load_state_dict(torch.load(path.with_suffix('.pt'),weights_only=True,map_location='cpu'))
        model.eval()
        with torch.no_grad():
            pred=model(*args,hqs_ctx=ctx).numpy()*scale
            assert np.allclose(pred,np.load(path.with_suffix('.npy')),atol=1e-5)
            if arm=='Bi':
                for i,lat in enumerate(model.lats):
                    assert lat.net.gate.weight.abs().max()>0
                    assert (lat.net.ssm.log_A-torch.arange(1.,5.).log()).abs().max()>0
                    gates.append([seed,i+1,*lat.net.stats])
                for lat in model.lats:lat.net.fixed=True
                fixed=model(*args,hqs_ctx=ctx).numpy()*scale
                print(seed,'gate frozen delta dB',20*np.log10(np.linalg.norm(fixed-d['D_sta'][:,87:135])/np.linalg.norm(pred-d['D_sta'][:,87:135])))
for name,header,data in [('summary','seed,arm,SNR_dB,peak_error_pct,E_both,throw_err_ms',rows),('gates','seed,stage,mean,std',gates)]:
    with open(name+'.csv','w',newline='') as f:
        w=csv.writer(f)
        w.writerow(header.split(','))
        w.writerows(data)
a=np.array([r[2:] for r in rows]).reshape(3,4,4)
print(arms,a.mean(0),a[:,:,0],a[:,3,0,None]-a[:,:3,0],np.array(gates)[:,2:].mean(0))
