from run_h import *
import models
import torch.nn.functional as fn
torch.set_num_threads(5)
torch.set_num_interop_threads(1)
def fit(seed,h,arm,epochs=30,snr=5,width=48):
    start=time.time()
    stem=Path('out')/f'{seed}_{snr}_{h}_{arm}_{epochs}_{width}'
    if stem.with_suffix('.json').exists():return
    d=make_step_fault_benchmark(snr_db=snr,seed=seed,throw_ms=h,q_const=50.)
    l=width//2-1 if width<256 else 110
    for k in ['D_obs','D_sta']:
        d[k]=d[k][:,110-l:110-l+width].copy()
    d['fault_left_idx']=l
    y=d['D_obs']
    p,c=estimate_structure_tensor_dip(y)
    tw=build_time_weight(nt=len(y),dt=.001,q_eff=50.,f_dom=30.,max_gain=4.)
    F=min(85.,estimate_coherence_band(y,dt=.001,t_slice=slice(600,None),min_fmax_hz=65.)['f_max_hz'])
    yn=y/np.sqrt(np.mean(y*y))
    lat=.2*max(estimate_noise_sigma(yn),.1)
    if arm.endswith('off'):lat=0.
    metrics={}
    def record(tag,pred,full,shifted,state,lats):
        if tag!=str(epochs):return
        assert np.isfinite(pred).all()
        metrics.update(fault_scores(pred,d))
        metrics['tile_diff']=np.linalg.norm(pred-full)/np.linalg.norm(full)
        torch.save(state,stem.with_suffix('.pt'))
        np.save(stem.with_suffix('.npy'),pred.astype('f4'))
    key=arm if arm in models.AXES+models.HYBRIDS else {'X0':'X0_None_1D','X1':'X1_CNN_NoLN','X3':'X3_LocalAttn'}[arm[:2]]
    print('START',stem,flush=True)
    res=train_combo_model('T4_UnrolledProx',key,y,d['L_Q'],tw,.001,F,p,c,epochs=epochs,lam_lat=lat,
        capture=record,seed=seed+100000,device=torch.device('cpu'),cut_loss=arm.endswith('cut'))
    assert metrics
    save(stem.with_suffix('.json'),dict(seed=seed,h=h,arm=arm,snr=snr,epochs=epochs,width=width,
        init=res['init_hash'],hash=sha(y),lat=lat,F=F,seconds=time.time()-start,metrics=metrics,history=res['epoch_snapshots']))
    print('DONE',stem,time.time()-start,metrics['E_both'],flush=True)
if __name__=='__main__':
    Path('out').mkdir(exist_ok=True)
    for h in (60,30,0):
        for arm in ('B4','B4P','B4L'):
            fit(int(sys.argv[1]),h,arm)
