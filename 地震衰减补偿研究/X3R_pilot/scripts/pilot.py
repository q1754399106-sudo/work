from run_h import *
import models
import torch.nn.functional as fn
torch.set_num_threads(5)
torch.set_num_interop_threads(1)
def reliability(y,p):
    # Fixed observation-only prior. Minimum edge reliability along each dip ray.
    warp=models.warp_section_along_dip
    def mean(z):
        return fn.avg_pool1d(z.T[:,None],25,1,12,count_include_pad=False)[:,0].T
    maps={0:torch.ones_like(y)}
    for sign in (-1,1):
        a=y
        for i in (1,2,3):
            dx=i*sign
            b=warp(y,p,dx)
            sim=2*mean(a*b)/(mean(a*a+b*b)+1e-6)
            edge=.1+.9*sim.clamp(0,1)
            maps[dx]=torch.minimum(maps[dx-sign],edge)
            a=b
    return torch.stack([maps[j] for j in range(-3,4)]).log()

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
    bias=reliability(torch.Tensor(yn),torch.Tensor(p))
    assert torch.isfinite(bias).all() and bias[3].abs().max()==0
    metrics={}
    def record(tag,pred,full,shifted,state,lats):
        if tag!=str(epochs):return
        assert np.isfinite(pred).all()
        metrics.update(fault_scores(pred,d))
        metrics['tile_diff']=np.linalg.norm(pred-full)/np.linalg.norm(full)
        if arm!='X1':
            cross=[]
            for layer in lats:
                w=layer.last_weights.numpy()
                mask=np.zeros((7,width),bool)
                for j in range(-3,4):
                    mask[j+3]=(np.arange(width)<=l)!=(np.arange(width)+j<=l)
                mass=(w*mask[:,None,:]).sum(0)
                rows=np.arange(1200)[:,None]
                cols=np.arange(width)[None,:]
                zone=(cols>=l-2)&(cols<=l+3)
                ev=zone & (np.abs(rows-(cols-l)*.3-(cols>l)*h-np.array([300,600,900])[:,None,None]).min(0)<=12)
                cross.append(float(mass[ev].mean()))
            metrics['cross']=np.mean(cross)
            metrics['gate']=np.mean([torch.sigmoid(4*m.raw_gate-3).item() for m in lats])
        torch.save(state,stem.with_suffix('.pt'))
        np.save(stem.with_suffix('.npy'),pred.astype('f4'))
    key='X1_CNN_NoLN' if arm=='X1' else 'X3_LocalAttn'
    print('START',stem,flush=True)
    res=train_combo_model('T4_UnrolledProx',key,y,d['L_Q'],tw,.001,F,p,c,epochs=epochs,lam_lat=lat,
        capture=record,seed=seed+100000,device=torch.device('cpu'),bias_map=bias if arm=='R' else None)
    assert metrics
    save(stem.with_suffix('.json'),dict(seed=seed,h=h,arm=arm,snr=snr,epochs=epochs,width=width,
        hash=sha(y),lat=lat,F=F,seconds=time.time()-start,metrics=metrics,history=res['epoch_snapshots']))
    print('DONE',stem,time.time()-start,metrics['E_both'],flush=True)
if __name__=='__main__':
    Path('out').mkdir(exist_ok=True)
    for h in (30,0,60):
        for arm in ('X3','R','X1'):
            fit(int(sys.argv[1]),h,arm)
