"""Round 6. One fresh process per fit, paired seeds and immutable result files."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
os.environ['OPENBLAS_NUM_THREADS']='16'
os.environ['OMP_NUM_THREADS']='1'
import sys, csv, json, hashlib, platform, time
from pathlib import Path
import numpy as np
import torch
from datasets import make_step_fault_benchmark, make_marmousi2_benchmark
from physics_ops import build_time_weight,estimate_structure_tensor_dip,estimate_coherence_band,estimate_noise_sigma
from trainers import train_combo_model
from metrics import evaluate_step_fault,evaluate_2d_synthetic,compute_multiband_errors
from baselines import aci_2d_dip_tw_unsupervised

ROOT=Path(__file__).resolve().parents[1]
WORK=Path(os.environ.get('PCDL_WORK',ROOT/'local'))
ROWS=list(csv.DictReader((ROOT/'runs.csv').read_text(encoding='utf-8-sig').splitlines()))
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False

def sha(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()

def clean(x):
    if isinstance(x,dict):return {k:clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [clean(v) for v in x]
    if isinstance(x,np.generic):return clean(x.item())
    if isinstance(x,float) and not np.isfinite(x):return None
    return x

def save(path,x):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(clean(x),ensure_ascii=False,allow_nan=False),encoding='utf8')
    tmp.replace(path)

def dataset(r):
    args=dict(snr_db=float(r['snr_db']),q_const=50.,seed=int(r['noise_seed']))
    if r['section']=='step':
        return make_step_fault_benchmark(**args,throw_ms=float(r['throw_ms']),fault_left_idx=int(r['fault_left_idx']))
    return make_marmousi2_benchmark(**args,x_start=330,nx_target=700)

def fault_scores(p,d):
    x=d['D_sta']
    l=d['fault_left_idx']
    h=d['throw_ms']
    m=evaluate_step_fault(p,x,d['D_obs'],throw_ms=h,fault_left_idx=l)
    t=np.arange(len(x))
    near=den=far=fd=0.
    jump=[]
    times=[]
    events=[]
    for t0,amp in d['events_ms_amp']:
        peaks=[]
        e0=den0=0.
        for i in [*range(l-3,l+5),*range(l-23,l-19),*range(l+21,l+25)]:
            a=t0+.3*(i-l)
            b=a+h*(i>l)
            tr=abs(t-b)<=6+1e-9
            wr=abs(t-(a+h*(i<=l)))<=6+1e-9
            E=np.sum((p[wr,i]-x[wr,i])**2)
            D=np.sum(x[tr,i]**2)
            if l-3<=i<=l+4:
                near+=np.sum((p[tr,i]-x[tr,i])**2)
                den+=D
                e0+=E
                den0+=D
                if i in (l,l+1):
                    w=np.where(abs(t-b)<=12+1e-9)[0]
                    j=w[np.argmax(p[w,i]*np.sign(amp))]
                    peaks.append((p[j,i],max(x[w,i]*np.sign(amp)),j-b))
            else:
                far+=E
                fd+=D
        jump.append(abs(peaks[0][0]-peaks[1][0])/np.mean([v[1] for v in peaks]))
        times.append(abs(peaks[1][2]-peaks[0][2]))
        events.append(float(np.sqrt(e0/den0)) if h else None)
    m.update(E_far=np.sqrt(far/fd) if h else None,near_err=np.sqrt(near/den),
             jump=np.mean(jump),time_jump=np.mean(times),event_E=events)
    return m

def run(r,epochs=180,device='cuda'):
    rid=r['run_id']
    start=time.time()
    d=dataset(r)
    y,x=d['D_obs'],d['D_sta']
    p,c=estimate_structure_tensor_dip(y)
    tw=build_time_weight(nt=len(y),dt=.001,q_eff=50.,f_dom=30.,max_gain=4.)
    F=min(85.,estimate_coherence_band(y,dt=.001,t_slice=slice(len(y)//2,len(y)),min_fmax_hz=65.)['f_max_hz'])
    def score(a):
        assert np.isfinite(a).all()
        if r['section']=='step':return fault_scores(a,d)
        s=evaluate_2d_synthetic(a,x,y,.001,d['blind_mask'],d['fault_mask'],d['gentle_mask'])
        s.update(compute_multiband_errors(a,x,.001,F,d['blind_mask']))
        return s
    out=WORK/('fits' if epochs==180 else 'smoke')/rid
    out.mkdir(parents=True,exist_ok=True)
    scales=max(float(np.sqrt(np.mean(y*y))),1e-8)
    lat=.2*max(estimate_noise_sigma(y/scales),.1)
    results={}
    def capture(tag,pred,full,shifted,state,stage):
        m=score(pred)
        if r['section']=='step' and d['throw_ms'] and tag=='selected':
            assert abs(m['E_both']-score(pred.copy())['E_both'])<=1e-6
        st=(stage or {}).get('last_stage_stats',[])
        assert all(0<=u['update_ratio']<=.020001 for u in st)
        results[tag]=dict(tile=m,full=score(full),shift=score(shifted) if shifted is not None else None,
                          cumulative_norm=sum(z['norm'] for z in st),
                          stages=st,tfDiff=np.linalg.norm(pred-full)/max(np.linalg.norm(full),1e-12))
        torch.save({k:v.cpu() for k,v in state.items()},out/(tag+'.pt'))
        if tag in ('100',str(epochs)):
            np.save(out/(tag+'.npy'),pred.astype('f4'))
    print('START',rid,device,epochs,flush=True)
    res=train_combo_model('T4_UnrolledProx','X1_CNN_NoLN',y,d['L_Q'],tw,.001,F,p,c,
        epochs=epochs,lam_lat=lat,stage_update=r['arm']!='M0',
        stage_placement='post' if r['arm']=='POST4' else 'interleaved',
        deterministic_warn_only=False,capture=capture,seed=int(r['train_seed']),device=torch.device(device))
    for key in ['pred','pred_ep50']:res.pop(key,None)
    if r['arm']=='M0' and r['batch']=='H1' and epochs==180:
        aci,_=aci_2d_dip_tw_unsupervised(y,d['L_Q'],Tw=tw,slope=p,coherency=c)
        res['references']=dict(uncomp=score(y),aci=score(aci))
    res.update(row=r,metrics=results,input_hash=sha(y),truth_hash=sha(x),F=F,
        torch_version=str(torch.__version__),host=platform.python_version(),device=torch.cuda.get_device_name() if device=='cuda' else device,
        elapsed=time.time()-start)
    save(out/'result.json',res)
    print('DONE',rid,res['elapsed'],results[str(epochs)]['tile'].get('snr_fault',results[str(epochs)]['tile'].get('E_both')),flush=True)

if __name__=='__main__':
    run(ROWS[int(sys.argv[1])],int(sys.argv[2]) if len(sys.argv)>2 else 180,sys.argv[3] if len(sys.argv)>3 else 'cuda')

