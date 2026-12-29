"""Fixed full-time seismic sections. All distances in km and event times in s."""
from pathlib import Path
import sys, csv, hashlib
import numpy as np
from scipy.io import savemat, loadmat
import torch
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'T9_0'))
from infer import infer
from benchmark import load
from physics_ops import build_attenuation_matrix
from datasets import _build_marmousi2_reflectivity

DT=.002
T=np.arange(501)*DT
X=np.arange(481)*.0125
Q=50.
SEED=91001
MAT=ROOT.parent/'M6_PhysicsCoupled/data/marmousi2_vp_12p5m_full.mat'


def build_control():
    arch=np.exp(-((X-2.10)/.90)**2)
    sag=np.exp(-((X-4.85)/.85)**2)
    events=[]
    amps=[]
    faults=[]
    # Top two horizons are continuous. Deeper horizons are offset by 32 ms.
    def layer(base,amp,fold=0,tilt=0,offset=0):
        time=base+tilt*(X-3)+fold*(-arch+.32*sag)
        xf=3.80+.63*(base-.20)
        if base>=.25:
            time=time+.032*(X>=xf)
            faults.append(xf)
        else:
            faults.append(np.nan)
        events.append(time+offset)
        amps.append(amp)
    layer(.075,.78)
    layer(.155,-.62,0,.009)
    layer(.253,.7,.031,.006)
    layer(.318,-.65,.043,.004)
    layer(.387,.48,.058,.001)
    # Top/base doublet: zero thickness at left; 32 ms at 3.2 km and beyond.
    thickness=.032*np.clip(X/3.2,0,1)
    layer(.467,.83,.072,-.002)
    layer(.467,-.83,.072,-.002,thickness)
    layer(.574,.58,.091,-.003)
    layer(.637,-.73,.099,-.005)
    layer(.698,.45,.105,-.007)
    layer(.756,.86,.105,-.007)
    layer(.818,-.83,.094,-.006)
    layer(.891,.62,.081,-.004)
    section=np.zeros((len(T),len(X)))
    for h,a in zip(events,amps):
        u=(np.pi*30*(T[:,None]-h[None]))**2
        section+=a*(1-2*u)*np.exp(-u)
    assert np.all(np.diff(events,axis=0)>=-1e-10)
    assert np.allclose(events[6]-events[5],thickness)
    return section,dict(horizon_s=np.array(events),reflection_amplitude=np.array(amps),
                         fault_x_km=np.array(faults),thickness_s=thickness)


def synthesize(name):
    if name=='control':
        target,info=build_control()
    else:
        assert np.isclose(loadmat(MAT,variable_names=['dx_m'])['dx_m'].item(),12.5)
        target=_build_marmousi2_reflectivity(330,len(X),len(T),DT,f0=30,marmousi2_mat=MAT)[0]
        info=dict(model_index_start=330,time_origin_s=.65)
    A=build_attenuation_matrix(len(T),DT,Q)
    clean=A@target
    n=np.random.default_rng(SEED).standard_normal(clean.shape)
    noise=n*(np.linalg.norm(clean)/np.linalg.norm(n))*10**(-15/20)
    data=dict(reference=target,attenuated=clean,noise=noise,observed=clean+noise,
              time_s=T,distance_km=X,q=Q,dt_s=DT,dx_m=12.5,f0_hz=30,seed=SEED,**info)
    assert np.isclose(snr(clean,clean+noise),15)
    return data,A


def snr(y,z):
    return 20*np.log10(np.linalg.norm(y)/np.linalg.norm(y-z))


def measure(ref,z,mask):
    u,v=ref[mask].flatten(),z[mask].flatten()
    return [snr(u,v),np.corrcoef(u,v)[0,1],np.linalg.norm(v)/np.linalg.norm(u)]


def score(name,ref,outputs,data):
    regions={'all':slice(None),'shallow':T<.3,'middle':(T>=.3)&(T<.7),'deep':T>=.7}
    if name=='control':
        regions['wedge']=(X[None,:]<3.2)&(abs(T[:,None]-data['horizon_s'][5])<.043)
        fault=np.zeros_like(ref,dtype=bool)
        for h,xf in zip(data['horizon_s'],data['fault_x_km']):
            if np.isfinite(xf):
                fault|=(abs(X[None]-xf)<=.075)&(abs(T[:,None]-h)<.028)
        regions['fault']=fault
    rows=[]
    for method,z in outputs.items():
        assert z.shape==ref.shape and np.isfinite(z).all()
        for region,mask in regions.items():
            rows.append([name,method,region,*measure(ref,z,mask)])
    return rows


def run():
    torch.set_num_threads(2)
    rows=[]
    hashes=[]
    for name in ['control','marmousi']:
        data,A=synthesize(name)
        sub=ROOT/name
        sub.mkdir(exist_ok=True)
        np.savez_compressed(sub/'section.npz',**data)
        savemat(sub/'section.mat',data,do_compression=True)
        y=data['observed']
        np.save(sub/'observed.npy',y)
        for key in ['reference','observed','attenuated','noise']:
            hashes.append([name,key,hashlib.sha256(data[key].tobytes()).hexdigest()])
        op=torch.Tensor(A)
        step=1/torch.linalg.matrix_norm(op,2).square()
        x=torch.Tensor(y)
        outputs={'observed':y}
        for k in range(30):
            x=x-step*(op.T@(op@x-torch.Tensor(y)))
            if k in [5,29]:
                outputs['phys'+str(k+1)]=x.numpy()
        for mode in ['feature','physics']:
            for seed in (91,92,93):
                outputs[f'{mode}_{seed}']=infer(load(mode,seed),y,Q)
        np.savez_compressed(sub/'results.npz',**outputs)
        rows+=score(name,data['reference'],outputs,data)
        print(name,[(r[1],round(r[3],3)) for r in rows if r[0]==name and r[2]=='all'],flush=True)
    for filename,header,values in [('scores',['section','method','region','snr_db','correlation','norm_ratio'],rows),
                                  ('sha256',['section','field','sha256_raw_float64'],hashes)]:
        with (ROOT/(filename+'.csv')).open('w',newline='') as f:
            w=csv.writer(f)
            w.writerow(header)
            w.writerows(values)


if __name__=='__main__':
    run()
