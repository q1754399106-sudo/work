"""P4.7 gain allocation using only observed batches and frozen development parameters."""
from dataclasses import dataclass
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
P46=ROOT.parent/"uq_rtm_p4_6_delay_risk_20261212"
_spec=importlib.util.spec_from_file_location("p46_kernel",P46/"scripts/model.py")
V=importlib.util.module_from_spec(_spec)
sys.modules[_spec.name]=V
_spec.loader.exec_module(V)
C=json.loads((ROOT/"config.json").read_text(encoding="utf-8"))
PROFILE=V.CFG["profiles"][V.CFG["primary"]]
HOLDOUT_FIELDS=("obs","truth","holdout_eta")
COLS=("l2","on","reject","gain_hf","full_l2","attainable","alpha","gain_train",
      "gain_low","gain_mid","phase_rmse","clip_zero","clip_one")
MAIN=("R0","P43_2","P43_6","fused_old","fused_new","union","P45_fixed","P45_no_se",
      "nested_hard","risk_hard","vsp","instrument","reference","no_calibration","P46","strict","oracle")
SOURCE=("R0","no_calibration","union","primary_three","naive_pool","anchor_only","source_policy",
        "anchor_risk","P45_fixed","P45_no_se","P46","strict","oracle")
ALLOC=("global_constant","uniform_batch","allocated","noise_only","spread_only","shuffle_matched",
       "diagnostic_uniform","diagnostic_lambda1")
NEW_SOURCE=("verified_record","inconsistent_record","missing_record")
FEATURE_NAMES=("noise_ratio","block_spread","phase_cv","bandwidth","center_frequency","noise_iqr","delay_fraction")
CURVE=(0.25,0.50,0.75,1.0)


@dataclass
class Batch:
    prepared: object
    eta: np.ndarray
    a46: np.ndarray
    reject: np.ndarray
    conflict: np.ndarray
    full_log: np.ndarray
    hf_weights: np.ndarray
    hf_log: np.ndarray
    features: np.ndarray

    @property
    def eligible(self):
        return self.a46>0


def simulation(rng,n,mode,batch,total):
    """Simulator only. Labels, order and latent inputs are discarded at the decision boundary."""
    standard=mode in ("mixed_primary","imbalanced","singleton","small_batch","large_batch")
    if standard:
        lo=float(rng.choice([9,10,12,14]))
        hi=float(rng.choice([34,36,40]))
    else:
        lo=float(rng.choice([11.5,13.5,15.5])) if mode=="new_band" else 10.
        hi=float(rng.choice([35.5,38.5,42.5])) if mode=="new_band" else 34.
    grid=V.Grid(lo,hi)
    share=rng.beta(2,2) if mode!="imbalanced" else rng.beta(1,8)
    high=rng.random(n)<share
    shift=(batch+0.5)/total
    noise=np.where(high,rng.uniform(.105,.19,n),rng.uniform(.028,.11,n))
    sd=np.where(high,rng.uniform(.27,.65,n),rng.uniform(.05,.43,n))
    if mode=="drift":
        noise=np.clip(noise+.09*(shift-.5),.012,.24)
        sd=np.clip(sd+.27*(shift-.5),0,.8)
    if mode=="change_point":
        after=np.arange(n)>=max(1,n//2)
        noise=np.where(after,rng.uniform(.15,.22,n),rng.uniform(.025,.075,n))
        sd=np.where(after,rng.uniform(.40,.69,n),rng.uniform(.04,.23,n))
    tau=rng.choice([-1.,0.,1.],n,p=[.31,.38,.31])*rng.uniform(.0006,.0043,n)
    regime=rng.choice(5,n,p=[.08,.10,.06,.12,.64])
    true_q=rng.uniform(95,165,n)
    mu=np.select([regime==0,regime==1],[0,1/800],default=1/true_q)
    alias=np.where(regime==2,rng.uniform(.002,.006,n),0)
    tilt=np.where(regime==3,rng.uniform(.06,.18,n),0)
    b,tr=V.old.OLD["blocks"],V.old.OLD["traces"]
    nf=len(grid.f)
    draw=V.old.previous.complex_normal
    eta=np.exp(sd[:,None]*rng.normal(size=(n,b+1))-sd[:,None]**2/2)*mu[:,None]
    common=(grid.f/22)**(np.where(regime==1,rng.normal(0,.4,n),0)[:,None])
    common*=1+np.where(regime==1,.42,0)[:,None]*np.cos(
                 .471*grid.w+2*np.pi*rng.random((n,1)))*np.exp(-.04*(grid.f-10))
    times=V.old.previous.TIMES
    gain=np.exp(-(eta[:,:b,None]*times-alias[:,None,None]*(1-times))[...,None]*grid.gamma
           +1j*tau[:,None,None,None]*np.array([0,1,0])[None,None,:,None]*grid.w)
    gain*=(grid.f/22)**(tilt[:,None,None,None]*np.array([0,1,.5])[None,None,:,None])
    incident=common[:,None,None,:]*draw(rng,(n,b,tr,nf))
    y=incident[:,:,None]*gain[:,:,:,None]+np.sqrt(noise)[:,None,None,None,None]*draw(rng,(n,b,3,tr,nf))
    p=np.mean(np.abs(y)**2,axis=3)
    floor=noise[:,None]*rng.gamma(tr*nf,size=(n,b))/(tr*nf)
    long=p[:,:,0].mean(axis=1)
    smooth=np.column_stack([long[:,max(0,i-3):i+4].mean(axis=1) for i in range(nf)])
    cross=np.sum(y[:,:,0]*y[:,:,1].conj(),axis=2)
    truth=common*draw(rng,(n,nf))
    obs=truth*np.exp(-eta[:,-1,None]*grid.gamma)+np.sqrt(noise)[:,None]*draw(rng,(n,nf))
    mean=eta[:,:b].mean(axis=1)
    center=np.column_stack((alias,mean,mean,mean))
    data=dict(powers=p-floor[...,None,None],floor=floor.mean(axis=1),smooth=smooth,cross=cross,
              truth=truth,obs=obs,holdout_eta=eta[:,-1],center=center,sensor_noise=rng.normal(size=(n,4)))
    return grid,data,{"latent_noise":noise,"latent_spread":sd,"latent_tau":tau,"latent_regime":regime}


def features(p):
    f=p.features
    def finite(term):
        d=f[term]
        return d[np.isfinite(d)]
    def median(term):
        valid=finite(term)
        return np.median(valid) if valid.size else 0.
    noise=finite("noise_ratio")
    iqr=np.subtract(*np.quantile(noise,[.75,.25])) if len(noise) else 0.
    return np.array([median("noise_ratio"),median("spread"),median("cv"),
                  p.grid.f[-1]-p.grid.f[0],p.grid.f.mean(),iqr,np.mean(f["choose_delay"])])


def acquire(prepared,observations,lineage):
    eta,a,reject,conflict,_=V.decide(prepared,observations,lineage,PROFILE,V.CFG["uniform_alpha"])
    g=prepared.grid
    full=V.transfer(eta,np.ones(len(eta)),prepared.floor,prepared.smooth,g)
    lm=np.log(np.abs(full))
    H=lm+1j*eta[:,None]*g.k
    hf=(g.f>=30)&(g.f<=34)
    return Batch(prepared,eta,a["risk_partial"],reject,conflict,H,
                 np.nan_to_num(prepared.smooth[:,hf]),lm[:,hf],features(prepared))


def hz_gain(weights,loggain,alpha):
    w=weights.sum(axis=1)
    adjusted=np.sum(weights*np.exp(2*loggain*alpha[:,None]),axis=1)
    ratio=np.divide(adjusted,w,out=np.ones_like(w),where=w>0)
    return 10*np.log10(ratio)


def observed_gain(logamp, alpha, observed, band):
    w=np.abs(observed[:,band])**2
    return hz_gain(w,logamp[:,band],alpha) if w.shape[1] else np.zeros(len(alpha))


def matched(weights,loggain,open_mask,offset,target,preferred):
    """Bisection using training-side power. Actual scoring spectra never enter here."""
    n=len(open_mask)
    if not open_mask.any():
        return np.zeros(n),dict(target=float(target),actual=0.,center=0.,
                                reachable=bool(abs(target)<=1e-10),plateau=True,
                                zero_clip=0,one_clip=0)
    def dose(center):
        return np.where(open_mask,np.clip(center+offset,0,1),0)
    def curve(a):
        return float(hz_gain(weights,loggain,a).mean())
    upper=float(curve(open_mask.astype(float)))
    reachable=0.<=target+1e-10 and target<=upper+1e-10
    plateau=upper<=1e-12
    lo,hi=-float(np.max(offset[open_mask])),1-float(np.min(offset[open_mask]))
    if plateau:
        center=float(preferred)
    elif target<=0:
        center=lo
    elif target>=upper:
        center=hi
    else:
        for _ in range(C["solve_steps"]):
            mid=(lo+hi)/2
            if curve(dose(mid))<target:
                lo=mid
            else:
                hi=mid
        center=(lo+hi)/2
    a=dose(center)
    return a,dict(target=float(target),actual=curve(a),center=center,reachable=bool(reachable),
            plateau=bool(plateau),zero_clip=int(np.sum(open_mask & (a<=0))),
            one_clip=int(np.sum(open_mask & (a>=1))))


def predictor(fit,x):
    z=np.clip((x-np.asarray(fit["center"]))/np.asarray(fit["scale"]),-4,4)
    return float(np.clip(fit["coef"][0]+z@fit["coef"][1:],0.08,1.))


def centered(values,eligible):
    return np.where(eligible,values-values[eligible].mean(),0) if eligible.any() else np.zeros_like(values)


def plan(branch,fit,lam,rng):
    mask=branch.eligible
    original=branch.a46
    n=len(mask)
    constant=predictor(fit,branch.features)
    uniform=constant*mask
    universal=float(fit["global"])*mask
    target=hz_gain(branch.hf_weights,branch.hf_log,uniform).mean()
    historic_target=hz_gain(branch.hf_weights,branch.hf_log,original).mean()
    historic_mean=float(original[mask].mean()) if mask.any() else 0.
    out={"P46":original,"global_constant":universal,"uniform_batch":uniform}
    receipt={}
    def compute(name,offset,budget,preferred=constant):
        dose,d=matched(branch.hf_weights,branch.hf_log,mask,offset,budget,preferred)
        out[name]=dose
        receipt[name]=d
    compute("allocated",lam*centered(original,mask),target)
    f=branch.prepared.features
    for name,key,scale in (("noise_only","noise_ratio",.3),("spread_only","spread",.005)):
        v=np.where(np.isfinite(f[key]),f[key],0)
        compute(name,lam*centered(-np.clip(v/scale,0,1),mask),target)
    ap=original.copy()
    ap[mask]=rng.permutation(ap[mask])
    compute("shuffle_matched",lam*centered(ap,mask),target)
    compute("diagnostic_uniform",np.zeros(n),historic_target,historic_mean)
    compute("diagnostic_lambda1",centered(original,mask),historic_target,historic_mean)
    return out,receipt


def loss(data,branch,alpha,extra_reject=None):
    obs,target=data["obs"],data["truth"]
    base=np.linalg.norm(obs-target,axis=1)/np.linalg.norm(target,axis=1)
    on=alpha>0
    H=np.exp(alpha[:,None]*branch.full_log)
    changed=H*obs
    orig_p=np.linalg.norm(target,axis=1)
    l=np.where(on,np.linalg.norm(changed-target,axis=1)/orig_p,base)
    ref=np.exp(branch.full_log)*obs
    full=np.linalg.norm(ref-target,axis=1)/orig_p
    available=np.isfinite(full)
    phase=np.angle(changed*np.conj(target))
    phase_rmse=np.sqrt(np.sum(np.abs(target)**2*phase**2,axis=1)/np.maximum(orig_p**2,1e-100))
    g=branch.prepared.grid
    hs=observed_gain(branch.full_log.real,alpha,obs,(g.f>=30)&(g.f<=34))
    ls=observed_gain(branch.full_log.real,alpha,obs,g.f<20)
    ms=observed_gain(branch.full_log.real,alpha,obs,(g.f>=20)&(g.f<30))
    gt=hz_gain(branch.hf_weights,branch.hf_log,alpha)
    rejected=branch.reject if extra_reject is None else branch.reject | extra_reject
    return np.column_stack((l,on,rejected,hs,full,available,alpha,gt,ls,ms,phase_rmse,
                            branch.eligible & ~on,branch.eligible & (alpha>=1)))


def archived(data,branch,observations,lineage):
    old,_,_=V.evaluate(data,branch.prepared,observations,lineage,False)
    fields=SOURCE if lineage else MAIN
    outputs={}
    for name in fields:
        if name in ("P46","strict"):
            key={"P46":"risk_partial","strict":"sensitivity_strict"}[name]
        else:
            key=name
        row=old[key]
        empty=np.full((len(row),3),np.nan)
        outputs[name]=np.column_stack((row,empty,np.zeros((len(row),2))))
    return outputs


def ext_source(data,scenario,rng):
    if scenario not in NEW_SOURCE:
        obs,mark=V.external(data,scenario,rng)
        n=len(mark)
        return obs,mark,np.full(n,np.nan),np.zeros(n,dtype=bool),np.full(n,.0007)
    label={"verified_record":"independent_anchor","inconsistent_record":"bad_anchor",
           "missing_record":"independent_anchor"}[scenario]
    obs,mark=V.external(data,label,rng)
    n=len(mark)
    reference=data["center"][:,3]+.0007*rng.normal(size=n)
    if scenario=="missing_record":
        reference[:]=np.nan
    return obs,mark,reference,np.ones(n,dtype=bool),np.full(n,.0007)


def record_guard(observation,verification,required,verification_se):
    raw,se,_,attested=observation
    usable=np.isfinite(verification)&np.isfinite(raw[:,3])
    conflict=usable&(np.abs(verification-raw[:,3])>3*np.hypot(se[:,3],verification_se))
    return required & (~attested | ~usable | conflict),conflict
