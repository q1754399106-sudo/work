"""P4.6 training statistics, calibration decisions and fractional spectral operator."""
from dataclasses import dataclass
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
P45 = ROOT.parent / "uq_rtm_p4_5_phase_calibration_20261212"
spec = importlib.util.spec_from_file_location("p45_model", P45 / "scripts/model.py")
old = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = old
spec.loader.exec_module(old)
CFG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
PC = old.PC
C = CFG["phase"]
Grid = old.Grid
STRESS = (*old.CFG["stress"], *CFG["new_stress"])
SCENARIOS = (*old.SCENARIOS, "partial_anchor_drift",
             *(f"misregistration_{round(100*rate)}" for rate in CFG["new_source"]["misregistration_rates"]))
PROFILES = tuple(CFG["profiles"])
CONTROL = ("P45_fixed", "P45_no_se", "nested_hard", "risk_hard", "risk_partial", "uniform_gain")
METRICS = ("l2", "active", "reject", "gain_db", "full_l2", "attainable", "alpha", "training_gain_db")


@dataclass
class Prepared:
    archived: tuple
    features: dict
    diagnostics: dict
    floor: np.ndarray
    smooth: np.ndarray
    grid: Grid


def centered_time(fit_phase, amplitude, grid):
    direction = grid.w - grid.w.mean()
    residual = fit_phase - amplitude[..., None]*grid.basis[:, 1]
    return np.sum(residual*direction, axis=-1)/np.dot(direction,direction)


def crossfitted_time(x, cross, grid):
    blocks = x.shape[1]
    summed = cross.sum(axis=1)
    leave = summed[:, None]-cross
    phase = -np.unwrap(np.angle(leave), axis=-1)
    apparent = (x.sum(axis=1, keepdims=True)-x)/(blocks-1)
    fit = phase @ grid.inv[1].T
    tau = centered_time(phase, apparent, grid)
    restricted_residual = phase - apparent[..., None]*grid.basis[:, 1] - tau[..., None]*grid.w
    prediction = (restricted_residual.mean(axis=-1)[..., None]
                  + apparent[..., None]*grid.basis[:, 1] + tau[..., None]*grid.w)
    free_prediction = fit @ grid.basis.T
    weight = np.abs(cross)
    normalization = np.maximum(weight.sum(axis=-1), 1e-60)
    def loss(pred):
        return ((weight-(cross*np.exp(1j*pred)).real).sum(axis=-1)/normalization).mean(axis=1)
    full_phase = -np.unwrap(np.angle(summed), axis=-1)
    return {
        "tau_constrained": centered_time(full_phase, x.mean(axis=1), grid),
        "tau_constrained_se": old.jack_se(tau),
        "tau_free_se": old.jack_se(fit[..., 2]),
        "constrained_cv_loss": loss(prediction),
        "free_cv_loss": loss(free_prediction),
    }


def grid_diagnostics(grid):
    matrix = grid.basis
    norm = np.linalg.norm(matrix, axis=0)
    scaled = matrix/norm
    nuisance = matrix[:, [0, 2]]
    residual = matrix[:, 1] - nuisance @ (np.linalg.pinv(nuisance) @ matrix[:, 1])
    centered = matrix[:, 1]-matrix[:, 1].mean()
    return {
        "dispersion_delay_correlation": float(np.corrcoef(matrix[:, 1], matrix[:, 2])[0, 1]),
        "normalized_condition_number": float(np.linalg.cond(scaled)),
        "remaining_dispersion_norm": float(np.linalg.norm(residual)),
        "remaining_dispersion_fraction": float(np.linalg.norm(residual)/np.linalg.norm(centered)),
    }


def prepare(powers, cross, floor, smooth, grid):
    archived = old.summarize_inputs({"powers": powers, "cross": cross},grid)
    x, m, _, _, _, _, diag = archived
    n, blocks, nf = cross.shape
    keep = np.array([np.delete(np.arange(blocks), j) for j in range(blocks)])
    outer_x = x[:, keep]
    outer_cross = cross[:, keep, :]
    # Each outer complement recomputes its own inner leave-one-block model selection.
    outer = old.kernel(outer_x.reshape(n*blocks, blocks-1),
                       outer_cross.reshape(n*blocks, blocks-1,nf),grid)
    example = {k:v.reshape(n,blocks) for k,v in outer.items()}
    gap = example["gap"]
    amp = outer_x.mean(axis=-1)
    phase = amp+gap
    covariance = (blocks-1)*np.mean((amp-amp.mean(axis=1,keepdims=True))
                                    *(phase-phase.mean(axis=1,keepdims=True)),axis=1)
    nested_se = old.jack_se(gap)
    instability = (example["choose_delay"]!=diag["choose_delay"][:,None]).mean(axis=1)
    nested_reject = example["reject"].any(axis=1) | ~np.isfinite(nested_se)
    common = (~diag["reject"] & (diag["rms"]<=PC["rms_max"]) & (diag["cv"]<=PC["cv_max_loss"])
              & ~diag["high_leverage"])
    no_se = common & (diag["lower"]<=PC["guard_tol"])
    nested_lower = np.maximum(0, np.abs(diag["gap"])-PC["t_90"]*nested_se)
    nested_hard = common & ~nested_reject & (nested_lower<=PC["guard_tol"]) & (nested_se<=PC["guard_max_se"])
    # A model that changes under deletion supplies weaker evidence, even when its SE is high.
    stable_conflict = (instability<=0.25) & ~nested_reject & (nested_lower>PC["guard_tol"])
    features = {
        "fixed": diag["adaptive_guard"], "no_se": no_se, "nested_hard": nested_hard,
        "risk_eligible": no_se & ~stable_conflict & ~nested_reject,
        "choose_delay": diag["choose_delay"], "cv": diag["cv"], "noise_ratio": floor/np.maximum(smooth.mean(axis=1),1e-12),
        "spread": x.std(axis=1,ddof=1), "flip": instability,
        "phase_rejected": diag["reject"] | ~np.isfinite(m),
    }
    diagnostics = {
        **diag, **crossfitted_time(x,cross,grid), "nested_se": nested_se, "nested_covariance": covariance,
        "nested_phase_se": old.jack_se(phase), "nested_amplitude_se": old.jack_se(amp),
        "nested_outer_rejects": example["reject"].sum(axis=1), "nested_reject": nested_reject,
        "nested_lower": nested_lower, "flip": instability, "noise_ratio": features["noise_ratio"],
        "spread": features["spread"], "nested_hard": nested_hard,
        "no_se": no_se, "risk_eligible": features["risk_eligible"],
    }
    return Prepared(archived,features,diagnostics,floor,smooth,grid)


def external(data, name, rng):
    """Simulator only. The policy receives observations but never this scenario name."""
    if name in ("main",*old.SCENARIOS):
        values, sigma, groups, anchor = old.external_observations(data,name,rng)
        altered = np.zeros(len(anchor),dtype=bool)
    elif name=="partial_anchor_drift":
        values,sigma,groups,anchor=old.external_observations(data,"shared_positive",rng)
        altered=rng.random(len(anchor))<0.5
        values[altered,3] += CFG["new_source"]["partial_anchor_drift"]
    else:
        values,sigma,groups,anchor=old.external_observations(data,"shared_no_anchor",rng)
        rate=int(name.removeprefix("misregistration_"))/100
        altered=rng.random(len(anchor))<rate
        groups[altered]=[1,2,3]
    return (values,sigma,groups,anchor), altered


def consensus(values, errors):
    included=np.broadcast_to([True,True,True,False],values.shape)
    eta,se,valid=old.pool(values,errors,included)
    agreement=old.agreements(values,errors,included,old.OLD["z_agreement"])
    complete=np.isfinite(values[:,:3]).all(axis=1)
    return eta,se,valid & agreement & complete,~(valid & complete & agreement)


def calibrate(prepared, observation, use_lineage):
    raw,sigma,groups,anchor=observation
    _,apparent,apparent_se,*_=prepared.archived
    values, errors=old.observations(apparent,apparent_se,raw,sigma)
    if use_lineage:
        eta,se,ok,reject,conflict=old.lineage_policy(values,errors,groups,anchor)
        # An unresolved discrepancy is a refusal. A genuinely independent anchor may exclude an outlier.
        return eta,se,ok,reject|~ok,conflict
    eta,se,ok,reject=consensus(values,errors)
    return eta,se,ok,reject,np.zeros(len(eta),dtype=bool)


def fraction(features, profile):
    noise=np.maximum(features["noise_ratio"]-profile["noise_start"],0)/profile["noise_span"]
    spread=np.maximum(features["spread"]-profile["spread_start"],0)/profile["spread_span"]
    cv=np.maximum(features["cv"]-C["cv_excess_start"],0)/C["cv_excess_scale"]
    loss=np.maximum(noise,spread) + C["flip_penalty"]*features["flip"]+cv
    confidence=np.clip(1-loss,profile["minimum"],1)
    base=np.where(features["fixed"],1.0,profile["extra"])
    partial=(confidence*base)
    active_risk=features["choose_delay"] | ~features["fixed"]
    scaling=np.where(active_risk,partial,1.0)
    return np.where(features["risk_eligible"],scaling,0)


def decide(prepared, observation, use_lineage, profile, uniform_alpha):
    eta,se,support,source_reject,conflict=calibrate(prepared,observation,use_lineage)
    f=prepared.features
    rejected=source_reject | f["phase_rejected"] | ~np.isfinite(eta) | ~np.isfinite(se)
    allowed=~rejected & support & (eta-old.OLD["critical_one_sided"]*se>old.ETA_MIN) & (eta<old.ETA_MAX)
    raw_fraction=fraction(f,profile)
    alpha={
        "P45_fixed": allowed*f["fixed"],"P45_no_se": allowed*f["no_se"],
        "nested_hard": allowed*f["nested_hard"],
        "risk_hard": allowed*(raw_fraction>=C["risk_hard_min"]),
        "risk_partial": np.where(allowed,raw_fraction,0),
        "uniform_gain": np.where(allowed & f["risk_eligible"],uniform_alpha,0),
    }
    safe=np.clip(np.where(np.isfinite(eta),eta,0),0,old.ETA_MAX)
    return safe,alpha,rejected,conflict,allowed


def transfer(eta, alpha, floor, smooth, grid):
    amplitude=np.clip(np.exp(np.pi*eta[:,None]*grid.f) *
                      (1-floor[:,None]/np.maximum(smooth,1e-12)),1,old.OLD["max_gain"])
    log_amplitude=np.log(amplitude)
    operator=np.exp(alpha[:,None]*(log_amplitude+1j*eta[:,None]*grid.k))
    return operator


def evaluate_operator(data, prepared, eta, alpha, rejected, attainable, fallback=None):
    obs, target=data["obs"],data["truth"]
    alpha=np.asarray(alpha,dtype=float)
    norm=np.linalg.norm(target,axis=1)
    r0=np.linalg.norm(obs-target,axis=1)/norm
    hf=(prepared.grid.f>=30)&(prepared.grid.f<=34)
    def values(scale, inputs):
        h=transfer(eta,scale,prepared.floor,prepared.smooth,prepared.grid)
        return h*inputs
    y=values(alpha,obs)
    full=values(np.ones(len(alpha)),obs)
    active=alpha>0
    l2=np.where(active,np.linalg.norm(y-target,axis=1)/norm,r0)
    full_l2=np.where(attainable,np.linalg.norm(full-target,axis=1)/norm,r0)
    if fallback is not None:
        fallback_l2,fallback_available=fallback
        use=~attainable & fallback_available
        full_l2=np.where(use,fallback_l2,full_l2)
        attainable=attainable|use
    gain=20*np.log10(np.linalg.norm(y[:,hf],axis=1)/np.linalg.norm(obs[:,hf],axis=1))
    train=np.sqrt(prepared.smooth)
    tg=20*np.log10(np.linalg.norm(values(alpha,train)[:,hf],axis=1)/np.linalg.norm(train[:,hf],axis=1))
    return np.column_stack((l2,active,rejected,np.where(active,gain,0),full_l2,attainable,alpha,np.where(active,tg,0)))


def evaluate(data, p, observation, lineage, development):
    unified=0.7 if CFG["uniform_alpha"] is None else CFG["uniform_alpha"]
    profile=CFG["profiles"][CFG["primary"]]
    # All candidate decisions are finalized before the observation/target pair is scored.
    eta, alpha, reject, conflict, allowed=decide(p,observation,lineage,profile,unified)
    variants={name:decide(p,observation,lineage,candidate,unified)[1]["risk_partial"]
              for name,candidate in CFG["profiles"].items()} if development else {}
    if not development:
        variants["sensitivity_strict"]=decide(p,observation,lineage,
            CFG["profiles"][CFG["formal_sensitivity_profile"]],unified)[1]["risk_partial"]
    # Exact historical methods are kept as comparators on the new identical observations.
    archived,_=old.evaluate(data,p.grid,p.archived,observation,lineage)
    if lineage:
        selection=("R0","no_calibration","union","primary_three","naive_pool","anchor_only","source_policy","oracle")
    else:
        selection=("R0","P43_2","P43_6","fused_old","fused_new","union","adaptive_guard","vsp",
                   "instrument","reference","no_calibration","oracle")
    methods={name:np.column_stack((archived[name],archived[name][:,1],np.full(len(eta),np.nan))) for name in selection}
    fallback_name="primary_three" if lineage else "no_calibration"
    fallback=(archived[fallback_name][:,4],archived[fallback_name][:,5].astype(bool))
    attainable=np.isfinite(calibrate(p,observation,lineage)[0]) & ~p.features["phase_rejected"] & ~reject
    for name,value in alpha.items():
        methods[name]=evaluate_operator(data,p,eta,value,reject,attainable,fallback)
    for name,value in variants.items():
        methods[("dev_" if development else "")+name]=evaluate_operator(data,p,eta,value,reject,attainable,fallback)
    if lineage:
        values,sigma,_,trusted=observation
        anchored=np.isfinite(values[:,3]) & trusted & ~p.features["phase_rejected"]
        q_anchor=np.clip(np.where(anchored,values[:,3],0),0,old.ETA_MAX)
        anchor_allowed=anchored & (values[:,3]-old.OLD["critical_one_sided"]*sigma[:,3]>old.ETA_MIN)
        anchor_allowed &= values[:,3]<old.ETA_MAX
        dosage=np.where(anchor_allowed,fraction(p.features,profile),0)
        methods["anchor_risk"]=evaluate_operator(data,p,q_anchor,dosage,~anchored,anchored,fallback)
    hf=(p.grid.f>=30)&(p.grid.f<=34)
    eligible=allowed & p.features["risk_eligible"]
    model_gain=transfer(eta,np.ones(len(eta)),p.floor,p.smooth,p.grid)
    calibration=None
    if development and not lineage:
        values=np.linspace(0,1,51)
        power=p.smooth[:,hf]
        lg=np.log(abs(model_gain[:,hf]))
        gain_curve=10*np.log10(np.sum(power[:,:,None]*np.exp(2*lg[:,:,None]*values),axis=1)
                                /np.sum(power,axis=1,keepdims=True))
        calibration=(np.sum(np.where(eligible[:,None],gain_curve,0),axis=0),
                     {m:float(methods["dev_"+m][:,7].sum()) for m in variants})
    return methods,conflict,calibration
