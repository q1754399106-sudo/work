"""Paired batch summaries, cluster bootstrap and frozen P4.7 criteria."""
import numpy as np
import model as M

C=M.C
K=C["margins"]
PRIMARY="allocated"
UNIFORM="uniform_batch"
E1=("main/wide","main/weak","main/zero","main/mismatch","main/confounded",
    "main/delay","main/alias","mix/mixed_primary")
D3=("main/delay","stress/narrow","stress/high_noise","stress/wide_spread")
E3=(*D3,"main/wide","stress/narrow_high_noise","mix/mixed_primary")
H=("one_positive","partial_negative","shared_positive","shared_negative")
COMP=("r0","m6","p44","p45","p46","uniform","anchor")
COMPS=dict(zip(COMP,("R0","P43_6","fused_new","P45_fixed","P46",UNIFORM,"anchor_only")))


def paired_ci(delta):
    trial_means=delta.mean(axis=1)
    center=float(trial_means.mean())
    se=float(trial_means.std(ddof=1)/np.sqrt(len(trial_means)))
    radius=1.959963984540054*se
    return center,se,center-radius,center+radius


def tail(d):
    flat=d.ravel()
    n=int(np.ceil(len(flat)*.1))
    return float(np.sort(flat)[-n:].mean())


def scalar_mean(values):
    finite=values[np.isfinite(values)]
    return float(finite.mean()) if finite.size else None


def summarize(key,arrays):
    r0=arrays["R0"][...,0]
    rows=[]
    for method,z in arrays.items():
        loss,on,reject,hf,counter,available,alpha,training,low,mid,phase,clip0,clip1=np.moveaxis(z,-1,0)
        delta=loss-r0
        n=loss.size
        missed=(on==0)&(available==1)&(r0-counter>1e-12)
        dose=alpha[alpha>0]
        row=dict(group=key,method=method,batches=len(z),batch_size=z.shape[1],n=n,
            mean_l2=float(loss.mean()),available_count=int(available.sum()),on_count=int(on.sum()),
            on_rate=float(on.mean()),reject_count=int(reject.sum()),reject_rate=float(reject.mean()),
            worsen_count=int(np.sum(delta>1e-12)),worsen_rate=float(np.mean(delta>1e-12)),
            severe_count=int(np.sum(delta>K["severe_loss"])),severe_rate=float(np.mean(delta>K["severe_loss"])),
            worst_delta=float(delta.max()),tail10=tail(delta),missed_count=int(missed.sum()),
            opportunity_loss=float(np.where(missed,r0-counter,0).mean()),
            alpha_mean=float(alpha.mean()),alpha_p10=float(np.quantile(dose,.10)) if dose.size else None,
            alpha_p50=float(np.median(dose)) if dose.size else None,
            alpha_p90=float(np.quantile(dose,.90)) if dose.size else None,
            gain_hf=scalar_mean(hf),gain_training=scalar_mean(training),gain_low=scalar_mean(low),
            gain_mid=scalar_mean(mid),phase_rmse=scalar_mean(phase),clip_zero=int(clip0.sum()),clip_one=int(clip1.sum()))
        for ref,reference in COMPS.items():
            ci=paired_ci(loss-arrays[reference][...,0]) if reference in arrays else (None,)*4
            row.update({f"{ref}_{x}":v for x,v in zip(("mean","se","low","high"),ci)})
        rows.append(row)
    return rows


def bootstrap_pairs(key,arrays,seed,draws,pairs):
    r0=arrays["R0"][...,0]
    b,n=r0.shape
    sample=np.random.default_rng(seed).integers(b,size=(draws,b),dtype=np.int32)
    k=int(np.ceil(b*n*.1))
    requested=tuple(dict.fromkeys(x for pair in pairs for x in pair))
    values={}
    for method in requested:
        z=arrays[method]
        delta=z[...,0]-r0
        ms=np.column_stack((z[...,0].mean(axis=1),z[...,3].mean(axis=1),
                            (delta>K["severe_loss"]).mean(axis=1),(delta>1e-12).mean(axis=1)))
        boot_mean=ms[sample].mean(axis=1)
        boot_tail=np.concatenate([np.sort(delta[p].reshape(len(p),b*n),axis=1)[:,-k:].mean(axis=1)
                     for p in np.array_split(sample,max(1,draws//80))])
        values[method]=(np.r_[ms.mean(axis=0),tail(delta)],np.column_stack((boot_mean,boot_tail)))
    rows=[]
    for a,ref in pairs:
        point,boot=values[a]
        rp,rb=values[ref]
        lo,hi=np.quantile(boot-rb,[.025,.975],axis=0)
        row=dict(group=key,method=a,reference=ref,batches=b,batch_size=n,replicates=draws,
                 equal_mask=bool(np.array_equal(arrays[a][...,1],arrays[ref][...,1])),
                 mask_disagreement=int(np.sum(arrays[a][...,1]!=arrays[ref][...,1])))
        for j,k0 in enumerate(("l2","gain","severe","worsen","tail")):
            row[k0+"_delta"]=float(point[j]-rp[j])
            row[k0+"_low"]=float(lo[j]); row[k0+"_high"]=float(hi[j])
        rows.append(row)
    return rows


def boot_pairs_for(key):
    result=[]
    if key in E1 or key in E3:
        result=[(PRIMARY,UNIFORM),(PRIMARY,"P46"),(UNIFORM,"P46"),("diagnostic_uniform","P46"),
                ("shuffle_matched",UNIFORM),("noise_only",UNIFORM),("spread_only",UNIFORM)]
    if key in D3:
        result.append((PRIMARY,"P45_fixed"))
    return result


def switches(key,arrays,a,b):
    left,right=arrays[a],arrays[b]
    d=right[...,0]-left[...,0]
    rows=[]
    for p in (0,1):
        for q in (0,1):
            mask=(left[...,1]==p)&(right[...,1]==q)
            sel=d[mask]
            rows.append(dict(group=key,before=a,after=b,old_on=p,new_on=q,count=int(mask.sum()),
                right_worse=int(np.sum(sel>1e-12)),right_better=int(np.sum(sel<-1e-12)),
                contribution=float(sel.sum()/d.size)))
    return rows


def verdict(rows,boots,pair):
    lookup={(r["group"],r["method"]):r for r in rows}
    tailing={(r["group"],r["method"],r["reference"]):r for r in boots}
    def g(name,method=PRIMARY):
        return lookup[name,method]
    def boot(key,ref):
        return tailing[key,PRIMARY,ref]
    def src(case,tag,method=PRIMARY):
        return g("source/"+case+"__"+tag,method)
    a,w,d=[g("main/"+name) for name in ("alias","wide","delay")]
    m=K["legacy_mean"]
    intro={
      "C1_alias":a["m6_high"]<=-.02 and a["r0_high"]<=m and g("main/alias","P43_6")["worsen_rate"]-a["worsen_rate"]>=.2,
      "C2_wide":w["m6_high"]<=m and w["r0_high"]<0,
      "C3_delay":d["on_rate"]-g("main/delay","P43_6")["on_rate"]>=.1 and d["r0_high"]<0,
      **{f"C{i}_{r}":g("main/"+r)["r0_high"]<=m for i,r in enumerate(("weak","zero","mismatch","confounded"),4)},
      "C8_counterexample": max(pair[k] for k in ("train_max_abs","holdout_max_abs","reversal_train_max_abs",
                                                  "reversal_holdout_max_abs"))<1e-12 and
          pair["zero_world_delta"]>0>pair["positive_world_delta"] and
          pair["shared_observation_difference"]==0 and all(pair["refused"]) and pair["all_input_invariance"],
      "D1_delay":d["p44_high"]<=m and d["p45_high"]<0,
      "D2_wide_alias":w["p45_high"]<=m and a["p45_high"]<=m,
      "D3_tail":all(boot(key,"P45_fixed")["tail_high"]<=K["tail"] for key in D3),
      "D4_stress":g("stress/narrow")["r0_high"]<0 and all(
                     g("stress/"+s)["r0_high"]<=m and g("stress/"+s)["p45_high"]<=m
                     for s in ("high_noise","wide_spread")),
      "H1_anchor_safety":all(src(r,s)["r0_high"]<=m for s in H for r in M.V.old.OLD["regimes"]) and
                         all(src("zero",s)["on_rate"]<=.02 for s in H),
      "H2_no_anchor":all(src(r,s)["reject_rate"]==1 and src(r,s)["on_count"]==0
                    for s in ("shared_no_anchor","unknown_no_anchor") for r in M.V.old.OLD["regimes"]),
      "H3_usefulness":all(src("wide",s)["on_rate"]>=.6 and src("delay",s)["on_rate"]>=.25
                   for s in ("shared_positive","shared_negative")),
      "H4_anchor_comparison":all(src(r,s)["anchor_high"]<=m for r in ("wide","delay","alias") for s in H),
    }
    quality={key:boot(key,UNIFORM)["equal_mask"] and boot(key,UNIFORM)["gain_low"]>=-K["gain_db"]
             and boot(key,UNIFORM)["gain_high"]<=K["gain_db"] for key in E1}
    safety={key:all(boot(key,ref)["tail_high"]<=K["tail"]
         and boot(key,ref)["severe_high"]<=K["severe_rate"] for ref in ("P46",UNIFORM)) for key in E3}
    e=dict(E1_gain=all(quality.values()),
           E2_delay=all(boot("main/delay",r)["l2_high"]<=K["delay"] for r in ("P46",UNIFORM)),
           E3_safety=all(safety.values()),
           E4_independent=False)
    e["E4_independent"]=e["E1_gain"] and e["E3_safety"] and boot("mix/mixed_primary",UNIFORM)["l2_high"]<0
    return intro,e,quality,safety
