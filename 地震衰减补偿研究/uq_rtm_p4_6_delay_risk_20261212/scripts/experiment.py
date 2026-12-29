"""Frozen P4.6 experiment and all paired output exports."""
import argparse
import csv
from datetime import datetime, timezone
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
import platform
import sys

import numpy as np
import model as M

ROOT = M.ROOT
C = M.CFG
BASE_CONTROL = ("R0", "P43_2", "P43_6", "fused_old", "fused_new", "union", "adaptive_guard",
                "vsp", "instrument", "reference", "no_calibration", "oracle", *M.CONTROL)
SOURCE_CONTROL = ("R0", "no_calibration", "union", "primary_three", "naive_pool", "anchor_only",
                  "source_policy", "oracle", *M.CONTROL, "anchor_risk")
TAIL_GROUPS = ("main/delay","stress/narrow","stress/high_noise","stress/wide_spread")



def write_json(name, obj):
    with name.open("x",encoding="utf-8",newline="\n") as handle:
        json.dump(obj,handle,indent=2,allow_nan=False,ensure_ascii=False)
        handle.write("\n")


def raw_json(path, raw):
    with path.open("xb") as file:
        with gzip.GzipFile(fileobj=file,mode="wb",filename="",mtime=0) as gz:
            with io.TextIOWrapper(gz, encoding="utf-8") as handle:
                json.dump(raw,handle,separators=(",",":"),allow_nan=False,ensure_ascii=False)
                handle.write("\n")


def csv_rows(path, rows):
    if not rows:
        return
    with path.open("x",encoding="utf-8",newline="") as handle:
        w=csv.DictWriter(handle,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def files_to_freeze():
    old=M.P45
    inputs=(ROOT/"PLAN_ZH.md",ROOT/"DEVELOPMENT_ZH.md",ROOT/"config.json",
            ROOT/"development"/"selection.json",ROOT/"development"/"SHA256SUMS.txt",ROOT/"scripts"/"model.py",
            ROOT/"scripts"/"experiment.py",ROOT/"scripts"/"fixture.py",ROOT/"scripts"/"p46_fixture.m",
            ROOT/"scripts"/"audit_report_integrity.py",ROOT/"scripts"/"replay_p45.py",
            old/"config.json",old/"scripts"/"model.py",
            old.parent/"uq_rtm_p4_4_identifiability_20261212"/"config.json",
            old.parent/"uq_rtm_p4_4_identifiability_20261212"/"scripts"/"experiment.py")
    return {p.relative_to(ROOT.parent).as_posix():sha256(p.read_bytes()).hexdigest() for p in inputs}


def serial(a):
    v=np.asarray(a)
    if v.dtype.kind in ("b","i","u"):
        return v.tolist()
    return np.where(np.isfinite(v),v.astype(object),None).tolist()


def mean_ci(d):
    center=float(d.mean())
    se=float(d.std(ddof=1)/np.sqrt(len(d)))
    return (center,se,center-1.959963984540054*se,center+1.959963984540054*se)


def top_loss(delta):
    count=int(np.ceil(len(delta)*C["tail_fraction"]))
    return float(np.sort(delta)[-count:].mean())


def summary_rows(meta, methods):
    base=methods["R0"][:,0]
    n=len(base)
    fields={"r0":"R0","m6":"P43_6","p44":"fused_new",
            "p45":"P45_fixed","anchor":"anchor_only","anchor_risk":"anchor_risk"}
    result=[]
    for name,m in methods.items():
        y,on,reject,hf,full,attainable,alpha,training=m.T
        delta=y-base
        worsened=delta>1e-12
        missed=(on==0)&(attainable==1)&(full-base<-1e-12)
        nz=alpha[alpha>0]
        row=dict(**meta,method=name,n=n,mean_l2=float(y.mean()),on_count=int(on.sum()),on_rate=float(on.mean()),
                 reject_count=int(reject.sum()),reject_rate=float(reject.mean()),worse_count=int(worsened.sum()),
                 worse_rate=float(worsened.mean()),severe_count=int(np.sum(delta>C["severe_delta"])),
                 worst_delta=float(delta.max()),missed_count=int(missed.sum()),missed_rate=float(missed.mean()),
                 opportunity_loss=float(np.where(missed,base-full,0).mean()),tail10_delta_r0=top_loss(delta),
                 alpha_mean=float(alpha.mean()),active_alpha_p10=float(np.quantile(nz,0.10)) if len(nz) else None,
                 active_alpha_p50=float(np.median(nz)) if len(nz) else None,
                 active_alpha_p90=float(np.quantile(nz,0.90)) if len(nz) else None,
                 gain_hf_db=float(hf.mean()),training_gain_db=float(np.nanmean(training)) if np.isfinite(training).any() else None)
        for field,ref in fields.items():
            values=mean_ci(y-methods[ref][:,0]) if ref in methods else [None]*4
            row.update({field+"_"+k:v for k,v in zip(("mean","se","low","high"),values)})
        result.append(row)
    return result


def tails(meta, methods, rng, repeats):
    names=tuple(methods)
    r0=methods["R0"][:,0]
    n=len(r0)
    k=int(np.ceil(C["tail_fraction"]*n))
    samples=rng.integers(n,size=(repeats,n),dtype=np.int32)
    tails={}
    points={}
    for name in names:
        delta=methods[name][:,0]-r0
        points[name]=top_loss(delta)
        tails[name]=np.concatenate([np.sort(delta[index],axis=1)[:,-k:].mean(axis=1)
                                    for index in np.array_split(samples,max(1,repeats//100))])
    out=[]
    for name in names:
        comparison=tails[name]-tails["P45_fixed"]
        low,high=np.quantile(comparison,[0.025,0.975])
        out.append(dict(**meta,method=name,control="P45_fixed",n=n,b_boot=repeats,
                        tail_delta=points[name]-points["P45_fixed"],
                        tail_ci_low=float(low),tail_ci_high=float(high)))
    return out


def diag_row(meta, d, grid, true_tau):
    finite=~d["reject"] & np.isfinite(d["gap"]) & np.isfinite(d["se"])
    nested=finite & ~d["nested_reject"] & np.isfinite(d["nested_se"])
    row=dict(**meta,n=len(finite),**M.grid_diagnostics(grid),
             phase_fit_valid=int(finite.sum()),nested_valid=int(nested.sum()),
             delay_selected=int((d["choose_delay"]&finite).sum()),unstable_trial_count=int(np.sum((d["flip"]>0)&nested)),
             unwrap_count=int(d["unwrap"].sum()),high_influence_count=int(d["high_leverage"].sum()),
             nested_outer_reject_total=int(d["nested_outer_rejects"].sum()))
    definitions={
        "fixed_gap":(d["gap"],finite),"fixed_se":(d["se"],finite),
        "fixed_covariance":(d["covariance"],finite),"nested_se":(d["nested_se"],nested),
        "nested_covariance":(d["nested_covariance"],nested),"nested_flip_rate":(d["flip"],nested),
        "free_cv_loss":(d["free_cv_loss"],finite),"constrained_cv_loss":(d["constrained_cv_loss"],finite),
        "noise_ratio":(d["noise_ratio"],finite),"spread":(d["spread"],finite),
    }
    for label,(a,valid) in definitions.items():
        row[label+"_mean"]=float(a[valid].mean()) if valid.any() else None
    for model,tau,err in (("free","tau","tau_free_se"),("constrained","tau_constrained","tau_constrained_se")):
        delta=d[tau]-true_tau
        keep=finite & np.isfinite(delta) & np.isfinite(d[err])
        row[model+"_tau_bias"]=float(np.mean(delta[keep])) if keep.any() else None
        row[model+"_tau_rmse"]=float(np.sqrt(np.mean(delta[keep]**2))) if keep.any() else None
        row[model+"_tau_se"]=float(d[err][keep].mean()) if keep.any() else None
        row[model+"_tau_nominal90"]=float(np.mean(np.abs(delta[keep])<=1.895*d[err][keep])) if keep.any() else None
    for label,mask,err in (("fixed",finite,"se"),("nested",nested,"nested_se")):
        report=mask.any() and meta["regime"] not in ("mismatch","confounded")
        row[label+"_gap_nominal90"]=float(np.mean(abs(d["gap"][mask])<=1.895*d[err][mask])) if report else None
    return row


def transitions(meta, methods, old, new):
    a,b=methods[old],methods[new]
    rows=[]
    for i in (0,1):
        for j in (0,1):
            same=(a[:,1]==i)&(b[:,1]==j)
            delta=b[same,0]-a[same,0]
            rows.append(dict(**meta,before=old,after=new,old_open=i,new_open=j,count=int(same.sum()),
                             worsened=int(np.sum(delta>1e-12)),improved=int(np.sum(delta<-1e-12)),
                             contribution=float(delta.sum()/len(a))))
    return rows


def hidden_check(data, prepared, observations):
    # Alter hidden quantities while retaining the exact same permitted records and observed spectrum.
    changed={**data,"truth":data["truth"]*1.3,"holdout_eta":data["holdout_eta"]+0.01,
             "center":data["center"]+0.003,"sensor_noise":data["sensor_noise"]-4}
    profile=C["profiles"][C["primary"]]
    def make(sample):
        p=M.prepare(sample["powers"],sample["cross"],sample["floor"],sample["smooth"],prepared.grid)
        return M.decide(p,observations,True,profile,0.5)
    a,b=make(data),make(changed)
    return all(np.array_equal(a[1][k],b[1][k]) for k in a[1]) and all(
               np.array_equal(a[i],b[i]) for i in (0,2,3,4))


def counterexample():
    result=M.old.previous.counterexample()
    m=np.full(2,0.005)
    raw=np.tile([0,0.005,0.005,np.nan],(2,1))
    sig=np.full_like(raw,0.001)
    reading,se=M.old.observations(m,np.full(2,0.001),raw,sig)
    _,_,support,reject,_=M.old.lineage_policy(reading,se,np.ones((2,3),int),np.zeros(2,bool))
    return dict(**result,shared_observation_difference=float(np.max(abs(raw[1,:3]-raw[0,:3]))),
                sufficient=support.tolist(),refused=reject.tolist())


def checks_for(rows, tail_rows, pair, blind):
    key={(r["family"],r["case"],r["method"]):r for r in rows}
    q=C["mean_margin"]
    def main(name,method="risk_partial"):
        return key["main",name,method]
    def source(case,sc,method="risk_partial"):
        return key["source",case+"__"+sc,method]
    w,a,d=(main(x) for x in ("wide","alias","delay"))
    safe=("one_positive","partial_negative","shared_positive","shared_negative")
    out={
        "C1_alias":a["m6_high"]<=-0.02 and a["r0_high"]<=q and main("alias","P43_6")["worse_rate"]-a["worse_rate"]>=0.20,
        "C2_wide":w["m6_high"]<=q and w["r0_high"]<0,
        "C3_delay":d["on_rate"]-main("delay","P43_6")["on_rate"]>=0.10 and d["r0_high"]<0,
        **{f"C{i}_{r}":main(r)["r0_high"]<=q for i,r in enumerate(("weak","zero","mismatch","confounded"),4)},
        "C8_counterexample":max(pair[k] for k in ("train_max_abs","holdout_max_abs","reversal_train_max_abs",
                                                 "reversal_holdout_max_abs"))<1e-12
            and pair["zero_world_delta"]>0>pair["positive_world_delta"] and all(pair["refused"]) and blind,
        "H1_anchor_safety":all(source(r,s)["r0_high"]<=q for s in safe for r in M.old.OLD["regimes"])
            and all(source("zero",s)["on_rate"]<=0.02 for s in safe),
        "H2_no_anchor":all(source(r,s)["reject_rate"]==1 and source(r,s)["on_count"]==0
                           for s in ("shared_no_anchor","unknown_no_anchor") for r in M.old.OLD["regimes"]),
        "H3_usefulness":all(source("wide",s)["on_rate"]>=0.60 and source("delay",s)["on_rate"]>=0.25
                             for s in ("shared_positive","shared_negative")),
        "H4_anchor_comparison":all(source(r,s)["anchor_high"]<=q for r in ("wide","delay","alias") for s in safe),
        "D1_delay":d["p44_high"]<=q and d["p45_high"]<0,
        "D2_wide_alias":w["p45_high"]<=q and a["p45_high"]<=q,
        "D3_tail":all(row["tail_ci_high"]<=C["tail_margin"] for row in tail_rows if row["method"]=="risk_partial" and row["family"]+"/"+row["case"] in TAIL_GROUPS),
        "D4_stress":key["stress","narrow","risk_partial"]["r0_high"]<0
            and all(key["stress",r,"risk_partial"]["r0_high"]<=q
                    and key["stress",r,"risk_partial"]["p45_high"]<=q for r in ("high_noise","wide_spread")),
    }
    return out


def spec_rows(development):
    n=C["dev_n"] if development else C["main_n"]
    ns=C["dev_n"] if development else C["stress_n"]
    rows=[("main",r,r,M.Grid(),0.002 if r=="delay" else 0,None,None,n)
          for r in M.old.OLD["regimes"]]
    return rows+[("stress",case,"delay",M.Grid(lo,hi),ms/1000,noise,sd,ns)
                 for case,ms,lo,hi,noise,sd in M.STRESS]


def run(dst,development,freeze):
    seed=C["dev_seed"] if development else C["formal_seed"]
    bseed=C["dev_boot_seed"] if development else C["formal_boot_seed"]
    repetitions=C["dev_bootstrap"] if development else C["bootstrap"]
    specs=spec_rows(development)
    seeds=np.random.SeedSequence(seed).spawn(len(specs))
    bs_rng=np.random.SeedSequence(bseed).spawn(len(specs))
    summaries=[]; ph=[]; conversions=[]; boot=[]; source_rows=[]; source_register=[]; blind=True
    curve=[]; goals=[]
    data_by_family={"main":{},"stress":{}}
    def write_groups(name,groups):
        raw_json(dst/(name+".json.gz"),{"columns":M.METRICS,"groups":groups})
    for sid,((family,case,regime,grid,tau,noise,spread,n),group_seed) in enumerate(zip(specs,seeds)):
        data_rng=np.random.default_rng(group_seed)
        ext_rng={k:np.random.default_rng(s) for k,s in zip(("main",*M.SCENARIOS),group_seed.spawn(1+len(M.SCENARIOS)))}
        conditions=("main",*M.SCENARIOS) if family=="main" else ("main",)
        batches={k:[] for k in conditions}
        diags=[]
        for offset in range(0,n,C["batch"]):
            data=M.old.simulate(data_rng,min(C["batch"],n-offset),regime,grid,tau,noise,spread)
            p=M.prepare(data["powers"],data["cross"],data["floor"],data["smooth"],grid)
            diags.append(p.diagnostics)
            for sc in conditions:
                observation,altered=M.external(data,sc,ext_rng[sc])
                if offset==0 and sc=="independent_anchor":
                    blind=blind and hidden_check(data,p,observation)
                outputs,conflict,matching=M.evaluate(data,p,observation,sc!="main",development)
                batches[sc].append((outputs,conflict,observation,altered))
                if matching is not None:
                    curve.append(matching[0])
                    goals.append(matching[1])
        diag={k:np.concatenate([d[k] for d in diags]) for k in diags[0]}
        by_source={}
        for sc,records in batches.items():
            types=family if sc=="main" else "source"
            who=case if sc=="main" else case+"__"+sc
            meta=dict(family=types,case=who,regime=regime,scenario=sc)
            methods={k:np.concatenate([rec[0][k] for rec in records]) for k in records[0][0]}
            summaries.extend(summary_rows(meta,methods))
            packed=dict(meta=meta,methods={k:serial(v) for k,v in methods.items()})
            if sc=="main":
                packed["diagnostics"]={k:serial(v) for k,v in diag.items()}
                packed["true_tau"]=tau
                packed["band"]=[grid.fmin,grid.fmax]
                data_by_family[family][family+"/"+case]=packed
                ph.append(diag_row(meta,diag,grid,tau))
                for left,right in (("P45_fixed","P45_no_se"),("P45_fixed","nested_hard"),
                    ("P45_no_se","risk_hard"),("risk_hard","risk_partial"),
                    ("P45_fixed","risk_partial"),("fused_new","risk_partial"),
                    ("uniform_gain","risk_partial")):
                    conversions.extend(transitions(meta,methods,left,right))
                if family+"/"+case in TAIL_GROUPS:
                    boot.extend(tails(meta,methods,np.random.default_rng(bs_rng[sid]),repetitions))
            else:
                conflict=np.concatenate([rec[1] for rec in records])
                observed=[np.concatenate([rec[2][i] for rec in records]) for i in range(4)]
                hidden=np.concatenate([rec[3] for rec in records])
                packed["evidence"]={k:serial(v) for k,v in zip(("values","reported_sigma","reported_lineage","anchor_attested"),observed)}
                packed["stress_injection_for_scoring_only"]=serial(hidden)
                packed["anchor_conflict"]=serial(conflict)
                by_source["source/"+who]=packed
                source_rows.append(dict(**meta,n=n,anchor_conflict_count=int(conflict.sum()),
                                        attested_anchor_count=int(observed[-1].sum()),
                                        missing_reading_count=int((~np.isfinite(observed[0])).sum()),
                                        injected_metadata_or_drift_count=int(hidden.sum())))
                records_map=(
                    ("instrument", "pickup/direct response", -1, "noise floor and spectral ratio"),
                    ("reference", "reference reflector", -2, "spectral tilt and reference tie"),
                    ("vsp", "downhole transmission", -2, "transfer estimate"),
                    ("anchor", "alternate acquisition chain", 0, "independent transfer estimate"),
                )
                for j,(channel,path,days,history) in enumerate(records_map):
                    registered=(tuple(sorted(set(observed[2][:,j].tolist()))) if j<3 else
                                ("anchor_attested",) if observed[-1].any() else ("none",))
                    source_register.append(dict(**meta,channel=channel,
                        record_id_pattern=f"SYN/{who}/{channel}/trial-1-to-{n}",
                        registered_chain_ids="|".join(str(g) for g in registered),
                        calibration_relative_day=days,source_path=path,
                        processing_history=history,available_readings=int(np.isfinite(observed[0][:,j]).sum()),
                        independently_verifiable_field_source=False))
                if family== "main" and case=="delay":
                    boot.extend(tails(meta,methods,np.random.default_rng(bs_rng[sid]),repetitions))
                conversions.extend(transitions(meta,methods,"P45_fixed","risk_partial"))
        if by_source:
            write_groups("source_"+case,by_source)
        print(f"{family}/{case} {n} independent trials, {len(conditions)} observation settings",flush=True)
    for k,v in data_by_family.items():
        write_groups(k,v)
    pair=counterexample()
    verdict=checks_for(summaries,boot,pair,blind)
    calib=dict(alpha_grid=np.linspace(0,1,51).tolist(),
               uniform_training_gain_sum=np.sum(curve,axis=0).tolist(),
               candidate_training_gain_sum={k:sum(item[k] for item in goals) for k in M.PROFILES}) if development else None
    doc=dict(mode="dev" if development else "formal",seed=seed,bootstrap_seed=bseed,freeze=freeze,
             python=platform.python_version(),numpy=np.__version__,primary=C["primary"],
             rows=summaries,phase_diagnostics=ph,conversions=conversions,tail=boot,source=source_rows,source_register=source_register,
             counterexample=pair,blind_invariance=blind,checks=verdict,development_gain_calibration=calib)
    write_json(dst/"summary.json",doc)
    for name,table in (("summary",summaries),("phase_diagnostics",ph),("transitions",conversions),
                       ("tail_bootstrap",boot),("provenance",source_rows),("calibration_register",source_register)):
        csv_rows(dst/(name+".csv"),table)
    print(json.dumps(verdict,sort_keys=True))


def main():
    parser=argparse.ArgumentParser()
    action=parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--dev",type=Path)
    action.add_argument("--formal",type=Path)
    action.add_argument("--freeze",action="store_true")
    args=parser.parse_args()
    if args.freeze:
        assert C["uniform_alpha"] is not None
        write_json(ROOT/"PRE_RUN_HASHES.json",dict(
            utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            python=platform.python_version(),numpy=np.__version__,sha256=files_to_freeze()))
    else:
        dst=args.formal or args.dev
        dst.mkdir(parents=True,exist_ok=True)
        if any(dst.iterdir()):
            raise SystemExit("Choose an empty output directory")
        freeze=None
        if args.formal:
            freeze=json.loads((ROOT/"PRE_RUN_HASHES.json").read_text(encoding="utf-8"))
            if freeze["sha256"]!=files_to_freeze() or (
                freeze["python"],freeze["numpy"])!=(platform.python_version(),np.__version__):
                raise SystemExit("Formal code, configuration, dependencies or environment changed")
        run(dst,bool(args.dev),freeze)


if __name__=="__main__":
    main()
