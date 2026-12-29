"""Audit P4.6 frozen inputs and regenerate tables from trial-level records."""
import argparse
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import experiment as E
import model as M


def check(ok,reason):
    if not ok:
        raise ValueError(reason)


def require_close(actual,reproduced,label):
    if reproduced is None:
        check(actual is None,label)
    else:
        check(actual is not None and np.isclose(actual,reproduced,rtol=1e-11,atol=2e-13),label)


def compare_export(root,stem,expected):
    with (root/(stem+".csv")).open(encoding="utf-8",newline="") as inp:
        csv_dict=list(csv.DictReader(inp))
    formatted=[{k:"" if v is None else str(v) for k,v in row.items()} for row in expected]
    check(csv_dict==formatted,stem+" CSV full content")


def row_audit(row,samples,all_methods):
    loss,active,refused,gain,forced,possible,alpha,train=samples.T
    n=len(loss)
    check(samples.shape==(row["n"],8) and np.isfinite(samples[:,:7]).all(),"paired sample data")
    base=all_methods["R0"][:,0]
    d=loss-base
    closed=active==0
    check(np.all(d[closed]==0) and np.all(gain[closed]==0),"exact fallback")
    check(np.array_equal(alpha>0,~closed) and np.min(alpha)>=0 and np.max(alpha)<=1,"dosage")
    check(np.isin(samples[:,[1,2,5]],(0,1)).all() and not np.any(~closed & (refused==1)),
          "discrete states")
    m=(base-forced>1e-12) & closed & (possible==1)
    selected=alpha[~closed]
    tail_n=int(np.ceil(n*M.CFG["tail_fraction"]))
    rec=dict(n=n,mean_l2=np.mean(loss),on_count=n-closed.sum(),on_rate=active.mean(),reject_count=refused.sum(),
             reject_rate=refused.mean(),worse_count=(d>1e-12).sum(),worse_rate=(d>1e-12).mean(),
             severe_count=(d>M.CFG["severe_delta"]).sum(),worst_delta=d.max(),missed_count=m.sum(),
             missed_rate=m.mean(),opportunity_loss=np.sum((base-forced)[m])/n,
             tail10_delta_r0=np.partition(d,n-tail_n)[-tail_n:].mean(),alpha_mean=alpha.mean(),
             active_alpha_p10=np.quantile(selected,0.1) if len(selected) else None,
             active_alpha_p50=np.quantile(selected,0.5) if len(selected) else None,
             active_alpha_p90=np.quantile(selected,0.9) if len(selected) else None,
             gain_hf_db=gain.mean(),training_gain_db=train[np.isfinite(train)].mean() if np.isfinite(train).any() else None)
    for k,name in (("r0","R0"),("m6","P43_6"),("p44","fused_new"),("p45","P45_fixed"),
                   ("anchor","anchor_only"),("anchor_risk","anchor_risk")):
        if name in all_methods:
            improve=loss-all_methods[name][:,0]
            mn=sum(improve)/n
            stderr=np.sqrt(((improve-mn)**2).sum()/(n*(n-1)))
            rad=1.959963984540054*stderr
            rec.update({k+"_"+a:b for a,b in zip(("mean","se","low","high"),(mn,stderr,mn-rad,mn+rad))})
        else:
            rec.update({k+"_"+a:None for a in ("mean","se","low","high")})
    check(set(rec)|{"family","case","regime","scenario","method"}==set(row),"all method columns")
    for k,v in rec.items():
        require_close(row[k],v,(row["case"],row["method"],k))


def phase_audit(row,d,grid,tau):
    phase={k:np.asarray(v,dtype=bool if isinstance(v[0],bool) else float) for k,v in d.items()}
    n=row["n"]
    check(all(v.shape==(n,) for v in phase.values()),"phase counts")
    rec=E.diag_row({k:row[k] for k in ("family","case","regime","scenario")},phase,grid,tau)
    check(set(rec)==set(row),"all phase columns")
    for k in set(rec)-{"family","case","regime","scenario"}:
        require_close(row[k],rec[k],("phase",row["case"],k))
    for mask_names in (("nested_se","nested_phase_se","nested_amplitude_se","nested_covariance"),
                       ("se","se_phase","se_amplitude","covariance")):
        se,a,b,c=[phase[k] for k in mask_names]
        keep=np.isfinite(se) & np.isfinite(a)
        np.testing.assert_allclose((se**2)[keep],(a**2+b**2-2*c)[keep],atol=1e-12,rtol=1e-10)


def switch_audit(row,methods):
    a,b=methods[row["before"]],methods[row["after"]]
    subset=(a[:,1]==row["old_open"]) & (b[:,1]==row["new_open"])
    diff=b[subset,0]-a[subset,0]
    check(row["count"]==len(diff) and row["worsened"]==np.count_nonzero(diff>1e-12)
          and row["improved"]==np.count_nonzero(diff<-1e-12),"selection transitions")
    require_close(row["contribution"],diff.sum()/len(a),"transition contribution")


def tail_audit(rows,methods,seed):
    n=len(methods["R0"])
    b=M.CFG["bootstrap"]
    nt=int(np.ceil(M.CFG["tail_fraction"]*n))
    sampled=np.random.default_rng(seed).integers(n,size=(b,n),dtype=np.int32)
    delta={method:values[:,0]-methods["R0"][:,0] for method,values in methods.items()}
    def assess(input):
        return np.concatenate([np.partition(input[draw],n-nt,axis=1)[:,-nt:].mean(axis=1)
                               for draw in np.array_split(sampled,20)])
    base=delta["P45_fixed"]
    reference=assess(base)
    for row in rows:
        v=delta[row["method"]]
        check(row["b_boot"]==b and row["n"]==n and row["control"]=="P45_fixed","bootstrap setup")
        lo,hi=np.quantile(assess(v)-reference,(0.025,0.975))
        require_close(row["tail_delta"],E.top_loss(v)-E.top_loss(base),"paired tail difference")
        require_close(row["tail_ci_low"],lo,"bootstrap low")
        require_close(row["tail_ci_high"],hi,"bootstrap high")


def matlab_check(root):
    evidence=json.loads((root/"matlab_comparison.json").read_text(encoding="utf-8"))
    expected=json.loads((root/"fixture.json").read_text(encoding="utf-8"))
    native=json.loads((root/"matlab_fixture.json").read_text(encoding="utf-8"))
    flat={}
    def flatten(sample,path,a,b):
        if isinstance(a,dict):
            check(a.keys()==b.keys(),"native output fields")
            for k,v in a.items():
                flatten(sample,path+"."+k,v,b[k])
        elif isinstance(a,list):
            check(len(a)==len(b),"native sample size")
            for i,(x,y) in enumerate(zip(a,b)):
                flatten(sample,f"{path}[{i}]",x,y)
        else:
            flat[sample,path]=(a,b)
    check(len(expected["samples"])==len(native["samples"])==8,"eight native samples")
    for a,b in zip(expected["samples"],native["samples"]):
        check(a["id"]==b["id"],"native fixture identity")
        flatten(a["id"],"value",a["expected"],b["result"])
    check(len(expected["boundaries"])==len(native["boundaries"])==5,"boundary fixture")
    for i,(a,b) in enumerate(zip(expected["boundaries"],native["boundaries"])):
        flatten(f"boundary_{i+1}","choose_delay",a["expected"],b)
    obtained=set()
    for observed in evidence["checks"]:
        key=(observed["sample"],observed["field"])
        check(key not in obtained,"duplicate native comparison")
        obtained.add(key)
        a,b=flat[key]
        check(a==observed["python"] and b==observed["matlab"],"native receipt values")
        if a is None or isinstance(a,bool):
            check(a==b and type(a) is type(b) and observed["delta"] is None,"native discrete equality")
        else:
            check(abs(b-a)<=1e-10 and b-a==observed["delta"],"native numeric tolerance")
        check(observed["passed"],"native verdict")
    check(set(flat)==obtained and len(flat)==evidence["test_count"] and evidence["all_passed"],"native coverage")
    peak=max(abs(c["delta"] or 0) for c in evidence["checks"])
    check(peak==evidence["max_abs"] and evidence["version"]==native["version"],"native overview")
    return evidence["test_count"],peak,evidence["version"]


def audit(root,allow_pending):
    s=json.loads((root/"summary.json").read_text(encoding="utf-8"))
    freeze=json.loads((M.ROOT/"PRE_RUN_HASHES.json").read_text(encoding="utf-8"))
    check(s["freeze"]==freeze and s["mode"]=="formal" and s["seed"]==M.CFG["formal_seed"]
           and s["bootstrap_seed"]==M.CFG["formal_boot_seed"] and s["primary"]==M.CFG["primary"],
          "frozen formal provenance")
    for path,h in freeze["sha256"].items():
        check(sha256((M.ROOT.parent/path).read_bytes()).hexdigest()==h, path)
    for line in (M.ROOT/"development/SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        h,p=line.split("  ",1)
        check(sha256((M.ROOT/"development"/p).read_bytes()).hexdigest()==h,p)
    for file,key in (("summary","rows"),("phase_diagnostics","phase_diagnostics"),
        ("transitions","conversions"),("tail_bootstrap","tail"),("provenance","source"),
        ("calibration_register","source_register")):
        compare_export(root,file,s[key])
    index={}
    for table in ("rows","phase_diagnostics","conversions","tail","source","source_register"):
        index[table]={}
        for row in s[table]:
            index[table].setdefault(row["family"]+"/"+row["case"],[]).append(row)
    parts=E.spec_rows(False)
    bootstrap_seeds=np.random.SeedSequence(s["bootstrap_seed"]).spawn(len(parts))
    selected={f"{f}/{name}":i for i,(f,name,*_) in enumerate(parts)}
    files=("main","stress",*(f"source_{x}" for x in M.old.OLD["regimes"]))
    result_keys=set()
    nrows=0; trials=0
    for name in files:
        with gzip.open(root/(name+".json.gz"),"rt",encoding="utf-8") as raw:
            dat=json.load(raw)
        check(tuple(dat["columns"])==M.METRICS,"raw trial schema")
        for key,g in dat["groups"].items():
            check(key not in result_keys,key)
            result_keys.add(key)
            methods={m:np.asarray(v,dtype=float) for m,v in g["methods"].items()}
            is_source=key.startswith("source/")
            expected=set(E.SOURCE_CONTROL if is_source else E.BASE_CONTROL)|{"sensitivity_strict"}
            check(set(methods)==expected,"method set and coverage")
            n=M.CFG["stress_n"] if key.startswith("stress/") else M.CFG["main_n"]
            check(all(a.shape==(n,8) for a in methods.values()),"full sample count")
            rows=index["rows"][key]
            check(set(methods)=={r["method"] for r in rows} and len(rows)==len(methods),"one row per method")
            for row in rows:
                row_audit(row,methods[row["method"]],methods)
                nrows+=1
                trials+=row["n"]
            for row in index["conversions"][key]:
                switch_audit(row,methods)
            if not is_source:
                check(np.allclose(methods["P45_fixed"][:,0],methods["adaptive_guard"][:,0],atol=1e-12,rtol=0),
                      "archived P4.5 selector identity on new trials")
                phase_audit(index["phase_diagnostics"][key][0],g["diagnostics"],M.Grid(*g["band"]),g["true_tau"])
            else:
                raw=g["evidence"]
                p=index["source"][key][0]
                records=index["source_register"][key]
                check(len(records)==4 and all(not r["independently_verifiable_field_source"] for r in records),
                      "provenance records")
                values=np.asarray(raw["values"],float)
                check(values.shape==(n,4) and np.min(raw["reported_sigma"])>0,"source measurements")
                check(p["anchor_conflict_count"]==sum(g["anchor_conflict"]) and
                      p["attested_anchor_count"]==sum(raw["anchor_attested"]) and
                      p["missing_reading_count"]==np.count_nonzero(~np.isfinite(values)) and
                      p["injected_metadata_or_drift_count"]==sum(g["stress_injection_for_scoring_only"]),
                      "source conflict/register counts")
                check([r["available_readings"] for r in records]==np.count_nonzero(np.isfinite(values),axis=0).tolist(),
                      "measurement counts by source")
            if key in index["tail"]:
                solution=selected["main/delay"] if is_source else selected[key]
                tail_audit(index["tail"][key],methods,bootstrap_seeds[solution])
        print(f"Verified {name} trial archive, full rows, transitions, and applicable bootstrap",flush=True)
    cases=set(selected)|{f"source/{r}__{sc}" for r in M.old.OLD["regimes"] for sc in M.SCENARIOS}
    check(result_keys==cases==set(index["rows"]),"all prespecified cases")
    pass_rows=E.checks_for(s["rows"],s["tail"],s["counterexample"],s["blind_invariance"])
    check(pass_rows==s["checks"],"recomputed frozen verdict")
    if not (root/"matlab_comparison.json").exists() and allow_pending:
        print("C9 pending; no native result inferred.")
    else:
        count,peak,version=matlab_check(root)
        print(version, count,"native scalar checks, max absolute difference",peak)
    print(nrows,"method rows;",trials,"method-trials;",len(result_keys),"paired case groups verified")
    print("Historical inputs, development hashes, formal freeze and all CSVs verified")
    print("Formal Python verdicts",json.dumps(pass_rows,sort_keys=True))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("--allow-pending-matlab",action="store_true")
    args=parser.parse_args()
    audit(args.root,args.allow_pending_matlab)
