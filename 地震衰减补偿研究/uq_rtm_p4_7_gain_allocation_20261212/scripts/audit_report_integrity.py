"""Mechanical audit of P4.7 frozen batches, spectra-independent budgets and summaries."""
import argparse
import ast
import csv
import gzip
from hashlib import sha256
import inspect
import json
from pathlib import Path

import numpy as np
import experiment as E
import fixture as F
import model as M
import statistics as S


def require(result,label):
    if not result:
        raise ValueError(label)


def close(a,b,label):
    if isinstance(a,(int,float)) and not isinstance(a,bool):
        require(np.isclose(a,b,rtol=1e-11,atol=2e-12),label)
    else:
        require(a==b,label)


def compare(expected, actual, label):
    require(len(expected)==len(actual),label+" row count")
    for rec,t in zip(expected,actual):
        require(rec.keys()==t.keys(),label+" column set")
        for k,v in rec.items():
            close(v,t[k],(label,k,v,t[k]))


def code_audit():
    allowed={"powers","cross","floor","smooth"}
    observed_code=ast.parse(inspect.getsource(E.observe))
    keys={x.slice.value for x in ast.walk(observed_code) if isinstance(x,ast.Subscript) and
          isinstance(x.value,ast.Name) and x.value.id=="d" and isinstance(x.slice,ast.Constant)}
    require(keys==allowed,"Raw training/truth boundary")
    forbidden={"obs","truth","holdout_eta","scenario","regime","latent","center"}
    # 'center' here means the generator's latent mean, not the fixed fitter's centering vector.
    forbidden.remove("center")
    for fn in (M.plan,M.features,M.acquire,M.matched,M.predictor,M.record_guard):
        tree=ast.parse(inspect.getsource(fn))
        require(not any(isinstance(x,ast.Constant) and isinstance(x.value,str) and x.value in forbidden
                        for x in ast.walk(tree)),"Forbidden read in "+fn.__name__)


def allocation_audit(group,methods,fit,lam):
    for j,t in enumerate(group["batches"]):
        train=np.asarray(t["hf_train"])
        logs=np.asarray(t["hf_full_loggain"])
        mask=np.asarray(t["eligible"],bool)
        a=np.asarray(t["base_dose"])
        require(np.array_equal(mask,a>0),"P46 eligibility")
        c=M.predictor(fit,np.asarray(t["features"]))
        uniform=mask*c
        target=M.hz_gain(train,logs,uniform).mean()
        # Refitting from archived training vectors for every unique independent cluster.
        recovered,meta=M.matched(train,logs,mask,lam*M.centered(a,mask),target,c)
        np.testing.assert_allclose(methods["allocated"][j,:,6],recovered,rtol=0,atol=1e-10)
        np.testing.assert_allclose(methods["uniform_batch"][j,:,6],uniform,rtol=0,atol=1e-12)
        np.testing.assert_allclose(methods["diagnostic_lambda1"][j,:,6],a,rtol=0,atol=1e-8)
        original=M.hz_gain(train,logs,a).mean()
        for name,state in t["receipts"].items():
            alpha=methods[name][j,:,6]
            got=M.hz_gain(train,logs,alpha).mean()
            require(abs(got-state["target"])<=1e-8 if state["reachable"] else True,"matching precision")
            require(abs(got-state["actual"])<=1e-10 and
                    np.sum(mask & (alpha==0))==state["zero_clip"] and
                    np.sum(mask & (alpha>=1))==state["one_clip"],"budget receipt")
        require(abs(meta["target"]-target)<=1e-12 and
                abs(t["receipts"]["diagnostic_uniform"]["target"]-original)<=1e-10,"audited targets")


def raw_invariants(arr):
    base=arr["R0"][...,0]
    for name,a in arr.items():
        require(np.isfinite(a[...,:7]).all(),name+" finite primary data")
        alpha=a[...,6]
        yes=a[...,1].astype(bool)
        require(np.all(alpha>=0) and np.all(alpha<=1) and np.array_equal(alpha>0,yes),name+" dosage")
        require(np.isin(a[...,[1,2,5]],(0,1)).all(),name+" booleans")
        require(np.all(a[...,0][~yes]==base[~yes]) and np.all(a[...,3][~yes]==0),name+" rollback")
        require(not np.any(yes & (a[...,2]==1)),name+" reject and on")
    if "record_guard" in arr:
        require(np.all(arr["record_guard"][...,6]<=arr["allocated"][...,6]),"separate source ablation")


def audit(folder):
    s=json.loads((folder/"summary.json").read_text(encoding="utf-8"))
    freeze=json.loads((M.ROOT/"PRE_RUN_HASHES.json").read_text(encoding="utf-8"))
    require(s["freeze"]==freeze and s["decision"]==M.C["decision"] and s["mode"]=="formal","run seal")
    for fp,v in freeze["sha256"].items():
        require(sha256((M.ROOT.parent/fp).read_bytes()).hexdigest()==v,fp)
    for line in (M.ROOT/"development/SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        h,name=line.split("  ",1)
        with (M.ROOT/"development"/name).open("rb") as f:
            require(__import__("hashlib").file_digest(f,"sha256").hexdigest()==h,name)
    code_audit()
    for file, table in (("summary","rows"),("cluster_bootstrap","bootstrap"),("matching","matching"),
                        ("transitions","switches"),("provenance","provenance"),("source_register","records")):
        with (folder/(file+".csv")).open(encoding="utf-8",newline="") as handle:
            table_rows=list(csv.DictReader(handle))
        reference=[{k:"" if v is None else str(v) for k,v in r.items()} for r in s[table]]
        require(table_rows==reference,file+" full export")
    buckets={}
    for key in ("rows","bootstrap","matching","switches","provenance","records"):
        buckets[key]={}
        for r in s[key]:
            buckets[key].setdefault(r["group"],[]).append(r)
    traces=E.specs()
    seeds=np.random.SeedSequence(M.C["seeds"]["bootstrap"]).spawn(len(traces))
    all_groups=set(); ncases=0; nmethods=0; ntrial=0; nobs=0
    for (key,n_b,n,spec),bs in zip(traces,seeds):
        with gzip.open(folder/(key.replace("/","_")+".json.gz"),"rt",encoding="utf-8") as f:
            x=json.load(f)
        require(tuple(x["columns"])==M.COLS,"raw columns")
        nobs+=n_b*n
        anticipated={key} if not key.startswith("main/") else {key,
                       *("source/"+key.split("/")[1]+"__"+t for t in E.SOURCES)}
        require(set(x["groups"])==anticipated,"complete batch groups")
        for label,group in x["groups"].items():
            ncases+=1
            all_groups.add(label)
            methods={m:np.asarray(a,dtype=float) for m,a in group["methods"].items()}
            rows=buckets["rows"][label]
            require(len(methods)==len(rows) and set(methods)=={r["method"] for r in rows},"full method rows")
            require(all(a.shape==(n_b,n,len(M.COLS)) for a in methods.values()),"paired shape")
            require(len(group["batches"])==n_b,"independent cluster count")
            raw_invariants(methods)
            compare(rows,S.summarize(label,methods),"sample summaries")
            nmethods+=len(rows)
            ntrial+=len(rows)*n_b*n
            if label==key:
                allocation_audit(group,methods,M.C["decision"]["fit"],M.C["decision"]["lambda_primary"])
                for r in buckets["matching"][label]:
                    cell=[b["receipts"][r["method"]] for b in group["batches"]]
                    require(r["unreachable"]==sum(not v["reachable"] for v in cell) and
                            r["plateau"]==sum(v["plateau"] for v in cell),"budget states exported")
                    close(r["max_error"],max(abs(v["actual"]-v["target"]) for v in cell),"peak mismatch")
                pairs=S.boot_pairs_for(label)
                if pairs:
                    compare(buckets["bootstrap"][label],S.bootstrap_pairs(label,methods,bs,
                            M.C["formal"]["boot"],pairs),"cluster bootstrap")
                a_b=(("P45_fixed","P46"),("P46","allocated"),("uniform_batch","allocated"))
            else:
                got=buckets["provenance"][label][0]
                for field in ("anchor_conflict","record_refused","record_disagreement","verification_required",
                              "injected_scoring_only"):
                    require(got[field]==sum(sum(t[field]) for t in group["batches"]),"provenance totals")
                require(len(buckets["records"][label])==5,"five registered channels")
                a_b=(("allocated","record_guard"),)
            compare(buckets["switches"][label],[r for a,b in a_b for r in S.switches(label,methods,a,b)],
                    "paired switching")
        print("verified",key,len(x["groups"]),"groups",flush=True)
    require(all_groups==set(buckets["rows"]),"no missing or extra groups")
    require(set(s["invariance"])=={p[0] for p in traces} and
            all(all(r.values()) for r in s["invariance"].values()),"blind invariance checks")
    hist,all_new,gain,safety=S.verdict(s["rows"],s["bootstrap"],s["counterexample"])
    require((hist,all_new,gain,safety)==(s["legacy"],s["new"],s["eq_groups"],s["safety_groups"]),
            "frozen verdict and subcriteria")
    if (folder/"matlab_comparison.json").exists():
        receipt=json.loads((folder/"matlab_comparison.json").read_text(encoding="utf-8"))
        repeat=F.comparison(folder,write=False)
        require(receipt==repeat,"MATLAB independent recomputation")
        print("Native C9",receipt["passes"],"comparisons",receipt["n"],"max",receipt["max_abs"],flush=True)
    else:
        print("Native C9 unverified; no receipt")
    print(nobs,"independent trials",ncases,"groups",nmethods,"method summary rows",ntrial,"method-trials")
    print("Full hashes, telemetry, dose refits, bootstrap, provenance and blind-input audit verified.")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    args=p.parse_args()
    audit(args.folder)
