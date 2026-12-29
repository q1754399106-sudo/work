"""P4.7 development, frozen confirmation and reproducible batch archive."""
import argparse
import csv
from datetime import datetime, timezone
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
import platform

import numpy as np
import model as M
import statistics as S

ROOT=M.ROOT
C=M.C
SOURCES=(*M.V.SCENARIOS,*M.NEW_SOURCE)


def js(path,value):
    with path.open("x",encoding="utf-8",newline="\n") as f:
        json.dump(value,f,allow_nan=False,indent=2,ensure_ascii=False)
        f.write("\n")


def csv_report(path,rows):
    with path.open("x",encoding="utf-8",newline="\n") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def compressed(path,data):
    with path.open("xb") as f:
        with gzip.GzipFile(filename="",fileobj=f,mode="wb",mtime=0,compresslevel=4) as packed:
            with io.TextIOWrapper(packed,encoding="utf-8") as text:
                json.dump(data,text,allow_nan=False,separators=(",",":"))
                text.write("\n")


def serial(data):
    a=np.asarray(data)
    return a.tolist() if a.dtype.kind in ("b","i","u") else np.where(np.isfinite(a),a.astype(object),None).tolist()


def specs(development=False):
    b=C["dev"]["selection_batches"] if development else C["formal"]["main_batches"]
    stress=C["dev"]["selection_batches"] if development else C["formal"]["stress_batches"]
    n=C["formal"]["default_size"]
    rows=[("main/"+case,b,n,(case,10,34,None,None,None)) for case in M.V.old.OLD["regimes"]]
    rows += [("stress/"+case,stress,n,("delay",lo,hi,ms/1000,noise,spread))
             for case,ms,lo,hi,noise,spread in M.V.STRESS]
    for case,size in C["mixes"].items():
        count=b if development else (C["formal"]["mixed_batches"] if case=="mixed_primary" else
                C["formal"]["singleton_batches"] if case=="singleton" else C["formal"]["secondary_mix_batches"])
        rows.append(("mix/"+case,count,size,None))
    return rows


def generate(key,n,spec,rng,index,count):
    if spec is None:
        grid,data,latent=M.simulation(rng,n,key.split("/")[1],index,count)
    else:
        regime,lo,hi,tau,noise,spread=spec
        grid=M.V.Grid(lo,hi)
        data=M.V.old.simulate(rng,n,regime,grid,tau,noise,spread)
        latent={}
    return grid,data,latent


def observe(d,grid,external,lineage):
    p=M.V.prepare(d["powers"],d["cross"],d["floor"],d["smooth"],grid)
    return M.acquire(p,external,lineage)


def learn(folder):
    root_seed=np.random.SeedSequence(C["seeds"]["fit"])
    rg,on=(np.random.default_rng(s) for s in root_seed.spawn(2))
    candidates=C["fit"]["dose_grid"]
    by_batch=[]; X=[]; targets=[]; objectives=[]
    k=C["dev"]["fit_batches"]
    for i in range(k):
        # Diverse training batches are synthetic and disjoint from selection and formal streams.
        name=("mixed_primary","imbalanced","new_band","drift","change_point")[i%5]
        grid,d,_=M.simulation(rg,C["dev"]["batch_size"],name,i,k)
        external,_=M.V.external(d,"main",on)
        p=observe(d,grid,external,False)
        r0=M.loss(d,p,np.zeros(len(p.a46)))[:,0]
        trials=[]
        for c in candidates:
            y=M.loss(d,p,c*p.eligible)[:,0]
            delta=y-r0
            severity=float(np.mean(delta>C["margins"]["severe_loss"]))
            tail=S.tail(delta)
            objective=float(y.mean()+C["fit"]["tail_weight"]*tail+C["fit"]["severe_weight"]*severity)
            trials.append([float(y.mean()),tail,severity,objective])
        losses=np.array(trials)[:,-1]
        best=candidates[int(np.argmin(losses))]
        if p.eligible.any():
            X.append(p.features); targets.append(best); objectives.append(losses)
        by_batch.append(dict(index=i+1,simulation_case=name,available=int(p.eligible.sum()),
                             features=p.features.tolist(),metrics=trials,selected_dose=best))
    x=np.array(X)
    center=x.mean(axis=0)
    scale=np.maximum(x.std(axis=0),1e-12)
    a=np.column_stack((np.ones(len(x)),np.clip((x-center)/scale,-4,4)))
    penalty=np.diag([0,*([C["fit"]["ridge"]]*x.shape[1])])
    coef=np.linalg.solve(a.T@a+penalty,a.T@targets)
    fit=dict(features=M.FEATURE_NAMES,center=center.tolist(),scale=scale.tolist(),coef=coef.tolist(),
             global_dose=candidates[int(np.argmin(np.asarray(objectives).mean(axis=0)))])
    fit["global"]=fit.pop("global_dose")
    js(folder/"fit.json",dict(seed=C["seeds"]["fit"],fit=fit,dose_grid=candidates,
       metrics=("mean_l2","tail10","severe_rate","objective"),batches=by_batch))
    return fit


def development(folder):
    fit=learn(folder)
    rows=specs(True)
    seeds=np.random.SeedSequence(C["seeds"]["development"]).spawn(len(rows))
    boot=np.random.SeedSequence(C["seeds"]["development_bootstrap"]).spawn(len(rows))
    lambdas=C["fit"]["lambda_grid"]
    summary=[]; boots=[]; archive={}
    for (key,count,n,spec),seed,sboot in zip(rows,seeds,boot):
        data_rng,ext_rng,perm=(np.random.default_rng(x) for x in seed.spawn(3))
        arms={}
        for i in range(count):
            grid,d,_=generate(key,n,spec,data_rng,i,count)
            external,_=M.V.external(d,"main",ext_rng)
            p=observe(d,grid,external,False)
            doses,_=M.plan(p,fit,0,perm)
            on=p.eligible
            target=M.hz_gain(p.hf_weights,p.hf_log,doses["uniform_batch"]).mean()
            result={"R0":M.loss(d,p,np.zeros(n)),"P46":M.loss(d,p,p.a46),
                    "uniform_batch":M.loss(d,p,doses["uniform_batch"])}
            for lam in lambdas:
                dose,_=M.matched(p.hf_weights,p.hf_log,on,lam*M.centered(p.a46,on),target,
                                 M.predictor(fit,p.features))
                result[f"lambda_{lam:g}"]=M.loss(d,p,dose)
            for name,values in result.items():
                arms.setdefault(name,[]).append(values)
        arrays={a:np.stack(x) for a,x in arms.items()}
        summary.extend(S.summarize(key,arrays))
        if key in (*S.E1,*S.E3):
            pairs=[(f"lambda_{lam:g}",control) for lam in lambdas for control in ("uniform_batch","P46")]
            boots.extend(S.bootstrap_pairs(key,arrays,sboot,C["dev"]["boot"],pairs))
        archive[key]={k:serial(v) for k,v in arrays.items()}
        print("development",key,count,n,flush=True)
    b={(r["group"],r["method"],r["reference"]):r for r in boots}
    rows=[]
    for lam in lambdas:
        name=f"lambda_{lam:g}"
        quality=all(b[key,name,"uniform_batch"]["equal_mask"] and
                    max(abs(b[key,name,"uniform_batch"]["gain_low"]),
                        abs(b[key,name,"uniform_batch"]["gain_high"]))<=C["margins"]["gain_db"]
                    for key in S.E1)
        safety=all(b[key,name,ref]["tail_high"]<=C["margins"]["tail"] and
                   b[key,name,ref]["severe_high"]<=C["margins"]["severe_rate"]
                   for key in S.E3 for ref in ("P46","uniform_batch"))
        effect=b["mix/mixed_primary",name,"uniform_batch"]
        rows.append(dict(lam=lam,gain=quality,safety=safety,mean=effect["l2_delta"],
                         high=effect["l2_high"],tail=effect["tail_high"]))
    eligible=[r for r in rows if r["gain"] and r["safety"]]
    chosen=min(eligible,key=lambda v:v["mean"]) if eligible else min(rows,key=lambda v:v["lam"])
    name=f"lambda_{chosen['lam']:g}"
    plan={}
    for key in (*S.E1,*S.E3):
        cell=b[key,name,"uniform_batch"]
        formal_b=C["formal"]["mixed_batches"] if key.startswith("mix/") else (
                 C["formal"]["stress_batches"] if key.startswith("stress/") else C["formal"]["main_batches"])
        plan[key]={k:float((cell[k+"_high"]-cell[k+"_low"])/2*np.sqrt(cell["batches"]/formal_b))
                   for k in ("l2","gain","severe","tail")}
    decision=dict(fit=fit,lambda_primary=chosen["lam"])
    js(folder/"selection.json",dict(decision=decision,eligibility=rows,projected_half_width=plan,
          criterion="min mixed L2 among safe and gain-equivalent candidates; else smallest positive lambda"))
    js(folder/"summary.json",dict(rows=summary,intervals=boots))
    csv_report(folder/"summary.csv",summary)
    csv_report(folder/"intervals.csv",boots)
    compressed(folder/"trials.json.gz",dict(columns=M.COLS,groups=archive))
    print("developed",json.dumps(chosen),flush=True)


def invariance(d,p,external,fit,lam):
    # The observed argument interface has no sample label, truth or order field.
    n=len(p.a46)
    alt={**d,"truth":d["truth"]*1.17,"holdout_eta":d["holdout_eta"]+.01,
         "center":d["center"]+.4,"sensor_noise":d["sensor_noise"]-5,
         "regime":"UNSEEN_RENAMED","scenario":"relabelled"}
    def assignments(data,obs):
        b=observe(data,p.prepared.grid,obs,False)
        return M.plan(b,fit,lam,np.random.default_rng(72))[0]
    base,_=M.plan(p,fit,lam,np.random.default_rng(72))
    changed=assignments(alt,external)
    ix=np.arange(n)[::-1]
    flipped=assignments({k:v[ix] for k,v in d.items()},tuple(v[ix] for v in external))
    anti=("P46","global_constant","uniform_batch","allocated","noise_only","spread_only","diagnostic_uniform","diagnostic_lambda1")
    h=all(np.array_equal(base[key],changed[key]) for key in anti)
    order=all(np.array_equal(base[key]>0,flipped[key][ix]>0)
              and np.allclose(base[key],flipped[key][ix],rtol=0,atol=1e-10) for key in anti)
    return dict(hidden_score_free=h,labels_ignored=h,permutation_equivariance=order)


def eval_batch(d,px,obs,lineage,fit,lam,rng,curve,record_info=None):
    a,receipt=M.plan(px,fit,lam,rng)
    outcomes=M.archived(d,px,obs,lineage)
    baseline_saved=outcomes["P46"]
    fit_loss=M.loss(d,px,a["P46"])
    np.testing.assert_allclose(fit_loss[:,[0,3,6]],baseline_saved[:,[0,3,6]],atol=1e-12,rtol=0)
    for name,dose in a.items():
        result=M.loss(d,px,dose)
        if lineage:
            result[px.reject,4:6]=baseline_saved[px.reject,4:6]
        outcomes[name]=result
    if curve:
        base=receipt["diagnostic_uniform"]["target"]
        for part in M.CURVE:
            for weight,tag in ((0,"uniform"),(lam,"allocated")):
                dose,rec=M.matched(px.hf_weights,px.hf_log,px.eligible,weight*M.centered(px.a46,px.eligible),
                                    part*base,part)
                name=f"curve_{tag}_{int(100*part)}"
                outcomes[name]=M.loss(d,px,dose)
                receipt[name]=rec
    extra=None
    if record_info is not None:
        z,required,sigma=record_info
        refused,mismatch=M.record_guard(obs,z,required,sigma)
        value=M.loss(d,px,np.where(refused,0,a["allocated"]),refused)
        value[px.reject,4:6]=baseline_saved[px.reject,4:6]
        outcomes["record_guard"]=value
        extra=(refused,mismatch)
    return outcomes,receipt,extra


def trace(batch,observations,p,receipt):
    return dict(batch_id=batch+1,f=serial(p.prepared.grid.f),features=serial(p.features),
      hf_train=serial(p.hf_weights),hf_full_loggain=serial(p.hf_log),eligible=serial(p.eligible),
      base_dose=serial(p.a46),receipts=receipt,source_observation=[serial(v) for v in observations])


def package(table):
    return {name:serial(a) for name,a in table.items()}


def frozen():
    files=[ROOT/k for k in ("PLAN_ZH.md","DEVELOPMENT_ZH.md","config.json","scripts/model.py",
           "scripts/statistics.py","scripts/experiment.py","scripts/replay_p46.py","scripts/fixture.py",
           "scripts/p47_fixture.m","scripts/audit_report_integrity.py","development/SHA256SUMS.txt",
           "development/selection.json")]
    files.extend([M.P46/"scripts/model.py",M.P46/"config.json",
         M.V.P45/"scripts/model.py",M.V.P45/"config.json",
         M.V.old.P44/"scripts/experiment.py",M.V.old.P44/"config.json"])
    return {p.relative_to(ROOT.parent).as_posix():sha256(p.read_bytes()).hexdigest() for p in files}


def confirmation(folder,seal,smoke=False):
    opt=C["decision"]
    fit=opt["fit"]; lam=opt["lambda_primary"]
    jobs=specs()
    if smoke:
        jobs=[(key,2,min(n,4),spec) for key,_,n,spec in jobs]
        smoke_seeds=np.random.SeedSequence([C["seeds"]["fixture"],437]).spawn(3)
        actual,perm,resamples=[seed.spawn(len(jobs)) for seed in smoke_seeds]
    else:
        actual=np.random.SeedSequence(C["seeds"]["formal"]).spawn(len(jobs))
        perm=np.random.SeedSequence(C["seeds"]["permutation"]).spawn(len(jobs))
        resamples=np.random.SeedSequence(C["seeds"]["bootstrap"]).spawn(len(jobs))
    rows=[]; boots=[]; transitions=[]; gains=[]; provenance=[]; record_register=[]; tests={}
    for (key,count,n,spec),sim,shuffle,boot in zip(jobs,actual,perm,resamples):
        main=key.startswith("main/")
        cases=("main",*SOURCES) if main else ("main",)
        data_rng=np.random.default_rng(sim.spawn(1)[0])
        ext_rng={s:np.random.default_rng(g) for s,g in zip(cases,sim.spawn(len(cases)))}
        perm_rng={s:np.random.default_rng(g) for s,g in zip(cases,shuffle.spawn(len(cases)))}
        scored={s:{} for s in cases}; trace_rows={s:[] for s in cases}; latent_batches=[]
        for i in range(count):
            g,d,latent=generate(key,n,spec,data_rng,i,count)
            p=M.V.prepare(d["powers"],d["cross"],d["floor"],d["smooth"],g)
            if latent:
                latent_batches.append({k:serial(v) for k,v in latent.items()})
            for source in cases:
                obs,inj,verification,required,precision=M.ext_source(d,source,ext_rng[source])
                lineage=source!="main"
                b=M.acquire(p,obs,lineage)
                if i==0 and source=="main":
                    tests[key]=invariance(d,b,obs,fit,lam)
                z,receipt,extra=eval_batch(d,b,obs,lineage,fit,lam,perm_rng[source],
                    not lineage and key in S.E3, (verification,required,precision) if lineage else None)
                for name,arr in z.items():
                    scored[source].setdefault(name,[]).append(arr)
                item=trace(i,obs,b,receipt)
                if lineage:
                    refused,mismatch=extra
                    item.update(anchor_conflict=serial(b.conflict),injected_scoring_only=serial(inj),
                       verification=serial(verification),verification_required=serial(required),
                       verification_se=serial(precision),record_refused=serial(refused),
                       record_disagreement=serial(mismatch))
                    # Source records need no per-frequency copy of the same trial's fit data.
                    item.pop("hf_train"); item.pop("hf_full_loggain")
                trace_rows[source].append(item)
        parts={}
        for source in cases:
            label=key if source=="main" else "source/"+key.split("/")[1]+"__"+source
            values={m:np.stack(a) for m,a in scored[source].items()}
            rows.extend(S.summarize(label,values))
            tr=trace_rows[source]
            entry=dict(methods=package(values),batches=tr,group=label)
            if source=="main":
                if latent_batches:
                    entry["scoring_only_latent"]=latent_batches
                pairs=S.boot_pairs_for(key)
                if pairs:
                    boots.extend(S.bootstrap_pairs(key,values,boot,40 if smoke else C["formal"]["boot"],pairs))
                for a,b in (("P45_fixed","P46"),("P46","allocated"),("uniform_batch","allocated")):
                    transitions.extend(S.switches(key,values,a,b))
                for name in tr[0]["receipts"]:
                    states=[x["receipts"][name] for x in tr]
                    gains.append(dict(group=key,method=name,n=n*count,
                        target=np.mean([z["target"] for z in states]).item(),
                        training=np.mean([z["actual"] for z in states]).item(),
                        max_error=float(np.max(np.abs([r["target"]-r["actual"] for r in states]))),
                        unreachable=sum(not r["reachable"] for r in states),plateau=sum(r["plateau"] for r in states),
                        clipped_zero=sum(r["zero_clip"] for r in states),clipped_one=sum(r["one_clip"] for r in states)))
            else:
                dictionary={label0:sum(sum(t[label0]) for t in tr) for label0 in (
                    "anchor_conflict","record_refused","record_disagreement","verification_required","injected_scoring_only")}
                provenance.append(dict(group=label,n=n*count,**dictionary))
                for j,(channel,path,history) in enumerate((("instrument","direct response","spectral ratio"),
                   ("reference","reference reflector","reference layer"),("vsp","downhole","transfer estimate"),
                   ("anchor","independent chain","alternate instrument"),("verification","repeat chain","independent log"))):
                    if j<4:
                        seen=sum(sum(row[j] is not None for row in t["source_observation"][0]) for t in tr)
                    else:
                        seen=sum(sum(v is not None for v in t["verification"]) for t in tr)
                    record_register.append(dict(group=label,channel=channel,record_id=f"SYN/{label}/{channel}/batch-trial",
                          observed_records=seen,relative_epoch_days=(-2,-4,-7,-1,0)[j],path=path,processing=history,field_verified=False))
                transitions.extend(S.switches(label,values,"allocated","record_guard"))
            parts[label]=entry
        filename=key.replace("/","_")+".json.gz"
        compressed(folder/filename,dict(columns=M.COLS,groups=parts))
        print("smoke" if smoke else "formal",key,count,n,len(cases),flush=True)
    q=M.V.old.previous.counterexample()
    raw=np.tile([0,.005,.005,np.nan],(2,1))
    values,se=M.V.old.observations(np.full(2,.005),np.full(2,.001),raw,np.full_like(raw,.001))
    _,_,_,reject,_=M.V.old.lineage_policy(values,se,np.ones((2,3),int),np.zeros(2,bool))
    pair=dict(**q,shared_observation_difference=float(np.max(np.abs(raw[0,:3]-raw[1,:3]))),
         refused=serial(reject),all_input_invariance=all(all(t.values()) for t in tests.values()))
    legacy,new,quality,safety=S.verdict(rows,boots,pair)
    summary=dict(mode="smoke" if smoke else "formal",freeze=seal,decision=opt,rows=rows,bootstrap=boots,matching=gains,
                 switches=transitions,provenance=provenance,records=record_register,invariance=tests,
                 counterexample=pair,legacy=legacy,new=new,eq_groups=quality,safety_groups=safety)
    js(folder/"summary.json",summary)
    for name,hh in (("summary",rows),("cluster_bootstrap",boots),("matching",gains),("transitions",transitions),
                    ("provenance",provenance),("source_register",record_register)):
        csv_report(folder/(name+".csv"),hh)
    print("legacy",json.dumps(legacy,sort_keys=True),flush=True)
    print("P4.7",json.dumps(new,sort_keys=True),flush=True)
    print("equivalence",json.dumps(quality),"safety",json.dumps(safety),flush=True)


def main():
    parser=argparse.ArgumentParser()
    action=parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--develop",type=Path)
    action.add_argument("--formal",type=Path)
    action.add_argument("--smoke",type=Path)
    action.add_argument("--freeze",action="store_true")
    args=parser.parse_args()
    if args.freeze:
        assert C["decision"] is not None
        js(ROOT/"PRE_RUN_HASHES.json",dict(utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            python=platform.python_version(),numpy=np.__version__,sha256=frozen()))
        return
    dest=args.develop or args.formal or args.smoke
    dest.mkdir(parents=True,exist_ok=True)
    if any(dest.iterdir()):
        raise SystemExit("Select a fresh output directory")
    if args.develop:
        development(dest)
    elif args.smoke:
        confirmation(dest,None,smoke=True)
    else:
        seal=json.loads((ROOT/"PRE_RUN_HASHES.json").read_text(encoding="utf-8"))
        if seal["sha256"]!=frozen() or (seal["python"],seal["numpy"])!=(platform.python_version(),np.__version__):
            raise SystemExit("Frozen inputs or environment changed")
        confirmation(dest,seal)


if __name__=="__main__":
    main()
