"""Write fixed P4.7 fixtures and independently compare MATLAB output."""
import argparse
import json
from pathlib import Path

import numpy as np
import experiment as E
import model as M


def fixture(out):
    rng=np.random.default_rng(M.C["seeds"]["fixture"])
    fit=M.C["decision"]["fit"]
    names=("all_closed","all_on","uniform","shrink","zero_budget","upper_budget",
           "unreachable","zero_energy","mixed_observed")
    result=[]
    for j,name in enumerate(names):
        g,d,_=M.simulation(rng,7,"mixed_primary",j,len(names))
        obs,_=M.V.external(d,"main",rng)
        p=E.observe(d,g,obs,False)
        weights=p.hf_weights.copy(); logs=p.hf_log.copy()
        mask=p.eligible.copy()
        if j<8:
            mask[:]=True
            # Force a nontrivial attainable envelope, independent of the fixture's seismic regime.
            logs=np.maximum(logs,np.linspace(.02,.31,logs.shape[1]))
        if name=="all_closed":
            mask[:]=False
        if name=="zero_energy":
            weights[:]=0
        if name=="mixed_observed":
            mask[np.arange(len(mask))%3==0]=False
        a=np.clip(p.a46+.35,.1,.95)
        mix=0 if name in ("all_on","uniform") else M.C["decision"]["lambda_primary"]
        offset=mix*M.centered(a,mask)
        pred=M.predictor(fit,p.features)
        upper=M.hz_gain(weights,logs,mask.astype(float)).mean()
        target=M.hz_gain(weights,logs,mask*pred).mean()
        if name in ("zero_budget","zero_energy"):
            target=0.
        if name=="upper_budget":
            target=upper
        if name=="unreachable":
            target=upper+1
        dose,checks=M.matched(weights,logs,mask,offset,target,pred)
        full=p.full_log
        y=np.exp(dose[:,None]*full)*d["obs"]
        expected_l2=np.linalg.norm(y-d["truth"],axis=1)/np.linalg.norm(d["truth"],axis=1)
        if name in ("all_on","shrink","zero_energy"):
            rr,_,measured,required,sigma=M.ext_source(d,{"all_on":"verified_record",
              "shrink":"inconsistent_record","zero_energy":"missing_record"}[name],rng)
        else:
            rr,_,measured,required,sigma=M.ext_source(d,"independent_anchor",rng)
        refuse,disagree=M.record_guard(rr,measured,required,sigma)
        s=E.serial
        inputs=dict(n=len(mask),n_hf=weights.shape[1],n_freq=len(g.f),
            weights=s(weights.ravel()),logs=s(logs.ravel()),mask=s(mask),offset=s(offset),
            target=float(target), features=s(p.features), log_real=s(full.real.ravel()),
            log_imag=s(full.imag.ravel()),obs_re=s(d["obs"].real.ravel()),obs_im=s(d["obs"].imag.ravel()),
            truth_re=s(d["truth"].real.ravel()),truth_im=s(d["truth"].imag.ravel()),
            anchor=s(rr[0][:,3]),anchor_sigma=s(rr[1][:,3]),attested=s(rr[3]),
            verification=s(measured),verification_sigma=s(sigma),required=s(required))
        expected=dict(alpha=s(dose),active=s(dose>0),l2=s(expected_l2),predicted_dose=pred,
                      source_reject=s(refuse),source_disagreement=s(disagree),**checks)
        result.append(dict(name=name,inputs=inputs,expected=expected))
    E.js(out/"fixture.json",dict(fit=fit,steps=M.C["solve_steps"],cases=result))


def comparison(folder,write=True):
    in_data=json.loads((folder/"fixture.json").read_text(encoding="utf-8"))
    actual=json.loads((folder/"matlab_fixture.json").read_text(encoding="utf-8"))
    checks=[]
    def compare(name,key,a,b):
        if isinstance(a,list):
            assert isinstance(b,list) and len(a)==len(b)
            for i,(x,y) in enumerate(zip(a,b)):
                compare(name,f"{key}[{i}]",x,y)
            return
        d=None if isinstance(a,bool) or not isinstance(b,(float,int)) else float(b-a)
        good=(type(a) is type(b) and a==b) if isinstance(a,bool) else d is not None and abs(d)<=1e-10
        checks.append(dict(case=name,key=key,python=a,matlab=b,difference=d,passed=good))
    assert len(in_data["cases"])==len(actual["cases"])==9
    for ref,row in zip(in_data["cases"],actual["cases"]):
        assert ref["name"]==row["name"] and ref["expected"].keys()==row["values"].keys()
        for key,value in ref["expected"].items():
            compare(ref["name"],key,value,row["values"][key])
    answer=dict(version=actual["version"],checks=checks,n=len(checks),
          max_abs=max(abs(a["difference"] or 0) for a in checks),passes=all(a["passed"] for a in checks))
    if write:
        E.js(folder/"matlab_comparison.json",answer)
    return answer


def native(out,session):
    import matlab.engine
    if session not in matlab.engine.find_matlab():
        raise SystemExit("Named MATLAB unavailable")
    eng=matlab.engine.connect_matlab(session,background=True).result(timeout=30)
    assert eng.sqrt(4.)==2
    prior=eng.path()
    try:
        eng.addpath(str(M.ROOT/"scripts"),"-begin",nargout=0)
        eng.p47_fixture(str(out/"fixture.json"),str(out/"matlab_fixture.json"),nargout=0,background=True).result()
    finally:
        eng.path(prior,nargout=0)


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("directory",type=Path)
    cli.add_argument("--session",default="P4Research")
    cli.add_argument("--prepare-only",action="store_true")
    arg=cli.parse_args()
    d=arg.directory.resolve()
    d.mkdir(parents=True,exist_ok=True)
    fixture(d)
    if not arg.prepare_only:
        native(d,arg.session)
        result=comparison(d)
        print(result["version"],result["n"],"comparisons, absolute maximum difference",result["max_abs"],
              "failed",sum(not c["passed"] for c in result["checks"]))
        if not result["passes"]:
            raise SystemExit("MATLAB check failed")


if __name__=="__main__":
    main()
