"""Materialize shared fixed inputs and compare independent MATLAB kernels."""
import argparse
import json
from pathlib import Path

import numpy as np

import experiment as E
import model as M


def vals(array):
    return E.serial(np.asarray(array).ravel())


def scalar(v):
    if isinstance(v,(bool,np.bool_)):
        return bool(v)
    return float(v) if np.isfinite(v) else None


def fixed_inputs(out):
    r=np.random.default_rng(M.CFG["fixture_seed"])
    profile=M.CFG["profiles"][M.CFG["primary"]]
    p= M.PC
    samples=[]
    specs=(
        ("wide","independent_anchor",0,10,34),
        ("delay","independent_anchor",0.002,10,34),
        ("delay","shared_negative",-0.004,8,46),
        ("delay","partial_anchor_drift",0.004,14,34),
        ("alias","shared_positive",0,10,34),
        ("zero","shared_no_anchor",0,10,34),
        ("zero","bad_anchor",0,10,34),
        ("wide","missing_precision",0,10,34),
    )
    for j,(regime,sc,tau,lo,hi) in enumerate(specs):
        g=M.Grid(lo,hi)
        u=M.old.simulate(r,1,regime,g,tau)
        if j==7:
            # One entire block cannot be fitted and produces explicit refusal.
            u["powers"][:,0]=0
        s=M.prepare(u["powers"],u["cross"],u["floor"],u["smooth"],g)
        obs,_=M.external(u,sc,r)
        eta,a,reject,conflict,ready=M.decide(s,obs,True,profile,float(M.CFG["uniform_alpha"] or 0.7))
        ar=s.archived
        values,sigma,groups,anchor=obs
        adapted=[]
        for value in (0.,0.37,1.):
            scale=np.array([value])
            # Fixed transfer doses are certified even when the policy does not permit applying them.
            op=M.transfer(np.array([0.008]),scale,u["floor"],u["smooth"],g)[0]
            adapted.append({"alpha":value,"real":vals(op.real),"imag":vals(op.imag)})
        chosen=a["risk_partial"]
        scores=M.evaluate_operator(u,s,eta,chosen,reject,ready)
        x=ar[0]
        n=len(x[0])
        outeridx=np.array([np.delete(np.arange(n),i) for i in range(n)])
        outer=M.old.kernel(x[0,outeridx],u["cross"][0,outeridx],g)
        d=s.diagnostics
        obs_row=dict(
            f=vals(g.f),x=vals(x),cross_real=vals(u["cross"].real),cross_imag=vals(u["cross"].imag),
            outer_gap=vals(outer["gap"]),outer_choice=vals(outer["choose_delay"]),
            full_choice=bool(d["choose_delay"][0]),floor=scalar(u["floor"][0]),smooth=vals(u["smooth"]),
            obs_re=vals(u["obs"].real),obs_im=vals(u["obs"].imag),
            truth_re=vals(u["truth"].real),truth_im=vals(u["truth"].imag),
            calibration=vals(values),reported_sigma=vals(sigma),lineage=vals(groups),anchor=bool(anchor[0]),
            mean=scalar(ar[1][0]),mean_se=scalar(ar[2][0]),
            features={key:scalar(quantity[0]) for key,quantity in s.features.items()}
        )
        terms={k:scalar(d[k][0]) for k in ("tau_constrained","tau_constrained_se","tau_free_se",
              "constrained_cv_loss","free_cv_loss","nested_se","flip")}
        expected=dict(**terms,active=bool(chosen[0]>0),alpha=scalar(chosen[0]),
                      reject=bool(reject[0]),conflict=bool(conflict[0]),ready=bool(ready[0]),
                      eta=scalar(eta[0]),l2=scalar(scores[0,0]),gain=scalar(scores[0,3]),
                      operators=adapted)
        samples.append(dict(id=f"{j+1}_{regime}_{sc}",inputs=obs_row,expected=expected))
    bounds=[]
    for improvement,se,tau in ((p["cv_gain"],0,0.002),(p["cv_gain"]+1e-9,0,0.002),
         (0.001,0.0005,p["clip_tau_s"]),(0.001,0.0005,p["clip_tau_s"]+1e-9),(0.00065,0.0005,0.002)):
        bounds.append(dict(improvement=improvement,se=se,tau=tau,expected=bool(
            improvement>p["cv_gain"]+p["cv_se_factor"]*se and abs(tau)<=p["clip_tau_s"])))
    E.write_json(out/"fixture.json",dict(profile=profile,phase=M.CFG["phase"],p45_phase=p,source=M.old.SC,
        q_min=float(M.old.ETA_MIN),q_max=float(M.old.ETA_MAX),max_gain=M.old.OLD["max_gain"],
        lower_z=M.old.OLD["critical_one_sided"],samples=samples,boundaries=bounds))


def comparisons(out):
    inp=json.loads((out/"fixture.json").read_text(encoding="utf-8"))
    result=json.loads((out/"matlab_fixture.json").read_text(encoding="utf-8"))
    checks=[]
    def compare(sample,path,a,b):
        if isinstance(a,list):
            assert isinstance(b,list) and len(a)==len(b)
            for i,(x,y) in enumerate(zip(a,b)):
                compare(sample,f"{path}[{i}]",x,y)
        elif isinstance(a,dict):
            assert a.keys()==b.keys()
            for k,v in a.items():
                compare(sample,f"{path}.{k}",v,b[k])
        else:
            if a is None or isinstance(a,bool):
                diff=None
                ok=type(a) is type(b) and a==b
            else:
                diff=b-a if isinstance(b,(float,int)) else None
                ok=diff is not None and abs(diff)<=1e-10
            checks.append(dict(sample=sample,field=path,python=a,matlab=b,delta=diff,passed=ok))
    assert len(inp["samples"])==len(result["samples"]) and len(inp["boundaries"])==len(result["boundaries"])
    for a,b in zip(inp["samples"],result["samples"]):
        assert a["id"]==b["id"]
        compare(a["id"],"value",a["expected"],b["result"])
    for j,(a,b) in enumerate(zip(inp["boundaries"],result["boundaries"])):
        compare(f"boundary_{j+1}","choose_delay",a["expected"],b)
    answer=dict(version=result["version"],test_count=len(checks),all_passed=all(c["passed"] for c in checks),
                max_abs=max(abs(c["delta"] or 0) for c in checks),checks=checks)
    E.write_json(out/"matlab_comparison.json",answer)
    print(answer["version"], len(checks), "scalar comparisons,",
          sum(not c["passed"] for c in checks),"failed, maximum absolute difference",answer["max_abs"])
    return answer["all_passed"]


def native(out,session):
    import matlab.engine
    if session not in matlab.engine.find_matlab():
        raise SystemExit("P4.6 MATLAB check pending: named session unavailable")
    eng=matlab.engine.connect_matlab(session,background=True).result(timeout=30)
    assert eng.sqrt(4.0)==2.0
    old_path=eng.path()
    try:
        eng.addpath(str(M.ROOT/"scripts"),"-begin",nargout=0)
        eng.p46_fixture(str(out/"fixture.json"),str(out/"matlab_fixture.json"),nargout=0,background=True).result()
    finally:
        eng.path(old_path,nargout=0)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("destination",type=Path)
    p.add_argument("--session",default="P4Research")
    p.add_argument("--prepare-only",action="store_true")
    args=p.parse_args()
    dest=args.destination.resolve()
    dest.mkdir(parents=True,exist_ok=True)
    fixed_inputs(dest)
    if not args.prepare_only:
        native(dest,args.session)
        if not comparisons(dest):
            raise SystemExit("Numerical disagreement")


if __name__=="__main__":
    main()
