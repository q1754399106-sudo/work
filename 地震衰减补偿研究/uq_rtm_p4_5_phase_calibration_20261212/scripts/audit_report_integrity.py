"""Independently recalculate formal tables and fixed-input tolerances from raw results."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

import experiment as E
import model as M


def verify(condition, message):
    if not condition:
        raise ValueError(message)


def close(value, expected):
    if expected is None:
        return value is None
    return value is not None and np.isclose(value, expected, rtol=1e-12, atol=2e-13)


def audit_loss(row, score, methods):
    pred, on, rejected, gain, forced, feasible = score.T
    n = len(pred)
    yes = on==1
    r0 = methods["R0"][:,0]
    delta = pred-r0
    verify(score.shape==(row["n"],6) and np.isfinite(score).all(), row["method"]+" data")
    verify(np.isin(score[:,[1,2,5]],(0,1)).all() and not np.any(yes & (rejected==1)),
           row["method"]+" decisions")
    verify(np.all(delta[~yes]==0) and np.all(gain[~yes]==0), row["method"]+" fallback")
    verify(np.array_equal(forced[yes],pred[yes]),row["method"]+" matched operator")
    worse = yes & (delta>1e-12)
    missed = ~yes & (feasible==1) & (r0-forced>1e-12)
    other = dict(r0="R0",m6="P43_6",anchor="anchor_only",old="fused_old",new="fused_new")
    desired = dict(n=n, mean_l2=pred.mean(), on_count=yes.sum(), on_rate=yes.mean(),
                   reject_count=rejected.sum(), reject_rate=rejected.mean(), harm_count=worse.sum(),
                   harm_rate=worse.mean(), missed_count=missed.sum(), missed_rate=missed.mean(),
                   mean_missed_gain=np.sum((r0-forced)[missed])/n, comparable_count=feasible.sum(),
                   gain_hf_db=gain.mean(), tail10_delta_r0=np.sort(delta)[-int(np.ceil(n/10)):].mean())
    for ident,basis in other.items():
        if basis not in methods:
            columns = [None]*4
        else:
            sample = pred-methods[basis][:,0]
            value = sum(sample)/n
            se = np.sqrt((np.dot(sample-value,sample-value)/n)/(n-1))
            r = 1.959963984540054*se
            columns = [value,se,value-r,value+r]
        desired.update({ident+"_"+k:v for k,v in zip(("mean","se","low","high"),columns)})
    verify(set(desired)|{"family","case","regime","scenario","method"}==set(row),"summary fields")
    for k,v in desired.items():
        verify(close(row[k],v), f"{row['case']} {row['method']} {k}")


def phase_row(row, diag):
    count = row["n"]
    arrays = {k: np.asarray(v, dtype=bool if isinstance(v[0],bool) else float) for k,v in diag.items()}
    verify(all(v.shape==(count,) for v in arrays.values()),"phase array coverage")
    blocked = arrays["reject"]
    valid = ~blocked & np.isfinite(arrays["gap"]) & np.isfinite(arrays["se"])
    verify(row["valid_count"]==valid.sum() and row["reject_count"]==blocked.sum(),"phase denominators")
    verify(row["unwrap_warning"]==arrays["unwrap"].sum() and
           row["high_leverage"]==arrays["high_leverage"].sum(),"phase rejects and warnings")
    verify(row["selected_delay"]==np.sum(arrays["choose_delay"] & valid),"phase choice")
    for name in (x[5:] for x in row if x.startswith("mean_")):
        verify(close(row["mean_"+name],arrays[name][valid].mean() if np.any(valid) else None),name)
    np.testing.assert_allclose(arrays["se"][valid]**2,
        (arrays["se_phase"]**2+arrays["se_amplitude"]**2-2*arrays["covariance"])[valid],atol=1e-12)
    for prefix, gap, err in (("", "gap", "se"),("full_", "gap_full","se_full")):
        applicable = row["regime"] not in ("mismatch","confounded") and valid.any()
        coverage = (abs(arrays[gap][valid]) <= M.PC["t_90"]*arrays[err][valid]).mean() if applicable else None
        verify(close(row[f"nominal_{prefix}gap_zero_coverage"],coverage),"coverage")


def conversion(row, methods):
    a,b = (methods[row[k]] for k in ("left","right"))
    valid=(a[:,1]==row["left_on"]) & (b[:,1]==row["right_on"])
    delta=b[valid,0]-a[valid,0]
    verify(row["n"]==valid.sum() and close(row["contribution"],delta.sum()/len(valid)),
           "switch count and contribution")
    verify(row["right_worse"]==np.sum(delta>1e-12) and row["right_better"]==np.sum(delta<-1e-12),
           "switch direction")


def verify_fixture(path):
    fixture = json.loads((path/"fixture.json").read_text(encoding="utf-8"))
    reference = json.loads((path/"matlab_fixture.json").read_text(encoding="utf-8"))
    report = json.loads((path/"matlab_comparison.json").read_text(encoding="utf-8"))
    expected = {(s["id"],k): (v,t["computed"][k]) for s,t in zip(fixture["samples"],reference["samples"])
                for k,v in s["expected"].items() if s["id"]==t["id"]}
    verify(len(fixture["samples"])==len(reference["samples"])==8,"native sample count")
    for j,(s,t) in enumerate(zip(fixture["boundaries"],reference["boundaries"]),1):
        expected[f"boundary_{j}","adaptive_guard"]=(s["expected"],t)
    verify(len(report["checks"])==len(expected)==245,"native check count")
    seen = set()
    for check in report["checks"]:
        key=(check["id"],check["field"])
        verify(key not in seen,"native check uniqueness")
        seen.add(key)
        a,b=expected[key]
        verify(a==check["python"] and b==check["matlab"],"native exact extraction")
        delta=None if a is None or b is None else b-a
        verify(delta==check["delta"] and check["passed"],"native residual receipt")
        verify((a==b and type(a) is type(b)) if a is None or isinstance(a,bool)
               else (delta is not None and abs(delta)<=1e-10),"native tolerance")
    verify(report["passed"] and report["version"]==reference["version"],"native verdict")
    return max(abs(c["delta"] or 0) for c in report["checks"]), report["version"]


def main():
    parse=argparse.ArgumentParser()
    parse.add_argument("destination",type=Path)
    parse.add_argument("--allow-pending-matlab",action="store_true")
    args=parse.parse_args()
    root=args.destination
    summary=json.loads((root/"summary.json").read_text(encoding="utf-8"))
    freeze=json.loads((M.ROOT/"PRE_RUN_HASHES.json").read_text(encoding="utf-8"))
    verify(summary["freeze"]==freeze and summary["mode"]=="formal"
           and summary["seed"]==M.CFG["formal_seed"] and summary["primary"]==M.CFG["phase_primary"],
           "frozen run identity")
    for path,h in freeze["sha256"].items():
        verify(hashlib.sha256((M.ROOT.parent/path).read_bytes()).hexdigest()==h,path)
    with gzip.open(root/"trials.json.gz","rt",encoding="utf-8") as handle:
        raw=json.load(handle)
    verify(tuple(raw["columns"])==E.METRICS,"trial schema")
    tables={"summary":"rows","phase_diagnostics":"diagnostics","gate_conversions":"conversions",
            "provenance":"provenance"}
    for csv_file,attribute in tables.items():
        with (root/(csv_file+".csv")).open(encoding="utf-8",newline="") as f:
            got=list(csv.DictReader(f))
        expected=[{k: "" if v is None else str(v) for k,v in r.items()} for r in summary[attribute]]
        verify(got==expected,csv_file+" full CSV export")
    data=raw["groups"]
    verify(set(data)=={*(f"main/{case}" for case in M.OLD["regimes"]),
                      *(f"stress/{row[0]}" for row in M.CFG["stress"]),
                      *(f"source/{r}__{s}" for r in M.OLD["regimes"] for s in M.SCENARIOS)},
           "all prespecified groups")
    index={key:{k:np.asarray(v) for k,v in g["methods"].items()} for key,g in data.items()}
    verified=set()
    total=0
    for key,g in index.items():
        is_source=key.startswith("source/")
        method_set=set(M.SOURCE_METHODS if is_source else M.BASE_METHODS)
        n=M.CFG["stress_n"] if key.startswith("stress/") else M.CFG["main_n"]
        verify(set(g)==method_set and all(len(a)==n for a in g.values()),"prespecified methods and N")
        if is_source:
            source_data=data[key]["evidence"]
            verify(set(source_data)=={"values","reported_sigma","primary_lineage","anchor_attested"}
                   and all(len(a)==n for a in source_data.values()),"raw external inputs")
            verify(np.min(np.asarray(source_data["reported_sigma"]))>0,"external precision")
    for r in summary["rows"]:
        key=f"{r['family']}/{r['case']}"
        ident=(key,r["method"])
        verify(ident not in verified,"duplicate results")
        verified.add(ident)
        methods=index[key]
        audit_loss(r,methods[r["method"]],methods)
        total+=r["n"]
    verify(sum(len(v) for v in index.values())==len(verified),"full method coverage")
    for r in summary["diagnostics"]:
        phase_row(r,data[f"{r['family']}/{r['case']}"]["phase"])
    for r in summary["conversions"]:
        conversion(r,index[f"{r['family']}/{r['case']}"])
    for r in summary["provenance"]:
        conflict=data[f"source/{r['case']}"]["conflict"]
        verify(len(conflict)==r["n"] and sum(conflict)==r["conflict_count"]
               and close(r["conflict_rate"],sum(conflict)/len(conflict)),"anchor conflicts")
    checks=E.criteria(summary["rows"],summary["counterexample"])
    verify(checks==summary["checks"],"formal verdict reproduced")
    print(f"{len(verified)} full summary rows and {total} method-trials verified")
    print(f"{len(summary['diagnostics'])} phase rows, {len(summary['conversions'])} transition rows, "
          f"{len(summary['provenance'])} calibration lineage rows, and all four CSV exports verified")
    if not (root/"matlab_comparison.json").is_file() and args.allow_pending_matlab:
        print("MATLAB C9 pending")
    else:
        max_error, version=verify_fixture(root)
        print(f"{version}: 245 fixed comparisons verified, maximum absolute difference {max_error:.5g}")
    print("Frozen sources and P4.4 dependencies verified")


if __name__=="__main__":
    main()
