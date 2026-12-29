"""Generate side-by-side failure indices from an audited P4.6 result directory."""
import argparse
import csv
import gzip
import io
import json
from pathlib import Path

import numpy as np

import experiment as E


def rm_index(directory, summary, output):
    all_names=("main","stress",*(f"source_{r}" for r in E.M.old.OLD["regimes"]))
    expected={ (r["family"],r["case"],r["method"]): r for r in summary["rows"]}
    names=("family","case","regime","scenario","trial_id","method","l2","delta_r0","alpha","active",
           "reject","worse","severe","missed","counterfactual_full_l2","gain_hf_db")
    total=0
    with (directory/"failures.csv.gz").open("xb") as file:
        with gzip.GzipFile(fileobj=file,mode="wb",filename="",mtime=0) as packed:
            with io.TextIOWrapper(packed,encoding="utf-8",newline="") as buffer:
                w=csv.writer(buffer,lineterminator="\n")
                w.writerow(names)
                for name in all_names:
                    with gzip.open(directory/(name+".json.gz"),"rt",encoding="utf-8") as inp:
                        g=json.load(inp)["groups"]
                    for group in g.values():
                        meta=group["meta"]
                        common=[meta[k] for k in names[:4]]
                        baseline=np.asarray(group["methods"]["R0"],float)[:,0]
                        for method,a in group["methods"].items():
                            z=np.asarray(a,dtype=float)
                            diff=z[:,0]-baseline
                            rejected=z[:,2]==1
                            harm=diff>1e-12
                            severe=diff>E.C["severe_delta"]
                            missed=(z[:,1]==0)&(z[:,5]==1)&(baseline-z[:,4]>1e-12)
                            target=expected[meta["family"],meta["case"],method]
                            assert all(int(arr.sum())==target[key] for arr,key in (
                                (rejected,"reject_count"),(harm,"worse_count"),(severe,"severe_count"),
                                (missed,"missed_count")))
                            use=np.flatnonzero(rejected|harm|missed)
                            for i in use:
                                w.writerow([*common,int(i)+1,method,z[i,0],diff[i],z[i,6],int(z[i,1]),int(rejected[i]),
                                    int(harm[i]),int(severe[i]),int(missed[i]),z[i,4],z[i,3]])
                            total+=len(use)
    groups={}
    for r in summary["rows"]:
        groups.setdefault((r["family"],r["case"]),[]).append(r)
    result=["# 全条件反超与恶化索引","",
            "每个条件列出完整非真值最低方法、低于主方案以及高于 R0 的方法。均值差≤1e−12 视为同值。",
            "全部数值和真值对照见 [方法全表](results/summary.csv)。",""]
    for family,title in (("main","主试验"),("stress","压力"),("source","来源")):
        result.extend([f"## {title}","","| 条件 | 最低非真值方法 | L2 | 反超主方案 | 比 R0 差 |",
                      "|---|---|---:|---|---|"])
        for (family_name,case),rows in groups.items():
            if family_name!=family:
                continue
            reference=next(r for r in rows if r["method"]=="risk_partial")
            minimum=min(r["mean_l2"] for r in rows if r["method"]!="oracle")
            best=[r["method"] for r in rows if r["method"]!="oracle" and abs(r["mean_l2"]-minimum)<=1e-12]
            superior=[r["method"] for r in rows if r["mean_l2"]<reference["mean_l2"]-1e-12]
            worse=[r["method"] for r in rows if r["r0_mean"]>1e-12]
            result.append(f"| {case} | {', '.join(best)} | {minimum:.6f} | "
                          f"{', '.join(superior) or '无'} | {', '.join(worse) or '无'} |")
        result.extend(["","反超主推与恶化核查。逐样本恶化、拒算和误关闭保存在 [失败索引](results/failures.csv.gz)。",""])
    with output.open("x",encoding="utf-8",newline="\n") as doc:
        doc.write("\n".join(result))
    print(f"{len(groups)} comparisons indexed, {total} unique method-trial failure rows verified")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("results",type=Path)
    p.add_argument("report",type=Path)
    args=p.parse_args()
    blob=json.loads((args.results/"summary.json").read_text(encoding="utf-8"))
    rm_index(args.results,blob,args.report)
