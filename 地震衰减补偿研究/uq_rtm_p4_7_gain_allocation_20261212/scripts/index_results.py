"""Export exact sample failure records and a complete cross-condition index."""
import argparse
from collections import Counter
from contextlib import ExitStack
import csv
import gzip
import io
import json
from pathlib import Path
import numpy as np

import experiment as E
import model as M


def indexes(results,report):
    summary=json.loads((results/"summary.json").read_text(encoding="utf-8"))
    lookup={(r["group"],r["method"]):r for r in summary["rows"]}
    names=("group","batch","trial","method","l2","delta_r0","alpha","active","gain_hf",
           "worse","severe","rejected","missed","full_l2")
    total=Counter()
    with ExitStack() as stack:
        writers={}
        for category in ("main","stress","mix","source"):
            raw=stack.enter_context((results/f"failures_{category}.csv.gz").open("xb"))
            zipped=stack.enter_context(gzip.GzipFile(filename="",fileobj=raw,mode="wb",mtime=0,compresslevel=4))
            buf=stack.enter_context(io.TextIOWrapper(zipped,encoding="utf-8",newline=""))
            writers[category]=csv.writer(buf,lineterminator="\n")
            writers[category].writerow(names)
        for key,*_ in E.specs():
            with gzip.open(results/(key.replace("/","_")+".json.gz"),"rt",encoding="utf-8") as f:
                bundle=json.load(f)
            for group,details in bundle["groups"].items():
                category=group.split("/")[0]
                writer=writers[category]
                r0=np.asarray(details["methods"]["R0"],float)[...,0]
                for method,values in details["methods"].items():
                    a=np.asarray(values,float)
                    delta=a[...,0]-r0
                    worse=delta>1e-12
                    severe=delta>M.C["margins"]["severe_loss"]
                    refused=a[...,2]==1
                    missed=(a[...,1]==0)&(a[...,5]==1)&(r0-a[...,4]>1e-12)
                    row=lookup[group,method]
                    for k,ar in (("worsen_count",worse),("severe_count",severe),
                                 ("reject_count",refused),("missed_count",missed)):
                        assert row[k]==int(ar.sum()),(group,method,k)
                    ij=np.argwhere(worse | refused | missed)
                    writer.writerows((group,int(i)+1,int(j)+1,method,a[i,j,0],delta[i,j],
                                      a[i,j,6],int(a[i,j,1]),a[i,j,3],
                                      int(worse[i,j]),int(severe[i,j]),int(refused[i,j]),
                                      int(missed[i,j]),a[i,j,4]) for i,j in ij)
                    total[category]+=len(ij)
    rows={}
    for r in summary["rows"]:
        rows.setdefault(r["group"],[]).append(r)
    pages=["# 全条件反超与恶化索引","",
           "全部数值和真值对照见 [全量 CSV](results/summary.csv)。差小于 10⁻¹² 视为同均值。",""]
    for category,title in (("main","主试验"),("stress","压力"),("mix","混合及批次变化"),("source","校准来源")):
        pages.extend([f"## {title}","","| 条件 | 最低非真值均值 | 方法 | 低于自适应 | 比 R0 差 |",
                      "|---|---:|---|---|---|"])
        for label,data in rows.items():
            if not label.startswith(category+"/"):
                continue
            top=min(r["mean_l2"] for r in data if r["method"]!="oracle")
            p=next(r for r in data if r["method"]=="allocated")
            least=[r["method"] for r in data if r["method"]!="oracle" and abs(top-r["mean_l2"])<=1e-12]
            surpass=[r["method"] for r in data if r["mean_l2"]<p["mean_l2"]-1e-12]
            harm=[r["method"] for r in data if r["r0_mean"]>1e-12]
            pages.append(f"| {label} | {top:.6f} | {', '.join(least)} | "
                         f"{', '.join(surpass) or '无'} | {', '.join(harm) or '无'} |")
        pages.extend(["",f"反超主推与恶化核查。各组原始记录俱全。"
                         f"[逐样本索引](results/failures_{category}.csv.gz) 共 {total[category]:,} 行。",""])
    with report.open("x",encoding="utf-8",newline="\n") as out:
        out.write("\n".join(pages))
    print(len(rows),"groups and",sum(total.values()),"unique method-trial failure entries")
    print(dict(total))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("results",type=Path)
    parser.add_argument("report",type=Path)
    args=parser.parse_args()
    indexes(args.results,args.report)
