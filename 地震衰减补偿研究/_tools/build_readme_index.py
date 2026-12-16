"""Rebuild the per-stage directory tables in ../README.md from ../目录标签.csv.

Usage (from any directory):
    python _tools/build_readme_index.py          # rewrite the table block in README.md
    python _tools/build_readme_index.py --check  # only check; exit 1 if anything is out of sync

The table block sits between the BEGIN/END markers below. Everything outside the
markers is hand-written and left untouched. The check also lists experiment
directories that have no row in the CSV and CSV rows whose entry file is missing.
Folders whose names start with "_" or "." are tooling, not experiments, and are skipped.
"""
import csv
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "目录标签.csv"
README = ROOT / "README.md"
BEGIN = "<!-- BEGIN 目录总表：由 _tools/build_readme_index.py 从 目录标签.csv 生成，请改 CSV 后重跑，不要手改本段 -->"
END = "<!-- END 目录总表 -->"
FIELDS = ["阶段", "中文名", "目录", "入口", "标签", "效果", "优点"]


def cell(text):
    return " ".join((text or "").split()).replace("|", "\\|")


def load_rows():
    with open(CSV_PATH, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != FIELDS:
            sys.exit(f"目录标签.csv 表头应为 {FIELDS}，实际为 {reader.fieldnames}")
        rows = list(reader)
    for i, r in enumerate(rows, start=2):
        if None in r or any(v is None for v in r.values()):
            sys.exit(f"目录标签.csv 第 {i} 行列数不对（多半是效果或优点里有未加引号的英文逗号）")
    return rows


def render(rows):
    out, stage = [BEGIN, ""], None
    for r in rows:
        if r["阶段"] != stage:
            if stage is not None:
                out.append("")
            stage = r["阶段"]
            out += [f"### {stage}", "", "| 中文名 | 目录 | 标签 | 效果 | 优点 |", "|---|---|---|---|---|"]
        target = f"{r['目录']}/{r['入口']}" if r["入口"] else r["目录"]
        link = f"[{r['目录']}]({target.replace(' ', '%20')})"
        out.append(f"| {cell(r['中文名'])} | {link} | {cell(r['标签'])} | {cell(r['效果'])} | {cell(r['优点'])} |")
    out += ["", END]
    return "\n".join(out)


def problems(rows):
    msgs = []
    listed = {r["目录"] for r in rows}
    for name in sorted(os.listdir(ROOT)):
        if (ROOT / name).is_dir() and not name.startswith(("_", ".")) and name not in listed:
            msgs.append(f"未登记的目录：{name}")
    for r in rows:
        p = ROOT / r["目录"] / r["入口"] if r["入口"] else ROOT / r["目录"]
        if not p.exists():
            msgs.append(f"入口不存在：{p.relative_to(ROOT)}")
    return msgs


def main():
    rows = load_rows()
    text = README.read_text(encoding="utf-8")
    if BEGIN not in text or END not in text:
        sys.exit("README.md 里找不到目录总表的 BEGIN/END 标记")
    head, rest = text.split(BEGIN, 1)
    _, tail = rest.split(END, 1)
    new = head + render(rows) + tail
    msgs = problems(rows)
    if "--check" in sys.argv:
        if new != text:
            msgs.append("README.md 的目录总表与 目录标签.csv 不一致，请运行 python _tools/build_readme_index.py")
        print("\n".join(msgs) or "OK：目录总表与 CSV 一致，所有目录均已登记")
        sys.exit(1 if msgs else 0)
    README.write_text(new, encoding="utf-8", newline="\n")
    print(f"已重建目录总表：{len(rows)} 行")
    if msgs:
        print("\n".join(msgs))


if __name__ == "__main__":
    main()
