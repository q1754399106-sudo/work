"""Scan downloaded Equinor Volve well LAS and seismic SEG-Y folders to rank candidate AVO wells."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from volve_avo.io_volve import audit_las_file, audit_segy_file


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit downloaded Equinor Volve LAS wells (DT/DTS/RHOB) and prestack SEG-Y gathers."
    )
    parser.add_argument("--wells-dir", type=Path, default=Path("data/raw/wells"), help="Directory containing LAS files")
    parser.add_argument("--seismic-dir", type=Path, default=Path("data/raw/seismic"), help="Directory containing SEG-Y files")
    parser.add_argument("--save-json", type=Path, default=None, help="Optional path to save JSON audit report")
    args = parser.parse_args()

    report: dict[str, Any] = {"wells": [], "seismic": []}

    print("=" * 88)
    print("VOLVE WELL LAS AUDIT (Looking for measured DT + dipole DTS + RHOB)")
    print("=" * 88)
    las_files = sorted(args.wells_dir.rglob("*.las")) + sorted(args.wells_dir.rglob("*.LAS")) if args.wells_dir.exists() else []
    seen: set[Path] = set()
    unique_las = [p for p in las_files if not (p.resolve() in seen or seen.add(p.resolve()))]

    if not unique_las:
        print(f"[INFO] No .las files found under {args.wells_dir}. See docs/VOLVE_DATA_GUIDE.md for download steps.")
    else:
        for p in unique_las:
            try:
                info = audit_las_file(p)
                report["wells"].append(info)
                status = "READY" if info["ready_for_primary_avo"] else "INCOMPLETE"
                print(
                    f"[{status:10s}] {info['well_name']:18s} | "
                    f"DT={info['dt']['mnemonic']}({info['dt']['coverage']*100:4.0f}%) | "
                    f"DTS={info['dts']['mnemonic']}({info['dts']['coverage']*100:4.0f}%) | "
                    f"RHOB={info['rhob']['mnemonic']}({info['rhob']['coverage']*100:4.0f}%) | {p.name}"
                )
            except Exception as exc:
                print(f"[ERROR     ] {p.name}: {exc}")

    print("\n" + "=" * 88)
    print("VOLVE SEISMIC SEG-Y AUDIT")
    print("=" * 88)
    segy_files = (
        sorted(args.seismic_dir.rglob("*.segy")) + sorted(args.seismic_dir.rglob("*.sgy"))
        if args.seismic_dir.exists()
        else []
    )
    if not segy_files:
        print(f"[INFO] No .segy/.sgy files found under {args.seismic_dir}. See docs/VOLVE_DATA_GUIDE.md for OSDU S3 command.")
    else:
        for p in segy_files:
            try:
                sinfo = audit_segy_file(p)
                report["seismic"].append(sinfo)
                print(
                    f"[SEGY] {p.name} | traces={sinfo['n_traces']} | dt={sinfo['dt_s']*1000:.1f} ms | "
                    f"T={sinfo['t_range_s'][0]:.2f}-{sinfo['t_range_s'][1]:.2f} s | "
                    f"sample_offsets={sinfo['sample_offsets_unique_count']} "
                    f"({sinfo['sample_offset_range'][0]:.0f}..{sinfo['sample_offset_range'][1]:.0f})"
                )
            except Exception as exc:
                print(f"[ERROR] {p.name}: {exc}")

    if args.save_json:
        args.save_json.parent.mkdir(parents=True, exist_ok=True)
        args.save_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved audit JSON to {args.save_json}")


if __name__ == "__main__":
    main()
