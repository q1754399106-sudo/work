"""One-command hydration script to fetch all required Equinor Volve OSDU S3 files after cloning."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch_volve_s3_gather import extract_well_supergather_from_s3, utm_to_st0202_il_xl


OSDU_BASE = "https://osdu-seismic-test-data.s3.amazonaws.com/"

DIRECT_FILES = [
    ("volve/welllogs/WLC_PETRO_COMPUTED_INPUT_1.LAS", "data/raw/wells/15_9_F_11A_NPD7079.las"),
    ("volve/welllogs/WLC_PETRO_COMPUTED_INPUT_1 2.LAS", "data/raw/wells/15_9_F_1A_NPD7224.las"),
    ("volve/welllogs/WLC_PETRO_COMPUTED_INPUT_1 9.LAS", "data/raw/wells/15_9_F_1B_NPD7264.las"),
    ("volve/checkshots/checkshot_15_9_F_11T2.ASC", "data/raw/vsp/checkshot_15_9_F_11T2.ASC"),
    ("volve/checkshots/checkshot_15_9_19A.txt", "data/raw/vsp/checkshot_15_9_19A.txt"),
    ("volve/checkshots/checkshot_15_9_19_SR.txt", "data/raw/vsp/checkshot_15_9_19_SR.txt"),
    ("volve/checkshots/checkshot_15_9_F_15A.txt", "data/raw/vsp/checkshot_15_9_F_15A.txt"),
]


def _download(url: str, dst: Path, force: bool = False) -> None:
    if dst.exists() and not force:
        print(f"[SKIP] {dst} already exists ({dst.stat().st_size / 1e6:.2f} MB)")
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    print(f"[GET ] {url} -> {dst}")
    with requests.get(url, stream=True, timeout=120) as resp:
        resp.raise_for_status()
        with dst.open("wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
    print(f"[OK  ] {dst} ({dst.stat().st_size / 1e6:.2f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Hydrate raw Equinor Volve LAS logs, VSP checkshots, and 5x5 ST0202R08 CIP gather from OSDU S3."
    )
    parser.add_argument("--root", type=Path, default=Path("."), help="Project root directory")
    parser.add_argument("--force", action="store_true", help="Re-download existing files")
    parser.add_argument("--skip-segy", action="store_true", help="Skip HTTP Range extraction of 5x5 CIP gather")
    args = parser.parse_args()

    for key, rel_dst in DIRECT_FILES:
        url = OSDU_BASE + key.replace(" ", "%20")
        _download(url, args.root / rel_dst, force=args.force)

    if not args.skip_segy:
        segy_dst = args.root / "data/raw/seismic/ST0202R08_F11A_hugin_5x5.segy"
        if segy_dst.exists() and not args.force:
            print(f"[SKIP] {segy_dst} already exists ({segy_dst.stat().st_size / 1e6:.2f} MB)")
        else:
            # 15/9-F-11 A Top Hugin penetration ED50 UTM (435285 E, 6479190 N) -> IL=10203, XL=2270
            il, xl = utm_to_st0202_il_xl(435285.0, 6479190.0)
            extract_well_supergather_from_s3(segy_dst, target_il=il, target_xl=xl, half_width_bins=2)

    print("\n[HYDRATION COMPLETE] You can now run:")
    print("  python scripts/run_volve_experiment.py --config configs/volve_f11a_real.yaml --inline 10203 --xline 2270")


if __name__ == "__main__":
    main()
