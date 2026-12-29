"""Record the stopped freeze gate and verify the local delivery manifest."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import budget as B
import develop as D


def freeze_status(root):
    selection_file = root / "development/selection.json"
    power_file = root / "precision/power_plan.json"
    selection = json.loads(selection_file.read_text(encoding="utf-8"))
    power = json.loads(power_file.read_text(encoding="utf-8"))
    if power["state"] != "precision_failed" or power["selected"] is not None:
        raise ValueError("Power results do not support a stopped freeze receipt")
    no_formal = ("formal", "PRE_RUN_HASHES.json")
    if any((root / name).exists() for name in no_formal):
        raise ValueError("Formal directory or pre-run seal already exists")
    criteria = [*(f"C{i}" for i in range(1, 10)), *(f"D{i}" for i in range(1, 5)),
                *(f"H{i}" for i in range(1, 5)), *(f"E{i}" for i in range(1, 5)), "F1", "F2"]
    if selection["selected"] != power["primary"]:
        raise ValueError("Primary changed between selection and precision")
    paths = [root / "config.json", root / "DEVELOPMENT_PROTOCOL_ZH.md", root / "Codex_P4_8_Handoff.md",
             root / "development/DEVELOPMENT_LOCK.json", selection_file, root / "precision/PRECISION_LOCK.json",
             power_file, root / "precision/power_by_criterion.csv", root / "precision/rare_events.csv",
             root / "fixed_inputs/p47/matlab_comparison.json", root / "fixed_inputs/p48/matlab_comparison.json",
             root / "audit.log", *sorted((root / "scripts").glob("*.*"))]
    B.E.js(root / "FREEZE_STATUS.json", dict(utc=datetime.now(timezone.utc).isoformat(),
        state="stopped_before_formal_freeze", reason="precision_below_preregistered_joint_target",
        baseline=B.C["baseline"], selected_in_development=selection["selected"],
        best_qualified_fixed=selection["best_qualified_fixed"], joint_power_target=power["target"],
        design_batches_frozen=None, formal_seed_used=False, generated_formal_batches=0,
        generated_formal_records=0, acceptance={k: "unadjudicated" for k in criteria},
        fixed_input_check="verified_as_standalone_matlab_comparison",
        sha256={path.relative_to(root).as_posix(): D.digest(path) for path in paths}))


def included(root):
    return {p.relative_to(root).as_posix(): D.digest(p) for p in sorted(root.rglob("*"))
            if p.is_file() and p.name != "SHA256SUMS.txt" and "__pycache__" not in p.parts}


def manifest(root):
    with (root / "SHA256SUMS.txt").open("x", encoding="utf-8", newline="\n") as f:
        for path, fingerprint in included(root).items():
            f.write(f"{fingerprint}  {path}\n")


def verify(root):
    records = (root / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
    expected = dict(tuple(reversed(row.split("  ", 1))) for row in records)
    if len(expected) != len(records) or included(root) != expected:
        raise ValueError("Delivery manifest does not match files")
    freeze = json.loads((root / "FREEZE_STATUS.json").read_text(encoding="utf-8"))
    if any(D.digest(root / path) != fingerprint for path, fingerprint in freeze["sha256"].items()):
        raise ValueError("Freeze stop receipt does not match files")
    print(f"Verified {len(records)} delivered files and the formal stop receipt")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=("freeze-status", "manifest", "verify"))
    p.add_argument("root", type=Path)
    arg = p.parse_args()
    {"freeze-status": freeze_status, "manifest": manifest, "verify": verify}[arg.command](arg.root.resolve())
