"""Read exact VSP channel definitions, depths, well-line intersections, and compute clean depth-indexed VSP Q."""
import json
import pathlib
import re
import numpy as np

from audit_usgs_ds32 import EX_DIR, read_usgs_segy

print("=== 1. EXACT VSP REEL HEADERS & CHANNEL DEFINITIONS FROM GEOMETRY.TXT ===")
for rel in [
    "Disk 1/AREA_1/VSP/GEOMETRY.TXT",
    "Disk 1/AREA_2/VSP/GEOMETRY.TXT",
    "Disk 1/AREA_3/VSP/GEOMETRY.TXT",
    "Disk 2/AREA_4/VSP/REDBIRD/GEOMETRY.TXT",
    "Disk 2/AREA_4/VSP/ETSI/GEOMETRY.TXT",
    "Disk 2/AREA_4/VSP/COLLINS/GEOMETRY.TXT",
]:
    p = EX_DIR / "application" / rel
    txt = p.read_text(encoding="ascii", errors="ignore")
    lines = txt.splitlines()
    print(f"\n--- {rel} ---")
    for ln in lines[:48]:
        if ln.strip():
            print(" ", ln)

print("\n=== 2. CHECK TECHINFO.TXT FOR AREA 1-4 WELLS & VELOCITIES ===")
ti = (EX_DIR / "application/Disk 1/DOCFILES/TECHINFO.TXT").read_text(encoding="ascii", errors="ignore")
for ln in ti.splitlines():
    if any(k in ln.lower() for k in ["area 1", "area 2", "area 3", "area 4", "madison", "well", "vsp", "monitor", "channel", "sweep", "intersect", "station"]):
        print(" ", ln[:115])
