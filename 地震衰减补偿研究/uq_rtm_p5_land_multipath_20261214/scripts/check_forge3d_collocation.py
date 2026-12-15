"""Check exact spatial collocation of Well 58-32 inside Utah FORGE 3D Navigation (read-only)."""
import pathlib
import re
import zipfile
import numpy as np

nav_zip = pathlib.Path(r"D:\tmp_uqrtm_p4_land_20261209\utah_forge\Navigation_1015_3D.zip")
# Well 58-32 from P4 RESULTS_ZH.md: E = 335449.5 m, N = 4263043.0 m (NAD83 UTM 12N)
w_e, w_n = 335449.5, 4263043.0

with zipfile.ZipFile(nav_zip) as zf:
    for nm in zf.namelist():
        lines = zf.read(nm).decode("ascii", errors="ignore").splitlines()
        es, ns = [], []
        for ln in lines:
            # Parse UTM 12N coordinates (~330000-340000 E, ~4258000-4268000 N)
            nums = re.findall(r"\b\d{6,7}\.\d+\b", ln)
            if len(nums) >= 2:
                vals = [float(x) for x in nums]
                e = [v for v in vals if 300000 <= v <= 360000]
                n = [v for v in vals if 4240000 <= v <= 4280000]
                if e and n:
                    es.append(e[0])
                    ns.append(n[0])
        es, ns = np.array(es), np.array(ns)
        if len(es):
            dists = np.hypot(es - w_e, ns - w_n)
            print(f"{nm}: n={len(es)}, E=[{es.min():.1f}, {es.max():.1f}], N=[{ns.min():.1f}, {ns.max():.1f}], min_dist_to_58_32={dists.min():.2f} m, within_250m={np.sum(dists <= 250.0)}")
        else:
            print(f"{nm}: no coords parsed; sample lines:", lines[25:35])
