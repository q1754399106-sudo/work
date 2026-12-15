"""Fix SEGP1 parsing for Utah FORGE 3D vs Well 58-32 AND probe/download Stratton WVSP/EVSP/SVSP."""
import hashlib
import pathlib
import re
import urllib.request
import zipfile
import numpy as np

# 1. Exact Utah FORGE 3D SEGP1 collocation with Well 58-32 (E=335449.5, N=4263043.0)
nav_zip = pathlib.Path(r"D:\tmp_uqrtm_p4_land_20261209\utah_forge\Navigation_1015_3D.zip")
w_e, w_n = 335449.5, 4263043.0
with zipfile.ZipFile(nav_zip) as zf:
    for nm in zf.namelist():
        lines = zf.read(nm).decode("ascii", errors="ignore").splitlines()
        es, ns = [], []
        for ln in lines:
            m = re.search(r"(\d{7})(\d{8})(\d{5})", ln)
            if m:
                e = int(m.group(1)) / 10.0
                n = int(m.group(2)) / 10.0
                if 320000 <= e <= 350000 and 4250000 <= n <= 4275000:
                    es.append(e)
                    ns.append(n)
        es, ns = np.array(es), np.array(ns)
        dists = np.hypot(es - w_e, ns - w_n)
        print(f"[FORGE 3D] {nm}: n={len(es)}, E=[{es.min():.1f},{es.max():.1f}], N=[{ns.min():.1f},{ns.max():.1f}], min_dist_58_32={dists.min():.2f} m, <=100m={int(np.sum(dists<=100))}, <=250m={int(np.sum(dists<=250))}")

# 2. Probe remaining directional VSP names on Stratton S3 (NVSP=North, WVSP=West, EVSP=East, SVSP=South!)
base = "https://s3.amazonaws.com/open.source.geoscience/open_data/stratton/segy/VSP/"
out = pathlib.Path(r"D:\tmp_uqrtm_p5_land_multipath_20261214\stratton")
for c in ["WVSP1.SGY", "WVSP2.SGY", "EVSP1.SGY", "EVSP2.SGY", "SVSP1.SGY", "SVSP2.SGY", "ZVSP.SGY", "VSP_ZERO.SGY"]:
    u = base + c
    try:
        req = urllib.request.Request(u, method="HEAD")
        with urllib.request.urlopen(req, timeout=8) as r:
            sz = r.headers.get("Content-Length")
            print(f"[STRATTON VSP] FOUND {c}: {sz} bytes")
            p = out / c
            urllib.request.urlretrieve(u, p)
            raw = p.read_bytes()[:3200]
            txt = raw.decode("cp500", errors="replace") if raw.count(0x40) > 200 else raw.decode("ascii", errors="replace")
            for ln in [txt[i:i+80].rstrip() for i in range(0, 3200, 80)]:
                if any(k in ln.upper() for k in ["WELL", "UPGOING", "DOWNGOING", "RAW", "DECON", "MIGRAT", "OFFSET", "DATUM", "NORMALIZ", "TIME"]):
                    print("   |", ln)
    except Exception:
        pass
