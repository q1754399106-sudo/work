"""WP0-2 Day-0 lightweight fetch: Stratton VSPs + 25MB HTTP Range slices + Utah FORGE GDR probes."""
import hashlib
import pathlib
import re
import urllib.request
import zipfile

OUT_STRATTON = pathlib.Path(r"D:\tmp_uqrtm_p5_land_multipath_20261214\stratton")
OUT_STRATTON.mkdir(parents=True, exist_ok=True)

print("=== 1. STRATTON FULL VSP DOWNLOADS ===")
full_files = [
    ("NVSP1.SGY", "https://s3.amazonaws.com/open.source.geoscience/open_data/stratton/segy/VSP/NVSP1.SGY"),
    ("NVSP2.SGY", "https://s3.amazonaws.com/open.source.geoscience/open_data/stratton/segy/VSP/NVSP2.SGY"),
]
for name, url in full_files:
    p = OUT_STRATTON / name
    urllib.request.urlretrieve(url, p)
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    print(f"  FULL {name}: {p.stat().st_size} bytes, sha256={h}")

print("\n=== 2. STRATTON 25MB HTTP RANGE SLICES ===")
range_files = [
    ("swath_1_head25mb.sgy", "https://s3.amazonaws.com/open.source.geoscience/open_data/stratton/segy/navmerged/swath_1_geometry.sgy", 25 * 1024 * 1024),
    ("cdpgathers_2_80_head25mb.sgy", "https://s3.amazonaws.com/open.source.geoscience/open_data/stratton/segy/cdp_gathers/cdpgathers_2-80.sgy", 25 * 1024 * 1024),
    ("Stratton3D_32bit_head25mb.sgy", "https://s3.amazonaws.com/open.source.geoscience/open_data/stratton/segy/processed/Stratton3D_32bit.sgy", 25 * 1024 * 1024),
]
for name, url, nbytes in range_files:
    req = urllib.request.Request(url, headers={"Range": f"bytes=0-{nbytes - 1}"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = resp.read()
        cr = resp.headers.get("Content-Range")
        st = resp.status
    p = OUT_STRATTON / name
    p.write_bytes(data)
    h = hashlib.sha256(data).hexdigest()
    print(f"  RANGE {name}: {len(data)} bytes, status={st}, content-range={cr}, sha256={h[:16]}...")

print("\n=== 3. LOCAL UTAH FORGE 3D ZIPS (READ-ONLY) ===")
for zname in ["Navigation_1015_3D.zip", "Velocity_1015_3D.zip"]:
    zp = pathlib.Path(r"D:\tmp_uqrtm_p4_land_20261209\utah_forge") / zname
    if zp.exists():
        with zipfile.ZipFile(zp) as zf:
            print(f"  {zname}: {len(zf.infolist())} entries")
            for info in zf.infolist()[:15]:
                print(f"    {info.filename} ({info.file_size} bytes)")

print("\n=== 4. LIVE UTAH FORGE GDR SUBMISSIONS PROBE ===")
for sid in [1015, 1187, 1470, 1496, 1568, 1585, 1655, 1723]:
    url = f"https://gdr.openei.org/submissions/{sid}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=20) as r:
            html = r.read().decode("utf-8", errors="ignore")
        m = re.search(r"<title>([^<]+)</title>", html, re.I)
        title = " ".join(m.group(1).split()) if m else "NO_TITLE"
        files = sorted(set(re.findall(r'/files/\d+/[^\s"\'<>]+', html)))
        print(f"  GDR {sid}: {title} | files={len(files)} sample={files[:5]}")
    except Exception as e:
        print(f"  GDR {sid}: ERR {e}")
