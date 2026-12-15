"""Query official US DOE GDR data.json & Zenodo API for true open-license land VSP + seismic datasets."""
import json
import urllib.parse
import urllib.request

print("=== 1. ZENODO REST API PROBE (land seismic + VSP + SEGY) ===")
for q in ["VSP SEGY land seismic", "Utah FORGE VSP", "Teapot Dome SEGY", "Stratton VSP"]:
    url = "https://zenodo.org/api/records?" + urllib.parse.urlencode({"q": q, "size": 5})
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "P5-WP02-Audit/1.0"})
        with urllib.request.urlopen(req, timeout=20) as r:
            d = json.loads(r.read().decode("utf-8", errors="ignore"))
        hits = d.get("hits", {}).get("hits", [])
        print(f"  Query '{q}': {len(hits)} hits")
        for h in hits:
            md = h.get("metadata", {})
            files = [f.get("key") for f in h.get("files", [])][:5]
            lic = md.get("license", {}).get("id", "unknown")
            print(f"    [{h.get('id')}] ({lic}) {md.get('title','')[:90]} | files={files}")
    except Exception as e:
        print(f"  Query '{q}' ERR: {e}")

print("\n=== 2. DOE GDR OFFICIAL CATALOG (gdr.openei.org/data.json) FOR UTAH FORGE VSP ===")
try:
    req = urllib.request.Request("https://gdr.openei.org/data.json", headers={"User-Agent": "P5-WP02-Audit/1.0"})
    with urllib.request.urlopen(req, timeout=45) as r:
        cat = json.loads(r.read().decode("utf-8", errors="ignore"))
    datasets = cat.get("dataset", [])
    print(f"  Total GDR datasets in catalog: {len(datasets)}")
    vsp_hits = []
    for ds in datasets:
        title = ds.get("title", "")
        desc = ds.get("description", "")
        blob = (title + " " + desc).lower()
        if ("forge" in blob or "utah" in blob) and ("vsp" in blob or "vertical seismic" in blob or "walkaway" in blob or "3d seismic" in blob):
            dists = ds.get("distribution", [])
            urls = [x.get("downloadURL") for x in dists if x.get("downloadURL")]
            vsp_hits.append((ds.get("identifier"), title, ds.get("license"), len(urls), urls[:4]))
    print(f"  Utah FORGE VSP/3D hits: {len(vsp_hits)}")
    for ident, title, lic, nu, sample in vsp_hits[:25]:
        print(f"    [{ident}] ({lic}) {title[:95]} | n_files={nu} sample={sample[:2]}")
except Exception as e:
    print(f"  GDR data.json ERR: {e}")
