"""Check Longyearbyen CO2 Lab (CC BY 4.0) on Zenodo + ALL Utah FORGE borehole/DAS/seismic records in GDR data.json."""
import json
import urllib.parse
import urllib.request

print("=== 1. ZENODO: Longyearbyen CO2 Lab (CC BY 4.0 Onshore Arctic Seismic + VSP + Wells!) ===")
for q in ['"Longyearbyen CO2 Lab"', '"Longyearbyen" seismic', '"Longyearbyen" VSP', '"Zero Offset VSP" segy', '"Walkaway VSP" segy']:
    url = "https://zenodo.org/api/records?" + urllib.parse.urlencode({"q": q, "size": 10})
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "P5-WP02-Audit/1.0"})
        with urllib.request.urlopen(req, timeout=20) as r:
            d = json.loads(r.read().decode("utf-8", errors="ignore"))
        hits = d.get("hits", {}).get("hits", [])
        print(f"  Query {q}: {len(hits)} hits")
        for h in hits:
            md = h.get("metadata", {})
            files = [(f.get("key"), f.get("size")) for f in h.get("files", [])]
            lic = md.get("license", {}).get("id", "unknown")
            print(f"    [{h.get('id')}] ({lic}) {md.get('title','')[:90]} | n_files={len(files)} sample={files[:4]}")
    except Exception as e:
        print(f"  Query {q} ERR: {e}")

print("\n=== 2. DOE GDR data.json: ALL Utah FORGE seismic/DAS/geophone/sonic/borehole ===")
try:
    req = urllib.request.Request("https://gdr.openei.org/data.json", headers={"User-Agent": "P5-WP02-Audit/1.0"})
    with urllib.request.urlopen(req, timeout=45) as r:
        cat = json.loads(r.read().decode("utf-8", errors="ignore"))
    datasets = cat.get("dataset", [])
    hits = []
    for ds in datasets:
        title = ds.get("title", "")
        desc = ds.get("description", "")
        blob = (title + " " + desc).lower()
        if "forge" in blob and any(k in blob for k in ["vsp", "das", "seismic", "sonic", "checkshot", "geophone", "attenuation"]):
            dists = ds.get("distribution", [])
            urls = [x.get("downloadURL") for x in dists if x.get("downloadURL")]
            hits.append((ds.get("identifier"), title, len(urls), urls[:3]))
    print(f"  Total Utah FORGE seismic/DAS/sonic hits: {len(hits)}")
    for ident, title, nu, sample in hits:
        if any(k in title.lower() for k in ["vsp", "das", "seismic", "velocity", "sonic", "geophone", "reflection", "58-32", "78-32", "16a"]):
            print(f"    [{ident}] {title[:95]} | n_files={nu}")
except Exception as e:
    print(f"  GDR ERR: {e}")
