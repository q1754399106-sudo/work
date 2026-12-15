"""List all datasets in the Zenodo lybco2lab (Longyearbyen CO2 Lab, CC BY 4.0) community."""
import json
import urllib.request

import urllib.parse

for page in [1, 2, 3, 4]:
    url = "https://zenodo.org/api/communities/lybco2lab/records?" + urllib.parse.urlencode({"size": 25, "page": page})
    req = urllib.request.Request(url, headers={"User-Agent": "P5-WP02-Audit/1.0"})
    with urllib.request.urlopen(req, timeout=20) as r:
        d = json.loads(r.read().decode("utf-8", errors="ignore"))
    hits = d.get("hits", {}).get("hits", [])
    total = d.get("hits", {}).get("total")
    if not hits:
        break
    print(f"=== lybco2lab page {page}: {len(hits)} records (total={total}) ===")
    for h in hits:
        md = h.get("metadata", {})
        t = md.get("title", "")
        lic = md.get("license", {}).get("id")
        files = [(f.get("key"), f.get("size")) for f in h.get("files", [])]
        print(f"  [{h.get('id')}] ({lic}) {t} | n={len(files)} sample={files[:3]}")
