"""Inspect Zenodo record 10797811 (Longyearbyen CO2 Lab Zero-Offset VSP DH4) and find companion seismic/well records."""
import json
import urllib.parse
import urllib.request

def get_json(url):
    req = urllib.request.Request(url, headers={"User-Agent": "P5-WP02-Audit/1.0"})
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read().decode("utf-8", errors="ignore"))

rec = get_json("https://zenodo.org/api/records/10797811")
md = rec.get("metadata", {})
print("=== RECORD 10797811 ===")
print("Title:", md.get("title"))
print("License:", md.get("license"))
print("Communities:", md.get("communities"))
print("Creators:", [c.get("name") for c in md.get("creators", [])])
print("Files:")
for f in rec.get("files", []):
    print(f"  {f.get('key')} | {f.get('size')} bytes | {f.get('checksum')}")

# Search all records in the same community or by title prefix "Longyearbyen CO2 Lab"
comms = [c.get("id") for c in md.get("communities", [])]
queries = []
for c in comms:
    queries.append(("community", f"https://zenodo.org/api/records?communities={urllib.parse.quote(c)}&size=50"))
queries.append(("title_prefix", "https://zenodo.org/api/records?" + urllib.parse.urlencode({"q": 'title:"Longyearbyen CO2 Lab"', "size": 50})))

for label, url in queries:
    try:
        d = get_json(url)
        hits = d.get("hits", {}).get("hits", [])
        print(f"\n=== {label}: {len(hits)} records ===")
        for h in hits:
            hmd = h.get("metadata", {})
            t = hmd.get("title", "")
            files = [(f.get("key"), f.get("size")) for f in h.get("files", [])]
            if any(k in t.lower() for k in ["vsp", "seism", "sonic", "log", "wireline", "well", "2d", "3d", "walkaway", "geophys", "dh4", "advent"]):
                print(f"  [{h.get('id')}] ({hmd.get('license',{}).get('id')}) {t} | files={files[:5]}")
    except Exception as e:
        print(f"  {label} ERR: {e}")
