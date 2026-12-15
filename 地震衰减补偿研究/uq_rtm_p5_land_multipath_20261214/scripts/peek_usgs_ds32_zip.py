"""Read central directory of https://pubs.usgs.gov/ds/032/application.zip via HTTP Range without full download."""
import io
import struct
import urllib.request
import zipfile

URL = "https://pubs.usgs.gov/ds/032/application.zip"
req = urllib.request.Request(URL, method="HEAD", headers={"User-Agent": "Mozilla/5.0"})
with urllib.request.urlopen(req, timeout=20) as r:
    size = int(r.headers.get("Content-Length", "0"))
    ar = r.headers.get("Accept-Ranges")
    print(f"HEAD {URL}: status={r.status}, size={size} ({size/1e6:.1f} MB), accept-ranges={ar}")

# Read last 256 KB to locate EOCD + Central Directory
tail_len = min(size, 256 * 1024)
req2 = urllib.request.Request(URL, headers={"Range": f"bytes={size - tail_len}-{size - 1}", "User-Agent": "Mozilla/5.0"})
with urllib.request.urlopen(req2, timeout=30) as r2:
    tail = r2.read()

eocd_pos = tail.rfind(b"PK\x05\x06")
if eocd_pos < 0:
    print("EOCD not found in last 256 KB")
else:
    cd_size, cd_offset = struct.unpack("<II", tail[eocd_pos + 12 : eocd_pos + 20])
    print(f"EOCD found! cd_size={cd_size}, cd_offset={cd_offset}")
    rel_cd = cd_offset - (size - tail_len)
    if rel_cd >= 0:
        cd_and_eocd = tail[rel_cd:]
    else:
        req3 = urllib.request.Request(URL, headers={"Range": f"bytes={cd_offset}-{size - 1}", "User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req3, timeout=30) as r3:
            cd_and_eocd = r3.read()
    # Parse central directory headers directly (PK\x01\x02)
    pos = 0
    entries = []
    while pos + 46 <= cd_size:
        if cd_and_eocd[pos : pos + 4] != b"PK\x01\x02":
            break
        comp_sz, uncomp_sz, fn_len, ex_len, cm_len = struct.unpack("<IIHHH", cd_and_eocd[pos + 20 : pos + 34])
        fn = cd_and_eocd[pos + 46 : pos + 46 + fn_len].decode("utf-8", errors="replace")
        entries.append((fn, uncomp_sz, comp_sz))
        pos += 46 + fn_len + ex_len + cm_len
    print(f"Total files inside ds32 application.zip: {len(entries)}")
    sgy = [e for e in entries if e[0].lower().endswith((".sgy", ".segy"))]
    vsp = [e for e in entries if "vsp" in e[0].lower()]
    txt = [e for e in entries if e[0].lower().endswith((".txt", ".htm", ".html", ".pdf", ".doc", ".asc"))]
    print(f"  SEG-Y files: {len(sgy)} | VSP-named files: {len(vsp)} | Docs/TXT: {len(txt)}")
    print("\n--- Sample VSP-related entries ---")
    for e in vsp[:35]:
        print(f"  {e[0]} ({e[1]} bytes)")
    print("\n--- Sample SEG-Y entries (first 40) ---")
    for e in sgy[:40]:
        print(f"  {e[0]} ({e[1]} bytes)")
    print("\n--- Top-level directories / docs ---")
    for e in txt[:30]:
        print(f"  {e[0]} ({e[1]} bytes)")
