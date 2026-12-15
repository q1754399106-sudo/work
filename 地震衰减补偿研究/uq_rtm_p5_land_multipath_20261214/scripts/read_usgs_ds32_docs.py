"""Extract ONLY the small TXT documentation files from USGS DS 32 zip via HTTP Range (zero 609MB download yet)."""
import struct
import urllib.request
import zlib

URL = "https://pubs.usgs.gov/ds/032/application.zip"
req = urllib.request.Request(URL, method="HEAD", headers={"User-Agent": "Mozilla/5.0"})
with urllib.request.urlopen(req, timeout=20) as r:
    size = int(r.headers["Content-Length"])

tail_len = min(size, 64 * 1024)
req2 = urllib.request.Request(URL, headers={"Range": f"bytes={size - tail_len}-{size - 1}", "User-Agent": "Mozilla/5.0"})
with urllib.request.urlopen(req2, timeout=20) as r2:
    tail = r2.read()

eocd = tail.rfind(b"PK\x05\x06")
cd_size, cd_offset = struct.unpack("<II", tail[eocd + 12 : eocd + 20])
cd = tail[cd_offset - (size - tail_len) :]

pos = 0
entries = {}
while pos + 46 <= cd_size:
    if cd[pos : pos + 4] != b"PK\x01\x02":
        break
    method, = struct.unpack("<H", cd[pos + 10 : pos + 12])
    comp_sz, uncomp_sz, fn_len, ex_len, cm_len = struct.unpack("<IIHHH", cd[pos + 20 : pos + 34])
    lh_off, = struct.unpack("<I", cd[pos + 42 : pos + 46])
    fn = cd[pos + 46 : pos + 46 + fn_len].decode("utf-8", errors="replace")
    entries[fn] = (method, comp_sz, uncomp_sz, lh_off)
    pos += 46 + fn_len + ex_len + cm_len

targets = [
    "application/Disk 1/DOCFILES/OVERVIEW.TXT",
    "application/Disk 1/AREA_1/SURFACE/DESCRIPT.TXT",
    "application/Disk 1/AREA_1/VSP/DESCRIPT.TXT",
    "application/Disk 1/AREA_1/VSP/PROCESS.TXT",
    "application/Disk 1/AREA_2/VSP/DESCRIPT.TXT",
    "application/Disk 1/AREA_3/SURFACE/DESCRIPT.TXT",
    "application/Disk 1/AREA_3/VSP/DESCRIPT.TXT",
    "application/Disk 2/AREA_4/SURFACE/DESCRIPT.TXT",
    "application/Disk 2/AREA_4/VSP/COLLINS/DESCRIPT.TXT",
    "application/Disk 2/AREA_4/VSP/ETSI/DESCRIPT.TXT",
    "application/Disk 2/AREA_4/VSP/REDBIRD/DESCRIPT.TXT",
]
# Print any matching paths from entries
for fn in sorted(entries.keys()):
    if any(fn.endswith(x) for x in ["OVERVIEW.TXT", "DESCRIPT.TXT"]) or fn.endswith("AREA_1/VSP/PROCESS.TXT") or fn.endswith("AREA_1/SURFACE/PROCESS.TXT"):
        method, comp_sz, uncomp_sz, lh_off = entries[fn]
        if comp_sz > 30000:
            continue
        end = lh_off + 30 + len(fn) + 256 + comp_sz
        req3 = urllib.request.Request(URL, headers={"Range": f"bytes={lh_off}-{end}", "User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req3, timeout=20) as r3:
            blob = r3.read()
        l_fn, l_ex = struct.unpack("<HH", blob[26:30])
        comp_data = blob[30 + l_fn + l_ex : 30 + l_fn + l_ex + comp_sz]
        raw = comp_data if method == 0 else zlib.decompress(comp_data, -15)
        txt = raw.decode("ascii", errors="replace")
        print(f"\n==================== {fn} ({uncomp_sz} B) ====================")
        print(txt[:1600])
