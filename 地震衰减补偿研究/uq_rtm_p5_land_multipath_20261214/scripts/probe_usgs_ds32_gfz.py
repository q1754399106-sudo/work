"""Probe USGS Data Series 32 (doi:10.3133/ds32) and GFZ COSC-1 VSP (doi:10.5880/GFZ.4.2.2020.010)."""
import re
import urllib.request

for name, url in [
    ("USGS_DS32", "https://pubs.usgs.gov/publication/ds32"),
    ("USGS_DS32_legacy", "https://pubs.usgs.gov/ds/2004/ds32/"),
    ("GFZ_COSC1_VSP", "https://doi.org/10.5880/GFZ.4.2.2020.010"),
]:
    print(f"\n=== {name}: {url} ===")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=25) as r:
            final_url = r.geturl()
            html = r.read().decode("utf-8", errors="ignore")
        print("  Resolved:", final_url, "len:", len(html))
        m = re.search(r"<title>([^<]+)</title>", html, re.I)
        if m:
            print("  Title:", " ".join(m.group(1).split()))
        links = sorted(set(re.findall(r'href=["\']([^"\']+(?:\.zip|\.tar|\.gz|\.sgy|\.segy|ds32|download|datapub|files)[^"\']*)["\']', html, re.I)))
        for u in links[:25]:
            print("  LINK:", u)
    except Exception as e:
        print("  ERR:", e)
