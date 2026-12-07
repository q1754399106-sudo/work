"""Fetch a 64-CMP (~3.0 km x 1.1 km) multi-Fresnel-zone regional CIP transect from OSDU Volve S3 SEG-Y.

Streams the 4 target inline brackets across F-11 A (IL=10203, XL=2270) and F-1 A (IL=10211, XL=2308)
in resumable HTTP Range chunks (minimizing TLS handshakes over proxies) and filters strictly by binary
trace headers to write a 100% valid 64-CMP local SEG-Y subset plus provenance JSON.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import struct
import time
from typing import Any

import numpy as np
import requests


DEFAULT_S3_URL = (
    "https://osdu-seismic-test-data.s3.us-east-1.amazonaws.com/"
    "volve/seismic/st0202/prestacks/ST0202R08_PZ_PrSDM_CIP_gathers_in_PP_Time.segy"
)

# 4 inlines spanning ~1.10 km across F-11 A (IL=10203, XL=2270) and F-1 A (IL=10211, XL=2308)
DEFAULT_INLINES = (10163, 10203, 10211, 10251)
# 16 crosslines every 16 bins (200 m spacing) spanning ~3.00 km across both wells
DEFAULT_XLINES = tuple(range(2150, 2391, 16))

# Verified trace index brackets [start, end) for XL in [2150, 2390] on ST0202R08_PZ_PrSDM_CIP_gathers_in_PP_Time.segy
# (always verified against binary trace headers at runtime; falls back to binary search if custom inlines requested)
KNOWN_ST0202_BRACKETS: dict[int, tuple[int, int]] = {
    10163: (1981088, 1992408),
    10203: (2424768, 2436088),
    10211: (2513504, 2524824),
    10251: (2957184, 2968504),
}


def _http_range(url: str, start: int, end: int, retries: int = 8) -> bytes:
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            with requests.Session() as s:
                resp = s.get(url, headers={"Range": f"bytes={start}-{end}"}, timeout=90)
                resp.raise_for_status()
                expected = end - start + 1
                if len(resp.content) != expected:
                    raise IOError(f"Short range read: got {len(resp.content)}, expected {expected}")
                return resp.content
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            time.sleep(min(2.0 * (attempt + 1), 10.0))
    assert last_exc is not None
    raise last_exc


def _read_trace_key(url: str, trace_idx: int, stride: int) -> tuple[int, int]:
    base = 3600 + trace_idx * stride
    hdr = _http_range(url, base, base + 239)
    il = struct.unpack(">i", hdr[188:192])[0]
    xl = struct.unpack(">i", hdr[192:196])[0]
    return il, xl


def _lower_bound(
    url: str,
    n_traces: int,
    stride: int,
    target_key: tuple[int, int],
    cache: dict[int, tuple[int, int]],
) -> int:
    lo, hi = 0, n_traces
    while lo < hi:
        mid = (lo + hi) // 2
        if mid not in cache:
            cache[mid] = _read_trace_key(url, mid, stride)
        if cache[mid] < target_key:
            lo = mid + 1
        else:
            hi = mid
    return lo


def fetch_regional_transect(
    out_segy: Path,
    inlines: tuple[int, ...] = DEFAULT_INLINES,
    xlines: tuple[int, ...] = DEFAULT_XLINES,
    s3_url: str = DEFAULT_S3_URL,
    traces_per_chunk: int = 1600,
) -> dict[str, Any]:
    """Stream selected (IL, XL) CMPs in resumable chunks and write a valid local SEG-Y subset."""
    hdr_3600 = _http_range(s3_url, 0, 3599)
    dt_us = struct.unpack(">h", hdr_3600[3216:3218])[0]
    ns = struct.unpack(">h", hdr_3600[3220:3222])[0]
    stride = 240 + ns * 4

    xl_set = set(xlines)
    xl_min, xl_max = min(xlines), max(xlines)

    # Resolve brackets using verified endpoints (or binary search if non-default)
    brackets: dict[int, tuple[int, int]] = {}
    cache: dict[int, tuple[int, int]] = {}
    for il in inlines:
        if il in KNOWN_ST0202_BRACKETS and xl_min >= 2150 and xl_max <= 2390:
            i0, i1 = KNOWN_ST0202_BRACKETS[il]
            k0 = _read_trace_key(s3_url, i0, stride)
            k1 = _read_trace_key(s3_url, i1 - 1, stride)
            if k0[0] == il and k1[0] == il and k0[1] <= xl_min and k1[1] >= xl_max:
                brackets[il] = (i0, i1)
                print(f"[VERIFIED] IL={il}: traces [{i0}, {i1}) first={k0}, last={k1}")
                continue
        # Fallback to binary search if needed
        with requests.Session() as s:
            total_bytes = int(s.head(s3_url, timeout=30).headers["Content-Length"])
        n_traces = (total_bytes - 3600) // stride
        i0 = _lower_bound(s3_url, n_traces, stride, (il, xl_min), cache)
        i1 = _lower_bound(s3_url, n_traces, stride, (il, xl_max + 1), cache)
        brackets[il] = (i0, i1)
        print(f"[SEARCHED] IL={il}: traces [{i0}, {i1})")

    out_segy.parent.mkdir(parents=True, exist_ok=True)
    extracted_traces = 0
    cdp_coords: dict[tuple[int, int], tuple[float, float]] = {}
    offsets_seen: set[int] = set()

    with out_segy.open("wb") as fout:
        fout.write(hdr_3600)
        for il in inlines:
            i0, i1 = brackets[il]
            il_kept = 0
            for pos in range(i0, i1, traces_per_chunk):
                end_tr = min(pos + traces_per_chunk, i1)
                b0 = 3600 + pos * stride
                b1 = 3600 + end_tr * stride - 1
                chunk = _http_range(s3_url, b0, b1)
                count = end_tr - pos
                for k in range(count):
                    rec = chunk[k * stride : (k + 1) * stride]
                    tr_il = struct.unpack(">i", rec[188:192])[0]
                    tr_xl = struct.unpack(">i", rec[192:196])[0]
                    if tr_il != il or tr_xl not in xl_set:
                        continue
                    tr_off = struct.unpack(">i", rec[36:40])[0]
                    scale = struct.unpack(">h", rec[70:72])[0]
                    factor = float(scale) if scale > 0 else (1.0 / abs(scale) if scale < 0 else 1.0)
                    cdpx = struct.unpack(">i", rec[180:184])[0] * factor
                    cdpy = struct.unpack(">i", rec[184:188])[0] * factor
                    fout.write(rec)
                    extracted_traces += 1
                    il_kept += 1
                    offsets_seen.add(tr_off)
                    cdp_coords[(tr_il, tr_xl)] = (cdpx, cdpy)
            print(f"[IL={il}] kept {il_kept} traces (running total: {extracted_traces} traces, {len(cdp_coords)} CMPs)")

    coords_arr = np.array(list(cdp_coords.values()), dtype=np.float64)
    if len(coords_arr) >= 2:
        diff = coords_arr[:, None, :] - coords_arr[None, :, :]
        max_dist_m = float(np.max(np.sqrt(np.sum(diff**2, axis=-1))))
    else:
        max_dist_m = 0.0

    sha256 = hashlib.sha256(out_segy.read_bytes()).hexdigest()
    meta = {
        "source_url": s3_url,
        "out_segy": str(out_segy),
        "sha256": sha256,
        "size_bytes": out_segy.stat().st_size,
        "dt_ms": dt_us / 1000.0,
        "n_samples": ns,
        "requested_inlines": list(inlines),
        "requested_xlines": list(xlines),
        "n_cmps": len(cdp_coords),
        "n_traces": extracted_traces,
        "n_unique_offsets": len(offsets_seen),
        "offset_range_m": [min(offsets_seen), max(offsets_seen)] if offsets_seen else [0, 0],
        "utm_x_range_m": [float(np.min(coords_arr[:, 0])), float(np.max(coords_arr[:, 0]))] if len(coords_arr) else [0.0, 0.0],
        "utm_y_range_m": [float(np.min(coords_arr[:, 1])), float(np.max(coords_arr[:, 1]))] if len(coords_arr) else [0.0, 0.0],
        "max_spatial_aperture_m": max_dist_m,
    }
    meta_path = out_segy.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"[DONE] Wrote {extracted_traces} traces across {len(cdp_coords)} CMPs "
        f"(aperture={max_dist_m:.1f} m, size={out_segy.stat().st_size / 1e6:.2f} MB) -> {out_segy}"
    )
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch 64-CMP Volve ST0202R08 regional transect from OSDU S3.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/raw/seismic/ST0202R08_regional_transect_64cmp.segy"),
        help="Output SEG-Y path",
    )
    parser.add_argument("--url", type=str, default=DEFAULT_S3_URL, help="OSDU S3 HTTPS URL")
    args = parser.parse_args()
    fetch_regional_transect(args.out, s3_url=args.url)


if __name__ == "__main__":
    main()
