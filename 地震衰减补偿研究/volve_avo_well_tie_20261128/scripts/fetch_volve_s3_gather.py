"""Surgically extract a well-adjacent prestack supergather directly from OSDU Volve S3 SEG-Y via HTTP Range requests.

Avoids downloading the entire 18.9 GiB ST0202R08_PZ_PrSDM_CIP_gathers_in_PP_Time.segy by using
exact binary search on (INLINE, XLINE) trace headers over HTTP Range requests and writing a
100% valid local SEG-Y subset (original 3600-byte EBCDIC+Binary header + selected CIP traces).
"""

from __future__ import annotations

import argparse
import struct
from pathlib import Path

import numpy as np
import requests


DEFAULT_S3_URL = (
    "https://osdu-seismic-test-data.s3.amazonaws.com/"
    "volve/seismic/st0202/prestacks/ST0202R08_PZ_PrSDM_CIP_gathers_in_PP_Time.segy"
)

# Exact verified ST0202R08 grid corners from EBCDIC C17-C20 (ED50 UTM Zone 31N)
_IL0, _XL0 = 9985.0, 1932.0
_X0, _Y0 = 438727.0, 6475514.4
_DX_DIL = (439888.3 - 438727.0) / (10369.0 - 9985.0)
_DY_DIL = (6480171.9 - 6475514.4) / (10369.0 - 9985.0)
_DX_DXL = (431401.3 - 438727.0) / (2536.0 - 1932.0)
_DY_DXL = (6477341.0 - 6475514.4) / (2536.0 - 1932.0)


def utm_to_st0202_il_xl(utm_x: float, utm_y: float) -> tuple[int, int]:
    """Map ED50 UTM Zone 31N (X, Y) to nearest live ST0202R08 (INLINE, XLINE) (step=2 grid)."""
    mat = np.array([[_DX_DIL, _DX_DXL], [_DY_DIL, _DY_DXL]], dtype=np.float64)
    rhs = np.array([utm_x - _X0, utm_y - _Y0], dtype=np.float64)
    dil, dxl = np.linalg.solve(mat, rhs)
    il_raw = _IL0 + float(dil)
    xl_raw = _XL0 + float(dxl)
    # Snap to every-2nd live grid (odd inlines 9985..10369, even xlines 1932..2536)
    il = int(round((il_raw - 9985.0) / 2.0) * 2 + 9985)
    xl = int(round((xl_raw - 1932.0) / 2.0) * 2 + 1932)
    il = max(9985, min(10369, il))
    xl = max(1932, min(2536, xl))
    return il, xl


def _http_range(session: requests.Session, url: str, start: int, end: int) -> bytes:
    resp = session.get(url, headers={"Range": f"bytes={start}-{end}"}, timeout=60)
    resp.raise_for_status()
    return resp.content


def _read_trace_key(session: requests.Session, url: str, trace_idx: int, stride: int) -> tuple[int, int, int, int, int]:
    """Read (INLINE, XLINE, OFFSET, CDPX, CDPY) for a single trace index."""
    base = 3600 + trace_idx * stride
    hdr = _http_range(session, url, base, base + 239)
    offset = struct.unpack(">i", hdr[36:40])[0]
    cdpx = struct.unpack(">i", hdr[180:184])[0]
    cdpy = struct.unpack(">i", hdr[184:188])[0]
    il = struct.unpack(">i", hdr[188:192])[0]
    xl = struct.unpack(">i", hdr[192:196])[0]
    return il, xl, offset, cdpx, cdpy


def _lower_bound(
    session: requests.Session,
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
            il, xl, _, _, _ = _read_trace_key(session, url, mid, stride)
            cache[mid] = (il, xl)
        if cache[mid] < target_key:
            lo = mid + 1
        else:
            hi = mid
    return lo


def extract_well_supergather_from_s3(
    out_segy: Path,
    target_il: int,
    target_xl: int,
    half_width_bins: int = 2,
    s3_url: str = DEFAULT_S3_URL,
) -> dict[str, int | str]:
    """Binary-search S3 SEG-Y and write a local valid SEG-Y containing [il +- 2*hw, xl +- 2*hw]."""
    session = requests.Session()
    head = session.head(s3_url, timeout=30)
    head.raise_for_status()
    total_bytes = int(head.headers["Content-Length"])

    hdr_3600 = _http_range(session, s3_url, 0, 3599)
    dt_us = struct.unpack(">h", hdr_3600[3216:3218])[0]
    ns = struct.unpack(">h", hdr_3600[3220:3222])[0]
    fmt = struct.unpack(">h", hdr_3600[3224:3226])[0]
    stride = 240 + ns * 4
    n_traces = (total_bytes - 3600) // stride

    print(
        f"[S3 SEG-Y] size={total_bytes/1e9:.2f} GB | dt={dt_us/1000:.1f} ms | ns={ns} | "
        f"fmt={fmt} | stride={stride} B | total_traces={n_traces:,}"
    )

    # Verify ascending (IL, XL) order at endpoints
    k_first = _read_trace_key(session, s3_url, 0, stride)
    k_last = _read_trace_key(session, s3_url, n_traces - 1, stride)
    print(f"[S3 SEG-Y] First trace: IL={k_first[0]}, XL={k_first[1]}, off={k_first[2]} | Last: IL={k_last[0]}, XL={k_last[1]}")
    if (k_first[0], k_first[1]) > (k_last[0], k_last[1]):
        raise RuntimeError("SEG-Y traces are not sorted in ascending (INLINE, XLINE) order.")

    il_list = [target_il + 2 * d for d in range(-half_width_bins, half_width_bins + 1)]
    xl_min = target_xl - 2 * half_width_bins
    xl_max = target_xl + 2 * half_width_bins

    cache: dict[int, tuple[int, int]] = {
        0: (k_first[0], k_first[1]),
        n_traces - 1: (k_last[0], k_last[1]),
    }

    out_segy.parent.mkdir(parents=True, exist_ok=True)
    extracted_traces = 0
    matched_cdps: set[tuple[int, int]] = set()
    offsets_seen: set[int] = set()

    with out_segy.open("wb") as fout:
        fout.write(hdr_3600)
        for il in il_list:
            i_start = _lower_bound(session, s3_url, n_traces, stride, (il, xl_min), cache)
            i_end = _lower_bound(session, s3_url, n_traces, stride, (il, xl_max + 1), cache)
            count = i_end - i_start
            if count <= 0:
                print(f"  IL={il}: 0 traces in XL=[{xl_min}, {xl_max}]")
                continue
            byte_start = 3600 + i_start * stride
            byte_end = 3600 + i_end * stride - 1
            print(f"  IL={il}: downloading {count} traces ({(byte_end - byte_start + 1)/1e6:.2f} MB)...")
            chunk = _http_range(session, s3_url, byte_start, byte_end)
            # Filter strictly inside (il, [xl_min, xl_max]) just in case of sparse gaps
            for k in range(count):
                rec = chunk[k * stride : (k + 1) * stride]
                tr_il = struct.unpack(">i", rec[188:192])[0]
                tr_xl = struct.unpack(">i", rec[192:196])[0]
                tr_off = struct.unpack(">i", rec[36:40])[0]
                if tr_il == il and xl_min <= tr_xl <= xl_max:
                    fout.write(rec)
                    extracted_traces += 1
                    matched_cdps.add((tr_il, tr_xl))
                    offsets_seen.add(tr_off)

    print(
        f"[DONE] Wrote {extracted_traces} traces ({len(matched_cdps)} CDPs, "
        f"{len(offsets_seen)} unique offsets [{min(offsets_seen) if offsets_seen else 0}..{max(offsets_seen) if offsets_seen else 0} m]) "
        f"-> {out_segy} ({out_segy.stat().st_size / 1e6:.2f} MB)"
    )
    return {
        "out_segy": str(out_segy),
        "target_il": target_il,
        "target_xl": target_xl,
        "extracted_traces": extracted_traces,
        "n_cdps": len(matched_cdps),
        "n_offsets": len(offsets_seen),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract well-adjacent CIP supergather from Volve OSDU S3 SEG-Y.")
    parser.add_argument("--out", type=Path, required=True, help="Output local SEG-Y file path")
    parser.add_argument("--utm-x", type=float, default=None, help="Target ED50 UTM Easting (m)")
    parser.add_argument("--utm-y", type=float, default=None, help="Target ED50 UTM Northing (m)")
    parser.add_argument("--inline", type=int, default=None, help="Explicit ST0202R08 INLINE (odd, 9985..10369)")
    parser.add_argument("--xline", type=int, default=None, help="Explicit ST0202R08 XLINE (even, 1932..2536)")
    parser.add_argument("--half-width", type=int, default=2, help="Supergather half-width in live bins (2 -> 5x5)")
    parser.add_argument("--url", type=str, default=DEFAULT_S3_URL, help="S3 HTTPS URL")
    args = parser.parse_args()

    if args.inline is not None and args.xline is not None:
        il, xl = args.inline, args.xline
    elif args.utm_x is not None and args.utm_y is not None:
        il, xl = utm_to_st0202_il_xl(args.utm_x, args.utm_y)
        print(f"Mapped UTM ({args.utm_x:.1f}, {args.utm_y:.1f}) -> ST0202R08 (IL={il}, XL={xl})")
    else:
        raise SystemExit("Provide either (--utm-x, --utm-y) or (--inline, --xline).")

    extract_well_supergather_from_s3(args.out, il, xl, half_width_bins=args.half_width, s3_url=args.url)


if __name__ == "__main__":
    main()
