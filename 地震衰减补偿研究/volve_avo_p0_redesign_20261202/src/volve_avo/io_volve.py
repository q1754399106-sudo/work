"""Equinor Volve LAS well-log, directional survey, VSP, and prestack SEG-Y loaders + regional CMP pooling."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


DT_MNEMONICS = ("DT", "DTC", "DT4P", "DTCO", "AC")
DTS_MNEMONICS = ("DTS", "DT4S", "DTSM", "DTSH")
RHOB_MNEMONICS = ("RHOB", "RHOZ", "DEN", "ZDEN")


@dataclass
class WellLogData:
    well_name: str
    depth_tvdss_m: np.ndarray
    vp_ms: np.ndarray
    vs_ms: np.ndarray
    rho_kgm3: np.ndarray
    has_measured_dts: bool = True
    dt_mnemonic: str = "DT"
    dts_mnemonic: str = "DTS"
    rho_mnemonic: str = "RHOB"
    target_xy_m: tuple[float, float] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class TimeDepthTable:
    tvdss_m: np.ndarray
    twt_s: np.ndarray

    def depth_to_twt(self, depth_m: np.ndarray | float) -> np.ndarray:
        order = np.argsort(self.tvdss_m)
        return np.interp(depth_m, self.tvdss_m[order], self.twt_s[order])

    def twt_to_depth(self, twt_s: np.ndarray | float) -> np.ndarray:
        order = np.argsort(self.twt_s)
        return np.interp(twt_s, self.twt_s[order], self.tvdss_m[order])


@dataclass
class VspQProfile:
    twt_s: np.ndarray
    q_vsp: np.ndarray

    def interpolate(self, t_s: np.ndarray) -> np.ndarray:
        order = np.argsort(self.twt_s)
        return np.interp(t_s, self.twt_s[order], self.q_vsp[order])


@dataclass
class GatherData:
    traces: np.ndarray  # shape (n_time, n_angles_or_offsets)
    t_s: np.ndarray
    angles_deg: np.ndarray | None = None
    offsets_m: np.ndarray | None = None
    single_cdp_traces: np.ndarray | None = None
    inline: int | None = None
    crossline: int | None = None
    ebcdic_header: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RegionalCmpGather:
    inline: int
    crossline: int
    cdpx_m: float
    cdpy_m: float
    offsets_m: np.ndarray
    traces: np.ndarray  # shape (n_time, n_offsets)


@dataclass
class RegionalCmpPool:
    t_s: np.ndarray
    cmps: list[RegionalCmpGather]
    spatial_aperture_m: float
    source_files: list[str]
    is_regional_transect: bool
    metadata: dict[str, Any] = field(default_factory=dict)


def _find_curve(las: Any, candidates: tuple[str, ...]) -> tuple[str | None, Any | None]:
    names_upper = {c.mnemonic.upper(): c for c in las.curves}
    for cand in candidates:
        if cand in names_upper:
            return cand, names_upper[cand]
    return None, None


def _sonic_to_velocity_ms(values: np.ndarray, unit: str) -> np.ndarray:
    u = (unit or "").strip().lower().replace(" ", "")
    valid = np.where((values > 0) & np.isfinite(values), values, np.nan)
    med = float(np.nanmedian(valid))
    if "us/ft" in u or "us/f" in u or ("ft" in u and "m" not in u):
        return 304800.0 / valid
    if "us/m" in u:
        return 1_000_000.0 / valid
    if med < 220.0:
        return 304800.0 / valid
    return 1_000_000.0 / valid


def _density_to_kgm3(values: np.ndarray, unit: str) -> np.ndarray:
    valid = np.where((values > 0) & np.isfinite(values), values, np.nan)
    med = float(np.nanmedian(valid))
    u = (unit or "").strip().lower()
    if "kg" in u or med > 100.0:
        return valid
    return valid * 1000.0


def load_two_column_csv(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Load a 2-column numeric CSV (with or without header)."""
    col0: list[float] = []
    col1: list[float] = []
    with Path(path).open("r", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) < 2:
                continue
            try:
                v0, v1 = float(row[0].strip()), float(row[1].strip())
            except ValueError:
                continue
            col0.append(v0)
            col1.append(v1)
    if not col0:
        raise ValueError(f"No numeric 2-column rows found in {path}")
    return np.asarray(col0, dtype=np.float64), np.asarray(col1, dtype=np.float64)


def load_time_depth_csv(path: str | Path) -> TimeDepthTable:
    tvdss_m, twt_s = load_two_column_csv(path)
    if float(np.nanmedian(twt_s)) > 20.0:
        twt_s = twt_s / 1000.0
    return TimeDepthTable(tvdss_m=tvdss_m, twt_s=twt_s)


def load_vsp_q_csv(path: str | Path) -> VspQProfile:
    twt_s, q_vals = load_two_column_csv(path)
    if float(np.nanmedian(twt_s)) > 20.0:
        twt_s = twt_s / 1000.0
    return VspQProfile(twt_s=twt_s, q_vsp=q_vals)


def load_directional_survey_csv(path: str | Path) -> dict[str, np.ndarray]:
    """Load directional survey CSV containing at least md_m and tvdss_m (optional x_m, y_m)."""
    with Path(path).open("r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    if not rows:
        raise ValueError(f"Empty directional survey CSV: {path}")
    cols: dict[str, list[float]] = {k.strip().lower(): [] for k in rows[0].keys() if k}
    for row in rows:
        for k, v in row.items():
            if not k:
                continue
            try:
                cols[k.strip().lower()].append(float(v))
            except (TypeError, ValueError):
                cols[k.strip().lower()].append(np.nan)
    return {k: np.asarray(v, dtype=np.float64) for k, v in cols.items()}


def load_volve_las(
    las_path: str | Path,
    survey_csv: str | Path | None = None,
    target_tvdss_range_m: tuple[float, float] | None = None,
) -> WellLogData:
    """Load Volve LAS file with automatic unit conversion and optional MD->TVDSS trajectory projection."""
    import lasio

    las = lasio.read(str(las_path))
    depth_raw = np.asarray(las.index, dtype=np.float64)
    dt_name, dt_curve = _find_curve(las, DT_MNEMONICS)
    dts_name, dts_curve = _find_curve(las, DTS_MNEMONICS)
    rho_name, rho_curve = _find_curve(las, RHOB_MNEMONICS)

    if dt_curve is None or rho_curve is None:
        raise ValueError(f"LAS file {las_path} is missing required DT ({dt_name}) or RHOB ({rho_name}) curves.")
    if dts_curve is None:
        raise ValueError(
            f"LAS file {las_path} lacks measured dipole shear curve (DTS/DT4S/DTSM)."
        )

    vp = _sonic_to_velocity_ms(np.asarray(dt_curve.data, dtype=np.float64), getattr(dt_curve, "unit", ""))
    vs = _sonic_to_velocity_ms(np.asarray(dts_curve.data, dtype=np.float64), getattr(dts_curve, "unit", ""))
    rho = _density_to_kgm3(np.asarray(rho_curve.data, dtype=np.float64), getattr(rho_curve, "unit", ""))

    target_xy: tuple[float, float] | None = None
    if survey_csv and Path(survey_csv).exists():
        surv = load_directional_survey_csv(survey_csv)
        md_key = next((k for k in ("md_m", "md", "dept") if k in surv), None)
        tvd_key = next((k for k in ("tvdss_m", "tvdss", "tvd_m", "tvd") if k in surv), None)
        if md_key and tvd_key:
            order = np.argsort(surv[md_key])
            depth_tvdss = np.interp(depth_raw, surv[md_key][order], surv[tvd_key][order])
        else:
            depth_tvdss = depth_raw
        x_key = next((k for k in ("x_m", "x", "easting") if k in surv), None)
        y_key = next((k for k in ("y_m", "y", "northing") if k in surv), None)
        if x_key and y_key and tvd_key:
            tvd_s = surv[tvd_key]
            if target_tvdss_range_m is not None:
                m = (tvd_s >= target_tvdss_range_m[0]) & (tvd_s <= target_tvdss_range_m[1])
            else:
                m = np.isfinite(tvd_s)
            if np.any(m):
                target_xy = (float(np.nanmean(surv[x_key][m])), float(np.nanmean(surv[y_key][m])))
    else:
        depth_tvdss = depth_raw

    valid = np.isfinite(depth_tvdss) & np.isfinite(vp) & np.isfinite(vs) & np.isfinite(rho)
    valid &= (vp > 1200.0) & (vs > 500.0) & (vp > vs * 1.2) & (rho > 1000.0)
    if np.sum(valid) < 20:
        raise ValueError(f"Insufficient valid (Vp, Vs, RHOB) samples in {las_path}: {int(np.sum(valid))}")

    order = np.argsort(depth_tvdss[valid])
    well_name = str(las.well.WELL.value).strip() if "WELL" in las.well else Path(las_path).stem
    return WellLogData(
        well_name=well_name,
        depth_tvdss_m=depth_tvdss[valid][order],
        vp_ms=vp[valid][order],
        vs_ms=vs[valid][order],
        rho_kgm3=rho[valid][order],
        has_measured_dts=True,
        dt_mnemonic=str(dt_name),
        dts_mnemonic=str(dts_name),
        rho_mnemonic=str(rho_name),
        target_xy_m=target_xy,
        metadata={"las_path": str(las_path)},
    )


def load_volve_segy_well_gather(
    segy_path: str | Path,
    target_inline: int | None = None,
    target_xline: int | None = None,
    target_xy_m: tuple[float, float] | None = None,
    half_width: int = 4,
) -> GatherData:
    """Extract well-adjacent prestack supergather and single-CDP gather from a Volve SEG-Y file.

    Note on ST0202R08 step-2 grid: live inlines and crosslines step by 2, so a 5x5 CDP supergather
    requires half_width=4 (|IL - IL0| <= 4 and |XL - XL0| <= 4 selects all 25 CDPs, whereas
    half_width=2 only selected 3x3 = 9 CDPs in the legacy codebase).
    """
    import segyio

    with segyio.open(str(segy_path), "r", ignore_geometry=True) as f:
        ebcdic = segyio.tools.wrap(f.text[0]) if f.text else ""
        t_s = np.asarray(f.samples, dtype=np.float64) / 1000.0
        n_traces = f.tracecount

        inlines = np.empty(n_traces, dtype=np.int64)
        xlines = np.empty(n_traces, dtype=np.int64)
        offsets = np.empty(n_traces, dtype=np.float64)
        cdpx = np.empty(n_traces, dtype=np.float64)
        cdpy = np.empty(n_traces, dtype=np.float64)

        for i in range(n_traces):
            h = f.header[i]
            inlines[i] = h[segyio.TraceField.INLINE_3D]
            xlines[i] = h[segyio.TraceField.CROSSLINE_3D]
            offsets[i] = h[segyio.TraceField.offset]
            scale = h[segyio.TraceField.SourceGroupScalar]
            factor = float(scale) if scale > 0 else (1.0 / abs(scale) if scale < 0 else 1.0)
            cdpx[i] = h[segyio.TraceField.CDP_X] * factor
            cdpy[i] = h[segyio.TraceField.CDP_Y] * factor

        if target_inline is None or target_xline is None:
            if target_xy_m is None:
                raise ValueError("Provide either (target_inline, target_xline) or target_xy_m.")
            dist2 = (cdpx - target_xy_m[0]) ** 2 + (cdpy - target_xy_m[1]) ** 2
            nearest = int(np.argmin(dist2))
            target_inline = int(inlines[nearest])
            target_xline = int(xlines[nearest])

        super_mask = (np.abs(inlines - target_inline) <= half_width) & (
            np.abs(xlines - target_xline) <= half_width
        )
        single_mask = (inlines == target_inline) & (xlines == target_xline)
        if not np.any(super_mask):
            raise ValueError(f"No traces found around IL={target_inline}, XL={target_xline} in {segy_path}")

        super_cdps = sorted(set(zip(inlines[super_mask].tolist(), xlines[super_mask].tolist())))
        super_ils = sorted(set(inlines[super_mask].tolist()))
        super_xls = sorted(set(xlines[super_mask].tolist()))
        il_step = int(np.min(np.diff(super_ils))) if len(super_ils) >= 2 else 0
        xl_step = int(np.min(np.diff(super_xls))) if len(super_xls) >= 2 else 0

        def _stack_by_offset(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            idxs = np.flatnonzero(mask)
            offs = offsets[idxs]
            uniq_offs = np.unique(offs)
            out = np.zeros((len(t_s), len(uniq_offs)), dtype=np.float64)
            for j, uo in enumerate(uniq_offs):
                sub = idxs[offs == uo]
                stack = np.mean([np.asarray(f.trace[int(k)], dtype=np.float64) for k in sub], axis=0)
                out[:, j] = stack
            return out, uniq_offs

        super_traces, super_offs = _stack_by_offset(super_mask)
        single_traces: np.ndarray | None = None
        if np.any(single_mask):
            st_raw, st_offs = _stack_by_offset(single_mask)
            if len(st_offs) == len(super_offs) and np.allclose(st_offs, super_offs):
                single_traces = st_raw
            else:
                # Interpolate single-CDP offsets onto supergather offset axis if trace count differs slightly
                single_interp = np.zeros((len(t_s), len(super_offs)), dtype=np.float64)
                for row_i in range(len(t_s)):
                    single_interp[row_i, :] = np.interp(super_offs, st_offs, st_raw[row_i, :], left=0.0, right=0.0)
                single_traces = single_interp

    return GatherData(
        traces=super_traces,
        t_s=t_s,
        offsets_m=super_offs,
        angles_deg=None,
        single_cdp_traces=single_traces,
        inline=target_inline,
        crossline=target_xline,
        ebcdic_header=ebcdic,
        metadata={
            "segy_path": str(segy_path),
            "supergather_half_width": int(half_width),
            "n_cdps_supergather": len(super_cdps),
            "n_traces_supergather": int(np.sum(super_mask)),
            "n_inlines_supergather": len(super_ils),
            "n_xlines_supergather": len(super_xls),
            "cdp_step_detected": [il_step, xl_step],
        },
    )


def load_volve_regional_cmp_pool(
    segy_paths: list[str | Path],
    is_regional_transect: bool = True,
) -> RegionalCmpPool:
    """Load individual prestack CMP gathers from one or more SEG-Y files for multi-CMP CW-BOSR pooling.

    Deduplicates by (INLINE_3D, CROSSLINE_3D) so overlapping files never double-count a CMP.
    """
    import segyio

    t_s_ref: np.ndarray | None = None
    seen_cdps: set[tuple[int, int]] = set()
    cmps: list[RegionalCmpGather] = []
    source_files: list[str] = []

    for sp in segy_paths:
        p = Path(sp)
        if not p.exists():
            continue
        source_files.append(str(p))
        with segyio.open(str(p), "r", ignore_geometry=True) as f:
            t_s = np.asarray(f.samples, dtype=np.float64) / 1000.0
            if t_s_ref is None:
                t_s_ref = t_s
            elif len(t_s) != len(t_s_ref) or not np.allclose(t_s, t_s_ref, atol=1e-6):
                raise ValueError(f"Mismatched time axis in regional SEG-Y {p}")

            groups: dict[tuple[int, int], list[tuple[int, float, float, float]]] = {}
            for i in range(f.tracecount):
                h = f.header[i]
                il = int(h[segyio.TraceField.INLINE_3D])
                xl = int(h[segyio.TraceField.CROSSLINE_3D])
                key = (il, xl)
                if key in seen_cdps:
                    continue
                off = float(h[segyio.TraceField.offset])
                scale = h[segyio.TraceField.SourceGroupScalar]
                factor = float(scale) if scale > 0 else (1.0 / abs(scale) if scale < 0 else 1.0)
                cx = float(h[segyio.TraceField.CDP_X]) * factor
                cy = float(h[segyio.TraceField.CDP_Y]) * factor
                groups.setdefault(key, []).append((i, off, cx, cy))

            for (il, xl), items in sorted(groups.items()):
                seen_cdps.add((il, xl))
                offs_raw = np.array([it[1] for it in items], dtype=np.float64)
                uniq_offs = np.unique(offs_raw)
                if len(uniq_offs) < 10:
                    continue
                traces = np.zeros((len(t_s), len(uniq_offs)), dtype=np.float64)
                for j, uo in enumerate(uniq_offs):
                    tr_idxs = [it[0] for it in items if it[1] == uo]
                    traces[:, j] = np.mean([np.asarray(f.trace[k], dtype=np.float64) for k in tr_idxs], axis=0)
                cx_med = float(np.median([it[2] for it in items]))
                cy_med = float(np.median([it[3] for it in items]))
                cmps.append(
                    RegionalCmpGather(
                        inline=il,
                        crossline=xl,
                        cdpx_m=cx_med,
                        cdpy_m=cy_med,
                        offsets_m=uniq_offs,
                        traces=traces,
                    )
                )

    if t_s_ref is None or not cmps:
        raise ValueError(f"No valid regional CMP gathers loaded from {segy_paths}")

    coords = np.array([[c.cdpx_m, c.cdpy_m] for c in cmps], dtype=np.float64)
    if len(coords) >= 2:
        diff = coords[:, None, :] - coords[None, :, :]
        aperture_m = float(np.max(np.sqrt(np.sum(diff**2, axis=-1))))
    else:
        aperture_m = 0.0

    return RegionalCmpPool(
        t_s=t_s_ref,
        cmps=cmps,
        spatial_aperture_m=aperture_m,
        source_files=source_files,
        is_regional_transect=is_regional_transect,
        metadata={
            "n_cmps": len(cmps),
            "spatial_aperture_m": aperture_m,
            "is_regional_transect": is_regional_transect,
            "source_files": source_files,
        },
    )
