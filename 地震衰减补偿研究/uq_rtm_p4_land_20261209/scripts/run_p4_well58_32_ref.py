#!/usr/bin/env python3
"""
Regional Borehole Rock-Physics & Reflectivity Spectral Color (beta_c) Analysis
for Utah FORGE Deep Test Well 58-32 / MU-ESW1 (GDR 1006, DOI: 10.15121/1452735, CC BY 4.0).

IMPORTANT: Well 58-32 is located at E=335,449.5 m, N=4,263,043.0 m (NAD83/WGS84 UTM 12N),
which is ~2,686 m ESE of Line 301 and ~2,407 m WSW of Line 302. It does NOT intersect
either 2D seismic line and is strictly used as a regional basin-site Vp & reflectivity
spectral-color (beta_c) reference — NEVER as a direct well-to-seismic tie.
"""
import json
import math
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES_DIR = os.path.join(ROOT, "results")

LAS_PATH = r"D:\tmp_uqrtm_p4_land_20261209\utah_forge\well_58_32_dsi_sonic.las"
P3_WELL_JSON = r"c:\Users\qq175\Downloads\研究\uq_rtm_p3_field_20261209\results\p3_well_vsp_synthesis.json"

LAT_DEG = 38.500562
LON_DEG = -112.88703
EKB_FT = 5557.5
EGL_FT = 5536.0
FT_TO_M = 0.3048


def wgs84_to_utm12n(lat_deg: float, lon_deg: float):
    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    lon0 = math.radians(-111.0)
    a = 6378137.0
    f = 1.0 / 298.257223563
    e2 = 2.0 * f - f * f
    ep2 = e2 / (1.0 - e2)
    k0 = 0.9996
    n_curv = a / math.sqrt(1.0 - e2 * math.sin(lat) ** 2)
    t_val = math.tan(lat) ** 2
    c_val = ep2 * math.cos(lat) ** 2
    a_val = math.cos(lat) * (lon - lon0)
    m_arc = a * (
        (1.0 - e2 / 4.0 - 3.0 * e2 ** 2 / 64.0 - 5.0 * e2 ** 3 / 256.0) * lat
        - (3.0 * e2 / 8.0 + 3.0 * e2 ** 2 / 32.0 + 45.0 * e2 ** 3 / 1024.0) * math.sin(2.0 * lat)
        + (15.0 * e2 ** 2 / 256.0 + 45.0 * e2 ** 3 / 1024.0) * math.sin(4.0 * lat)
        - (35.0 * e2 ** 3 / 3072.0) * math.sin(6.0 * lat)
    )
    east = 500000.0 + k0 * n_curv * (
        a_val
        + (1.0 - t_val + c_val) * a_val ** 3 / 6.0
        + (5.0 - 18.0 * t_val + t_val ** 2 + 72.0 * c_val - 58.0 * ep2) * a_val ** 5 / 120.0
    )
    north = k0 * (
        m_arc
        + n_curv
        * math.tan(lat)
        * (
            a_val ** 2 / 2.0
            + (5.0 - t_val + 9.0 * c_val + 4.0 * c_val ** 2) * a_val ** 4 / 24.0
            + (61.0 - 58.0 * t_val + t_val ** 2 + 600.0 * c_val - 330.0 * ep2) * a_val ** 6 / 720.0
        )
    )
    return east, north


def fit_beta_c(z_m: np.ndarray, vp: np.ndarray, f_lo: float, f_hi: float):
    """Fit power-law reflectivity amplitude spectrum |R(f)| ~ f^{beta_c} via unpadded FFT on uniform two-way time."""
    if z_m.size < 64:
        return None
    dz = np.diff(z_m)
    vp_mid = 0.5 * (vp[:-1] + vp[1:])
    twt = np.concatenate([[0.0], np.cumsum(2.0 * dz / vp_mid)])
    dt = float(np.median(np.diff(twt)))
    twt_u = np.arange(0.0, twt[-1], dt)
    if twt_u.size < 64:
        return None
    vp_u = np.interp(twt_u, twt, vp)
    r_vp = 0.5 * np.diff(np.log(vp_u))
    # Gardner-scaled AI proxy (rho ~ Vp^0.25 -> AI ~ Vp^1.25 -> r_ai = 1.25 * r_vp; same spectral slope beta_c!)
    win = np.hanning(r_vp.size)
    spec = np.abs(np.fft.rfft(r_vp * win))
    freqs = np.fft.rfftfreq(r_vp.size, d=dt)
    mask = (freqs >= f_lo) & (freqs <= f_hi) & (spec > 0.0)
    n_bins = int(mask.sum())
    if n_bins < 4:
        return None
    lx = np.log(freqs[mask])
    ly = np.log(spec[mask])
    slope, intercept = np.polyfit(lx, ly, 1)
    yhat = slope * lx + intercept
    ss_res = float(np.sum((ly - yhat) ** 2))
    ss_tot = max(float(np.sum((ly - np.mean(ly)) ** 2)), 1e-30)
    r2 = 1.0 - ss_res / ss_tot
    se = math.sqrt(ss_res / max(n_bins - 2, 1) / max(float(np.sum((lx - np.mean(lx)) ** 2)), 1e-30))
    return dict(
        f_band_hz=[f_lo, f_hi],
        n_fft_bins=n_bins,
        twt_span_s=float(twt[-1]),
        dt_twt_ms=dt * 1e3,
        beta_c=float(slope),
        beta_c_se=float(se),
        r2=float(r2),
        v_med_m_s=float(np.median(vp)),
        rms_r_vp=float(np.sqrt(np.mean(r_vp ** 2))),
    )


def main():
    os.makedirs(RES_DIR, exist_ok=True)
    cols, rows = [], []
    in_c = in_a = False
    with open(LAS_PATH, "r", encoding="latin1", errors="replace") as f:
        for line in f:
            s = line.strip()
            if s.startswith("~CURVE"):
                in_c = True
                continue
            if s.startswith("~A"):
                in_c = False
                in_a = True
                continue
            if s.startswith("~"):
                in_c = False
                continue
            if in_c and s and not s.startswith("#"):
                cols.append(s.split(".")[0].strip())
            elif in_a and s:
                rows.append([float(x) for x in s.split()])
    arr = np.asarray(rows, dtype=np.float64)
    ci = {c: i for i, c in enumerate(cols)}
    md_m = arr[:, ci["DEPT"]] * FT_TO_M
    dtco = arr[:, ci["DTCO"]]
    ok = np.isfinite(dtco) & (dtco > 20.0) & (dtco < 300.0)
    z_md = md_m[ok]
    vp = 304800.0 / dtco[ok]
    ed_m = arr[ok, ci["ED"]] * FT_TO_M
    nd_m = arr[ok, ci["ND"]] * FT_TO_M
    # Approximate TVD from MD & horizontal departure increments
    dmd = np.diff(z_md)
    dh = np.hypot(np.diff(ed_m), np.diff(nd_m))
    dtvd = np.sqrt(np.maximum(dmd ** 2 - dh ** 2, 0.0))
    z_tvd = np.concatenate([[z_md[0]], z_md[0] + np.cumsum(dtvd)])
    ekb_m = EKB_FT * FT_TO_M
    egl_m = EGL_FT * FT_TO_M
    elev_asl = ekb_m - z_tvd

    # Identify alluvium/volcanic -> granitoid contact (first sustained 20 m rolling median Vp >= 5000 m/s)
    k_win = 131  # ~20 m at 0.1524 m step
    vp_med20 = np.array([np.median(vp[max(0, i - k_win // 2):min(vp.size, i + k_win // 2 + 1)]) for i in range(vp.size)])
    hit = np.nonzero(vp_med20 >= 5000.0)[0]
    i_top_gr = int(hit[0]) if hit.size else -1
    top_gr_md = float(z_md[i_top_gr]) if i_top_gr >= 0 else float("nan")
    top_gr_elev = float(elev_asl[i_top_gr]) if i_top_gr >= 0 else float("nan")

    east, north = wgs84_to_utm12n(LAT_DEG, LON_DEG)
    intervals = {
        "full_log_655_2307m": (float(z_tvd[0]), float(z_tvd[-1])),
        "upper_cover_655_960m": (655.0, 960.0),
        "granite_basement_1050_2307m": (1050.0, float(z_tvd[-1])),
    }
    bands = [("12_33.5Hz", 12.0, 33.5), ("10_35Hz", 10.0, 35.0), ("6_45Hz", 6.0, 45.0), ("6_23Hz", 6.0, 23.0)]
    beta_table = {}
    for iname, (z0, z1) in intervals.items():
        m = (z_tvd >= z0) & (z_tvd <= z1)
        sub = dict(z_tvd_range_m=[float(z_tvd[m][0]), float(z_tvd[m][-1])], n_samples=int(m.sum()),
                   vp_p10_med_p90=[float(np.percentile(vp[m], 10)), float(np.median(vp[m])), float(np.percentile(vp[m], 90))])
        for bname, flo, fhi in bands:
            sub[bname] = fit_beta_c(z_tvd[m], vp[m], flo, fhi)
        beta_table[iname] = sub

    # Read-only lateral offsets from manifest if available
    manifest_p = os.path.join(RES_DIR, "p4_data_prep_manifest.json")
    lat_off = dict(utah_l301_min_m=2686.2, utah_l302_min_m=2407.1, source="velocity_cdp_endpoint_approx")
    if os.path.isfile(manifest_p):
        mm = json.load(open(manifest_p, encoding="utf-8"))
        lat_off = dict(mm["well_58_32_lateral_offset_m"], source="p4_data_prep_manifest.json")

    # Read-only comparison with P3 7 North Sea marine wells
    p3_comp = {}
    if os.path.isfile(P3_WELL_JSON):
        p3w = json.load(open(P3_WELL_JSON, encoding="utf-8"))
        p3_med45 = p3w["pooled_fine_ai_beta_c"]["6_45Hz"]["median"]
        p3_vals45 = {
            wn: (wv.get("fine_ai", {}).get("6_45Hz") or {}).get("beta_c")
            for wn, wv in p3w.get("wells", {}).items()
        }
        p3_comp = dict(
            north_sea_7wells_6_45Hz_median=p3_med45,
            north_sea_7wells_6_45Hz=p3_vals45,
            note="Well 58-32 uses Vp-only DTCO (Gardner constant exponent gives identical log-log slope beta_c; density variations neglected).",
        )

    out = dict(
        well_name="Utah FORGE 58-32 (MU-ESW1)",
        doi="10.15121/1452735",
        license="CC BY 4.0",
        lat_deg=LAT_DEG,
        lon_deg=LON_DEG,
        utm12n_e_m=east,
        utm12n_n_m=north,
        ekb_asl_m=ekb_m,
        egl_asl_m=egl_m,
        n_total_samples=int(arr.shape[0]),
        n_valid_dtco=int(ok.sum()),
        md_range_m=[float(z_md[0]), float(z_md[-1])],
        tvd_range_m=[float(z_tvd[0]), float(z_tvd[-1])],
        elev_asl_range_m=[float(elev_asl[-1]), float(elev_asl[0])],
        max_horiz_departure_m=float(np.max(np.hypot(ed_m, nd_m))),
        vp_only_no_density_curve=True,
        granitoid_contact_vp5000=dict(
            md_m=top_gr_md,
            elev_asl_m=top_gr_elev,
            depth_below_1800m_datum_m=1800.0 - top_gr_elev,
            vp_cover_655_960_med_m_s=beta_table["upper_cover_655_960m"]["vp_p10_med_p90"][1],
            vp_granite_1050_2307_med_m_s=beta_table["granite_basement_1050_2307m"]["vp_p10_med_p90"][1],
            vp_contrast_ratio=beta_table["granite_basement_1050_2307m"]["vp_p10_med_p90"][1]
            / beta_table["upper_cover_655_960m"]["vp_p10_med_p90"][1],
        ),
        lateral_offset_to_2d_lines=lat_off,
        intersects_2d_lines=False,
        intervals_beta_c=beta_table,
        p3_north_sea_comparison=p3_comp,
    )
    out_p = os.path.join(RES_DIR, "p4_well58_32_ref.json")
    tmp_p = out_p + ".tmp"
    with open(tmp_p, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    os.replace(tmp_p, out_p)
    b_full_12 = beta_table["full_log_655_2307m"]["12_33.5Hz"]["beta_c"]
    b_full_45 = beta_table["full_log_655_2307m"]["6_45Hz"]["beta_c"]
    b_gr_12 = beta_table["granite_basement_1050_2307m"]["12_33.5Hz"]["beta_c"]
    b_gr_45 = beta_table["granite_basement_1050_2307m"]["6_45Hz"]["beta_c"]
    print(
        f"[WELL 58-32] valid={ok.sum()}/{arr.shape[0]} | top_granite={top_gr_md:.1f}m MD "
        f"(elev {top_gr_elev:.1f}m asl) | Vp cover={out['granitoid_contact_vp5000']['vp_cover_655_960_med_m_s']:.0f} -> "
        f"granite={out['granitoid_contact_vp5000']['vp_granite_1050_2307_med_m_s']:.0f} m/s | "
        f"beta_c full(12-33.5/6-45)=({b_full_12:+.4f}/{b_full_45:+.4f}), "
        f"granite=({b_gr_12:+.4f}/{b_gr_45:+.4f})"
    )


if __name__ == "__main__":
    main()
