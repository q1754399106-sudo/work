"""Backus upscaling, exact Zoeppritz multi-layer primary forward model, 1D Kennett reflectivity check, and Protocol A/B builders."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, filtfilt

from .io_volve import TimeDepthTable, WellLogData


@dataclass
class BackusResult:
    depth_m: np.ndarray
    vp0_ms: np.ndarray
    vs0_ms: np.ndarray
    rho_kgm3: np.ndarray
    eps_thomsen: np.ndarray
    delta_thomsen: np.ndarray
    gamma_thomsen: np.ndarray
    eta_alkhalifah: np.ndarray
    window_length_m: float


def backus_average(
    depth_m: np.ndarray,
    vp_ms: np.ndarray,
    vs_ms: np.ndarray,
    rho_kgm3: np.ndarray,
    f_max_hz: float = 65.0,
    window_fraction: float = 0.12,
) -> BackusResult:
    """Compute Backus (1962) effective VTI medium upscaling and Thomsen anisotropy parameters.

    Window length L = window_fraction * (min_Vp / f_max_hz), targeting lambda_min / 10 to lambda_min / 8.
    """
    z = np.asarray(depth_m, dtype=np.float64)
    dz = float(np.median(np.diff(z)))
    vp_min = float(np.percentile(vp_ms, 5))
    lam_min = vp_min / max(f_max_hz, 1.0)
    win_m = max(window_fraction * lam_min, 3.0 * dz)
    half_n = max(int(round(0.5 * win_m / max(dz, 1e-6))), 1)
    win_len = 2 * half_n + 1

    # Smooth boxcar moving average using cumulative sums (edge-padded)
    def _mavg(arr: np.ndarray) -> np.ndarray:
        pad = np.pad(arr, (half_n, half_n), mode="edge")
        csum = np.cumsum(np.insert(pad, 0, 0.0))
        return (csum[win_len:] - csum[:-win_len]) / float(win_len)

    mu = rho_kgm3 * (vs_ms**2)
    m_mod = rho_kgm3 * (vp_ms**2)
    lam = np.maximum(m_mod - 2.0 * mu, 1e-6)

    rho_eff = _mavg(rho_kgm3)
    c33 = 1.0 / np.maximum(_mavg(1.0 / np.maximum(m_mod, 1e-6)), 1e-18)
    c44 = 1.0 / np.maximum(_mavg(1.0 / np.maximum(mu, 1e-6)), 1e-18)
    c66 = _mavg(mu)
    lam_over_m = _mavg(lam / np.maximum(m_mod, 1e-6))
    c13 = c33 * lam_over_m
    c11 = _mavg(4.0 * mu * (lam + mu) / np.maximum(m_mod, 1e-6)) + c33 * (lam_over_m**2)

    vp0 = np.sqrt(np.maximum(c33 / rho_eff, 1.0))
    vs0 = np.sqrt(np.maximum(c44 / rho_eff, 1.0))

    eps = (c11 - c33) / np.maximum(2.0 * c33, 1e-6)
    gamma = (c66 - c44) / np.maximum(2.0 * c44, 1e-6)
    denom_d = np.maximum(2.0 * c33 * (c33 - c44), 1e-6)
    delta = ((c13 + c44) ** 2 - (c33 - c44) ** 2) / denom_d
    eta = (eps - delta) / np.maximum(1.0 + 2.0 * delta, 1e-3)

    return BackusResult(
        depth_m=z,
        vp0_ms=vp0,
        vs0_ms=vs0,
        rho_kgm3=rho_eff,
        eps_thomsen=eps,
        delta_thomsen=delta,
        gamma_thomsen=gamma,
        eta_alkhalifah=eta,
        window_length_m=float(win_len * dz),
    )


def zoeppritz_scattering_blocks(
    vp1: float,
    vs1: float,
    rho1: float,
    vp2: float,
    vs2: float,
    rho2: float,
    p: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Solve exact 4x4 Aki-Richards (2002) Zoeppritz system for all 4 elastic 2x2 scattering blocks.

    Returns (R_D, T_D, T_U, R_U) in complex128 for horizontal slowness p = sin(theta1) / vp1.
    """
    a1, b1, r1 = complex(vp1), complex(vs1), complex(rho1)
    a2, b2, r2 = complex(vp2), complex(vs2), complex(rho2)
    pc = complex(p)

    st1 = pc * a1
    st2 = pc * a2
    sp1 = pc * b1
    sp2 = pc * b2

    def _cos_from_sin(s: complex) -> complex:
        c = np.sqrt(1.0 - s * s + 0j)
        return c if c.imag >= 0.0 else -c

    ct1 = _cos_from_sin(st1)
    ct2 = _cos_from_sin(st2)
    cp1 = _cos_from_sin(sp1)
    cp2 = _cos_from_sin(sp2)

    s2t1 = 2.0 * st1 * ct1
    s2t2 = 2.0 * st2 * ct2
    s2p1 = 2.0 * sp1 * cp1
    s2p2 = 2.0 * sp2 * cp2
    c2p1 = 1.0 - 2.0 * sp1 * sp1
    c2p2 = 1.0 - 2.0 * sp2 * sp2

    f3_3 = (r2 * (b2**2) * a1) / (r1 * (b1**2) * a2)
    f3_4 = (r2 * b2 * a1) / (r1 * (b1**2))
    f4_3 = (r2 * a2) / (r1 * a1)
    f4_4 = (r2 * b2) / (r1 * a1)

    m_mat = np.array(
        [
            [-st1, -cp1, st2, cp2],
            [ct1, -sp1, ct2, -sp2],
            [s2t1, (a1 / b1) * c2p1, f3_3 * s2t2, f3_4 * c2p2],
            [-c2p1, (b1 / a1) * s2p1, f4_3 * c2p2, -f4_4 * s2p2],
        ],
        dtype=np.complex128,
    )

    b_mat = np.array(
        [
            [st1, cp1, -st2, -cp2],
            [ct1, -sp1, ct2, -sp2],
            [s2t1, (a1 / b1) * c2p1, f3_3 * s2t2, f3_4 * c2p2],
            [c2p1, -(b1 / a1) * s2p1, -f4_3 * c2p2, f4_4 * s2p2],
        ],
        dtype=np.complex128,
    )

    x_sol = np.linalg.solve(m_mat, b_mat)
    r_d = x_sol[0:2, 0:2]
    t_d = x_sol[2:4, 0:2]
    t_u = x_sol[0:2, 2:4]
    r_u = x_sol[2:4, 2:4]
    return r_d, t_d, t_u, r_u


def zoeppritz_rpp(
    vp1: float,
    vs1: float,
    rho1: float,
    vp2: float,
    vs2: float,
    rho2: float,
    angles_deg: np.ndarray,
) -> np.ndarray:
    """Exact real-part PP reflection coefficient R_PP(theta) for an array of incidence angles."""
    out = np.empty(len(angles_deg), dtype=np.float64)
    for j, ang in enumerate(angles_deg):
        p = np.sin(np.radians(float(ang))) / max(float(vp1), 1.0)
        r_d, _, _, _ = zoeppritz_scattering_blocks(vp1, vs1, rho1, vp2, vs2, rho2, p)
        out[j] = float(np.real(r_d[0, 0]))
    return out


def resample_well_to_twt(
    well: WellLogData,
    td_table: TimeDepthTable,
    t_s: np.ndarray,
    f_max_hz: float = 65.0,
    backus_fraction: float = 0.12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, BackusResult]:
    """Backus-average the well logs in depth, then map Vp0, Vs0, Rho onto uniform seismic TWT grid."""
    backus = backus_average(
        well.depth_tvdss_m,
        well.vp_ms,
        well.vs_ms,
        well.rho_kgm3,
        f_max_hz=f_max_hz,
        window_fraction=backus_fraction,
    )
    twt_well = td_table.depth_to_twt(backus.depth_m)
    order = np.argsort(twt_well)
    twt_sorted = twt_well[order]
    vp_t = np.interp(t_s, twt_sorted, backus.vp0_ms[order])
    vs_t = np.interp(t_s, twt_sorted, backus.vs0_ms[order])
    rho_t = np.interp(t_s, twt_sorted, backus.rho_kgm3[order])
    return vp_t, vs_t, rho_t, backus


def build_multilayer_zoeppritz_reflectivity(
    vp_t: np.ndarray,
    vs_t: np.ndarray,
    rho_t: np.ndarray,
    angles_deg: np.ndarray,
) -> np.ndarray:
    """Compute primary-only exact multi-layer Zoeppritz PP reflectivity R_PP(t, theta)."""
    n_t = len(vp_t)
    n_a = len(angles_deg)
    refl = np.zeros((n_t, n_a), dtype=np.float64)
    for i in range(n_t - 1):
        if (
            abs(vp_t[i + 1] - vp_t[i]) < 1e-6
            and abs(vs_t[i + 1] - vs_t[i]) < 1e-6
            and abs(rho_t[i + 1] - rho_t[i]) < 1e-6
        ):
            continue
        refl[i, :] = zoeppritz_rpp(
            float(vp_t[i]),
            float(vs_t[i]),
            float(rho_t[i]),
            float(vp_t[i + 1]),
            float(vs_t[i + 1]),
            float(rho_t[i + 1]),
            angles_deg,
        )
    return refl


def convolve_reflectivity(refl: np.ndarray, wavelet: np.ndarray) -> np.ndarray:
    """Convolve each angle trace of reflectivity (n_t, n_a) with a zero-phase wavelet."""
    n_t, n_a = refl.shape
    out = np.empty_like(refl)
    for j in range(n_a):
        out[:, j] = np.convolve(refl[:, j], wavelet, mode="same")
    return out


def build_fullwave_kennett_gather(
    vp_t: np.ndarray,
    vs_t: np.ndarray,
    rho_t: np.ndarray,
    t_s: np.ndarray,
    angles_deg: np.ndarray,
    wavelet: np.ndarray,
    ref_time_s: float,
    layer_stride: int = 1,
) -> np.ndarray:
    """1D elastic full-wave Kennett invariant-imbedding reflectivity check (incl. transmission & internal multiples).

    Evaluates exact PP-PS coupled Redheffer star recursion in (omega, p) domain for constant ray
    parameter p = sin(theta) / Vp(ref_time_s), then aligns to primary NMO time for direct AVO comparison.
    """
    n_t = len(t_s)
    dt = float(t_s[1] - t_s[0])
    # Coarsen slightly for speed while preserving thin beds << wavelength
    idx = np.arange(0, n_t, max(layer_stride, 1))
    vp_l = vp_t[idx]
    vs_l = vs_t[idx]
    rho_l = rho_t[idx]
    dt_l = dt * max(layer_stride, 1)
    # Two-way vertical time per layer is dt_l -> layer thickness h = 0.5 * Vp * dt_l
    h_l = 0.5 * vp_l * dt_l
    n_layers = len(vp_l)

    ref_idx = int(np.argmin(np.abs(t_s - ref_time_s)))
    vp_ref = float(vp_t[ref_idx])

    n_fft = int(2 ** np.ceil(np.log2(max(2 * n_t, 512))))
    freqs = np.fft.rfftfreq(n_fft, d=dt)
    omegas = 2.0 * np.pi * freqs
    # Small negative imaginary frequency shift (w_c = w - i*gamma) for causal wrap-around damping
    # in numpy rfft convention X(w) = sum x(t) exp(-i w t): exp(-i w_c t) = exp(-i w t) * exp(-gamma t)
    gamma_damp = 2.0 / (n_fft * dt)
    w_complex = omegas - 1j * gamma_damp

    # Zero-phase wavelet spectrum centered at t=0
    w_pad = np.zeros(n_fft, dtype=np.float64)
    half_w = len(wavelet) // 2
    w_pad[: len(wavelet) - half_w] = wavelet[half_w:]
    if half_w > 0:
        w_pad[-half_w:] = wavelet[:half_w]
    w_spec = np.fft.rfft(w_pad)

    gather_out = np.zeros((n_t, len(angles_deg)), dtype=np.float64)
    eye2 = np.eye(2, dtype=np.complex128)
    ref_layer = min(ref_idx // max(layer_stride, 1), n_layers - 1)
    t_vert_rel = float(t_s[ref_idx] - t_s[0])

    for j, ang in enumerate(angles_deg):
        p = np.sin(np.radians(float(ang))) / max(vp_ref, 1.0)
        # Choose vertical slowness branch with Im(q) <= 0 so exp(-i w q h) decays for evanescent waves
        qa_raw = np.sqrt((1.0 / (vp_l**2) - p**2) + 0j)
        qb_raw = np.sqrt((1.0 / (vs_l**2) - p**2) + 0j)
        qa = np.where(qa_raw.imag > 0.0, -qa_raw, qa_raw)
        qb = np.where(qb_raw.imag > 0.0, -qb_raw, qb_raw)
        blocks = [
            zoeppritz_scattering_blocks(
                float(vp_l[k]),
                float(vs_l[k]),
                float(rho_l[k]),
                float(vp_l[k + 1]),
                float(vs_l[k + 1]),
                float(rho_l[k + 1]),
                p,
            )
            for k in range(n_layers - 1)
        ]

        # Vectorized Kennett invariant-imbedding recursion over ALL frequencies simultaneously
        n_f = len(w_complex)
        r00 = np.zeros(n_f, dtype=np.complex128)
        r01 = np.zeros(n_f, dtype=np.complex128)
        r10 = np.zeros(n_f, dtype=np.complex128)
        r11 = np.zeros(n_f, dtype=np.complex128)

        # Tau-p two-way intercept time to reference horizon, aligned back to zero-offset TWT index
        t_tau_ref = float(np.sum(2.0 * h_l[: max(ref_layer, 1)] * np.real(qa[: max(ref_layer, 1)])))
        shift_nmo = t_vert_rel - t_tau_ref

        for k in range(n_layers - 2, -1, -1):
            r_d, t_d, t_u, r_u = blocks[k]
            if k < n_layers - 2:
                # Causal propagation across layer k+1 (delay = +q*h -> exp(-i * w_c * q * h))
                ea = np.exp(-1j * w_complex * qa[k + 1] * h_l[k + 1])
                eb = np.exp(-1j * w_complex * qb[k + 1] * h_l[k + 1])
                rp00 = ea * ea * r00
                rp01 = ea * eb * r01
                rp10 = eb * ea * r10
                rp11 = eb * eb * r11
            else:
                rp00, rp01, rp10, rp11 = r00, r01, r10, r11

            # C = I - R_U @ R_prop (2x2 vectorized over n_f)
            ru00, ru01, ru10, ru11 = r_u[0, 0], r_u[0, 1], r_u[1, 0], r_u[1, 1]
            c00 = 1.0 - (ru00 * rp00 + ru01 * rp10)
            c01 = -(ru00 * rp01 + ru01 * rp11)
            c10 = -(ru10 * rp00 + ru11 * rp10)
            c11 = 1.0 - (ru10 * rp01 + ru11 * rp11)
            inv_det = 1.0 / (c00 * c11 - c01 * c10)
            ic00 = c11 * inv_det
            ic01 = -c01 * inv_det
            ic10 = -c10 * inv_det
            ic11 = c00 * inv_det

            # M1 = inv(C) @ T_D
            td00, td01, td10, td11 = t_d[0, 0], t_d[0, 1], t_d[1, 0], t_d[1, 1]
            m1_00 = ic00 * td00 + ic01 * td10
            m1_01 = ic00 * td01 + ic01 * td11
            m1_10 = ic10 * td00 + ic11 * td10
            m1_11 = ic10 * td01 + ic11 * td11

            # M2 = R_prop @ M1
            m2_00 = rp00 * m1_00 + rp01 * m1_10
            m2_01 = rp00 * m1_01 + rp01 * m1_11
            m2_10 = rp10 * m1_00 + rp11 * m1_10
            m2_11 = rp10 * m1_01 + rp11 * m1_11

            # R_below = R_D + T_U @ M2
            tu00, tu01, tu10, tu11 = t_u[0, 0], t_u[0, 1], t_u[1, 0], t_u[1, 1]
            r00 = r_d[0, 0] + tu00 * m2_00 + tu01 * m2_10
            r01 = r_d[0, 1] + tu00 * m2_01 + tu01 * m2_11
            r10 = r_d[1, 0] + tu10 * m2_00 + tu11 * m2_10
            r11 = r_d[1, 1] + tu10 * m2_01 + tu11 * m2_11

        # Delay through top layer in tau-p domain (arrival time tau(t0, p) = sum 2*h_m*qa_m)
        phase_top = np.exp(-2j * w_complex * qa[0] * h_l[0])
        rpp_spec = r00 * phase_top

        trace_tau = np.fft.irfft(rpp_spec * w_spec, n=n_fft) * np.exp(gamma_damp * np.arange(n_fft) * dt)
        # Exact tau-p to zero-offset migrated TWT (t0) mapping for ALL depths simultaneously
        t_tau_grid = np.arange(n_fft, dtype=np.float64) * dt
        tau_of_layer = np.cumsum(2.0 * h_l * np.real(qa))
        t0_of_layer = t_s[idx] - t_s[0]
        tau_at_t0 = np.interp(t_s - t_s[0], t0_of_layer, tau_of_layer)
        gather_out[:, j] = np.interp(tau_at_t0, t_tau_grid, trace_tau, left=0.0, right=0.0)

    return gather_out


def zero_phase_bandpass(
    data: np.ndarray,
    dt_s: float,
    f_low_hz: float,
    f_high_hz: float,
    order: int = 4,
) -> np.ndarray:
    """Apply zero-phase Butterworth bandpass filter along axis 0."""
    nyq = 0.5 / dt_s
    low = max(f_low_hz / nyq, 1e-4)
    high = min(f_high_hz / nyq, 0.99)
    b, a = butter(order, [low, high], btype="bandpass")
    return filtfilt(b, a, data, axis=0)


def extract_zero_phase_wavelet_from_near_gather(
    gather: np.ndarray,
    t_s: np.ndarray,
    angles_deg: np.ndarray,
    window_s: tuple[float, float],
    near_angle_range: tuple[float, float] = (5.0, 15.0),
    wavelet_length_s: float = 0.128,
) -> np.ndarray:
    """Extract a smoothed zero-phase statistical wavelet from the near-angle stack in window_s."""
    dt_s = float(t_s[1] - t_s[0])
    wmask = (t_s >= window_s[0]) & (t_s <= window_s[1])
    amask = (angles_deg >= near_angle_range[0]) & (angles_deg <= near_angle_range[1])
    if not np.any(amask):
        amask = angles_deg <= np.percentile(angles_deg, 40)

    near_stack = np.mean(gather[np.ix_(wmask, amask)], axis=1)
    n_seg = len(near_stack)
    taper = np.hanning(n_seg)
    n_fft = int(2 ** np.ceil(np.log2(max(n_seg * 2, 256))))
    amp_spec = np.abs(np.fft.rfft(near_stack * taper, n=n_fft))

    # Smooth amplitude spectrum slightly to avoid imprinting individual bed notches into wavelet
    k = max(int(round(len(amp_spec) * 0.03)), 3)
    if k % 2 == 0:
        k += 1
    kernel = np.hanning(k + 2)[1:-1]
    kernel /= np.sum(kernel)
    amp_smooth = np.convolve(np.pad(amp_spec, k // 2, mode="edge"), kernel, mode="valid")

    wav_full = np.fft.irfft(amp_smooth.astype(np.complex128), n=n_fft)
    wav_centered = np.fft.fftshift(wav_full)
    n_wav = int(round(wavelet_length_s / dt_s))
    if n_wav % 2 == 0:
        n_wav += 1
    mid = n_fft // 2
    half = n_wav // 2
    wav = wav_centered[mid - half : mid + half + 1] * np.hanning(n_wav)
    norm = float(np.max(np.abs(wav)))
    return wav / max(norm, 1e-12)


def apply_constant_phase_rotation(data: np.ndarray, phase_deg: float) -> np.ndarray:
    """Rotate seismic trace or gather along axis 0 by a constant phase (deg) using analytic signal."""
    if abs(phase_deg) < 1e-6:
        return data.copy()
    from scipy.signal import hilbert

    analytic = hilbert(data, axis=0)
    return np.real(analytic * np.exp(1j * np.radians(phase_deg)))


def estimate_reference_wavelet_phase_deg(
    obs_near_stack: np.ndarray,
    syn_zero_phase_near: np.ndarray,
    ref_mask: np.ndarray,
) -> float:
    """Estimate constant residual wavelet phase (deg) strictly inside reference window Omega_ref.

    Allows fair well-to-seismic tie when field seismic designature leaves a constant phase offset,
    without touching the target reservoir window Omega_tar.
    """
    from scipy.signal import hilbert

    a = obs_near_stack[ref_mask] - np.mean(obs_near_stack[ref_mask])
    syn_a = hilbert(syn_zero_phase_near)
    best_r = -2.0
    best_ph = 0.0
    for ph in np.linspace(-180.0, 175.0, 72):
        b_full = np.real(syn_a * np.exp(1j * np.radians(float(ph))))
        b = b_full[ref_mask] - np.mean(b_full[ref_mask])
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        r = float(np.dot(a, b) / denom) if denom > 1e-12 else 0.0
        if r > best_r:
            best_r = r
            best_ph = float(ph)
    return best_ph


def ricker_wavelet(f_peak_hz: float, dt_s: float, length_s: float = 0.128) -> np.ndarray:
    """Generate a unit-peak zero-phase Ricker wavelet."""
    n_wav = int(round(length_s / dt_s))
    if n_wav % 2 == 0:
        n_wav += 1
    t = (np.arange(n_wav) - n_wav // 2) * dt_s
    pf2 = (np.pi * f_peak_hz * t) ** 2
    return (1.0 - 2.0 * pf2) * np.exp(-pf2)
