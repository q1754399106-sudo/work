"""A8.1 deterministic constant-Q inversion solvers (strictly CPU float64, 4 threads).

Read-only reuse of A7_v1/wang.py for the exact Wang attenuation operator.
Zero CUDA imports or GPU memory allocation so Track A has zero contention with GPU tracks.
"""
from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch as t
from scipy.optimize import minimize, minimize_scalar

t.set_default_dtype(t.float64)
t.set_num_threads(4)
DEVICE = t.device("cpu")

ROOT = Path(__file__).resolve().parents[1]
A7_DIR = ROOT.parent / "A7_v1"
SECTION_DIR = ROOT.parent / "Section_v1"

if str(A7_DIR) not in sys.path:
    sys.path.insert(0, str(A7_DIR))

import wang  # noqa: E402  (read-only import from A7_v1)

N_TIME = 501
DT = 0.002
Q_MIN = 20.0
Q_MAX = 150.0
ASSUMED_FREQ = 30.0

ARM_NAMES: List[str] = [
    "B0_CG_fixed",
    "B1_A7",
    "B2_CG_trueQ",
    "A81_debiased_amp",
    "A81_phase_stat",
    "A81_conflict_gate",
    "A81_marg_mle",
]


def A_mat(beta: float) -> t.Tensor:
    """Wang constant-Q forward attenuation matrix for beta = 100 / Q (501 x 501, CPU float64)."""
    b = t.tensor([float(beta)], dtype=t.float64, device=DEVICE)
    q_grid = (100.0 / b[:, None, None]).expand(-1, N_TIME, 1)
    return wang.explicit_matrix(q_grid, dt=DT)[0]


def wmat(freq: float) -> t.Tensor:
    """Zero-phase Ricker wavelet convolution matrix (501 x 501, CPU float64)."""
    s = t.arange(N_TIME, dtype=t.float64, device=DEVICE) * DT
    u = (math.pi * float(freq) * (s[:, None] - s[None, :])) ** 2
    return (1.0 - 2.0 * u) * t.exp(-u)


def tf(y: t.Tensor) -> t.Tensor:
    """A7 STFT transform: 64-sample Hann window (128 ms), hop 16 (32 ms), nfft 128, bins 1..20."""
    win = t.hann_window(64, device=y.device, dtype=y.dtype)
    v = t.stft(
        y.T,
        n_fft=128,
        hop_length=16,
        win_length=64,
        window=win,
        center=True,
        pad_mode="constant",
        return_complex=True,
    )
    return v[:, 1:21, :] / win.norm()


def eval_tf(y: t.Tensor) -> t.Tensor:
    """Independent evaluation STFT (matching A7_v1/score.py): 96-sample Hann, hop 24, nfft 250, 8-80 Hz."""
    win = t.hann_window(96, device=y.device, dtype=y.dtype)
    z = t.stft(
        y.T,
        n_fft=250,
        hop_length=24,
        win_length=96,
        window=win,
        center=True,
        pad_mode="constant",
        return_complex=True,
    )
    return z[:, 4:41, :]


# Exact linear STFT analysis operator V (640 x 501, complex128) on CPU for Wiener shrinkage debiasing.
_STFT_BASIS_V: t.Tensor = tf(t.eye(N_TIME, dtype=t.float64, device=DEVICE)).permute(1, 2, 0).reshape(-1, N_TIME)
_STFT_NF = 20
_STFT_NT = 32


def cg5(H: t.Tensor, y: t.Tensor, r: t.Tensor, reg: float) -> t.Tensor:
    """5-step restarted block-global CG on regularized normal equations (H^T H + reg I) r = H^T y."""
    def apply_M(z: t.Tensor) -> t.Tensor:
        return H.T @ (H @ z) + reg * z

    e = H.T @ y - apply_M(r)
    p = e
    old = e.square().sum()
    for _ in range(5):
        d = apply_M(p)
        alpha = old / (p * d).sum().clamp_min(1e-30)
        r = r + alpha * p
        e = e - alpha * d
        new = e.square().sum()
        p = e + (new / old.clamp_min(1e-30)) * p
        old = new
    return r


def gaussian_nll(y: t.Tensor, q: float, freq: float, snr_lin: float) -> float:
    """Per-sample Gaussian marginal negative log-likelihood under C = s H(Q,f) H(Q,f)^T + n I."""
    W = wmat(freq)
    H = A_mat(100.0 / float(q)) @ W
    C = H @ H.T
    total_power = y.square().mean()
    noise_var = total_power / (1.0 + float(snr_lin))
    sig_power = total_power - noise_var
    C = C * (sig_power / C.diagonal().mean())
    C.diagonal().add_(noise_var)
    L = t.linalg.cholesky(C)
    z = t.linalg.solve_triangular(L, y, upper=False)
    return float(2.0 * L.diagonal().log().mean() + z.square().mean())


def estimate_q_init(y: t.Tensor, freq: float = ASSUMED_FREQ, noise_db: float = 15.0) -> Tuple[float, List[Tuple[float, float]]]:
    """Exact A6.1/A7 covariance-MLE Q initializer (matching A7_v1/init_q.py)."""
    W = wmat(freq)
    frac = 1.0 / (1.0 + 10.0 ** (float(noise_db) / 10.0))
    scale = y.square().mean()

    def loss(q_val: float) -> float:
        H = A_mat(100.0 / float(q_val)) @ W
        C = H @ H.T
        C = C * ((1.0 - frac) * scale / C.diagonal().mean())
        C.diagonal().add_(frac * scale)
        L = t.linalg.cholesky(C)
        z = t.linalg.solve_triangular(L, y, upper=False)
        return float(2.0 * L.diagonal().log().mean() + z.square().mean())

    qs = np.arange(20.0, 151.0, 5.0)
    scores = [loss(float(q)) for q in qs]
    j = int(np.argmin(scores))
    lo = float(qs[max(0, j - 1)])
    hi = float(qs[min(len(qs) - 1, j + 1)])
    fit = minimize_scalar(loss, bounds=(lo, hi), method="bounded", options={"xatol": 0.001})
    return float(fit.x), list(zip(qs.tolist(), scores))


def wiener_tf_shrinkage(H: t.Tensor, sig_power: t.Tensor, noise_var: t.Tensor, reg: float) -> t.Tensor:
    """Exact per-(f,t) STFT amplitude shrinkage factor rho(f,t) of Wiener resolution R = H(H^T H + reg I)^-1 H^T."""
    eye = t.eye(N_TIME, dtype=t.float64, device=DEVICE)
    R = H @ t.linalg.solve(H.T @ H + reg * eye, H.T)
    C_sig = H @ H.T
    C_sig = C_sig * (sig_power / C_sig.diagonal().mean())
    C_y = (C_sig + noise_var * eye).to(t.complex128)
    VC = _STFT_BASIS_V @ C_y
    p_obs = (VC * _STFT_BASIS_V.conj()).sum(-1).real.clamp_min(1e-30)
    VR = _STFT_BASIS_V @ R.to(t.complex128)
    p_pred = ((VR @ C_y) * VR.conj()).sum(-1).real.clamp_min(1e-30)
    rho = (p_pred / p_obs).sqrt().reshape(1, _STFT_NF, _STFT_NT)
    return rho


def _sign_agree(g1: float, g2: float, eps1: float = 1e-12, eps2: float = 1e-12) -> int:
    """Return +1 if same sign, -1 if opposite sign, 0 if either gradient is numerically zero."""
    if abs(g1) <= eps1 or abs(g2) <= eps2:
        return 0
    return 1 if (g1 * g2 > 0.0) else -1


class A81Problem:
    """Unified A8.1 constant-Q inversion problem encapsulating all 7 pre-registered arms."""

    def __init__(self, y: t.Tensor, assumed_db: float = 15.0, assumed_freq: float = ASSUMED_FREQ):
        assert y.device.type == "cpu" and y.dtype == t.float64 and y.shape[0] == N_TIME
        self.y = y
        self.assumed_db = float(assumed_db)
        self.assumed_freq = float(assumed_freq)
        self.W = wmat(self.assumed_freq)
        self.q0, self.init_profile = estimate_q_init(y, self.assumed_freq, self.assumed_db)
        self.snr_lin_init = 10.0 ** (self.assumed_db / 10.0)
        self.noise = y.square().mean() / (1.0 + self.snr_lin_init)
        self.signal = y.square().mean() - self.noise
        self.Y = tf(y)
        self.Y_abs = self.Y.abs()
        a_sq = self.Y_abs.square()
        w = a_sq / (a_sq + self.noise)
        self.weights = w / (w * a_sq).sum()
        self.base_stat = self.stat(A_mat(100.0 / self.q0) @ self.W)
        self._marg_cache: Optional[Tuple[float, float, float, float]] = None

    def stat(self, H: t.Tensor) -> float:
        """Per-sample Gaussian covariance NLL for fixed assumed noise/signal variance."""
        C = H @ H.T
        C = C * (self.signal / C.diagonal().mean())
        C.diagonal().add_(self.noise)
        L = t.linalg.cholesky(C)
        z = t.linalg.solve_triangular(L, self.y, upper=False)
        return float(2.0 * L.diagonal().log().mean() + z.square().mean())

    def parts_a7(self, q: float, x: t.Tensor) -> np.ndarray:
        """Exact A7 3-part objective [raw_amp, raw_phase, stat_delta] at candidate Q."""
        op = A_mat(100.0 / float(q))
        Z = tf(op @ x)
        Z_abs = Z.abs()
        mag = (Z_abs - self.Y_abs).square()
        phase = 2.0 * (Z_abs * self.Y_abs - (Z * self.Y.conj()).real)
        return np.array(
            [
                float((self.weights * mag).sum()),
                float((self.weights * phase).sum()),
                self.stat(op @ self.W) - self.base_stat,
            ],
            dtype=np.float64,
        )

    def parts_debiased_amp(self, q: float, x: t.Tensor, rho_tf: t.Tensor) -> Tuple[np.ndarray, float]:
        """Debiased amplitude term using Wiener TF shrinkage rho(f,t) + analytic projection gain g(q)."""
        op = A_mat(100.0 / float(q))
        Z = tf(op @ x)
        Z_abs = Z.abs()
        b_shrunk = rho_tf * self.Y_abs
        gain = float((self.weights * Z_abs * b_shrunk).sum() / (self.weights * Z_abs.square()).sum().clamp_min(1e-30))
        mag = (gain * Z_abs - b_shrunk).square()
        phase = 2.0 * (Z_abs * self.Y_abs - (Z * self.Y.conj()).real)
        parts = np.array(
            [
                float((self.weights * mag).sum()),
                float((self.weights * phase).sum()),
                self.stat(op @ self.W) - self.base_stat,
            ],
            dtype=np.float64,
        )
        return parts, gain

    def parts_phase_stat(self, q: float, x: t.Tensor) -> np.ndarray:
        """Magnitude-normalized phase dispersion (Z_hat = Z/|Z|) + statistical NLL (zero amplitude weight)."""
        op = A_mat(100.0 / float(q))
        Z = tf(op @ x)
        Z_abs = Z.abs()
        cos_delta = (Z * self.Y.conj()).real / (Z_abs * self.Y_abs).clamp_min(1e-30)
        phase_norm = 2.0 * self.Y_abs.square() * (1.0 - cos_delta)
        return np.array(
            [
                0.0,
                float((self.weights * phase_norm).sum()),
                self.stat(op @ self.W) - self.base_stat,
            ],
            dtype=np.float64,
        )

    def fit_marginal_mle(self) -> Tuple[float, float, float, float]:
        """Joint marginal Gaussian MLE over (Q in [20,150], f0 in [24,36] Hz, SNR in [0,30] dB).

        Multi-start across f0 in {26, 30, 34} Hz to avoid local traps; never relies on shrunk waveform x.
        Returns (Q_mle, f0_fit, db_fit, nll_mle).
        """
        if self._marg_cache is not None:
            return self._marg_cache

        bounds = np.log([[Q_MIN, Q_MAX], [24.0, 36.0], [1.0, 1000.0]])
        snr0 = float(np.clip(self.snr_lin_init, 1.0, 1000.0))

        def obj(v: np.ndarray) -> float:
            qv, fv, rv = np.exp(v)
            return gaussian_nll(self.y, float(qv), float(fv), float(rv))

        best_val = gaussian_nll(self.y, self.q0, self.assumed_freq, snr0)
        best_x = np.log([self.q0, self.assumed_freq, snr0])

        # Multi-start seeds at f0 in {26, 30, 34} Hz using coarse Q scan per f0
        qs_coarse = np.array([25.0, 40.0, 60.0, 90.0, 130.0])
        starts: List[np.ndarray] = [best_x.copy()]
        for f_seed in (26.0, 34.0):
            vals = [gaussian_nll(self.y, float(qc), f_seed, snr0) for qc in qs_coarse]
            q_seed = float(qs_coarse[int(np.argmin(vals))])
            starts.append(np.log([q_seed, f_seed, snr0]))

        for x0 in starts:
            fit = minimize(
                obj,
                x0,
                method="L-BFGS-B",
                bounds=bounds,
                options={"eps": 1e-5, "maxiter": 80, "ftol": 1e-11},
            )
            if np.isfinite(fit.fun) and float(fit.fun) < best_val:
                best_val = float(fit.fun)
                best_x = fit.x.copy()

        q_fit, f_fit, r_fit = [float(val) for val in np.exp(best_x)]
        db_fit = 10.0 * math.log10(r_fit)
        self._marg_cache = (q_fit, f_fit, db_fit, best_val)
        return self._marg_cache

    def _beta_grad(self, eval_parts_fn, q: float) -> np.ndarray:
        """Central finite-difference derivative of 3-component objective w.r.t. beta = 100 / Q."""
        beta = 100.0 / float(q)
        h = beta * 1e-4
        # Clamp perturbations strictly inside positive finite domain
        b_plus = beta + h
        b_minus = max(beta - h, 1e-6)
        p_plus = eval_parts_fn(100.0 / b_plus)
        p_minus = eval_parts_fn(100.0 / b_minus)
        return (p_plus - p_minus) / (b_plus - b_minus)

    @t.no_grad()
    def run_arm(self, arm: str, true_q: Optional[float] = None) -> Tuple[t.Tensor, float, List[Dict], Dict]:
        """Run one of the 7 pre-registered A8.1 arms under identical 6x5 CG waveform solver budget."""
        assert arm in ARM_NAMES, f"Unknown arm: {arm}"
        q = float(self.q0)
        f0_fit = self.assumed_freq
        db_fit = self.assumed_db
        nll_mle = self.base_stat

        if arm == "B2_CG_trueQ":
            assert true_q is not None
            q = float(true_q)
        elif arm == "A81_marg_mle":
            q, f0_fit, db_fit, nll_mle = self.fit_marginal_mle()

        r = t.zeros_like(self.y)
        x = self.y.clone()
        history: List[Dict] = []

        for k in range(5, 31, 5):
            q_before = q
            H = A_mat(100.0 / q) @ self.W
            reg = float(self.noise * H.square().sum() / N_TIME / self.signal)
            r = cg5(H, self.y, r, reg)
            x = self.W @ r

            # Compute Wiener shrinkage factor when needed (only for A81_debiased_amp)
            rho_tf: Optional[t.Tensor] = None
            mean_rho = 1.0
            proj_gain = 1.0
            if arm == "A81_debiased_amp":
                rho_tf = wiener_tf_shrinkage(H, self.signal, self.noise, reg)
                mean_rho = float(rho_tf.mean())

            def eval_arm_parts(q_cand: float) -> np.ndarray:
                if arm == "A81_debiased_amp":
                    assert rho_tf is not None
                    p_vec, _ = self.parts_debiased_amp(q_cand, x, rho_tf)
                    return p_vec
                if arm == "A81_phase_stat":
                    return self.parts_phase_stat(q_cand, x)
                return self.parts_a7(q_cand, x)

            if arm == "A81_debiased_amp":
                assert rho_tf is not None
                parts_before, proj_gain = self.parts_debiased_amp(q, x, rho_tf)
            else:
                parts_before = eval_arm_parts(q)

            # Numerical derivatives w.r.t. beta = 100 / Q for gradient-sign diagnostics & conflict gate
            grads = self._beta_grad(eval_arm_parts, q)
            g_amp, g_phase, g_stat = float(grads[0]), float(grads[1]), float(grads[2])
            sign_ap = _sign_agree(g_amp, g_phase, eps1=1e-12, eps2=1e-12)
            sign_as = _sign_agree(g_amp, g_stat, eps1=1e-12, eps2=1e-7)
            sign_ps = _sign_agree(g_phase, g_stat, eps1=1e-12, eps2=1e-7)
            amp_conflict = int((sign_ap == -1) or (sign_as == -1))

            # Arm-specific weights for Q update
            if arm in ("B0_CG_fixed", "B2_CG_trueQ", "A81_marg_mle"):
                w_vec = np.array([0.0, 0.0, 0.0], dtype=np.float64)
                do_update = False
            elif arm == "A81_phase_stat":
                w_vec = np.array([0.0, 1.0, 1.0], dtype=np.float64)
                do_update = k < 30
            elif arm == "A81_conflict_gate":
                w_amp = 0.0 if amp_conflict else 1.0
                w_vec = np.array([w_amp, 1.0, 1.0], dtype=np.float64)
                do_update = k < 30
            else:
                # B1_A7 and A81_debiased_amp
                w_vec = np.array([1.0, 1.0, 1.0], dtype=np.float64)
                do_update = k < 30

            obj_before = float(w_vec @ parts_before)
            obj_after = obj_before
            parts_after = parts_before
            step_accepted = 0

            if do_update:
                low = max(Q_MIN, q / 1.10)
                high = min(Q_MAX, q * 1.10)
                opt = minimize_scalar(
                    lambda u: float(w_vec @ eval_arm_parts(float(np.exp(u)))),
                    bounds=(math.log(low), math.log(high)),
                    method="bounded",
                    options={"xatol": 1e-5},
                )
                q_prop = float(np.exp(opt.x))
                f_prop = float(opt.fun)

                direction_ok = True
                if arm == "A81_conflict_gate":
                    # Accept only direction-consistent updates along active gradient consensus
                    g_active = float(w_vec @ grads)
                    delta_beta = (100.0 / q_prop) - (100.0 / q)
                    if abs(g_active) > 1e-12 and (delta_beta * (-g_active) <= 0.0):
                        direction_ok = False

                if f_prop < obj_before and direction_ok:
                    q = q_prop
                    parts_after = eval_arm_parts(q)
                    obj_after = float(w_vec @ parts_after)
                    step_accepted = 1

            assert obj_after <= obj_before + 1e-10, f"Monotonicity violated on {arm} k={k}: {obj_after} > {obj_before}"
            rel_res = float((A_mat(100.0 / q) @ x - self.y).norm() / self.y.norm())

            history.append(
                {
                    "k": k,
                    "Q_before": q_before,
                    "Q_after": q,
                    "amp_term": float(parts_after[0]),
                    "phase_term": float(parts_after[1]),
                    "stat_term": float(parts_after[2]),
                    "g_amp": g_amp,
                    "g_phase": g_phase,
                    "g_stat": g_stat,
                    "sign_agree_ap": sign_ap,
                    "sign_agree_as": sign_as,
                    "sign_agree_ps": sign_ps,
                    "amp_conflict": amp_conflict,
                    "w_amp": float(w_vec[0]),
                    "obj_before": obj_before,
                    "obj_after": obj_after,
                    "step_accepted": step_accepted,
                    "rel_residual": rel_res,
                    "mean_wiener_rho": mean_rho,
                    "proj_gain": proj_gain,
                    "f0_fit": f0_fit,
                    "db_fit": db_fit,
                }
            )

        meta = {
            "Q_init": float(self.q0),
            "Q_final": float(q),
            "f0_fit": float(f0_fit),
            "db_fit": float(db_fit),
            "nll_init": float(self.base_stat),
            "nll_mle": float(nll_mle),
        }
        return x, q, history, meta
