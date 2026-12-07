"""Configuration dataclasses and YAML loader for the Volve AVO P0 redesign pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ExperimentConfig:
    name: str = "volve_avo_p0_redesign"
    output_dir: str = "outputs/volve_run"
    f_ref_hz: float = 30.0


@dataclass
class PathsConfig:
    seismic_segy: str = ""
    regional_seismic_segy: str = ""
    regional_fallback_segy_list: list[str] = field(default_factory=list)
    velocity_segy: str = ""
    well_las: str = ""
    well_survey_csv: str = ""
    well_td_csv: str = ""
    vsp_q_csv: str = ""


@dataclass
class WindowsConfig:
    ref_window_s: tuple[float, float] = (2.15, 2.45)
    target_window_s: tuple[float, float] = (2.55, 2.85)
    target_horizon_s: float = 2.68


@dataclass
class ConditioningConfig:
    # ST0202R08 stores every 2nd INLINE/XLINE (step=2); half_width=4 spans 5x5=25 CDPs.
    supergather_half_width: int = 4
    enable_parabolic_rmo: bool = True
    max_rmo_shift_s: float = 0.008
    angle_min_deg: float = 5.0
    angle_max_deg: float = 32.0
    angle_bin_step_deg: float = 2.0
    gate1_angle_sweep_max_deg: list[float] = field(default_factory=lambda: [25.0, 28.0, 32.0, 35.0])


@dataclass
class ForwardModelConfig:
    backus_window_fraction: float = 0.12
    f_max_hz: float = 65.0
    wavelet_length_s: float = 0.128
    near_angle_for_wavelet_deg: tuple[float, float] = (5.0, 15.0)
    common_bandpass_hz: tuple[float, float] = (10.0, 40.0)
    run_fullwave_reflectivity_check: bool = True


@dataclass
class OperatorsConfig:
    m1_mode: str = "zero_offset_invq"
    wang_sigma2: float = 0.01
    gabor_window_s: float = 0.16
    gabor_hop_s: float = 0.02
    eb_noise_floor_freq_hz: tuple[float, float] = (65.0, 100.0)
    regional_n_spatial_blocks: int = 8


@dataclass
class AvoConfig:
    shuey_regression: str = "huber"
    huber_delta: float = 1.345
    high_freq_snr_band_hz: tuple[float, float] = (42.0, 65.0)


@dataclass
class GatesThresholdsConfig:
    gate0_min_raw_near_corr: float = 0.60
    gate0_min_spectral_slope_drop: float = 0.0
    c1_max_p_nrmse_degradation: float = 0.05
    c2_min_g_nrmse_improvement: float = 0.10
    c3_max_polarization_deg_improvement: float = 1.0
    c4_max_oracle_gap_ratio: float = 0.50
    c5_max_far_hf_noise_blowup_db: float = 6.0


@dataclass
class PipelineConfig:
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)
    windows: WindowsConfig = field(default_factory=WindowsConfig)
    conditioning: ConditioningConfig = field(default_factory=ConditioningConfig)
    forward_model: ForwardModelConfig = field(default_factory=ForwardModelConfig)
    operators: OperatorsConfig = field(default_factory=OperatorsConfig)
    avo: AvoConfig = field(default_factory=AvoConfig)
    gates_and_thresholds: GatesThresholdsConfig = field(default_factory=GatesThresholdsConfig)

    def validate(self) -> None:
        r0, r1 = self.windows.ref_window_s
        t0, t1 = self.windows.target_window_s
        if r0 >= r1:
            raise ValueError(f"ref_window_s invalid: {self.windows.ref_window_s}")
        if t0 >= t1:
            raise ValueError(f"target_window_s invalid: {self.windows.target_window_s}")
        if not (r1 <= t0 or t1 <= r0):
            raise ValueError(
                "ref_window_s and target_window_s MUST NOT overlap to prevent "
                "out-of-sample scalar calibration leakage (α fitted strictly on Ω_ref)."
            )
        if not (t0 <= self.windows.target_horizon_s <= t1):
            raise ValueError(
                f"target_horizon_s ({self.windows.target_horizon_s}) must lie inside "
                f"target_window_s {self.windows.target_window_s}"
            )
        if self.conditioning.angle_min_deg >= self.conditioning.angle_max_deg:
            raise ValueError("angle_min_deg must be strictly less than angle_max_deg")
        if self.operators.m1_mode not in {"zero_offset_invq", "spectral_balance"}:
            raise ValueError(f"Unsupported m1_mode: {self.operators.m1_mode}")
        if self.avo.shuey_regression not in {"huber", "ols"}:
            raise ValueError(f"Unsupported shuey_regression: {self.avo.shuey_regression}")


def _to_pair(val: Any) -> tuple[float, float]:
    return (float(val[0]), float(val[1]))


def load_config(path: str | Path) -> PipelineConfig:
    """Load and validate a PipelineConfig from a YAML file."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    paths_raw = dict(raw.get("paths", {}))
    if "regional_fallback_segy_list" in paths_raw and paths_raw["regional_fallback_segy_list"] is not None:
        paths_raw["regional_fallback_segy_list"] = [str(x) for x in paths_raw["regional_fallback_segy_list"]]
    cfg = PipelineConfig(
        experiment=ExperimentConfig(**raw.get("experiment", {})),
        paths=PathsConfig(**paths_raw),
        windows=WindowsConfig(
            ref_window_s=_to_pair(raw.get("windows", {}).get("ref_window_s", (2.15, 2.45))),
            target_window_s=_to_pair(raw.get("windows", {}).get("target_window_s", (2.55, 2.85))),
            target_horizon_s=float(raw.get("windows", {}).get("target_horizon_s", 2.68)),
        ),
        conditioning=ConditioningConfig(
            supergather_half_width=int(raw.get("conditioning", {}).get("supergather_half_width", 4)),
            enable_parabolic_rmo=bool(raw.get("conditioning", {}).get("enable_parabolic_rmo", True)),
            max_rmo_shift_s=float(raw.get("conditioning", {}).get("max_rmo_shift_s", 0.008)),
            angle_min_deg=float(raw.get("conditioning", {}).get("angle_min_deg", 5.0)),
            angle_max_deg=float(raw.get("conditioning", {}).get("angle_max_deg", 32.0)),
            angle_bin_step_deg=float(raw.get("conditioning", {}).get("angle_bin_step_deg", 2.0)),
            gate1_angle_sweep_max_deg=[
                float(x) for x in raw.get("conditioning", {}).get("gate1_angle_sweep_max_deg", [25.0, 28.0, 32.0, 35.0])
            ],
        ),
        forward_model=ForwardModelConfig(
            backus_window_fraction=float(raw.get("forward_model", {}).get("backus_window_fraction", 0.12)),
            f_max_hz=float(raw.get("forward_model", {}).get("f_max_hz", 65.0)),
            wavelet_length_s=float(raw.get("forward_model", {}).get("wavelet_length_s", 0.128)),
            near_angle_for_wavelet_deg=_to_pair(
                raw.get("forward_model", {}).get("near_angle_for_wavelet_deg", (5.0, 15.0))
            ),
            common_bandpass_hz=_to_pair(raw.get("forward_model", {}).get("common_bandpass_hz", (10.0, 40.0))),
            run_fullwave_reflectivity_check=bool(
                raw.get("forward_model", {}).get("run_fullwave_reflectivity_check", True)
            ),
        ),
        operators=OperatorsConfig(
            m1_mode=str(raw.get("operators", {}).get("m1_mode", "zero_offset_invq")),
            wang_sigma2=float(raw.get("operators", {}).get("wang_sigma2", 0.01)),
            gabor_window_s=float(raw.get("operators", {}).get("gabor_window_s", 0.16)),
            gabor_hop_s=float(raw.get("operators", {}).get("gabor_hop_s", 0.02)),
            eb_noise_floor_freq_hz=_to_pair(
                raw.get("operators", {}).get("eb_noise_floor_freq_hz", (65.0, 100.0))
            ),
            regional_n_spatial_blocks=int(raw.get("operators", {}).get("regional_n_spatial_blocks", 8)),
        ),
        avo=AvoConfig(
            shuey_regression=str(raw.get("avo", {}).get("shuey_regression", "huber")),
            huber_delta=float(raw.get("avo", {}).get("huber_delta", 1.345)),
            high_freq_snr_band_hz=_to_pair(raw.get("avo", {}).get("high_freq_snr_band_hz", (42.0, 65.0))),
        ),
        gates_and_thresholds=GatesThresholdsConfig(**raw.get("gates_and_thresholds", {})),
    )
    cfg.validate()
    return cfg
