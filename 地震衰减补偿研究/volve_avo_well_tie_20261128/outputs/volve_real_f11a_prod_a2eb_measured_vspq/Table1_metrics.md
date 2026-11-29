# Table 1: Volve Field Self-Calibrated Q-Compensation & AVO Well-Tie Quantitative Summary

| Protocol | Method | α (Ω_ref) | r(P) | NRMSE(P) | r(G) | NRMSE(G) | |Δθ_AVO| (°) | Horizon R² | Far HF Δ (dB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ProtocolA_StateMatched | M0_Raw | 5.0701 | 0.774 | 0.976 | 0.737 | 1.329 | 123.84 | 0.270 | +0.00 |
| ProtocolA_StateMatched | M1_Ctrl | 1.8956 | 0.809 | 0.804 | 0.719 | 1.458 | 71.04 | -0.032 | +4.19 |
| ProtocolA_StateMatched | M2_ConvInvQ | 1.8925 | 0.810 | 0.803 | 0.715 | 1.441 | 73.31 | -0.026 | +3.83 |
| ProtocolA_StateMatched | M3_Proposed | 0.9145 | 0.671 | 0.819 | 0.431 | 1.902 | 145.00 | 0.186 | +12.70 |
| ProtocolA_StateMatched | M4_Oracle | 0.6050 | 0.761 | 0.680 | 0.550 | 1.608 | 92.46 | 0.010 | +10.41 |
| ProtocolB_CommonBandpass | M0_Raw | 4.2653 | 0.658 | 0.859 | 0.785 | 0.793 | 15.59 | 0.611 | +0.00 |
| ProtocolB_CommonBandpass | M1_Ctrl | 2.0669 | 0.831 | 0.784 | 0.835 | 1.141 | 14.01 | 0.578 | +4.30 |
| ProtocolB_CommonBandpass | M2_ConvInvQ | 2.0612 | 0.831 | 0.785 | 0.828 | 1.130 | 15.58 | 0.540 | +4.13 |
| ProtocolB_CommonBandpass | M3_Proposed | 1.6657 | 0.862 | 0.758 | 0.742 | 1.626 | 54.04 | -0.037 | +11.49 |
| ProtocolB_CommonBandpass | M4_Oracle | 0.9730 | 0.890 | 0.706 | 0.737 | 1.691 | 25.78 | 0.029 | +9.77 |

## C1–C5 Acceptance Verdict: **FAIL / DIAGNOSTIC TRIGGERED**

- **C1_P_non_degradation**: PASS
- **C2_G_dual_protocol_gain**: FAIL
- **C3_polarization_convergence**: FAIL
- **C4_oracle_proximity**: FAIL
- **C5_physical_guardrails**: FAIL

  - `C1_ProtocolA_StateMatched`: NRMSE(P): M0=0.976 -> M3=0.819 (delta=-0.157)
  - `C2_ProtocolA_StateMatched`: NRMSE(G): M0=1.329, M1=1.458, M2=1.441, M3=1.902 (imp vs M0=-43.1%); r(G): 0.737->0.431
  - `C3_ProtocolA_StateMatched`: |dTheta_AVO|: M0=123.84°, M1=71.04°, M2=73.31°, M3=145.00°
  - `C4_ProtocolA_StateMatched`: Oracle gap |M3-M4|=0.2935 vs gain |M0-M3|=0.0000 (ratio=293537.91)
  - `C5_ProtocolA_StateMatched`: Far HF power vs Raw=+12.70 dB (limit <= 6.0 dB); fullwave_ok=False
  - `C1_ProtocolB_CommonBandpass`: NRMSE(P): M0=0.859 -> M3=0.758 (delta=-0.101)
  - `C2_ProtocolB_CommonBandpass`: NRMSE(G): M0=0.793, M1=1.141, M2=1.130, M3=1.626 (imp vs M0=-105.1%); r(G): 0.785->0.742
  - `C3_ProtocolB_CommonBandpass`: |dTheta_AVO|: M0=15.59°, M1=14.01°, M2=15.58°, M3=54.04°
  - `C4_ProtocolB_CommonBandpass`: Oracle gap |M3-M4|=0.0648 vs gain |M0-M3|=0.0000 (ratio=64787.66)
  - `C5_ProtocolB_CommonBandpass`: Far HF power vs Raw=+11.49 dB (limit <= 6.0 dB); fullwave_ok=False
