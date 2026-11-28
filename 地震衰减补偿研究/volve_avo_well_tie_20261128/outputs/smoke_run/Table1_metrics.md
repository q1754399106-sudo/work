# Table 1: Volve Field Self-Calibrated Q-Compensation & AVO Well-Tie Quantitative Summary

| Protocol | Method | α (Ω_ref) | r(P) | NRMSE(P) | r(G) | NRMSE(G) | |Δθ_AVO| (°) | Horizon R² | Far HF Δ (dB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ProtocolA_StateMatched | M0_Raw | 0.0005 | 0.841 | 0.667 | 0.207 | 0.996 | 126.05 | 0.978 | +0.00 |
| ProtocolA_StateMatched | M1_Ctrl | 0.0004 | 0.932 | 0.516 | -0.058 | 1.136 | 107.99 | 0.885 | +1.97 |
| ProtocolA_StateMatched | M2_ConvInvQ | 0.0004 | 0.933 | 0.518 | 0.392 | 0.920 | 79.22 | 0.526 | +3.21 |
| ProtocolA_StateMatched | M3_Proposed | 0.0004 | 0.931 | 0.530 | 0.482 | 0.882 | 75.43 | 0.852 | +3.29 |
| ProtocolA_StateMatched | M4_Oracle | 0.0003 | 0.889 | 0.600 | 0.884 | 0.583 | 0.62 | 0.984 | +4.55 |
| ProtocolB_CommonBandpass | M0_Raw | 0.0008 | 0.967 | 0.430 | 0.818 | 0.659 | 12.22 | 0.978 | +0.00 |
| ProtocolB_CommonBandpass | M1_Ctrl | 0.0006 | 0.978 | 0.335 | 0.808 | 0.637 | 15.01 | 0.973 | +2.89 |
| ProtocolB_CommonBandpass | M2_ConvInvQ | 0.0006 | 0.978 | 0.338 | 0.932 | 0.501 | 6.93 | 0.990 | +3.99 |
| ProtocolB_CommonBandpass | M3_Proposed | 0.0006 | 0.979 | 0.341 | 0.938 | 0.500 | 6.85 | 0.991 | +3.93 |
| ProtocolB_CommonBandpass | M4_Oracle | 0.0004 | 0.984 | 0.246 | 0.992 | 0.237 | 0.31 | 0.996 | +5.65 |

## C1–C5 Acceptance Verdict: **FAIL / DIAGNOSTIC TRIGGERED**

- **C1_P_non_degradation**: PASS
- **C2_G_dual_protocol_gain**: PASS
- **C3_polarization_convergence**: PASS
- **C4_oracle_proximity**: FAIL
- **C5_physical_guardrails**: PASS

  - `C1_ProtocolA_StateMatched`: NRMSE(P): M0=0.667 -> M3=0.530 (delta=-0.137)
  - `C2_ProtocolA_StateMatched`: NRMSE(G): M0=0.996, M1=1.136, M2=0.920, M3=0.882 (imp vs M0=11.5%); r(G): 0.207->0.482
  - `C3_ProtocolA_StateMatched`: |dTheta_AVO|: M0=126.05°, M1=107.99°, M2=79.22°, M3=75.43°
  - `C4_ProtocolA_StateMatched`: Oracle gap |M3-M4|=0.2986 vs gain |M0-M3|=0.1144 (ratio=2.61)
  - `C5_ProtocolA_StateMatched`: Far HF power vs Raw=+3.29 dB (limit <= 6.0 dB); fullwave_ok=True
  - `C1_ProtocolB_CommonBandpass`: NRMSE(P): M0=0.430 -> M3=0.341 (delta=-0.089)
  - `C2_ProtocolB_CommonBandpass`: NRMSE(G): M0=0.659, M1=0.637, M2=0.501, M3=0.500 (imp vs M0=24.2%); r(G): 0.818->0.938
  - `C3_ProtocolB_CommonBandpass`: |dTheta_AVO|: M0=12.22°, M1=15.01°, M2=6.93°, M3=6.85°
  - `C4_ProtocolB_CommonBandpass`: Oracle gap |M3-M4|=0.2632 vs gain |M0-M3|=0.1594 (ratio=1.65)
  - `C5_ProtocolB_CommonBandpass`: Far HF power vs Raw=+3.93 dB (limit <= 6.0 dB); fullwave_ok=True
