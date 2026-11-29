# Table 1: Volve Field Self-Calibrated Q-Compensation & AVO Well-Tie Quantitative Summary

| Protocol | Method | α (Ω_ref) | r(P) | NRMSE(P) | r(G) | NRMSE(G) | |Δθ_AVO| (°) | Horizon R² | Far HF Δ (dB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ProtocolA_StateMatched | M0_Raw | 0.9885 | 0.221 | 0.975 | 0.157 | 1.011 | 31.48 | -0.038 | +0.00 |
| ProtocolA_StateMatched | M1_Ctrl | 1.2302 | 0.078 | 1.082 | 0.189 | 1.145 | 20.56 | 0.613 | -5.55 |
| ProtocolA_StateMatched | M2_ConvInvQ | 1.2304 | 0.068 | 1.086 | 0.231 | 1.155 | 26.06 | 0.753 | -6.36 |
| ProtocolA_StateMatched | M3_Proposed | 0.0661 | 0.716 | 0.862 | 0.622 | 0.835 | 13.33 | 0.730 | -4.64 |
| ProtocolA_StateMatched | M4_Oracle | 0.2052 | 0.210 | 0.979 | -0.172 | 1.144 | 47.52 | 0.621 | +10.83 |
| ProtocolB_CommonBandpass | M0_Raw | 0.2094 | 0.195 | 0.991 | 0.103 | 0.995 | 166.36 | 0.526 | +0.00 |
| ProtocolB_CommonBandpass | M1_Ctrl | 0.2368 | 0.843 | 0.918 | 0.653 | 0.911 | 34.55 | 0.901 | -5.23 |
| ProtocolB_CommonBandpass | M2_ConvInvQ | 0.2312 | 0.842 | 0.921 | 0.673 | 0.902 | 29.32 | 0.872 | -5.51 |
| ProtocolB_CommonBandpass | M3_Proposed | 0.0699 | 0.855 | 0.805 | 0.587 | 0.829 | 32.38 | 0.884 | -1.35 |
| ProtocolB_CommonBandpass | M4_Oracle | -0.0017 | -0.496 | 1.001 | -0.405 | 1.002 | 129.94 | 0.903 | +8.98 |

## C1–C5 Acceptance Verdict: **FAIL / DIAGNOSTIC TRIGGERED**

- **C1_P_non_degradation**: PASS
- **C2_G_dual_protocol_gain**: PASS
- **C3_polarization_convergence**: FAIL
- **C4_oracle_proximity**: FAIL
- **C5_physical_guardrails**: PASS

  - `C1_ProtocolA_StateMatched`: NRMSE(P): M0=0.975 -> M3=0.862 (delta=-0.112)
  - `C2_ProtocolA_StateMatched`: NRMSE(G): M0=1.011, M1=1.145, M2=1.155, M3=0.835 (imp vs M0=17.4%); r(G): 0.157->0.622
  - `C3_ProtocolA_StateMatched`: |dTheta_AVO|: M0=31.48°, M1=20.56°, M2=26.06°, M3=13.33°
  - `C4_ProtocolA_StateMatched`: Oracle gap |M3-M4|=0.3094 vs gain |M0-M3|=0.1758 (ratio=1.76)
  - `C5_ProtocolA_StateMatched`: Far HF power vs Raw=-4.64 dB (limit <= 6.0 dB); fullwave_ok=True
  - `C1_ProtocolB_CommonBandpass`: NRMSE(P): M0=0.991 -> M3=0.805 (delta=-0.186)
  - `C2_ProtocolB_CommonBandpass`: NRMSE(G): M0=0.995, M1=0.911, M2=0.902, M3=0.829 (imp vs M0=16.7%); r(G): 0.103->0.587
  - `C3_ProtocolB_CommonBandpass`: |dTheta_AVO|: M0=166.36°, M1=34.55°, M2=29.32°, M3=32.38°
  - `C4_ProtocolB_CommonBandpass`: Oracle gap |M3-M4|=0.1730 vs gain |M0-M3|=0.1663 (ratio=1.04)
  - `C5_ProtocolB_CommonBandpass`: Far HF power vs Raw=-1.35 dB (limit <= 6.0 dB); fullwave_ok=True
