# Table 1: Volve Field Self-Calibrated Q-Compensation & AVO Well-Tie Quantitative Summary

| Protocol | Method | α (Ω_ref) | r(P) | NRMSE(P) | r(G) | NRMSE(G) | |Δθ_AVO| (°) | Horizon R² | Far HF Δ (dB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ProtocolA_StateMatched | M0_Raw | 0.9885 | 0.221 | 0.975 | 0.157 | 1.011 | 31.48 | -0.038 | +0.00 |
| ProtocolA_StateMatched | M1_Ctrl | 1.1553 | 0.062 | 1.087 | 0.169 | 1.152 | 22.03 | 0.659 | -5.42 |
| ProtocolA_StateMatched | M2_ConvInvQ | 1.1559 | 0.053 | 1.091 | 0.212 | 1.161 | 27.02 | 0.779 | -6.11 |
| ProtocolA_StateMatched | M3_Proposed | 0.0546 | 0.697 | 0.887 | 0.618 | 0.858 | 11.58 | 0.759 | -3.50 |
| ProtocolA_StateMatched | M4_Oracle | 0.2321 | 0.223 | 0.975 | -0.166 | 1.119 | 43.44 | 0.646 | +7.85 |
| ProtocolB_CommonBandpass | M0_Raw | 0.2622 | 0.270 | 0.985 | 0.165 | 0.988 | 164.14 | 0.526 | +0.00 |
| ProtocolB_CommonBandpass | M1_Ctrl | 0.2172 | 0.841 | 0.920 | 0.664 | 0.911 | 38.56 | 0.865 | -5.53 |
| ProtocolB_CommonBandpass | M2_ConvInvQ | 0.2105 | 0.840 | 0.923 | 0.685 | 0.903 | 32.85 | 0.825 | -5.76 |
| ProtocolB_CommonBandpass | M3_Proposed | 0.0656 | 0.850 | 0.817 | 0.589 | 0.833 | 34.90 | 0.846 | -0.86 |
| ProtocolB_CommonBandpass | M4_Oracle | 0.0265 | 0.563 | 0.983 | 0.435 | 0.978 | 53.02 | 0.895 | +8.73 |

## C1–C5 Acceptance Verdict: **FAIL / DIAGNOSTIC TRIGGERED**

- **C1_P_non_degradation**: PASS
- **C2_G_dual_protocol_gain**: PASS
- **C3_polarization_convergence**: FAIL
- **C4_oracle_proximity**: FAIL
- **C5_physical_guardrails**: PASS

  - `C1_ProtocolA_StateMatched`: NRMSE(P): M0=0.975 -> M3=0.887 (delta=-0.087)
  - `C2_ProtocolA_StateMatched`: NRMSE(G): M0=1.011, M1=1.152, M2=1.161, M3=0.858 (imp vs M0=15.1%); r(G): 0.157->0.618
  - `C3_ProtocolA_StateMatched`: |dTheta_AVO|: M0=31.48°, M1=22.03°, M2=27.02°, M3=11.58°
  - `C4_ProtocolA_StateMatched`: Oracle gap |M3-M4|=0.2602 vs gain |M0-M3|=0.1523 (ratio=1.71)
  - `C5_ProtocolA_StateMatched`: Far HF power vs Raw=-3.50 dB (limit <= 6.0 dB); fullwave_ok=True
  - `C1_ProtocolB_CommonBandpass`: NRMSE(P): M0=0.985 -> M3=0.817 (delta=-0.168)
  - `C2_ProtocolB_CommonBandpass`: NRMSE(G): M0=0.988, M1=0.911, M2=0.903, M3=0.833 (imp vs M0=15.7%); r(G): 0.165->0.589
  - `C3_ProtocolB_CommonBandpass`: |dTheta_AVO|: M0=164.14°, M1=38.56°, M2=32.85°, M3=34.90°
  - `C4_ProtocolB_CommonBandpass`: Oracle gap |M3-M4|=0.1448 vs gain |M0-M3|=0.1550 (ratio=0.93)
  - `C5_ProtocolB_CommonBandpass`: Far HF power vs Raw=-0.86 dB (limit <= 6.0 dB); fullwave_ok=True
