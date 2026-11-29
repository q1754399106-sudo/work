# Table 1: Volve Field Self-Calibrated Q-Compensation & AVO Well-Tie Quantitative Summary

| Protocol | Method | α (Ω_ref) | r(P) | NRMSE(P) | r(G) | NRMSE(G) | |Δθ_AVO| (°) | Horizon R² | Far HF Δ (dB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ProtocolA_StateMatched | M0_Raw | 0.0005 | 0.841 | 0.667 | 0.207 | 0.996 | 126.05 | 0.978 | +0.00 |
| ProtocolA_StateMatched | M1_Ctrl | 0.0002 | 0.961 | 0.431 | -0.131 | 1.175 | 92.11 | 0.956 | +2.99 |
| ProtocolA_StateMatched | M2_ConvInvQ | 0.0002 | 0.962 | 0.430 | 0.025 | 1.104 | 87.12 | 0.911 | +3.40 |
| ProtocolA_StateMatched | M3_Proposed | 0.0002 | 0.967 | 0.405 | 0.967 | 0.387 | 0.83 | 0.989 | +6.52 |
| ProtocolA_StateMatched | M4_Oracle | 0.0002 | 0.968 | 0.339 | 0.971 | 0.311 | 1.45 | 0.989 | +6.54 |
| ProtocolB_CommonBandpass | M0_Raw | 0.0008 | 0.962 | 0.428 | 0.812 | 0.656 | 11.97 | 0.978 | +0.00 |
| ProtocolB_CommonBandpass | M1_Ctrl | 0.0004 | 0.974 | 0.248 | 0.769 | 0.644 | 21.32 | 0.961 | +5.01 |
| ProtocolB_CommonBandpass | M2_ConvInvQ | 0.0004 | 0.973 | 0.254 | 0.957 | 0.337 | 3.42 | 0.995 | +6.03 |
| ProtocolB_CommonBandpass | M3_Proposed | 0.0004 | 0.969 | 0.261 | 0.985 | 0.236 | 0.09 | 0.996 | +8.21 |
| ProtocolB_CommonBandpass | M4_Oracle | 0.0004 | 0.970 | 0.244 | 0.985 | 0.191 | 0.27 | 0.996 | +8.25 |

## C1–C5 Acceptance Verdict: **FAIL / DIAGNOSTIC TRIGGERED**

- **C1_P_non_degradation**: PASS
- **C2_G_dual_protocol_gain**: PASS
- **C3_polarization_convergence**: PASS
- **C4_oracle_proximity**: PASS
- **C5_physical_guardrails**: FAIL

  - `C1_ProtocolA_StateMatched`: NRMSE(P): M0=0.667 -> M3=0.405 (delta=-0.262)
  - `C2_ProtocolA_StateMatched`: NRMSE(G): M0=0.996, M1=1.175, M2=1.104, M3=0.387 (imp vs M0=61.1%); r(G): 0.207->0.967
  - `C3_ProtocolA_StateMatched`: |dTheta_AVO|: M0=126.05°, M1=92.11°, M2=87.12°, M3=0.83°
  - `C4_ProtocolA_StateMatched`: Oracle gap |M3-M4|=0.0763 vs gain |M0-M3|=0.6086 (ratio=0.13)
  - `C5_ProtocolA_StateMatched`: Far HF power vs Raw=+6.52 dB (limit <= 6.0 dB); fullwave_ok=True
  - `C1_ProtocolB_CommonBandpass`: NRMSE(P): M0=0.428 -> M3=0.261 (delta=-0.168)
  - `C2_ProtocolB_CommonBandpass`: NRMSE(G): M0=0.656, M1=0.644, M2=0.337, M3=0.236 (imp vs M0=64.0%); r(G): 0.812->0.985
  - `C3_ProtocolB_CommonBandpass`: |dTheta_AVO|: M0=11.97°, M1=21.32°, M2=3.42°, M3=0.09°
  - `C4_ProtocolB_CommonBandpass`: Oracle gap |M3-M4|=0.0453 vs gain |M0-M3|=0.4197 (ratio=0.11)
  - `C5_ProtocolB_CommonBandpass`: Far HF power vs Raw=+8.21 dB (limit <= 6.0 dB); fullwave_ok=True
