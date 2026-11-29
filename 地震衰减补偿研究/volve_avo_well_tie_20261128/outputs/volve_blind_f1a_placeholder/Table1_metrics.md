# Table 1: Volve Field Self-Calibrated Q-Compensation & AVO Well-Tie Quantitative Summary

| Protocol | Method | α (Ω_ref) | r(P) | NRMSE(P) | r(G) | NRMSE(G) | |Δθ_AVO| (°) | Horizon R² | Far HF Δ (dB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ProtocolA_StateMatched | M0_Raw | 0.9885 | 0.221 | 0.975 | 0.157 | 1.011 | 31.48 | -0.038 | +0.00 |
| ProtocolA_StateMatched | M1_Ctrl | 1.5417 | 0.173 | 1.048 | 0.262 | 1.127 | 21.33 | 0.590 | -6.61 |
| ProtocolA_StateMatched | M2_ConvInvQ | 1.5410 | 0.236 | 1.015 | 0.361 | 1.097 | 24.73 | 0.776 | -7.90 |
| ProtocolA_StateMatched | M3_Proposed | 6.7152 | -0.036 | 1.260 | 0.397 | 1.396 | 28.66 | 0.892 | -28.44 |
| ProtocolA_StateMatched | M4_Oracle | 0.3137 | 0.462 | 0.928 | 0.448 | 0.909 | 35.97 | 0.878 | -5.50 |
| ProtocolB_CommonBandpass | M0_Raw | 0.0610 | 0.917 | 0.989 | 0.846 | 0.982 | 19.84 | 0.913 | +0.00 |
| ProtocolB_CommonBandpass | M1_Ctrl | 0.9641 | -0.316 | 1.119 | -0.332 | 1.201 | 175.31 | 0.148 | -4.67 |
| ProtocolB_CommonBandpass | M2_ConvInvQ | 0.9627 | -0.327 | 1.121 | -0.273 | 1.203 | 127.43 | 0.012 | -5.16 |
| ProtocolB_CommonBandpass | M3_Proposed | 2.8284 | -0.432 | 1.107 | -0.017 | 1.017 | 34.36 | 0.595 | -20.52 |
| ProtocolB_CommonBandpass | M4_Oracle | 0.1669 | 0.794 | 0.930 | 0.718 | 0.901 | 24.18 | 0.905 | -2.02 |

## C1–C5 Acceptance Verdict: **FAIL / DIAGNOSTIC TRIGGERED**

- **C1_P_non_degradation**: FAIL
- **C2_G_dual_protocol_gain**: FAIL
- **C3_polarization_convergence**: FAIL
- **C4_oracle_proximity**: FAIL
- **C5_physical_guardrails**: FAIL

  - `C1_ProtocolA_StateMatched`: NRMSE(P): M0=0.975 -> M3=1.260 (delta=+0.285)
  - `C2_ProtocolA_StateMatched`: NRMSE(G): M0=1.011, M1=1.127, M2=1.097, M3=1.396 (imp vs M0=-38.2%); r(G): 0.157->0.397
  - `C3_ProtocolA_StateMatched`: |dTheta_AVO|: M0=31.48°, M1=21.33°, M2=24.73°, M3=28.66°
  - `C4_ProtocolA_StateMatched`: Oracle gap |M3-M4|=0.4871 vs gain |M0-M3|=0.0000 (ratio=487096.27)
  - `C5_ProtocolA_StateMatched`: Far HF power vs Raw=-28.44 dB (limit <= 6.0 dB); fullwave_ok=False
  - `C1_ProtocolB_CommonBandpass`: NRMSE(P): M0=0.989 -> M3=1.107 (delta=+0.118)
  - `C2_ProtocolB_CommonBandpass`: NRMSE(G): M0=0.982, M1=1.201, M2=1.203, M3=1.017 (imp vs M0=-3.5%); r(G): 0.846->-0.017
  - `C3_ProtocolB_CommonBandpass`: |dTheta_AVO|: M0=19.84°, M1=175.31°, M2=127.43°, M3=34.36°
  - `C4_ProtocolB_CommonBandpass`: Oracle gap |M3-M4|=0.1160 vs gain |M0-M3|=0.0000 (ratio=116023.55)
  - `C5_ProtocolB_CommonBandpass`: Far HF power vs Raw=-20.52 dB (limit <= 6.0 dB); fullwave_ok=False
