# Table 1: Volve Field Self-Calibrated Q-Compensation & AVO Well-Tie Quantitative Summary

| Protocol | Method | α (Ω_ref) | r(P) | NRMSE(P) | r(G) | NRMSE(G) | |Δθ_AVO| (°) | Horizon R² | Far HF Δ (dB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ProtocolA_StateMatched | M0_Raw | 5.0701 | 0.774 | 0.976 | 0.737 | 1.329 | 123.84 | 0.270 | +0.00 |
| ProtocolA_StateMatched | M1_Ctrl | 2.7384 | 0.752 | 0.918 | 0.652 | 1.605 | 145.42 | 0.589 | +6.54 |
| ProtocolA_StateMatched | M2_ConvInvQ | 2.7328 | 0.753 | 0.917 | 0.644 | 1.610 | 145.63 | 0.589 | +6.83 |
| ProtocolA_StateMatched | M3_Proposed | 2.8493 | 0.755 | 0.918 | 0.643 | 1.613 | 145.46 | 0.590 | +6.87 |
| ProtocolA_StateMatched | M4_Oracle | 0.4638 | 0.844 | 0.696 | 0.755 | 1.172 | 4.71 | 0.761 | +4.95 |
| ProtocolB_CommonBandpass | M0_Raw | 4.9518 | 0.749 | 0.860 | 0.807 | 0.915 | 12.88 | 0.611 | +0.00 |
| ProtocolB_CommonBandpass | M1_Ctrl | 3.3241 | 0.832 | 0.831 | 0.792 | 1.218 | 20.18 | 0.335 | +4.80 |
| ProtocolB_CommonBandpass | M2_ConvInvQ | 3.3162 | 0.833 | 0.831 | 0.785 | 1.223 | 22.46 | 0.286 | +5.10 |
| ProtocolB_CommonBandpass | M3_Proposed | 3.4056 | 0.832 | 0.830 | 0.785 | 1.216 | 22.24 | 0.298 | +5.09 |
| ProtocolB_CommonBandpass | M4_Oracle | 0.5417 | 0.956 | 0.735 | 0.821 | 1.266 | 0.40 | 0.920 | +2.78 |

## C1–C5 Acceptance Verdict: **FAIL / DIAGNOSTIC TRIGGERED**

- **C1_P_non_degradation**: PASS
- **C2_G_dual_protocol_gain**: FAIL
- **C3_polarization_convergence**: FAIL
- **C4_oracle_proximity**: FAIL
- **C5_physical_guardrails**: FAIL

  - `C1_ProtocolA_StateMatched`: NRMSE(P): M0=0.976 -> M3=0.918 (delta=-0.058)
  - `C2_ProtocolA_StateMatched`: NRMSE(G): M0=1.329, M1=1.605, M2=1.610, M3=1.613 (imp vs M0=-21.4%); r(G): 0.737->0.643
  - `C3_ProtocolA_StateMatched`: |dTheta_AVO|: M0=123.84°, M1=145.42°, M2=145.63°, M3=145.46°
  - `C4_ProtocolA_StateMatched`: Oracle gap |M3-M4|=0.4417 vs gain |M0-M3|=0.0000 (ratio=441724.35)
  - `C5_ProtocolA_StateMatched`: Far HF power vs Raw=+6.87 dB (limit <= 6.0 dB); fullwave_ok=False
  - `C1_ProtocolB_CommonBandpass`: NRMSE(P): M0=0.860 -> M3=0.830 (delta=-0.030)
  - `C2_ProtocolB_CommonBandpass`: NRMSE(G): M0=0.915, M1=1.218, M2=1.223, M3=1.216 (imp vs M0=-32.8%); r(G): 0.807->0.785
  - `C3_ProtocolB_CommonBandpass`: |dTheta_AVO|: M0=12.88°, M1=20.18°, M2=22.46°, M3=22.24°
  - `C4_ProtocolB_CommonBandpass`: Oracle gap |M3-M4|=0.0502 vs gain |M0-M3|=0.0000 (ratio=50244.86)
  - `C5_ProtocolB_CommonBandpass`: Far HF power vs Raw=+5.09 dB (limit <= 6.0 dB); fullwave_ok=False
