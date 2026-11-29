# Table 1: Volve Field Self-Calibrated Q-Compensation & AVO Well-Tie Quantitative Summary

| Protocol | Method | α (Ω_ref) | r(P) | NRMSE(P) | r(G) | NRMSE(G) | |Δθ_AVO| (°) | Horizon R² | Far HF Δ (dB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ProtocolA_StateMatched | M0_Raw | 5.0701 | 0.774 | 0.976 | 0.737 | 1.329 | 123.84 | 0.270 | +0.00 |
| ProtocolA_StateMatched | M1_Ctrl | 1.7925 | 0.852 | 0.852 | 0.836 | 1.124 | 13.33 | 0.749 | -3.06 |
| ProtocolA_StateMatched | M2_ConvInvQ | 1.7963 | 0.852 | 0.855 | 0.838 | 1.104 | 14.18 | 0.733 | -3.62 |
| ProtocolA_StateMatched | M3_Proposed | 0.8144 | 0.845 | 0.629 | 0.684 | 1.479 | 43.28 | -0.040 | +5.29 |
| ProtocolA_StateMatched | M4_Oracle | 1.0326 | 0.835 | 0.659 | 0.681 | 1.480 | 66.30 | -0.021 | +5.68 |
| ProtocolB_CommonBandpass | M0_Raw | 4.3091 | 0.649 | 0.836 | 0.762 | 0.772 | 15.59 | 0.611 | +0.00 |
| ProtocolB_CommonBandpass | M1_Ctrl | 1.6902 | 0.806 | 0.769 | 0.847 | 0.846 | 5.73 | 0.915 | -2.28 |
| ProtocolB_CommonBandpass | M2_ConvInvQ | 1.6887 | 0.805 | 0.772 | 0.850 | 0.827 | 6.07 | 0.911 | -2.96 |
| ProtocolB_CommonBandpass | M3_Proposed | 1.0461 | 0.896 | 0.711 | 0.780 | 1.439 | 13.49 | 0.447 | +7.16 |
| ProtocolB_CommonBandpass | M4_Oracle | 1.2959 | 0.883 | 0.700 | 0.793 | 1.329 | 15.33 | 0.417 | +6.98 |

## C1–C5 Acceptance Verdict: **FAIL / DIAGNOSTIC TRIGGERED**

- **C1_P_non_degradation**: PASS
- **C2_G_dual_protocol_gain**: FAIL
- **C3_polarization_convergence**: FAIL
- **C4_oracle_proximity**: FAIL
- **C5_physical_guardrails**: FAIL

  - `C1_ProtocolA_StateMatched`: NRMSE(P): M0=0.976 -> M3=0.629 (delta=-0.347)
  - `C2_ProtocolA_StateMatched`: NRMSE(G): M0=1.329, M1=1.124, M2=1.104, M3=1.479 (imp vs M0=-11.3%); r(G): 0.737->0.684
  - `C3_ProtocolA_StateMatched`: |dTheta_AVO|: M0=123.84°, M1=13.33°, M2=14.18°, M3=43.28°
  - `C4_ProtocolA_StateMatched`: Oracle gap |M3-M4|=0.0015 vs gain |M0-M3|=0.0000 (ratio=1546.94)
  - `C5_ProtocolA_StateMatched`: Far HF power vs Raw=+5.29 dB (limit <= 6.0 dB); fullwave_ok=False
  - `C1_ProtocolB_CommonBandpass`: NRMSE(P): M0=0.836 -> M3=0.711 (delta=-0.125)
  - `C2_ProtocolB_CommonBandpass`: NRMSE(G): M0=0.772, M1=0.846, M2=0.827, M3=1.439 (imp vs M0=-86.4%); r(G): 0.762->0.780
  - `C3_ProtocolB_CommonBandpass`: |dTheta_AVO|: M0=15.59°, M1=5.73°, M2=6.07°, M3=13.49°
  - `C4_ProtocolB_CommonBandpass`: Oracle gap |M3-M4|=0.1106 vs gain |M0-M3|=0.0000 (ratio=110565.05)
  - `C5_ProtocolB_CommonBandpass`: Far HF power vs Raw=+7.16 dB (limit <= 6.0 dB); fullwave_ok=False
