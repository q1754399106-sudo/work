# Table 1: Volve Field Self-Calibrated Q-Compensation & AVO Well-Tie Quantitative Summary

| Protocol | Method | α (Ω_ref) | r(P) | NRMSE(P) | r(G) | NRMSE(G) | |Δθ_AVO| (°) | Horizon R² | Far HF Δ (dB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ProtocolA_StateMatched | M0_Raw | 0.9885 | 0.221 | 0.975 | 0.157 | 1.011 | 31.48 | -0.038 | +0.00 |
| ProtocolA_StateMatched | M1_Ctrl | 2.3653 | 0.328 | 0.989 | 0.321 | 1.193 | 77.08 | 0.072 | -11.28 |
| ProtocolA_StateMatched | M2_ConvInvQ | 2.3552 | 0.387 | 0.950 | 0.441 | 1.157 | 55.74 | 0.302 | -12.70 |
| ProtocolA_StateMatched | M3_Proposed | 0.2423 | 0.574 | 0.820 | 0.590 | 0.948 | 145.59 | 0.441 | -44.03 |
| ProtocolA_StateMatched | M4_Oracle | 0.2052 | 0.210 | 0.979 | -0.172 | 1.144 | 47.52 | 0.621 | +10.83 |
| ProtocolB_CommonBandpass | M0_Raw | 0.0190 | -0.001 | 1.000 | -0.082 | 1.001 | 152.31 | 0.526 | +0.00 |
| ProtocolB_CommonBandpass | M1_Ctrl | 1.4743 | 0.770 | 0.767 | 0.545 | 0.841 | 42.78 | 0.927 | -5.19 |
| ProtocolB_CommonBandpass | M2_ConvInvQ | 1.4642 | 0.763 | 0.771 | 0.622 | 0.784 | 42.25 | 0.912 | -5.85 |
| ProtocolB_CommonBandpass | M3_Proposed | 0.1769 | 0.794 | 0.673 | 0.668 | 0.782 | 44.55 | 0.946 | -36.47 |
| ProtocolB_CommonBandpass | M4_Oracle | 0.0141 | 0.325 | 0.995 | 0.151 | 0.996 | 64.12 | 0.903 | +8.98 |

## C1–C5 Acceptance Verdict: **FAIL / DIAGNOSTIC TRIGGERED**

- **C1_P_non_degradation**: PASS
- **C2_G_dual_protocol_gain**: FAIL
- **C3_polarization_convergence**: FAIL
- **C4_oracle_proximity**: FAIL
- **C5_physical_guardrails**: PASS

  - `C1_ProtocolA_StateMatched`: NRMSE(P): M0=0.975 -> M3=0.820 (delta=-0.155)
  - `C2_ProtocolA_StateMatched`: NRMSE(G): M0=1.011, M1=1.193, M2=1.157, M3=0.948 (imp vs M0=6.2%); r(G): 0.157->0.590
  - `C3_ProtocolA_StateMatched`: |dTheta_AVO|: M0=31.48°, M1=77.08°, M2=55.74°, M3=145.59°
  - `C4_ProtocolA_StateMatched`: Oracle gap |M3-M4|=0.1958 vs gain |M0-M3|=0.0623 (ratio=3.14)
  - `C5_ProtocolA_StateMatched`: Far HF power vs Raw=-44.03 dB (limit <= 6.0 dB); fullwave_ok=True
  - `C1_ProtocolB_CommonBandpass`: NRMSE(P): M0=1.000 -> M3=0.673 (delta=-0.327)
  - `C2_ProtocolB_CommonBandpass`: NRMSE(G): M0=1.001, M1=0.841, M2=0.784, M3=0.782 (imp vs M0=21.9%); r(G): -0.082->0.668
  - `C3_ProtocolB_CommonBandpass`: |dTheta_AVO|: M0=152.31°, M1=42.78°, M2=42.25°, M3=44.55°
  - `C4_ProtocolB_CommonBandpass`: Oracle gap |M3-M4|=0.2139 vs gain |M0-M3|=0.2187 (ratio=0.98)
  - `C5_ProtocolB_CommonBandpass`: Far HF power vs Raw=-36.47 dB (limit <= 6.0 dB); fullwave_ok=True
