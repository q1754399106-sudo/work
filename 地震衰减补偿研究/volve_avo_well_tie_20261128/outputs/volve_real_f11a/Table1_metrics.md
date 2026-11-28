# Table 1: Volve Field Self-Calibrated Q-Compensation & AVO Well-Tie Quantitative Summary

| Protocol | Method | α (Ω_ref) | r(P) | NRMSE(P) | r(G) | NRMSE(G) | |Δθ_AVO| (°) | Horizon R² | Far HF Δ (dB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ProtocolA_StateMatched | M0_Raw | 5.0701 | 0.774 | 0.976 | 0.737 | 1.329 | 123.84 | 0.270 | +0.00 |
| ProtocolA_StateMatched | M1_Ctrl | 1.7899 | 0.816 | 0.922 | 0.851 | 1.025 | 13.49 | 0.894 | -6.07 |
| ProtocolA_StateMatched | M2_ConvInvQ | 1.7929 | 0.817 | 0.923 | 0.853 | 1.021 | 12.85 | 0.894 | -6.46 |
| ProtocolA_StateMatched | M3_Proposed | 2.3300 | 0.811 | 0.913 | 0.857 | 0.855 | 12.78 | 0.921 | -19.65 |
| ProtocolA_StateMatched | M4_Oracle | 2.3604 | 0.766 | 0.851 | 0.850 | 0.770 | 13.91 | 0.937 | -32.84 |
| ProtocolB_CommonBandpass | M0_Raw | 5.1797 | 0.605 | 1.083 | 0.769 | 0.985 | 15.50 | 0.611 | +0.00 |
| ProtocolB_CommonBandpass | M1_Ctrl | 1.9003 | 0.846 | 0.968 | 0.884 | 0.989 | 3.76 | 0.963 | -6.33 |
| ProtocolB_CommonBandpass | M2_ConvInvQ | 1.9006 | 0.847 | 0.966 | 0.890 | 0.978 | 3.67 | 0.964 | -7.02 |
| ProtocolB_CommonBandpass | M3_Proposed | 2.2501 | 0.811 | 0.909 | 0.855 | 0.803 | 4.83 | 0.968 | -15.44 |
| ProtocolB_CommonBandpass | M4_Oracle | 2.0324 | 0.761 | 0.785 | 0.753 | 0.786 | 3.98 | 0.976 | -29.74 |

## C1–C5 Acceptance Verdict: **FAIL / DIAGNOSTIC TRIGGERED**

- **C1_P_non_degradation**: PASS
- **C2_G_dual_protocol_gain**: PASS
- **C3_polarization_convergence**: FAIL
- **C4_oracle_proximity**: PASS
- **C5_physical_guardrails**: PASS

  - `C1_ProtocolA_StateMatched`: NRMSE(P): M0=0.976 -> M3=0.913 (delta=-0.063)
  - `C2_ProtocolA_StateMatched`: NRMSE(G): M0=1.329, M1=1.025, M2=1.021, M3=0.855 (imp vs M0=35.7%); r(G): 0.737->0.857
  - `C3_ProtocolA_StateMatched`: |dTheta_AVO|: M0=123.84°, M1=13.49°, M2=12.85°, M3=12.78°
  - `C4_ProtocolA_StateMatched`: Oracle gap |M3-M4|=0.0846 vs gain |M0-M3|=0.4741 (ratio=0.18)
  - `C5_ProtocolA_StateMatched`: Far HF power vs Raw=-19.65 dB (limit <= 6.0 dB); fullwave_ok=True
  - `C1_ProtocolB_CommonBandpass`: NRMSE(P): M0=1.083 -> M3=0.909 (delta=-0.174)
  - `C2_ProtocolB_CommonBandpass`: NRMSE(G): M0=0.985, M1=0.989, M2=0.978, M3=0.803 (imp vs M0=18.4%); r(G): 0.769->0.855
  - `C3_ProtocolB_CommonBandpass`: |dTheta_AVO|: M0=15.50°, M1=3.76°, M2=3.67°, M3=4.83°
  - `C4_ProtocolB_CommonBandpass`: Oracle gap |M3-M4|=0.0175 vs gain |M0-M3|=0.1812 (ratio=0.10)
  - `C5_ProtocolB_CommonBandpass`: Far HF power vs Raw=-15.44 dB (limit <= 6.0 dB); fullwave_ok=True
