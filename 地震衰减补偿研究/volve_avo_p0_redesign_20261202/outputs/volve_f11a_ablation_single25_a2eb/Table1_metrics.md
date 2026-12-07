# Table 1: Volve AVO P0 Redesign Quantitative Summary (PB_IndivRefPhase + RMS rel_G)

| Protocol | Method | ref_φ (°) | α (Ω_ref) | r(P) | NRMSE(P) | r(G) | NRMSE(G) | |Δθ_AVO| (°) | Horizon R² | rel_G_RMS (obs/syn) | rel_G_pt (obs/syn) | Far HF Δ (dB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ProtocolA_StateMatched | M0_Raw | -65.0 | 5.3285 | 0.807 | 0.885 | 0.796 | 1.085 | 79.72 | 0.030 | 1.465/0.928 | -0.092/0.959 | +0.00 |
| ProtocolA_StateMatched | M1_Ctrl | -55.0 | 2.0096 | 0.822 | 0.741 | 0.732 | 1.266 | 36.84 | -0.042 | 1.548/1.057 | 0.265/1.036 | +4.43 |
| ProtocolA_StateMatched | M2_ConvInvQ | -55.0 | 2.0046 | 0.823 | 0.739 | 0.725 | 1.240 | 41.14 | -0.057 | 1.531/1.058 | 0.235/1.035 | +3.89 |
| ProtocolA_StateMatched | M3_Proposed | -50.0 | 2.5683 | 0.840 | 0.836 | 0.832 | 0.992 | 18.73 | 0.389 | 1.568/1.095 | 0.785/0.916 | -6.87 |
| ProtocolA_StateMatched | M4_Oracle | -45.0 | 1.5705 | 0.842 | 0.783 | 0.821 | 0.997 | 18.18 | 0.521 | 1.572/1.220 | 0.890/0.929 | -6.06 |
| ProtocolB_CommonBandpass | M0_Raw | -65.0 | 5.4992 | 0.814 | 0.795 | 0.853 | 0.796 | 6.58 | 0.603 | 1.458/1.078 | 1.961/0.977 | +0.00 |
| ProtocolB_CommonBandpass | M1_Ctrl | -50.0 | 2.4396 | 0.869 | 0.855 | 0.834 | 1.144 | 7.72 | 0.678 | 1.607/1.087 | 1.099/0.952 | +4.53 |
| ProtocolB_CommonBandpass | M2_ConvInvQ | -50.0 | 2.4308 | 0.869 | 0.856 | 0.823 | 1.124 | 9.34 | 0.631 | 1.594/1.087 | 1.100/0.952 | +4.26 |
| ProtocolB_CommonBandpass | M3_Proposed | -50.0 | 2.5650 | 0.859 | 0.869 | 0.862 | 0.922 | 7.60 | 0.790 | 1.521/1.087 | 1.345/0.952 | -1.69 |
| ProtocolB_CommonBandpass | M4_Oracle | -45.0 | 1.5665 | 0.863 | 0.882 | 0.828 | 1.036 | 8.37 | 0.772 | 1.540/1.089 | 1.408/0.946 | -0.45 |

## C1–C5 Acceptance Verdict: **FAIL / DIAGNOSTIC TRIGGERED**

- **C1_P_non_degradation**: FAIL
- **C2_G_dual_protocol_gain**: FAIL
- **C3_polarization_convergence**: FAIL
- **C4_oracle_proximity**: FAIL
- **C5_physical_guardrails**: FAIL

  - `C1_ProtocolA_StateMatched`: NRMSE(P): M0=0.885 -> M3=0.836 (delta=-0.049)
  - `C2_ProtocolA_StateMatched`: NRMSE(G): M0=1.085, M1=1.266, M2=1.240, M3=0.992 (imp vs M0=8.6%); r(G): 0.796->0.832
  - `C3_ProtocolA_StateMatched`: |dTheta_AVO|: M0=79.72°, M1=36.84°, M2=41.14°, M3=18.73°
  - `C4_ProtocolA_StateMatched`: Oracle gap |M3-M4|=0.0051 vs gain |M0-M3|=0.0934 (ratio=0.05)
  - `C5_ProtocolA_StateMatched`: Far HF power vs Raw=-6.87 dB (limit <= 6.0 dB); fullwave_ok=False
  - `C1_ProtocolB_CommonBandpass`: NRMSE(P): M0=0.795 -> M3=0.869 (delta=+0.074)
  - `C2_ProtocolB_CommonBandpass`: NRMSE(G): M0=0.796, M1=1.144, M2=1.124, M3=0.922 (imp vs M0=-15.9%); r(G): 0.853->0.862
  - `C3_ProtocolB_CommonBandpass`: |dTheta_AVO|: M0=6.58°, M1=7.72°, M2=9.34°, M3=7.60°
  - `C4_ProtocolB_CommonBandpass`: Oracle gap |M3-M4|=0.1134 vs gain |M0-M3|=0.0000 (ratio=113352.03)
  - `C5_ProtocolB_CommonBandpass`: Far HF power vs Raw=-1.69 dB (limit <= 6.0 dB); fullwave_ok=False
