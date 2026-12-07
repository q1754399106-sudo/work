# Table 1: Volve AVO P0 Redesign Quantitative Summary (PB_IndivRefPhase + RMS rel_G)

| Protocol | Method | ref_φ (°) | α (Ω_ref) | r(P) | NRMSE(P) | r(G) | NRMSE(G) | |Δθ_AVO| (°) | Horizon R² | rel_G_RMS (obs/syn) | rel_G_pt (obs/syn) | Far HF Δ (dB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ProtocolA_StateMatched | M0_Raw | -65.0 | 5.3285 | 0.807 | 0.885 | 0.796 | 1.085 | 79.72 | 0.030 | 1.465/0.928 | -0.092/0.959 | +0.00 |
| ProtocolA_StateMatched | M1_Ctrl | -40.0 | 1.8518 | 0.813 | 0.886 | 0.858 | 0.899 | 12.04 | 0.857 | 1.488/1.022 | 1.185/0.887 | -5.22 |
| ProtocolA_StateMatched | M2_ConvInvQ | -40.0 | 1.8560 | 0.813 | 0.889 | 0.859 | 0.892 | 12.75 | 0.851 | 1.506/1.019 | 1.186/0.886 | -5.82 |
| ProtocolA_StateMatched | M3_Proposed | -45.0 | 0.9801 | 0.857 | 0.753 | 0.825 | 0.930 | 15.71 | 0.647 | 1.527/1.341 | 1.174/0.947 | -7.89 |
| ProtocolA_StateMatched | M4_Oracle | -45.0 | 1.5705 | 0.842 | 0.783 | 0.821 | 0.997 | 18.18 | 0.521 | 1.572/1.220 | 0.890/0.929 | -6.06 |
| ProtocolB_CommonBandpass | M0_Raw | -65.0 | 5.4992 | 0.814 | 0.795 | 0.853 | 0.796 | 6.58 | 0.603 | 1.458/1.078 | 1.961/0.977 | +0.00 |
| ProtocolB_CommonBandpass | M1_Ctrl | -40.0 | 1.8699 | 0.832 | 0.917 | 0.893 | 0.830 | 3.83 | 0.948 | 1.482/1.092 | 1.874/0.940 | -4.98 |
| ProtocolB_CommonBandpass | M2_ConvInvQ | -40.0 | 1.8689 | 0.832 | 0.917 | 0.899 | 0.815 | 3.85 | 0.948 | 1.501/1.092 | 1.910/0.940 | -5.92 |
| ProtocolB_CommonBandpass | M3_Proposed | -40.0 | 0.9365 | 0.853 | 0.923 | 0.799 | 1.050 | 9.67 | 0.779 | 1.522/1.092 | 1.563/0.940 | -1.44 |
| ProtocolB_CommonBandpass | M4_Oracle | -45.0 | 1.5665 | 0.863 | 0.882 | 0.828 | 1.036 | 8.37 | 0.772 | 1.540/1.089 | 1.408/0.946 | -0.45 |

## C1–C5 Acceptance Verdict: **FAIL / DIAGNOSTIC TRIGGERED**

- **C1_P_non_degradation**: FAIL
- **C2_G_dual_protocol_gain**: FAIL
- **C3_polarization_convergence**: FAIL
- **C4_oracle_proximity**: FAIL
- **C5_physical_guardrails**: FAIL

  - `C1_ProtocolA_StateMatched`: NRMSE(P): M0=0.885 -> M3=0.753 (delta=-0.132)
  - `C2_ProtocolA_StateMatched`: NRMSE(G): M0=1.085, M1=0.899, M2=0.892, M3=0.930 (imp vs M0=14.3%); r(G): 0.796->0.825
  - `C3_ProtocolA_StateMatched`: |dTheta_AVO|: M0=79.72°, M1=12.04°, M2=12.75°, M3=15.71°
  - `C4_ProtocolA_StateMatched`: Oracle gap |M3-M4|=0.0673 vs gain |M0-M3|=0.1555 (ratio=0.43)
  - `C5_ProtocolA_StateMatched`: Far HF power vs Raw=-7.89 dB (limit <= 6.0 dB); fullwave_ok=False
  - `C1_ProtocolB_CommonBandpass`: NRMSE(P): M0=0.795 -> M3=0.923 (delta=+0.128)
  - `C2_ProtocolB_CommonBandpass`: NRMSE(G): M0=0.796, M1=0.830, M2=0.815, M3=1.050 (imp vs M0=-31.9%); r(G): 0.853->0.799
  - `C3_ProtocolB_CommonBandpass`: |dTheta_AVO|: M0=6.58°, M1=3.83°, M2=3.85°, M3=9.67°
  - `C4_ProtocolB_CommonBandpass`: Oracle gap |M3-M4|=0.0138 vs gain |M0-M3|=0.0000 (ratio=13814.58)
  - `C5_ProtocolB_CommonBandpass`: Far HF power vs Raw=-1.44 dB (limit <= 6.0 dB); fullwave_ok=False
