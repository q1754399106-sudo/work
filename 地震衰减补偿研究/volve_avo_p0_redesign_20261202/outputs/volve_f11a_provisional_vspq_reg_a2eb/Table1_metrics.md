# Table 1: Volve AVO P0 Redesign Quantitative Summary (PB_IndivRefPhase + RMS rel_G)

| Protocol | Method | ref_φ (°) | α (Ω_ref) | r(P) | NRMSE(P) | r(G) | NRMSE(G) | |Δθ_AVO| (°) | Horizon R² | rel_G_RMS (obs/syn) | rel_G_pt (obs/syn) | Far HF Δ (dB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ProtocolA_StateMatched | M0_Raw | -65.0 | 5.3285 | 0.807 | 0.885 | 0.796 | 1.085 | 79.72 | 0.030 | 1.465/0.928 | -0.092/0.959 | +0.00 |
| ProtocolA_StateMatched | M1_Ctrl | -45.0 | 1.8655 | 0.826 | 0.832 | 0.838 | 0.970 | 12.24 | 0.693 | 1.503/1.078 | 0.996/0.926 | -2.19 |
| ProtocolA_StateMatched | M2_ConvInvQ | -45.0 | 1.8675 | 0.826 | 0.835 | 0.839 | 0.942 | 13.20 | 0.666 | 1.488/1.077 | 0.999/0.925 | -2.99 |
| ProtocolA_StateMatched | M3_Proposed | -45.0 | 1.4265 | 0.845 | 0.793 | 0.821 | 0.985 | 17.61 | 0.568 | 1.566/1.243 | 0.985/0.932 | -6.80 |
| ProtocolA_StateMatched | M4_Oracle | -45.0 | 0.3599 | 0.871 | 0.633 | 0.815 | 0.903 | 12.24 | 0.676 | 1.530/1.609 | 1.325/0.991 | -7.55 |
| ProtocolB_CommonBandpass | M0_Raw | -65.0 | 5.4992 | 0.814 | 0.795 | 0.853 | 0.796 | 6.58 | 0.603 | 1.458/1.078 | 1.961/0.977 | +0.00 |
| ProtocolB_CommonBandpass | M1_Ctrl | -45.0 | 1.9974 | 0.864 | 0.896 | 0.897 | 0.907 | 4.00 | 0.900 | 1.500/1.089 | 1.634/0.946 | -1.25 |
| ProtocolB_CommonBandpass | M2_ConvInvQ | -45.0 | 1.9950 | 0.864 | 0.897 | 0.898 | 0.877 | 4.57 | 0.891 | 1.487/1.089 | 1.659/0.946 | -2.13 |
| ProtocolB_CommonBandpass | M3_Proposed | -45.0 | 1.4123 | 0.871 | 0.897 | 0.824 | 1.045 | 8.71 | 0.777 | 1.547/1.089 | 1.477/0.946 | -0.94 |
| ProtocolB_CommonBandpass | M4_Oracle | -40.0 | 0.2833 | 0.847 | 0.731 | 0.719 | 1.023 | 8.66 | 0.731 | 1.525/1.092 | 1.509/0.940 | -0.30 |

## C1–C5 Acceptance Verdict: **FAIL / DIAGNOSTIC TRIGGERED**

- **C1_P_non_degradation**: FAIL
- **C2_G_dual_protocol_gain**: FAIL
- **C3_polarization_convergence**: FAIL
- **C4_oracle_proximity**: FAIL
- **C5_physical_guardrails**: FAIL

  - `C1_ProtocolA_StateMatched`: NRMSE(P): M0=0.885 -> M3=0.793 (delta=-0.093)
  - `C2_ProtocolA_StateMatched`: NRMSE(G): M0=1.085, M1=0.970, M2=0.942, M3=0.985 (imp vs M0=9.2%); r(G): 0.796->0.821
  - `C3_ProtocolA_StateMatched`: |dTheta_AVO|: M0=79.72°, M1=12.24°, M2=13.20°, M3=17.61°
  - `C4_ProtocolA_StateMatched`: Oracle gap |M3-M4|=0.0818 vs gain |M0-M3|=0.1002 (ratio=0.82)
  - `C5_ProtocolA_StateMatched`: Far HF power vs Raw=-6.80 dB (limit <= 6.0 dB); fullwave_ok=False
  - `C1_ProtocolB_CommonBandpass`: NRMSE(P): M0=0.795 -> M3=0.897 (delta=+0.102)
  - `C2_ProtocolB_CommonBandpass`: NRMSE(G): M0=0.796, M1=0.907, M2=0.877, M3=1.045 (imp vs M0=-31.3%); r(G): 0.853->0.824
  - `C3_ProtocolB_CommonBandpass`: |dTheta_AVO|: M0=6.58°, M1=4.00°, M2=4.57°, M3=8.71°
  - `C4_ProtocolB_CommonBandpass`: Oracle gap |M3-M4|=0.0216 vs gain |M0-M3|=0.0000 (ratio=21574.34)
  - `C5_ProtocolB_CommonBandpass`: Far HF power vs Raw=-0.94 dB (limit <= 6.0 dB); fullwave_ok=False
