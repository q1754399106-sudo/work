# Table 1: Volve AVO P0 Redesign Quantitative Summary (PB_IndivRefPhase + RMS rel_G)

| Protocol | Method | ref_φ (°) | α (Ω_ref) | r(P) | NRMSE(P) | r(G) | NRMSE(G) | |Δθ_AVO| (°) | Horizon R² | rel_G_RMS (obs/syn) | rel_G_pt (obs/syn) | Far HF Δ (dB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ProtocolA_StateMatched | M0_Raw | -115.0 | 1.2884 | 0.013 | 1.037 | -0.020 | 1.112 | 33.19 | 0.073 | 2.213/1.596 | -1.815/0.125 | +0.00 |
| ProtocolA_StateMatched | M1_Ctrl | -70.0 | 0.3844 | 0.325 | 0.951 | 0.056 | 1.038 | 40.14 | 0.694 | 1.551/1.797 | -0.786/-0.416 | +3.70 |
| ProtocolA_StateMatched | M2_ConvInvQ | -70.0 | 0.3826 | 0.327 | 0.951 | 0.059 | 1.035 | 38.96 | 0.685 | 1.528/1.794 | -0.807/-0.417 | +3.09 |
| ProtocolA_StateMatched | M3_Proposed | -75.0 | 0.3257 | 0.260 | 0.967 | -0.020 | 1.050 | 39.68 | 0.673 | 1.586/1.748 | -1.016/-0.346 | +1.77 |
| ProtocolA_StateMatched | M4_Oracle | -70.0 | 0.1954 | 0.239 | 0.972 | -0.149 | 1.081 | 34.32 | 0.568 | 1.314/1.911 | -0.769/-0.602 | +4.78 |
| ProtocolB_CommonBandpass | M0_Raw | -90.0 | 0.2117 | 0.344 | 0.984 | 0.288 | 0.979 | 19.97 | 0.880 | 2.600/1.346 | 3.366/0.395 | +0.00 |
| ProtocolB_CommonBandpass | M1_Ctrl | -10.0 | 0.1128 | 0.915 | 0.940 | 0.759 | 0.913 | 10.98 | 0.777 | 1.943/1.329 | -1.055/0.862 | +4.16 |
| ProtocolB_CommonBandpass | M2_ConvInvQ | -10.0 | 0.1122 | 0.915 | 0.940 | 0.754 | 0.916 | 10.88 | 0.772 | 1.919/1.329 | -1.053/0.862 | +4.05 |
| ProtocolB_CommonBandpass | M3_Proposed | +5.0 | 0.0887 | 0.900 | 0.950 | 0.712 | 0.933 | 4.33 | 0.732 | 1.982/1.333 | -1.710/0.880 | +5.38 |
| ProtocolB_CommonBandpass | M4_Oracle | +10.0 | 0.0479 | 0.882 | 0.957 | 0.679 | 0.941 | 4.56 | 0.591 | 1.667/1.334 | -1.557/0.859 | +8.17 |

## C1–C5 Acceptance Verdict: **FAIL / DIAGNOSTIC TRIGGERED**

- **C1_P_non_degradation**: PASS
- **C2_G_dual_protocol_gain**: FAIL
- **C3_polarization_convergence**: FAIL
- **C4_oracle_proximity**: FAIL
- **C5_physical_guardrails**: PASS

  - `C1_ProtocolA_StateMatched`: NRMSE(P): M0=1.037 -> M3=0.967 (delta=-0.069)
  - `C2_ProtocolA_StateMatched`: NRMSE(G): M0=1.112, M1=1.038, M2=1.035, M3=1.050 (imp vs M0=5.6%); r(G): -0.020->-0.020
  - `C3_ProtocolA_StateMatched`: |dTheta_AVO|: M0=33.19°, M1=40.14°, M2=38.96°, M3=39.68°
  - `C4_ProtocolA_StateMatched`: Oracle gap |M3-M4|=0.0318 vs gain |M0-M3|=0.0625 (ratio=0.51)
  - `C5_ProtocolA_StateMatched`: Far HF power vs Raw=+1.77 dB (limit <= 6.0 dB); fullwave_ok=True
  - `C1_ProtocolB_CommonBandpass`: NRMSE(P): M0=0.984 -> M3=0.950 (delta=-0.035)
  - `C2_ProtocolB_CommonBandpass`: NRMSE(G): M0=0.979, M1=0.913, M2=0.916, M3=0.933 (imp vs M0=4.7%); r(G): 0.288->0.712
  - `C3_ProtocolB_CommonBandpass`: |dTheta_AVO|: M0=19.97°, M1=10.98°, M2=10.88°, M3=4.33°
  - `C4_ProtocolB_CommonBandpass`: Oracle gap |M3-M4|=0.0087 vs gain |M0-M3|=0.0463 (ratio=0.19)
  - `C5_ProtocolB_CommonBandpass`: Far HF power vs Raw=+5.38 dB (limit <= 6.0 dB); fullwave_ok=True
