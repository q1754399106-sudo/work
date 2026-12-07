# Table 1: Volve AVO P0 Redesign Quantitative Summary (PB_IndivRefPhase + RMS rel_G)

| Protocol | Method | ref_φ (°) | α (Ω_ref) | r(P) | NRMSE(P) | r(G) | NRMSE(G) | |Δθ_AVO| (°) | Horizon R² | rel_G_RMS (obs/syn) | rel_G_pt (obs/syn) | Far HF Δ (dB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ProtocolA_StateMatched | M0_Raw | -115.0 | 1.2884 | 0.013 | 1.037 | -0.020 | 1.112 | 33.19 | 0.073 | 2.213/1.596 | -1.815/0.125 | +0.00 |
| ProtocolA_StateMatched | M1_Ctrl | -75.0 | 0.2741 | 0.269 | 0.966 | 0.146 | 1.000 | 49.71 | 0.883 | 1.874/1.616 | -1.815/-0.239 | -0.16 |
| ProtocolA_StateMatched | M2_ConvInvQ | -75.0 | 0.2710 | 0.271 | 0.966 | 0.173 | 0.991 | 48.63 | 0.858 | 1.826/1.612 | -1.859/-0.237 | -0.94 |
| ProtocolA_StateMatched | M3_Proposed | -70.0 | 0.2123 | 0.257 | 0.969 | -0.087 | 1.063 | 34.54 | 0.611 | 1.415/1.839 | -0.858/-0.574 | +3.77 |
| ProtocolA_StateMatched | M4_Oracle | -70.0 | 0.1954 | 0.239 | 0.972 | -0.149 | 1.081 | 34.32 | 0.568 | 1.314/1.911 | -0.769/-0.602 | +4.78 |
| ProtocolB_CommonBandpass | M0_Raw | -90.0 | 0.2117 | 0.344 | 0.984 | 0.288 | 0.979 | 19.97 | 0.880 | 2.600/1.346 | 3.366/0.395 | +0.00 |
| ProtocolB_CommonBandpass | M1_Ctrl | +10.0 | 0.0946 | 0.905 | 0.940 | 0.776 | 0.910 | 4.77 | 0.854 | 2.234/1.334 | -2.474/0.859 | +1.29 |
| ProtocolB_CommonBandpass | M2_ConvInvQ | +10.0 | 0.0945 | 0.904 | 0.940 | 0.774 | 0.913 | 4.45 | 0.848 | 2.180/1.334 | -2.352/0.859 | +0.57 |
| ProtocolB_CommonBandpass | M3_Proposed | +10.0 | 0.0555 | 0.888 | 0.954 | 0.684 | 0.939 | 4.44 | 0.640 | 1.793/1.334 | -1.683/0.859 | +7.18 |
| ProtocolB_CommonBandpass | M4_Oracle | +10.0 | 0.0479 | 0.882 | 0.957 | 0.679 | 0.941 | 4.56 | 0.591 | 1.667/1.334 | -1.557/0.859 | +8.17 |

## C1–C5 Acceptance Verdict: **FAIL / DIAGNOSTIC TRIGGERED**

- **C1_P_non_degradation**: PASS
- **C2_G_dual_protocol_gain**: FAIL
- **C3_polarization_convergence**: FAIL
- **C4_oracle_proximity**: PASS
- **C5_physical_guardrails**: FAIL

  - `C1_ProtocolA_StateMatched`: NRMSE(P): M0=1.037 -> M3=0.969 (delta=-0.068)
  - `C2_ProtocolA_StateMatched`: NRMSE(G): M0=1.112, M1=1.000, M2=0.991, M3=1.063 (imp vs M0=4.4%); r(G): -0.020->-0.087
  - `C3_ProtocolA_StateMatched`: |dTheta_AVO|: M0=33.19°, M1=49.71°, M2=48.63°, M3=34.54°
  - `C4_ProtocolA_StateMatched`: Oracle gap |M3-M4|=0.0186 vs gain |M0-M3|=0.0493 (ratio=0.38)
  - `C5_ProtocolA_StateMatched`: Far HF power vs Raw=+3.77 dB (limit <= 6.0 dB); fullwave_ok=True
  - `C1_ProtocolB_CommonBandpass`: NRMSE(P): M0=0.984 -> M3=0.954 (delta=-0.030)
  - `C2_ProtocolB_CommonBandpass`: NRMSE(G): M0=0.979, M1=0.910, M2=0.913, M3=0.939 (imp vs M0=4.1%); r(G): 0.288->0.684
  - `C3_ProtocolB_CommonBandpass`: |dTheta_AVO|: M0=19.97°, M1=4.77°, M2=4.45°, M3=4.44°
  - `C4_ProtocolB_CommonBandpass`: Oracle gap |M3-M4|=0.0022 vs gain |M0-M3|=0.0399 (ratio=0.06)
  - `C5_ProtocolB_CommonBandpass`: Far HF power vs Raw=+7.18 dB (limit <= 6.0 dB); fullwave_ok=True
