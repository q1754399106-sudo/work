# Table 1: Volve AVO P0 Redesign Quantitative Summary (PB_IndivRefPhase + RMS rel_G)

| Protocol | Method | ref_φ (°) | α (Ω_ref) | r(P) | NRMSE(P) | r(G) | NRMSE(G) | |Δθ_AVO| (°) | Horizon R² | rel_G_RMS (obs/syn) | rel_G_pt (obs/syn) | Far HF Δ (dB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ProtocolA_StateMatched | M0_Raw | +5.0 | 0.0005 | 0.840 | 0.669 | 0.402 | 0.917 | 120.92 | 0.962 | 0.265/0.870 | -0.159/0.670 | +0.00 |
| ProtocolA_StateMatched | M1_Ctrl | -5.0 | 0.0002 | 0.946 | 0.475 | 0.188 | 1.000 | 70.09 | 0.902 | 0.313/1.030 | -0.087/0.931 | +2.88 |
| ProtocolA_StateMatched | M2_ConvInvQ | -5.0 | 0.0002 | 0.946 | 0.474 | 0.177 | 1.017 | 75.82 | 0.898 | 0.440/1.030 | -0.143/0.932 | +2.88 |
| ProtocolA_StateMatched | M3_Proposed | -5.0 | 0.0002 | 0.982 | 0.226 | 0.985 | 0.172 | 5.73 | 0.990 | 1.176/1.083 | 1.143/1.020 | +6.94 |
| ProtocolA_StateMatched | M4_Oracle | +0.0 | 0.0002 | 0.984 | 0.182 | 0.987 | 0.164 | 2.11 | 0.991 | 1.020/1.034 | -1.095/-1.116 | +6.43 |
| ProtocolB_CommonBandpass | M0_Raw | -5.0 | 0.0008 | 0.977 | 0.429 | 0.914 | 0.595 | 8.47 | 0.989 | 0.300/0.717 | -0.302/-0.854 | +0.00 |
| ProtocolB_CommonBandpass | M1_Ctrl | +0.0 | 0.0004 | 0.941 | 0.355 | 0.886 | 0.541 | 15.89 | 0.982 | 0.383/0.717 | -0.304/-0.836 | +4.97 |
| ProtocolB_CommonBandpass | M2_ConvInvQ | +0.0 | 0.0004 | 0.940 | 0.360 | 0.966 | 0.345 | 3.41 | 0.996 | 0.570/0.717 | -0.609/-0.836 | +5.49 |
| ProtocolB_CommonBandpass | M3_Proposed | +0.0 | 0.0003 | 0.893 | 0.452 | 0.939 | 0.356 | 0.29 | 0.996 | 0.682/0.717 | -0.821/-0.836 | +9.08 |
| ProtocolB_CommonBandpass | M4_Oracle | +0.0 | 0.0004 | 0.910 | 0.424 | 0.957 | 0.302 | 0.10 | 0.996 | 0.660/0.717 | -0.780/-0.836 | +8.38 |

## C1–C5 Acceptance Verdict: **FAIL / DIAGNOSTIC TRIGGERED**

- **C1_P_non_degradation**: PASS
- **C2_G_dual_protocol_gain**: FAIL
- **C3_polarization_convergence**: PASS
- **C4_oracle_proximity**: PASS
- **C5_physical_guardrails**: FAIL

  - `C1_ProtocolA_StateMatched`: NRMSE(P): M0=0.669 -> M3=0.226 (delta=-0.443)
  - `C2_ProtocolA_StateMatched`: NRMSE(G): M0=0.917, M1=1.000, M2=1.017, M3=0.172 (imp vs M0=81.2%); r(G): 0.402->0.985
  - `C3_ProtocolA_StateMatched`: |dTheta_AVO|: M0=120.92°, M1=70.09°, M2=75.82°, M3=5.73°
  - `C4_ProtocolA_StateMatched`: Oracle gap |M3-M4|=0.0086 vs gain |M0-M3|=0.7447 (ratio=0.01)
  - `C5_ProtocolA_StateMatched`: Far HF power vs Raw=+6.94 dB (limit <= 6.0 dB); fullwave_ok=True
  - `C1_ProtocolB_CommonBandpass`: NRMSE(P): M0=0.429 -> M3=0.452 (delta=+0.023)
  - `C2_ProtocolB_CommonBandpass`: NRMSE(G): M0=0.595, M1=0.541, M2=0.345, M3=0.356 (imp vs M0=40.2%); r(G): 0.914->0.939
  - `C3_ProtocolB_CommonBandpass`: |dTheta_AVO|: M0=8.47°, M1=15.89°, M2=3.41°, M3=0.29°
  - `C4_ProtocolB_CommonBandpass`: Oracle gap |M3-M4|=0.0534 vs gain |M0-M3|=0.2388 (ratio=0.22)
  - `C5_ProtocolB_CommonBandpass`: Far HF power vs Raw=+9.08 dB (limit <= 6.0 dB); fullwave_ok=True
