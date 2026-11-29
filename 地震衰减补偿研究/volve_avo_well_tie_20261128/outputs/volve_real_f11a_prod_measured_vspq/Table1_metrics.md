# Table 1: Volve Field Self-Calibrated Q-Compensation & AVO Well-Tie Quantitative Summary

| Protocol | Method | α (Ω_ref) | r(P) | NRMSE(P) | r(G) | NRMSE(G) | |Δθ_AVO| (°) | Horizon R² | Far HF Δ (dB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ProtocolA_StateMatched | M0_Raw | 5.0701 | 0.774 | 0.976 | 0.737 | 1.329 | 123.84 | 0.270 | +0.00 |
| ProtocolA_StateMatched | M1_Ctrl | 2.7384 | 0.752 | 0.918 | 0.652 | 1.605 | 145.42 | 0.589 | +6.54 |
| ProtocolA_StateMatched | M2_ConvInvQ | 2.7328 | 0.753 | 0.917 | 0.644 | 1.610 | 145.63 | 0.589 | +6.83 |
| ProtocolA_StateMatched | M3_Proposed | 2.5004 | 0.738 | 0.918 | 0.599 | 1.729 | 151.25 | 0.647 | +7.86 |
| ProtocolA_StateMatched | M4_Oracle | 0.6050 | 0.761 | 0.680 | 0.550 | 1.608 | 92.46 | 0.010 | +10.41 |
| ProtocolB_CommonBandpass | M0_Raw | 4.9121 | 0.747 | 0.857 | 0.806 | 0.910 | 12.91 | 0.611 | +0.00 |
| ProtocolB_CommonBandpass | M1_Ctrl | 3.3037 | 0.831 | 0.826 | 0.793 | 1.209 | 20.21 | 0.335 | +4.80 |
| ProtocolB_CommonBandpass | M2_ConvInvQ | 3.2959 | 0.831 | 0.826 | 0.785 | 1.214 | 22.50 | 0.286 | +5.10 |
| ProtocolB_CommonBandpass | M3_Proposed | 3.2683 | 0.832 | 0.828 | 0.779 | 1.246 | 25.28 | 0.221 | +5.69 |
| ProtocolB_CommonBandpass | M4_Oracle | 0.9423 | 0.890 | 0.718 | 0.666 | 1.753 | 23.10 | 0.029 | +9.77 |

## C1–C5 Acceptance Verdict: **FAIL / DIAGNOSTIC TRIGGERED**

- **C1_P_non_degradation**: PASS
- **C2_G_dual_protocol_gain**: FAIL
- **C3_polarization_convergence**: FAIL
- **C4_oracle_proximity**: FAIL
- **C5_physical_guardrails**: FAIL

  - `C1_ProtocolA_StateMatched`: NRMSE(P): M0=0.976 -> M3=0.918 (delta=-0.058)
  - `C2_ProtocolA_StateMatched`: NRMSE(G): M0=1.329, M1=1.605, M2=1.610, M3=1.729 (imp vs M0=-30.1%); r(G): 0.737->0.599
  - `C3_ProtocolA_StateMatched`: |dTheta_AVO|: M0=123.84°, M1=145.42°, M2=145.63°, M3=151.25°
  - `C4_ProtocolA_StateMatched`: Oracle gap |M3-M4|=0.1208 vs gain |M0-M3|=0.0000 (ratio=120774.75)
  - `C5_ProtocolA_StateMatched`: Far HF power vs Raw=+7.86 dB (limit <= 6.0 dB); fullwave_ok=False
  - `C1_ProtocolB_CommonBandpass`: NRMSE(P): M0=0.857 -> M3=0.828 (delta=-0.028)
  - `C2_ProtocolB_CommonBandpass`: NRMSE(G): M0=0.910, M1=1.209, M2=1.214, M3=1.246 (imp vs M0=-36.9%); r(G): 0.806->0.779
  - `C3_ProtocolB_CommonBandpass`: |dTheta_AVO|: M0=12.91°, M1=20.21°, M2=22.50°, M3=25.28°
  - `C4_ProtocolB_CommonBandpass`: Oracle gap |M3-M4|=0.5070 vs gain |M0-M3|=0.0000 (ratio=506991.11)
  - `C5_ProtocolB_CommonBandpass`: Far HF power vs Raw=+5.69 dB (limit <= 6.0 dB); fullwave_ok=False
