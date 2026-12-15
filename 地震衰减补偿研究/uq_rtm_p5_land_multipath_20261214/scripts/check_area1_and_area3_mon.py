"""Quick check of AREA_1 depth/time alignment and AREA_3 monitor channels 2/3/4."""
import numpy as np
from audit_usgs_ds32 import EX_DIR, read_usgs_segy

m1, h1, t1 = read_usgs_segy(EX_DIR / "application/Disk 1/AREA_1/VSP/RAWVSP.SGY", 4000)
m = h1["tracf"] == 1
d1 = h1["offset"][m]
sub1 = t1[m]
pks1 = np.max(np.abs(sub1), axis=1)
tpk1 = np.argmax(np.abs(sub1), axis=1) * m1["dt_s"]
print("AREA_1 ch1: n=", len(d1), "offset_ft=", d1.min(), "..", d1.max(), "sample (idx, depth_ft, tpk_s):")
for i in [0, 25, 50, 100, 150, 200, 240, 250]:
    if i < len(d1):
        print(f"  i={i:3d} depth={d1[i]:5d} ft ({d1[i]*0.3048:6.1f} m) tpk={tpk1[i]:.3f} s pk={pks1[i]:.3g}")

m3, h3, t3 = read_usgs_segy(EX_DIR / "application/Disk 1/AREA_3/VSP/RAWVSP.SGY", 4000)
dt3 = m3["dt_s"]
print("\nAREA_3 channels (1=downhole, 2=accel, 3=downhole monitor, 4=surface ref):")
for ch in [1, 2, 3, 4]:
    sub = t3[h3["tracf"] == ch]
    rms = np.sqrt(np.mean(sub ** 2, axis=1))
    tpk = np.argmax(np.abs(sub), axis=1) * dt3
    # Check correlation of monitor ch spectral centroid with shot index (source drift!)
    p_hi = []
    for row in sub:
        i0 = max(0, int(np.argmax(np.abs(row))) - 20)
        seg = row[i0 : min(len(row), i0 + 100)]
        if len(seg) >= 32:
            fs = np.fft.rfftfreq(256, d=dt3)
            amp = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), n=256))
            fm = (fs >= 15) & (fs <= 55)
            p_hi.append(float(np.sum(fs[fm] * amp[fm]) / max(np.sum(amp[fm]), 1e-30)))
    r_drift = float(np.corrcoef(np.arange(len(p_hi)), p_hi)[0, 1]) if len(p_hi) > 5 else np.nan
    print(f"  ch={ch}: n={len(sub)}, rms p10/p50/p90={np.percentile(rms,[10,50,90]).round(2)}, tpk_med={np.median(tpk):.3f}s, fc_med={np.median(p_hi):.1f}Hz, fc_drift_r_vs_idx={r_drift:+.3f}")
