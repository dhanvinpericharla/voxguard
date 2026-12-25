"""Step 3c. Things that must NOT differ between real and AI clips (they are not voice clues): loudness, edges, silence floor."""

import sys, csv, glob, os, numpy as np, soundfile as sf

sys.path.insert(0, "/voxguard/code")
import vg_phone as vp

B = "/voxguard"
w = csv.writer(open(f"{B}/tables/_leakage.csv", "w", newline=""))
w.writerow(["clip_id", "version", "level_db", "peak_db", "lead_s", "trail_s", "floor_db", "dc"])
for v in ("clean", "phone_ideal", "phone_real"):
    for p in sorted(glob.glob(f"{B}/audio/{v}/*.*")):
        x, sr = sf.read(p)
        n = int(0.01 * sr)
        m = len(x) // n
        e = 10 * np.log10(np.mean(x[: m * n].reshape(m, n) ** 2, 1) + 1e-12)
        top = np.percentile(e, 95)
        k = np.flatnonzero(e > top - 30)
        w.writerow(
            [
                os.path.splitext(os.path.basename(p))[0],
                v,
                round(20 * np.log10(vp.active_rms(x, sr)), 3),
                round(20 * np.log10(np.abs(x).max() + 1e-9), 3),
                k[0] * 0.01,
                (m - 1 - k[-1]) * 0.01,
                round(float(np.percentile(e, 2) - top), 3),
                round(float(x.mean()), 7),
            ]
        )
print("DONE")
