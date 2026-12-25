"""Step 3. Measure every clue on every version of every clip.   usage: python step3_measure.py worker n_workers [only_ai]   (safe to re-run)"""

import sys, os, glob, csv, time, numpy as np, soundfile as sf

sys.path.insert(0, "/voxguard/code")
import vg_features as vf

B = "/voxguard"
k, n = int(sys.argv[1]), int(sys.argv[2])
only = sys.argv[3] if len(sys.argv) > 3 else ""
out = f"{B}/tables/_features_{only}{k}.csv"
COL = [
    "clip_id",
    "version",
    "duration_s",
    "n_pauses",
    "n_breaths",
    "breath_level_db",
    "voiced_s",
    "f0_median",
    "f0_floor",
    "f0_ceiling",
    "audit_background_db",
    "wide_50_300",
    "wide_3400_5500",
    "wide_5500_7900",
] + sum(vf.CLUES.values(), [])
done = set()
for f in glob.glob(f"{B}/tables/_features_*.csv"):
    done |= {(r["clip_id"], r["version"]) for r in csv.DictReader(open(f))}
new = not os.path.exists(out)
fh = open(out, "a", newline="")
w = csv.DictWriter(fh, COL, extrasaction="ignore")
if new:
    w.writeheader()
J = [
    (v, p)
    for v in ("clean", "phone_ideal", "phone_real", "real_call")
    for p in sorted(glob.glob(f"{B}/audio/{v}/*.*"))
]
J.sort(key=lambda q: os.path.basename(q[1]))
J = [q for q in J if not only or os.path.basename(q[1]).startswith("A_")][k::n]
t = time.time()
c = 0
for v, p in J:
    i = os.path.splitext(os.path.basename(p))[0]
    if (i, v) in done:
        continue
    x, sr = sf.read(p)
    r = vf.measure(x, sr)
    w.writerow(
        {
            "clip_id": i,
            "version": v,
            **{a: (round(float(b), 6) if np.isfinite(b) else "") for a, b in r.items()},
        }
    )
    c += 1
    if c % 100 == 0:
        fh.flush()
        print(c, len(J), round((time.time() - t) / c, 3), "s each", flush=True)
fh.close()
print("DONE", c, round(time.time() - t), flush=True)
