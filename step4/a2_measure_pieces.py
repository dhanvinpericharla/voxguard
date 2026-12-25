"""Step 4, part 2. Measure the 41 clues of every piece with the Step 3 code (vg_features.py).
The website's engine gives the same numbers (parity_test.mjs), so the models learn from exactly what the website will measure.
usage: python a2_measure_pieces.py worker n_workers [samples folder] [output prefix]      (safe to stop and start again)
"""

import sys, os, csv, glob, json, time, numpy as np

sys.path.insert(0, "/voxguard/code")
import vg_features as vf

S = "/voxguard/step4"
k, n = int(sys.argv[1]), int(sys.argv[2])
d = sys.argv[3] if len(sys.argv) > 3 else f"{S}/samples"
out = f"{sys.argv[4] if len(sys.argv) > 4 else S + '/clues'}_{k}.csv"
COL = ["clip_id", "piece", "version", "duration_s", "voiced_s", "n_pauses", "n_breaths", "f0_median"] + sum(
    vf.CLUES.values(), []
)
J = json.load(open(f"{d}/index.json"))
done = set()
for f in glob.glob(f"{sys.argv[4] if len(sys.argv) > 4 else S + '/clues'}_[0-9].csv"):
    done |= {(r["clip_id"], r["piece"], r["version"]) for r in csv.DictReader(open(f))}
new = not os.path.exists(out)
fh = open(out, "a", newline="")
w = csv.DictWriter(fh, COL, extrasaction="ignore")
if new:
    w.writeheader()
role = (
    {
        r["clip_id"]: r["split"]
        for r in csv.DictReader(open("/voxguard/package/VoxGuard_Step4_Package/data/clip_manifest.csv"))
    }
    if len(sys.argv) < 4
    else {}
)
rank = lambda q: (
    (
        0
        if q[2][0] == "p" and role.get(q[1], "train") in ("train", "val")
        else 1 if q[2] == "s4" else 2 if q[2][0] == "p" else 3
    ),
    q[1],
    q[2],
    q[0],
)  # the pieces needed first come first
need = lambda q: not role or not (
    q[2][0] == "x"
    or (role.get(q[1]) in ("train", "val") and any(h in q[1] for h in ("kokoro", "kitten", "pocket")))
)  # training never uses the hold-out systems, and the random cuts proved unnecessary
jobs = sorted((q for q in ((v, *q) for v in J for q in J[v]) if need(q)), key=rank)[k::n]
X = {v: np.memmap(f"{d}/{v}.i16", "<i2", "r") for v in J if J[v]}
t = time.time()
c = 0
for v, i, p, off, ln, sr in jobs:
    if (i, p, v) in done:
        continue
    r = vf.measure(X[v][off : off + ln].astype(np.float64) / 32768, sr)
    w.writerow(
        {
            "clip_id": i,
            "piece": p,
            "version": v,
            **{a: (round(float(b), 6) if np.isfinite(b) else "") for a, b in r.items()},
        }
    )
    c += 1
    if c % 500 == 0:
        fh.flush()
        print(c, len(jobs), round((time.time() - t) / c, 3), "s each", flush=True)
fh.close()
print("DONE", c, round((time.time() - t) / 60, 1), "min", flush=True)
