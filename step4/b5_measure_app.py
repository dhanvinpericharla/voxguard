"""Step 4, for the software's own forest: the 41 clues of the sounds in app/ (made by c3_app_dataset.py).
The good and the rough copies of the Step 1-3 clips were already measured (a2_measure_pieces.py), so only their laptop copies are measured here.
Re-made speech (re_...) keeps the timing of a real person, so it would teach the forest wrong things about pauses. It is left out.
usage: python b5_measure_app.py worker n_workers [val|new]     (safe to stop and start again; val = only the laptop copies of validation people and the 29 real callers that may be looked at; new = only the extra voices and people)
"""

import sys, os, csv, glob, json, time, numpy as np

sys.path.insert(0, "/voxguard/code")
import vg_features as vf

S = "/voxguard/step4"
k, n = int(sys.argv[1]), int(sys.argv[2])
out = f"{S}/app/clues_{k}.csv"
COL = ["clip_id", "piece", "version", "label", "ai_system", "person", "split", "sex", "duration_s"] + sum(
    vf.CLUES.values(), []
)
done, jobs = set(), []
for f in glob.glob(f"{S}/app/clues_[0-9].csv"):
    done |= {(r["clip_id"], r["piece"], r["version"]) for r in csv.DictReader(open(f))}
for j in sorted(glob.glob(f"{S}/app/*_[0-9].json")):
    src = os.path.basename(j).split("_")[0]
    jobs += [
        (j[:-5] + ".i16", *r)
        for r in json.load(open(j))
        if not (src == "base" and r[2] != "laptop") and not r[6].startswith("re_")
    ]
jobs = (
    [q for q in jobs if q[9] == "call" or (q[9] == "val" and q[3] == "laptop")]
    if "val" in sys.argv[3:]
    else (
        [q for q in jobs if os.path.basename(q[0]).split("_")[0] in ("more", "more5", "people")]
        if "new" in sys.argv[3:]
        else jobs
    )
)
jobs = jobs[k::n]
new = not os.path.exists(out)
fh = open(out, "a", newline="")
w = csv.DictWriter(fh, COL, extrasaction="ignore")
t, c, X = time.time(), 0, {}
if new:
    w.writeheader()
for f, i, p, v, off, ln, lab, sy, who, sp, sx in jobs:
    if (i, p, v) in done:
        continue
    if f not in X:
        X[f] = np.memmap(f, "<i2", "r")
    r = vf.measure(X[f][off : off + ln].astype(np.float64) / 32768, 8000)
    w.writerow(
        {
            "clip_id": i,
            "piece": p,
            "version": v,
            "label": lab,
            "ai_system": sy,
            "person": who,
            "split": sp,
            "sex": sx,
            **{a: (round(float(b), 6) if np.isfinite(b) else "") for a, b in r.items()},
        }
    )
    c += 1
    if c % 500 == 0:
        fh.flush()
        print(c, len(jobs), round((time.time() - t) / c, 3), "s each", flush=True)
fh.close()
print("DONE", c, round((time.time() - t) / 60, 1), "min", flush=True)
