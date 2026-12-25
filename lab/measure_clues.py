"""All clues for many sounds, measured by the website's own engine.   usage: python measure_clues.py jobs.csv out_prefix worker n_workers     jobs.csv: id,file,kind,start,length (start is a share of the clip, length in seconds, 0 = everything)"""

import os, sys, csv, json, time, struct, subprocess, numpy as np, soundfile as sf

os.environ.setdefault("NOISE_DIR", "/voxguard/raw/ms-snsd/noise_train")
sys.path.insert(0, "/voxguard/lab")
import ways
from listen3 import sound

jobs = list(csv.DictReader(open(sys.argv[1])))
k, n = int(sys.argv[3]), int(sys.argv[4])
jobs = jobs[k::n]
N = subprocess.Popen(["node", "/voxguard/lab/clue_pipe.mjs"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
t0 = time.time()
rows, names = [], None
for i, j in enumerate(jobs):
    raw = (
        j["kind"] == "clean8k"
    )  # "clean8k": the clean sound without the phone line, only with 8,000 numbers a second (for the question which clues survive the phone)
    try:
        y, _ = sound(dict(j, kind="clean") if raw else j)
    except Exception as e:
        print("way failed", j["id"], j["kind"], repr(e)[:100], flush=True)
        continue
    if y is None or len(y) < 24000:
        continue
    y = np.asarray(y, "<f4")
    N.stdin.write(struct.pack("<i", -len(y) if raw else len(y)) + y.tobytes())
    N.stdin.flush()
    o = json.loads(N.stdout.readline())
    if not o or "error" in o:
        print("no clues", j["id"], j["kind"], o, flush=True) if o else None
        continue
    names = names or list(o)
    rows.append([j["id"], j["kind"]] + [o[q] for q in names])
    if (i + 1) % 500 == 0:
        print(f"{i + 1} of {len(jobs)} in {(time.time() - t0) / 60:.1f} min", flush=True)
w = csv.writer(open(f"{sys.argv[2]}_{k}.csv", "w", newline=""))
w.writerow(["id", "kind"] + names)
w.writerows([[("" if v is None else round(v, 6) if isinstance(v, float) else v) for v in r] for r in rows])
print("DONE", len(rows), f"{(time.time() - t0) / 60:.1f} min")
