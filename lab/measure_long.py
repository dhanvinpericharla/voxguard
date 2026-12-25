"""How long must a recording be?  The same call is heard for 4, 10 and 30 seconds: as it is, on a good and on a bad phone line. Cut exactly as the website cuts.
usage: python measure_long.py ear.onnx      reads raw/v3/long.csv, PART=0/2 and PART=1/2 for two copies, writes raw/v3/long_<k>.csv: one row per piece (4 = the first 4 seconds, 10a = 0 to 10, 10b = 10 to 20, 10c = 20 to the end) with the value of the ear and all clues
"""

import os, sys, csv, json, time, numpy as np

os.environ.setdefault("NOISE_DIR", "/voxguard/raw/ms-snsd/noise_train")
sys.path.insert(0, "/voxguard/lab")
from listen3 import sound, windows
from measure_all import pipe, ask, ready, listen

R = os.environ.get("LONG_DIR", "/voxguard/raw/v3")
J = [
    dict(j, kind=k, start=0, length=30)
    for j in csv.DictReader(open(f"{R}/long.csv"))
    for k in ("clean", "phone_good", "phone_bad")
]
k0, parts = map(int, os.environ.get("PART", "0/1").split("/"))
J = J[k0::parts]
e, U = ready(sys.argv[1])
__import__("torch").set_num_threads(1 if parts > 1 else 2)
N = pipe("clue_pipe.mjs")
t0 = time.time()
rows, names = [], None
for i, j in enumerate(J):
    y, t = sound(j)
    if y is None or len(y) < 28 * 16000:
        continue
    P = {"4": y[:64000], "10a": y[:160000], "10b": y[160000:320000], "10c": y[320000:]}
    W = [(n, np.asarray(x[a:b], np.float32)) for n, x in P.items() for a, b in windows(len(x))]
    v = {}
    for T in {len(w) for _, w in W}:
        q = [k for k, (_, w) in enumerate(W) if len(w) == T]
        for k, z in zip(q, listen(e, U, np.stack([W[k][1] for k in q]))):
            v.setdefault(W[k][0], []).append(float(z))
    for n, x in P.items():
        o = ask(N, np.asarray(x, "<f4"))
        if not o or "error" in o:
            continue
        names = names or list(o)
        rows.append(
            [j["id"], j["kind"], n, round(len(y) / 16000, 2), round(float(np.mean(v[n])), 4)]
            + [o[q] for q in names]
        )
    if (i + 1) % 50 == 0:
        print(f"{i + 1} of {len(J)} in {(time.time() - t0) / 60:.1f} min", flush=True)
w = csv.writer(open(f"{R}/long_{k0}.csv", "w", newline=""))
w.writerow(["id", "kind", "piece", "seconds", "ear"] + names)
w.writerows([["" if v is None else round(v, 6) if isinstance(v, float) else v for v in r] for r in rows])
print("DONE", len(rows), f"{(time.time() - t0) / 60:.1f} min")
