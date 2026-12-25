"""Calibrate the pause ruler on 20 tuning talkers (separately for 16 kHz clean and 8 kHz phone audio); test talkers are never used here."""

import sys, os, itertools, numpy as np, pandas as pd, soundfile as sf

sys.argv = ["x"]
src = open("/voxguard/code/validate_pauses.py").read()
exec(src[: src.index("rows = []")])
import pickle

PK = "/voxguard/logs/pause_cache.pkl"
if not os.path.exists(PK):
    D = []
    for r in ev.itertuples():
        x, sr = sf.read(r.path)
        x = x / vp.active_rms(x, sr) * 10 ** (-26 / 20)
        g, a, b = gold(tg[r.utt])
        s = vp.draw_settings(r.utt, NZ)
        s["buffer_per_min"] = 0.0
        for name, (y, q) in dict(
            clean=(x, 16000),
            phone_ideal=(vp.phone_ideal(x), 8000),
            phone_real=(vp.phone_real(x, s, noise8(s["noise"]))[0], 8000),
        ).items():
            p, h = vf.vad_prob(y / (np.abs(y).max() + 1e-9) * 0.7, q)
            db, X, f = vf.frame_db(y, q)
            t = np.arange(len(db)) * 0.01 + 0.01
            D.append((name, r.spk in dev, db, np.interp(t, (np.arange(len(p)) + 0.5) * h, p), g, a, b))
    pickle.dump(D, open(PK, "wb"))
D = pickle.load(open(PK, "rb"))


def det(db, pv, fr, cap, mincap, gate, force):
    sp = db[pv > 0.6]
    top = np.percentile(sp, 85)
    fl = np.percentile(db, 5)
    thr = min(max(fl + fr * (top - fl), top - cap), top - mincap)
    q = ((db < thr) & (pv < gate)) | (pv < force)
    q = np.convolve(q.astype(int), np.ones(3), "same") >= 2
    e = np.flatnonzero(np.diff(np.r_[0, q.astype(int), 0]))
    m = []
    for x in zip(e[::2], e[1::2]):
        if m and x[0] - m[-1][1] <= 3:
            m[-1][1] = x[1]
        else:
            m.append(list(x))
    return [(u * 0.01 + 0.005, v * 0.01 + 0.005) for u, v in m if v - u >= 10]


def score(sel, f):
    tp = F = G = 0
    gm, dm = [], []
    for n, isdev, db, pv, g, a, b in sel:
        Q = [z for z in f(db, pv) if z[0] > a and z[1] < b]
        used = set()
        for u, v in g:
            j = [
                i
                for i, z in enumerate(Q)
                if i not in used and min(v, z[1]) - max(u, z[0]) > 0.3 * min(v - u, z[1] - z[0])
            ]
            if j:
                tp += 1
                used.add(j[0])
        F += len(Q)
        G += len(g)
        gm.append(len(g) / (b - a))
        dm.append(len(Q) / (b - a))
    P, R = tp / max(F, 1), tp / G
    return 2 * P * R / (P + R + 1e-9), P, R, F / G, np.corrcoef(gm, dm)[0, 1]


grid = list(
    itertools.product(
        (0.35, 0.5, 0.65, 0.8), (24.0, 60.0), (3.0, 12.0), (0.35, 0.5, 0.65, 0.8), (0.05, 0.2, 0.35, 0.5)
    )
)
for n in ("clean", "phone_ideal", "phone_real"):
    tune = [d for d in D if d[0] == n and d[1]]
    test = [d for d in D if d[0] == n and not d[1]]
    res = []
    for k in grid:
        s = score(tune, lambda db, pv: det(db, pv, *k))
        res.append((s[0] - 0.15 * abs(np.log(s[3])), k, s))
    res.sort(key=lambda q: -q[0])
    print("==", n)
    for q in res[:3]:
        print("  tune", tuple(np.round(q[2], 3)), q[1])
    print("  TEST", np.round(score(test, lambda db, pv: det(db, pv, *res[0][1])), 3))
ph = [d for d in D if d[0] != "clean" and d[1]]
res = []
for k in grid:
    s1 = score([d for d in ph if d[0] == "phone_ideal"], lambda db, pv: det(db, pv, *k))
    s2 = score([d for d in ph if d[0] == "phone_real"], lambda db, pv: det(db, pv, *k))
    res.append((s1[0] + s2[0] - 0.15 * abs(np.log(s1[3])) - 0.15 * abs(np.log(s2[3])), k, s1, s2))
res.sort(key=lambda q: -q[0])
print("== one rule for all phone audio")
for q in res[:3]:
    print("  tune", np.round(q[2], 3), np.round(q[3], 3), q[1])
for n in ("phone_ideal", "phone_real"):
    print(
        "  TEST",
        n,
        np.round(score([d for d in D if d[0] == n and not d[1]], lambda db, pv: det(db, pv, *res[0][1])), 3),
    )
