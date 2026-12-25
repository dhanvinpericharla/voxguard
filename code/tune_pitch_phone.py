"""Choose the pitch recipe for phone audio: which settings follow the clean-audio pitch most closely? Tuned on half the talkers, scored on the rest."""

import sys, itertools, numpy as np, pandas as pd, soundfile as sf, parselmouth
from parselmouth.praat import call
from scipy.signal import firwin, fftconvolve

src = open("/voxguard/code/validate_pauses.py").read()
sys.path.insert(0, "/voxguard/code")
import re, glob, soxr, vg_phone as vp, vg_features as vf

exec(src[src.index("NZ = sorted") : src.index("rows = []")].replace("{R}", "/voxguard/raw"))
T = "/voxguard/tables"
LP = firwin(161, 900, fs=8000)


def pre(y, m):
    if m == "raw":
        return y
    r = np.maximum(y, 0)
    r = fftconvolve(r - r.mean(), LP, "same")
    g = {"rect": 1.0, "rect2": 2.0}[m]
    return y + g * r * (
        np.std(y) / (np.std(r) + 1e-9)
    )  # half-wave rectifying brings back the missing low fundamental


def track(y, sr, meth, oc, vt, ojc):
    s = parselmouth.Sound(np.asarray(y, float), sr)
    a = call(s, f"To Pitch ({meth})", 0.01, 60, 15, "no", 0.03, vt, oc, ojc, 0.14, 500)
    f = a.selected_array["frequency"]
    v = f[f > 0]
    if len(v) < 30:
        return None
    q1, q3 = np.percentile(v, [25, 75])
    lo, hi = max(60.0, 0.75 * q1), min(500.0, 1.5 * q3)
    hi = max(hi, 1.8 * lo)
    b = call(s, f"To Pitch ({meth})", 0.01, lo, 15, "no", 0.03, vt, oc, ojc, 0.14, hi)
    return b.xs(), b.selected_array["frequency"]


R = pd.read_csv(f"{T}/real_selection.csv", dtype={"spk": str})
R = R[(R.part == "V") | (R.dur < 13)].groupby(["part", "sex"]).sample(24, random_state=15)
sp = sorted(R.spk.unique())
tune = set(np.random.default_rng(2).permutation(sp)[: len(sp) // 2])
D = []
for r in R.itertuples():
    x, sr = sf.read(r.path)
    x = x / vp.active_rms(x, sr) * 10 ** (-26 / 20)
    s = vp.draw_settings(r.clip_id, NZ)
    s["buffer_per_min"] = 0.0
    c = track(x, sr, "ac", 0.01, 0.45, 0.35)
    if c:
        D.append((r.spk in tune, r.sex, c, vp.phone_ideal(x), vp.phone_real(x, s, noise8(s["noise"]))[0]))


def score(sel, ver, cfg):
    g, m, lost, big = [], [], [], []
    for d in sel:
        c = track(pre(d[ver], cfg[0]), 8000, *cfg[1:])
        if c is None:
            big.append(1)
            lost.append(1.0)
            continue
        t, f = d[2]
        h = np.interp(t, c[0], c[1])
        j = np.clip(np.searchsorted(c[0], t), 1, len(c[0]) - 1)
        h = np.where(np.abs(c[0][j - 1] - t) < np.abs(c[0][j] - t), c[1][j - 1], c[1][j])
        k = f > 0
        both = k & (h > 0)
        e = np.abs(12 * np.log2(f[both] / h[both]))
        g.append((e > 3.16).mean())
        lost.append((k & (h <= 0)).sum() / k.sum())
        q = abs(12 * np.log2(np.median(c[1][c[1] > 0]) / np.median(f[k])))
        m.append(q)
        big.append(q > 1)
    return (
        round(100 * np.mean(g), 1),
        round(100 * np.mean(lost), 1),
        round(np.median(m), 2),
        round(100 * np.mean(big), 1),
    )


res = []
for cfg in itertools.product(
    ("raw", "rect", "rect2"), ("ac", "cc"), (0.01, 0.03, 0.06), (0.45, 0.6), (0.35, 0.7)
):
    a, b = score([d for d in D if d[0]], 3, cfg), score([d for d in D if d[0]], 4, cfg)
    res.append((a[0] + b[0] + 0.2 * (a[3] + b[3]) + 0.1 * (a[1] + b[1]), cfg, a, b))
res.sort(key=lambda q: q[0])
print("columns: frames off >20 %, voiced frames lost %, median shift (st), clips shifted >1 st %")
for q in res[:5]:
    print("tune", q[1], "ideal", q[2], "real", q[3])
for name, cfg in (("BEST", res[0][1]), ("OLD", ("raw", "ac", 0.01, 0.45, 0.35))):
    print(
        "TEST",
        name,
        cfg,
        "ideal",
        score([d for d in D if not d[0]], 3, cfg),
        "real",
        score([d for d in D if not d[0]], 4, cfg),
    )
