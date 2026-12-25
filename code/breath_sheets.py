"""Blind check of the breath detector: draw pauses as spectrograms WITHOUT showing what the detector decided."""

import sys, numpy as np, pandas as pd, soundfile as sf, matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "/voxguard/code")
import vg_phone as vp, vg_features as vf

T = "/voxguard/tables"
rng = np.random.default_rng(11)
R = pd.read_csv(f"{T}/real_selection.csv", dtype={"spk": str})
R = R[R.part == "L"].sample(frac=1, random_state=4).drop_duplicates("spk")
R2 = pd.read_csv(f"{T}/real_selection.csv", dtype={"spk": str})
R2 = R2[(R2.part == "L") & ~R2.clip_id.isin(R.clip_id)].sample(80, random_state=9)
items = []
for r in pd.concat([R, R2]).itertuples():
    x, sr = sf.read(r.path)
    x = x / vp.active_rms(x, sr) * 10 ** (-26 / 20)
    d = vf.find_pauses(x, sr)
    if d is None:
        continue
    P = [(a, b) for a, b in d["p"] if b - a >= 0.25 and a > 0.3 and b < len(x) / sr - 0.3]
    if not P:
        continue
    a, b = P[int(rng.integers(len(P)))]
    B = [q for q in vf.find_breaths(d) if q[0] >= a - 0.02 and q[1] <= b + 0.03]
    items.append(
        dict(
            clip_id=r.clip_id,
            path=r.path,
            a=a,
            b=b,
            det=len(B) > 0,
            seg=str([(round(q[0], 2), round(q[1], 2)) for q in B]),
        )
    )
    if len(items) >= 96:
        break
D = pd.DataFrame(items)
D["id"] = np.arange(1, len(D) + 1)
D.to_csv(f"{T}/_breath_check_key.csv", index=False)
for s in range(0, len(D), 24):
    fig, ax = plt.subplots(4, 6, figsize=(20, 12.5))
    for c, r in zip(ax.flat, D.iloc[s : s + 24].itertuples()):
        x, sr = sf.read(r.path)
        x = x / vp.active_rms(x, sr) * 10 ** (-26 / 20)
        i, j = int((r.a - 0.15) * sr), int((r.b + 0.15) * sr)
        y = x[i:j]
        c.specgram(
            y,
            NFFT=320,
            Fs=sr,
            noverlap=288,
            cmap="magma",
            vmin=-125,
            vmax=-60,
            xextent=(r.a - 0.15, r.b + 0.15),
        )
        c.axvline(r.a, color="c", lw=0.8)
        c.axvline(r.b, color="c", lw=0.8)
        w = c.inset_axes([0, 0.80, 1, 0.2])
        w.plot(y, lw=0.5, color="w")
        w.set_ylim(-0.03, 0.03)
        w.set_facecolor((0, 0, 0, 0.55))
        w.set_xticks([])
        w.set_yticks([])
        c.set_title(f"{r.id}   pause {r.b - r.a:.2f} s", fontsize=11)
        c.set_yticks([0, 2000, 4000, 6000, 8000])
        c.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(f"/voxguard/logs/breath_sheet_{s // 24 + 1}.png", dpi=75)
    plt.close(fig)
print(len(D), "pauses drawn; detector decisions kept hidden in the key file")
