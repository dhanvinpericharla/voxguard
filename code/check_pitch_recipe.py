"""Is one pitch recipe good enough for clean AND phone audio? Old and new recipe against a second program (WORLD) and against each other."""

import sys, numpy as np, pandas as pd, soundfile as sf, pyworld, re, glob, soxr

sys.path.insert(0, "/voxguard/code")
import vg_phone as vp, vg_features as vf

src = open("/voxguard/code/validate_pauses.py").read()
exec(src[src.index("NZ = sorted") : src.index("rows = []")].replace("{R}", "/voxguard/raw"))
T = "/voxguard/tables"
R = pd.read_csv(f"{T}/real_selection.csv", dtype={"spk": str})
R = R.groupby("part").sample(75, random_state=8)
rows = []
A = []
RE = dict(
    old=dict(method="ac", voicing=0.45, octave=0.01, jump=0.35),
    new=dict(method="cc", voicing=0.60, octave=0.01, jump=0.70),
)
Q = [
    "f0_mean",
    "f0_sd_st",
    "f0_range_st",
    "f0_slope_st_s",
    "jitter_local",
    "shimmer_local",
    "hnr_mean",
    "hnr_sd",
    "voiced_s",
]


def near(t, u, f):
    j = np.clip(np.searchsorted(u, t), 1, len(u) - 1)
    return np.where(np.abs(u[j - 1] - t) < np.abs(u[j] - t), f[j - 1], f[j])


for r in R.itertuples():
    x, sr = sf.read(r.path)
    x = x / vp.active_rms(x, sr) * 10 ** (-26 / 20)
    s = vp.draw_settings(r.clip_id, NZ)
    s["buffer_per_min"] = 0.0
    V = dict(
        clean=(x, 16000),
        phone_ideal=(vp.phone_ideal(x), 8000),
        phone_real=(vp.phone_real(x, s, noise8(s["noise"]))[0], 8000),
    )
    f, tt = pyworld.dio(x, sr, f0_floor=60, f0_ceil=500, frame_period=10)
    f = pyworld.stonemask(x, f, tt, sr)
    for n, c in RE.items():
        vf.PITCH.update(c)
        q = {v: vf.pitch_block(z, a) for v, (z, a) in V.items()}
        if any(b is None for b in q.values()):
            continue
        c0 = q["clean"]
        g = near(c0[1], tt, f)
        k = (c0[2] > 0) & (g > 0)
        w = dict(
            clip=r.clip_id,
            part=r.part,
            sex=r.sex,
            recipe=n,
            voiced=(c0[2] > 0).mean(),
            world_off=(np.abs(12 * np.log2(c0[2][k] / g[k])) > 3.16).mean(),
            world_med=abs(12 * np.log2(np.median(c0[2][k]) / np.median(g[k]))),
        )
        for v in ("phone_ideal", "phone_real"):
            h = near(c0[1], q[v][1], q[v][2])
            k = (c0[2] > 0) & (h > 0)
            w[v + "_off"] = (np.abs(12 * np.log2(c0[2][k] / h[k])) > 3.16).mean()
            w[v + "_med"] = abs(12 * np.log2(q[v][0]["f0_median"] / c0[0]["f0_median"]))
        rows.append(w)
        A += [dict(clip=r.clip_id, recipe=n, version=v, **{a: q[v][0][a] for a in Q}) for v in V]
D = pd.DataFrame(rows)
D.to_csv(f"{T}/validation_pitch_cross.csv", index=False)
G = D.groupby("recipe")
print((100 * G[["voiced", "world_off", "phone_ideal_off", "phone_real_off"]].mean()).round(2).to_string())
print(G[["world_med", "phone_ideal_med", "phone_real_med"]].median().round(3).to_string())
for v in ("phone_ideal", "phone_real"):
    print(
        v,
        "clips shifted > 1 semitone %",
        (100 * G[v + "_med"].apply(lambda z: (z > 1).mean())).round(1).to_dict(),
    )
A = pd.DataFrame(A).pivot(index=["recipe", "clip"], columns="version", values=Q)
print("rank agreement of each number, phone copy against clean copy")
print(
    pd.DataFrame(
        {
            (n, v): {a: A.loc[n][a]["clean"].corr(A.loc[n][a][v], method="spearman") for a in Q}
            for n in RE
            for v in ("phone_ideal", "phone_real")
        }
    )
    .round(2)
    .to_string()
)
print(
    "old against new recipe on clean audio",
    {a: round(A.loc["old"][a]["clean"].corr(A.loc["new"][a]["clean"], method="spearman"), 3) for a in Q},
)
