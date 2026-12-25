"""Step 1a. Choose the real clips and fix the train / validation / test split BEFORE anything is synthesised.

Split rule: a person belongs to exactly one split. Every AI clip later inherits the split of the real
clip whose words it speaks, and cloned voices are only taken from people in that same split.
"""

import glob, os, re, numpy as np, pandas as pd, soundfile as sf

R = "/voxguard/raw"
T = "/voxguard/tables"
rng = np.random.default_rng(20261223)

# ---------- speakers ----------
sp = [l for l in open(f"{R}/LibriSpeech/SPEAKERS.TXT") if not l.startswith(";")]
libri_sex = {l.split("|")[0].strip(): l.split("|")[1].strip() for l in sp}
L = pd.read_csv(f"{T}/_libri_index.csv", dtype={"spk": str, "chap": str})
L["sex"] = L.spk.map(libri_sex)
vinfo = {}
for l in open(f"{R}/vctk/speaker-info.txt"):
    p = l.split()
    if p and p[0].startswith("p"):
        vinfo[p[0]] = (p[2], p[3])
V = []
for f in sorted(glob.glob(f"{R}/ms-snsd/clean_train/p*_*.wav")):
    u = os.path.basename(f)[:-4]
    i = sf.info(f)
    V.append((u, u.split("_")[0], i.frames / i.samplerate, i.samplerate, f))
V = pd.DataFrame(V, columns=["utt", "spk", "dur", "sr", "path"])
V["sex"] = V.spk.map(lambda s: vinfo[s][0])
V["accent"] = V.spk.map(lambda s: vinfo[s][1])


def split_speakers(df, frac=(0.62, 0.14, 0.24)):
    out = {}
    for sex, g in df.drop_duplicates("spk").groupby("sex"):
        ids = sorted(g.spk)
        rng.shuffle(ids)
        n = len(ids)
        a = round(frac[0] * n)
        b = a + max(1, round(frac[1] * n))
        for k, s in enumerate(ids):
            out[s] = "train" if k < a else "val" if k < b else "test"
    return out


Ls, Vs = split_speakers(L), split_speakers(V)
L["split"] = L.spk.map(Ls)
V["split"] = V.spk.map(Vs)


# ---------- clips ----------
def pick(df, lo, hi, cap):
    keep = []
    for s, g in df[(df.dur >= lo) & (df.dur <= hi)].groupby("spk"):
        idx = g.index.to_numpy().copy()
        rng.shuffle(idx)
        keep += list(idx[:cap])
    return df.loc[sorted(keep)].copy()


Lr = pick(L, 8.0, 30.0, 30)
Lr["part"] = "L"
Vr = pick(V, 2.8, 12.0, 15)
Vr["part"] = "V"
real = pd.concat([Lr, Vr], ignore_index=True)
real["clip_id"] = ["R_" + p + "_" + u for p, u in zip(real.part, real.utt)]

# ---------- transcripts ----------
txt = {}
for f in glob.glob(f"{R}/aligned-librispeech/librispeech_test_clean/*/*.lab"):
    txt[os.path.basename(f)[:-4]] = open(f).read().strip()
for f in glob.glob(f"{R}/LibriSpeech/train-clean-5/*/*/*.trans.txt"):
    for l in open(f):
        a, b = l.strip().split(" ", 1)
        txt[a] = b
real["ref_text"] = [txt.get(u, "") for u in real.utt]
real.to_csv(f"{T}/real_selection.csv", index=False)
L.to_csv(f"{T}/_libri_index.csv", index=False)
V.to_csv(f"{T}/_vctk_index.csv", index=False)
print(
    real.groupby(["part", "split"]).agg(
        clips=("utt", "size"), speakers=("spk", "nunique"), hours=("dur", lambda x: round(x.sum() / 3600, 2))
    )
)
print(real.groupby(["part", "sex"]).agg(clips=("utt", "size"), speakers=("spk", "nunique")))
print(
    "clips per speaker",
    real.groupby(["part", "spk"]).size().groupby("part").describe()[["min", "50%", "max"]],
)
print("missing text (L)", int(((real.part == "L") & (real.ref_text == "")).sum()))
print("accents V:", V.drop_duplicates("spk").accent.value_counts().to_dict())
