"""Step 1c. Decide, before synthesis, which generator says which sentence in whose voice.

Rules built in:  same words as a real clip | same sex as the real talker | cloned person is in the same split as the text's talker
                 reference audio is never the clip being copied | Pocket TTS (its terms demand consent) only clones VCTK voices.
"""

import re, difflib, glob, os, numpy as np, pandas as pd, sys

sys.path.insert(0, "/voxguard/code")
from vg_asr import norm, wer

T = "/voxguard/tables"
R = "/voxguard/raw"
rng = np.random.default_rng(77)
real = pd.read_csv(f"{T}/real_selection.csv", dtype={"spk": str, "chap": str}).set_index("clip_id")
asr = (
    pd.concat([pd.read_csv(f"{T}/_asr_real_{k}.csv") for k in (0, 1)])
    .drop_duplicates("clip_id")
    .set_index("clip_id")
    .asr.fillna("")
)
real["asr"] = asr.reindex(real.index).fillna("")


def punctuate(ref, hyp):
    """Official words, with capitals and punctuation taken from the recogniser wherever the words agree."""
    r = ref.lower().split()
    h = hyp.split()
    hn = [re.sub(r"[^a-z0-9']", "", w.lower()) for w in h]
    out = list(r)
    for a, b, n in difflib.SequenceMatcher(
        None, [re.sub(r"[^a-z0-9']", "", w) for w in r], hn, autojunk=False
    ).get_matching_blocks():
        for k in range(n):
            out[a + k] = h[b + k]
    t = " ".join(out)
    t = t[0].upper() + t[1:]
    t = re.sub(r"[,;:]$", ".", t)
    return t if t[-1] in ".!?" else t + "."


vt = {}
for s in real[real.part == "V"].spk.unique():
    for f in glob.glob(f"/voxguard/scout/milletyann_VCTK-Corpus-0.92/VCTK-Corpus-0.92/txt/{s}/*.txt"):
        vt[os.path.basename(f)[:-4]] = " ".join(open(f).read().split())
real.loc[real.part == "V", "ref_text"] = [vt.get(u, "") for u in real[real.part == "V"].utt]
real["ref_text"] = real.ref_text.fillna("")
real["text"] = [
    (punctuate(r, a) if p == "L" and r else (r if p == "V" and r else a))
    for p, r, a in zip(real.part, real.ref_text, real.asr)
]
real["wer_real"] = [wer(r, a) if r else np.nan for r, a in zip(real.ref_text, real.asr)]
print(
    "real clips: median word error rate of the recogniser",
    real.groupby("part").wer_real.median().round(3).to_dict(),
    "| share over 25%:",
    (real.wer_real > 0.25).groupby(real.part).mean().round(3).to_dict(),
    "| no official text",
    int((real.ref_text == "").sum()),
)

ok = real[(real.wer_real.fillna(0) <= 0.25) & (real.text.str.split().str.len() >= 4)].copy()
L = ok[(ok.part == "L") & (ok.dur <= 20)]
V = ok[ok.part == "V"]
Lx = pd.read_csv(f"{T}/_libri_index.csv", dtype={"spk": str, "chap": str})
Vx = pd.read_csv(f"{T}/_vctk_index.csv")
ltxt = {}
for f in glob.glob(f"{R}/aligned-librispeech/librispeech_test_clean/*/*.lab"):
    ltxt[os.path.basename(f)[:-4]] = open(f).read().strip()
for f in glob.glob(f"{R}/LibriSpeech/train-clean-5/*/*/*.trans.txt"):
    for l in open(f):
        a, b = l.strip().split(" ", 1)
        ltxt[a] = b
sid = {}
for l in open(f"{R}/vctk/vits_train_filelist.txt"):
    p = l.split("|")
    sid[p[0].split("/")[1]] = int(p[1])
kok = dict(F=[0, 1, 2, 3, 4, 7, 8], M=[5, 6, 9, 10])
kokn = [
    "af",
    "af_bella",
    "af_nicole",
    "af_sarah",
    "af_sky",
    "am_adam",
    "am_michael",
    "bf_emma",
    "bf_isabella",
    "bm_george",
    "bm_lewis",
]
kit = dict(M=[0, 2, 4, 6], F=[1, 3, 5, 7])


def balanced(df, n):
    """n clips spread evenly over talkers."""
    d = df.sample(frac=1, random_state=int(rng.integers(1 << 30))).copy()
    d["k"] = d.groupby("spk").cumcount()
    d["j"] = rng.random(len(d))
    return d.sort_values(["k", "j"]).head(n)


def ref_libri(spk, utt):
    c = Lx[(Lx.spk == spk) & Lx.dur.between(3, 9) & (Lx.utt != utt) & Lx.utt.isin(ltxt)]
    if len(c) == 0:
        c = Lx[(Lx.spk == spk) & (Lx.utt != utt) & Lx.utt.isin(ltxt)].nsmallest(3, "dur")
    r = c.iloc[int(rng.integers(len(c)))]
    return r.path, ltxt[r.utt].lower().capitalize() + "."


def ref_vctk(spk, utt, k, lo=2.5):
    c = Vx[(Vx.spk == spk) & (Vx.dur >= lo) & (Vx.utt != utt) & Vx.utt.isin(vt)]
    r = c.sample(k, random_state=int(rng.integers(1 << 30)))
    return "|".join(r.path), " ".join(vt[u] for u in r.utt)


def pool(ix, spk, sec):
    c = ix[(ix.spk == spk) & (ix.dur >= 2)].sample(frac=1, random_state=int(rng.integers(1 << 30)))
    return "|".join(c[c.dur.cumsum() <= sec].path)


rows = []


def add(gen, r, part, **k):
    rows.append(
        dict(
            generator=gen,
            part=part,
            text_from=r.name,
            text=r.text,
            sex=r.sex,
            split=r.split,
            text_spk=r.spk,
            **k,
        )
    )


for _, r in balanced(L, 420).iterrows():
    p, t = ref_libri(r.spk, r.utt)
    add("zipvoice", r, "L", voice=f"LS{r.spk}", clone_of=r.spk, ref=p, ref_text=t)
Vs = V.drop_duplicates("spk")


def same_vctk(r):
    c = Vs[(Vs.sex == r.sex) & (Vs.split == r.split)].spk.tolist()
    return c[int(rng.integers(len(c)))]


for _, r in balanced(L, 320).iterrows():
    s = same_vctk(r)
    p, t = ref_vctk(s, "", 3)
    add("pocket", r, "L", voice=s, clone_of=s, ref=p, ref_text=t)
for _, r in balanced(L, 200).iterrows():
    s = same_vctk(r)
    add("vits_vctk", r, "L", voice=s, clone_of=s, sid=sid[s])
for _, r in balanced(L, 240).iterrows():
    v = kok[r.sex][int(rng.integers(len(kok[r.sex])))]
    add("kokoro", r, "L", voice=kokn[v], sid=v)
for _, r in balanced(L, 160).iterrows():
    v = kit[r.sex][int(rng.integers(4))]
    add("kitten", r, "L", voice=f"kitten{v}", sid=v)
for _, r in balanced(L[L.sex == "F"], 120).iterrows():
    add("matcha_lj", r, "L", voice="LJSpeech", sid=0)
Ls = L.drop_duplicates("spk")
lp = {s: pool(Lx, s, 60) for s in Ls.spk}
vp = {s: pool(Vx, s, 45) for s in Vs.spk}
for _, r in balanced(L, 300).iterrows():
    c = Ls[(Ls.sex == r.sex) & (Ls.split == r.split) & (Ls.spk != r.spk)].spk.tolist()
    s = c[int(rng.integers(len(c)))]
    add("knnvc", r, "L", voice=f"LS{s}", clone_of=s, ref=lp[s], src=r.path)
for _, r in balanced(V, 180).iterrows():
    p, t = ref_vctk(r.spk, r.utt, 1, 3.0)
    add("zipvoice", r, "V", voice=r.spk, clone_of=r.spk, ref=p, ref_text=t)
for _, r in balanced(V, 180).iterrows():
    p, t = ref_vctk(r.spk, r.utt, 3)
    add("pocket", r, "V", voice=r.spk, clone_of=r.spk, ref=p, ref_text=t)
for _, r in balanced(V, 160).iterrows():
    add("vits_vctk", r, "V", voice=r.spk, clone_of=r.spk, sid=sid[r.spk])
for _, r in balanced(V, 120).iterrows():
    c = Vs[(Vs.sex == r.sex) & (Vs.split == r.split) & (Vs.spk != r.spk)].spk.tolist()
    s = c[int(rng.integers(len(c)))]
    add("knnvc", r, "V", voice=s, clone_of=s, ref=vp[s], src=r.path)
J = pd.DataFrame(rows)
J["n"] = J.groupby(["generator", "part"]).cumcount()
J["clip_id"] = "A_" + J.part + "_" + J.generator + "_" + J.n.map("{:04d}".format)
J["seed"] = rng.integers(1, 2**31 - 1, len(J))
J["dur_text"] = J.text_from.map(real.dur)
J["order"] = J.groupby(["generator", "part"]).cumcount() / J.groupby(["generator", "part"]).n.transform(
    "size"
)
J = J.sort_values("order").drop(columns=["n"])
J.to_csv(f"{T}/ai_plan.csv", index=False)
real.reset_index().to_csv(f"{T}/real_selection.csv", index=False)
print(
    J.groupby(["part", "generator"])
    .agg(
        clips=("clip_id", "size"),
        voices=("voice", "nunique"),
        hours=("dur_text", lambda x: round(x.sum() / 3600, 2)),
    )
    .to_string()
)
print(J.groupby(["split"]).size().to_dict(), J.sex.value_counts().to_dict())
print("Pocket clones non-VCTK voices:", int((~J[J.generator == "pocket"].voice.str.startswith("p")).sum()))
print(real.text.sample(4, random_state=3).str[:160].to_string(index=False))
