"""A first small comparison: which layers of WavLM tell real from AI voices, on systems and recording sources that were left out."""

import pandas as pd, numpy as np, glob, os, hashlib, sys

sys.path.insert(0, "/voxguard/lab")
import ways

B = "/voxguard"
g = np.random.default_rng(1)
rows = []
I = pd.concat([pd.read_csv(f) for f in glob.glob(f"{B}/raw/v3/index/*.csv")])
I = I[(I.key != "openspeech")]
I["file"] = I.key.map(lambda k: f"{B}/raw/v3/clips/{k}/") + I.id + ".flac"
I["source"] = I.key
I = I[I.seconds >= 2.5]
cap = {
    "cv_doane": 450,
    "cv_echospot_xx": 120,
    "cv_sakura": 100,
    "cv_sakura_xx": 60,
    "ocean762": 150,
    "ami_cookbook": 0,
    "cv_edemolt": 0,
    "cv_mds09": 0,
    "cv_dreamer": 0,
    "cv_accents": 0,
    "cv_echospot_en": 80,
}
for k, q in I.groupby("key"):
    n = min(len(q), cap.get(k, 34))
    rows.append(q.sample(n, random_state=1)[["id", "file", "label", "system", "source", "voice", "lang"]])
D = f"{B}/package/VoxGuard_Step4_Package/data"
t = pd.read_csv(f"{D}/clues_all_clips.csv", low_memory=False)
c = t[(t.version == "clean") & (t.split == "train")].drop_duplicates("clip_id")
c = c.assign(
    id=c.clip_id,
    file=f"{B}/audio/clean/" + c.clip_id + ".flac",
    system=c.ai_system.fillna("human"),
    source=np.where(c.label == 1, "own_" + c.ai_system.fillna(""), "librispeech"),
    voice=c.person_group.astype(str),
    lang="en",
)
for s, q in c.groupby("system"):
    rows.append(
        q.sample(min(len(q), 230 if s == "human" else 24), random_state=1)[
            ["id", "file", "label", "system", "source", "voice", "lang"]
        ]
    )
P = pd.concat([pd.read_csv(f"{B}/step4/more/{p}.csv") for p in ("plan", "plan2", "plan4_ok", "plan5_ok")])
P["file"] = f"{B}/step4/more/raw/" + P.id + ".wav"
P = P[P.file.map(os.path.exists) & (P.split == "train")]
P = P.assign(label=1, source="own_" + P.system, voice=P.id, lang="en")
for s, q in P.groupby("system"):
    rows.append(
        q.sample(min(len(q), 20), random_state=1)[
            ["id", "file", "label", "system", "source", "voice", "lang"]
        ]
    )
V = [f for f in sorted(glob.glob(f"{B}/raw/ms-snsd/clean_train/p*.wav"))]
v = pd.DataFrame(dict(file=V))
v["id"] = "vctk_" + v.file.map(lambda f: os.path.basename(f)[:-4])
v["voice"] = v.id.str.extract(r"vctk_(p\d+)")[0]
v = v.groupby("voice").head(400).groupby("voice").sample(4, random_state=1)
v = v.assign(label=0, system="human", source="vctk", lang="en")
rows.append(v[["id", "file", "label", "system", "source", "voice", "lang"]])
J = pd.concat(rows, ignore_index=True)
J.to_csv(f"{B}/raw/v3/pilot_clips.csv", index=False)
K = []
for r in J.itertuples():
    q = np.random.default_rng(ways.seed_of("pilot|" + r.id))
    K += [
        (r.id, r.file, "clean", round(q.random(), 3), 5),
        (r.id, r.file, ways.pick(r.id)[0], round(q.random(), 3), 5),
    ]
pd.DataFrame(K, columns=["id", "file", "kind", "start", "length"]).sample(frac=1, random_state=2).to_csv(
    f"{B}/raw/v3/pilot_jobs.csv", index=False
)
print(J.groupby(["label", "source"]).size().to_string())
print(len(J), "clips", len(K), "sounds", J.groupby("label").size().to_dict())
