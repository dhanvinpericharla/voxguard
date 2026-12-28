"""The list of all recordings for version 4 (experiment 3) and the group of each one, fixed BEFORE anything was trained on the new ones.
train  practice: everything of version 3 (its sealed test is over, so its recordings may be used for learning now), the new collections that were not drawn by lot, and our AI copies of everyday recordings
test   locked away: the collections drawn by lot (lab/sources4.py), six collections of services that the program never practices with, copies of Common Voice speakers made by other students, and new collections of real people
"""

import pandas as pd, numpy as np, glob, os, sys, re

sys.path.insert(0, "/voxguard/lab")
import sources4 as S

B = "/voxguard"
R = f"{B}/raw/v3"
O = pd.read_csv(f"{R}/master.csv", low_memory=False)
O["round"] = "v3"
O.loc[O.split == "test", "round"] = "v3 test"
O.loc[O.split == "test", "split"] = "train"
FAM = dict(
    eleven_v4="elevenlabs new",
    eleven_v3="elevenlabs new",
    eleven_v2="elevenlabs new",
    eleven_flash="elevenlabs new",
    eleven_other="elevenlabs new",
    cartesia="cartesia",
    minimax="minimax",
    fish="fish",
    inworld="inworld",
    gemini="gemini",
    openai="openai new",
    microsoft="microsoft new",
    deepgram="deepgram",
    parler="parler",
    mithi="mithi",
    kokoro="kokoro",
    copies_open="copies by others",
    gnani="gnani",
    xai="xai",
    **{
        "eleven_v3 library": "elevenlabs library",
        "eleven_v4 copy": "elevenlabs copy",
        "eleven copy": "elevenlabs copy",
        "bench open": "bench open",
        "bench open copies": "bench open copies",
        "bench services": "bench services",
        "bench service copies": "bench service copies",
    },
)
rows = [O]
new = {q[0]: q for q in S.AI + S.HUMAN}
for k, q in new.items():
    f = f"{R}/index/{k}.csv"
    if not os.path.exists(f):
        print("missing", k)
        continue
    d = pd.read_csv(f)
    d["file"] = f"{R}/clips/{k}/" + d.id + ".flac"
    d["source"] = k
    ai = q[3] != "human"
    d["family"] = FAM.get(q[3], q[3]) if ai else "human"
    d["split"] = "test" if k in S.TEST_AI + S.TEST_HUMAN else "train"
    d["person"] = d.voice.astype(str).radd("cv:") if k.startswith("cv_") else k + ":" + d.voice.astype(str)
    d["license"] = q[4]
    d["round"] = "v4"
    if k == "real_natsec":
        d["person"] = "natsec"
    if k == "real_benchref":
        d["person"] = "benchref:" + d.voice.astype(str)
    if k.startswith("fs_") or (k in {q[0] for q in S.LATE} and not k.startswith("vibe_")):
        d["person"] = k
    rows.append(
        d[
            [
                "id",
                "file",
                "label",
                "system",
                "family",
                "source",
                "person",
                "lang",
                "split",
                "seconds",
                "talk",
                "format",
                "repo",
                "path",
                "license",
                "round",
            ]
        ]
    )
C = [pd.read_csv(f) for f in sorted(glob.glob(f"{R}/index/clones4_[0-9].csv"))]
if C:
    c = pd.concat(C).drop_duplicates("job")
    rows.append(
        pd.DataFrame(
            dict(
                id=c.id,
                file=f"{R}/clips/own4_" + c.maker + "/" + c.id + ".flac",
                label=1,
                system=c.maker,
                family="everyday copies " + c.maker,
                source="own4_" + c.maker,
                person=c.person,
                lang="en",
                split="train",
                seconds=c.seconds,
                talk=np.nan,
                format="",
                repo="made by us from " + c.source,
                path=c.reference,
                license="our own copies of open recordings",
                round="v4",
            )
        )
    )
M = pd.concat(rows, ignore_index=True)
M["id"] = M.id.astype(str)
assert not M.id.duplicated().any()
M = M[M.file.map(os.path.exists)]
cv = lambda s: s.str.extract(r"(common_voice_[A-Za-z-]+_\d+)")[0].dropna()
te = M[(M.split == "test") & (M.label == 0)]
tr = M[(M.split == "train") & (M.label == 0)]
twice = set(cv(te.person)) & (set(cv(tr.person)) | set(cv(tr.path.astype(str))))
M = M[~((M.split == "test") & (M.label == 0) & cv(M.person).reindex(M.index).isin(twice))]
print(len(twice), "recordings of Common Voice were in both groups and left the test")
M.to_csv(f"{R}/master4.csv", index=False)
if __name__ == "__main__":
    print(
        M.groupby(["split", "label", "round"])
        .agg(
            n=("id", "size"),
            people=("person", "nunique"),
            sources=("source", "nunique"),
            families=("family", "nunique"),
        )
        .to_string()
    )
    print(
        M[(M["round"] == "v4")]
        .groupby(["split", "label", "family", "source"])
        .agg(
            n=("id", "size"), voices=("person", "nunique"), min=("seconds", lambda s: round(s.sum() / 60, 1))
        )
        .to_string()
    )
