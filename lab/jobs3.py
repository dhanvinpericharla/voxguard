"""Lists of sounds to measure.   usage: python jobs3.py clue_train | clue_more | fusion | test | long
clue_train  about 6,000 pieces of up to 10 seconds from training people and training systems, for the clue judges (phone lines get a bigger share here)
clue_more   10,000 more pieces for the final clue judges: other recordings of the same groups, more phone lines, and the sources that were left out before (without the recordings that decide about the limits)
fusion      recordings of sources, systems and people that the first round of learning never heard: they decide how the two judges are joined, the confidence and the limits
test        the sealed test: up to 60 recordings of every AI collection (all of openspeech) and 2 to 8 recordings of every person, each as it is, on a good and on a bad phone line, and in ONE of three other ways (file, microphone, replay), drawn from its name
Columns: id,file,kind,start,length,label,family,source,person   (start is a share of the recording, length in seconds)
"""

import sys, numpy as np, pandas as pd

sys.path.insert(0, "/voxguard/lab")
import ways

B = "/voxguard"
what = sys.argv[1]
DEV = {
    "chirp_voxloop",
    "maya2_vaeil",
    "loudr1",
    "mimo",
    "zonos3",
    "s2s_vaeil",
    "ovcs",
    "cv_sakura",
    "thai_parliament",
    "lorenzo_podcast",
}
HUMAN = dict(
    cv_doane=0.27,
    cv_sakura_xx=0.10,
    ocean762=0.10,
    librispeech=0.14,
    librispeech2=0.08,
    vctk=0.10,
    harper_calls=0.09,
    lrac25_real=0.05,
    lrac25_noisy=0.05,
    lrac25_room=0.03,
    lrac25_clean=0.04,
    lrac25_books=0.04,
    eliot_books=0.05,
    luganda=0.03,
    armenian=0.02,
    lrac25_spanish=0.012,
    lrac25_mandarin=0.012,
    sarawak=0.012,
    rh_kathleen=0.006,
    rh_cathy=0.006,
    rh_nathalie=0.006,
    rh_kerstin=0.006,
    rh_flemish=0.006,
    openscience=0.004,
)
KIND = dict(
    clue_more=dict(
        clean=0.08, file=0.08, mic=0.08, replay=0.08, phone_good=0.31, phone_bad=0.31, voip=0.04, speaker=0.02
    ),
    clue_train=dict(
        clean=0.18, file=0.12, mic=0.12, replay=0.10, phone_good=0.21, phone_bad=0.17, voip=0.06, speaker=0.04
    ),
    fusion=dict(file=0.2, mic=0.17, replay=0.17, phone_good=0.2, phone_bad=0.16, voip=0.06, speaker=0.04),
).get(what)
if (
    what == "long"
):  # calls of 30 seconds and more: one of each LibriSpeech reader, at most 24 of every other collection
    m = pd.read_csv(f"{B}/raw/v3/long_all.csv")
    m["order"] = [ways.seed_of("long|" + i) for i in m.id]
    m = m.sort_values("order")
    m = m[(m.source != "libri_dev") | (m.groupby("person").cumcount() < 1)]
    m = m[(m.source == "libri_dev") | (m.groupby("source").cumcount() < 24)].drop(columns="order")
    m.to_csv(f"{B}/raw/v3/long.csv", index=False)
    print(
        "long",
        len(m),
        m.groupby(["label", "source"]).agg(n=("id", "size"), voices=("person", "nunique")).to_string(),
    )
    sys.exit()
if what == "test":
    m = pd.read_csv(f"{B}/raw/v3/master.csv", low_memory=False)
    m = m[m.split == "test"].copy()
    m["order"] = [ways.seed_of("test|" + i) for i in m.id]
    m = m.sort_values("order")
    m = m[
        (m.label == 1)
        | (m.groupby("person").cumcount() < m.source.map({"libri_dev": 4, "ocean762": 2}).fillna(8))
    ]
    m = m[
        m.groupby("source").cumcount()
        < m.source.map({"openspeech": 999, "libri_dev": 999, "ocean762": 999}).fillna(
            pd.Series(np.where(m.label == 1, 60, 110), index=m.index)
        )
    ]
    q = pd.concat(
        [m.assign(kind=k) for k in ("clean", "phone_good", "phone_bad")]
        + [m.assign(kind=[("file", "mic", "replay")[ways.seed_of("third|" + i) % 3] for i in m.id])]
    )
    q["start"] = [round((ways.seed_of("spot|" + i) % 1000) / 1000, 3) for i in q.id]
    q["length"] = 10
    key = np.where(q.source == "openspeech", "openspeech " + q.system.astype(str), q.source)
    first = pd.Series(key, index=q.id).groupby(level=0).first().reset_index()
    first["order"] = [ways.seed_of("old|" + i) for i in first.id]
    first = first.sort_values("order")
    most = np.where(
        first[0].str.startswith("openspeech"),
        2,
        np.where(first.id.map(q.drop_duplicates("id").set_index("id").label) == 1, 14, 30),
    )
    old = set(
        first.id[first.groupby(0).cumcount() < most]
    )  # version 2 is slow, so it hears an even share of the test: 2 recordings of every unknown AI model, 14 of every other AI collection, 30 of every collection of real people
    q["old"] = (q.id.isin(old) & q.kind.isin(["clean", "phone_good", "phone_bad"])).astype(int)
    q = q.sample(frac=1, random_state=9)
    q[
        [
            "id",
            "file",
            "kind",
            "start",
            "length",
            "label",
            "system",
            "family",
            "source",
            "person",
            "lang",
            "old",
        ]
    ].to_csv(f"{B}/raw/v3/test_jobs.csv", index=False)
    q.drop_duplicates("id").assign(kind="clean8k")[
        ["id", "file", "kind", "start", "length", "label", "system", "family", "source", "person", "lang"]
    ].to_csv(f"{B}/raw/v3/test_clean_jobs.csv", index=False)
    print(
        "test",
        len(q),
        q.groupby("label").size().to_dict(),
        q.kind.value_counts().to_dict(),
        "| also for version 2:",
        int(q.old.sum()),
        q[(q.old == 1) & (q.kind == "clean")].groupby("label").size().to_dict(),
    )
    print(
        q.drop_duplicates("id")
        .groupby(["label", "source"])
        .agg(recordings=("id", "size"), voices=("person", "nunique"), systems=("system", "nunique"))
        .to_string()
    )
    sys.exit()
m = pd.read_csv(f"{B}/raw/v3/master.csv", low_memory=False)
m = m[m.split == "train"]
same = set(pd.read_csv(f"{B}/raw/v3/same_voice.csv").person)
m = m[~((m.label == 0) & m.person.isin(same))]
m["key"] = m.person.map(lambda p: ways.seed_of("val|" + str(p)) % 100)
m["dev"] = m.source.isin(DEV)
gone = {k + str(p) for p in m.person[m.dev & (m.label == 0)] for k in ("copies3:", "copies4:")}
m = m[~m.person.isin(gone)]
draw = lambda i, n: str(
    np.random.default_rng(ways.seed_of(f"{what}|{i}|{n}")).choice(list(KIND), p=list(KIND.values()))
)
spot = lambda i, n: round(float(np.random.default_rng(ways.seed_of(f"{what}|spot|{i}|{n}")).random()), 3)
if what in ("clue_train", "clue_more"):
    N = 6000 if what == "clue_train" else 10000
    m = (
        m[(m.key >= 7) & ~m.dev]
        if what == "clue_train"
        else m[(m.key >= 7) & ~m.id.isin(set(pd.read_csv(f"{B}/raw/v3/fusion_jobs.csv").id))]
    )
    a = m[m.label == 1]
    f = a.groupby("family").id.size()
    w = np.sqrt(f) * np.where(f.index.str.startswith("own ") | (f.index == "copies"), 1.0, 2.0)
    w["copies"] *= 1.2
    w = np.minimum(w / w.sum(), 0.13)
    w = w / w.sum()
    L = [
        a[a.family == k].sample(
            max(1, min(2 * int((a.family == k).sum()), round(p * N / 2))), replace=True, random_state=i
        )
        for i, (k, p) in enumerate(w.items())
    ]
    h = m[m.label == 0]
    HUMAN = dict(
        HUMAN,
        **({} if what == "clue_train" else dict(cv_sakura=0.10, thai_parliament=0.05, lorenzo_podcast=0.05)),
    )
    HUMAN = {k: v for k, v in HUMAN.items() if (h.source == k).any()}
    t = sum(HUMAN.values())
    L += [
        h[h.source == k].sample(
            round(p / t * N / 2),
            replace=True,
            weights=1 / np.sqrt(h[h.source == k].groupby("person").id.transform("size")),
            random_state=i,
        )
        for i, (k, p) in enumerate(HUMAN.items())
    ]
    q = pd.concat(L).sample(frac=1, random_state=1).reset_index(drop=True)
    q["n"] = q.groupby("id").cumcount()
    q["kind"] = [draw(i, n) for i, n in zip(q.id, q.n)]
    q = q.drop_duplicates(["id", "kind"])
    if what == "clue_more":
        done = {tuple(r) for r in pd.read_csv(f"{B}/raw/v3/clue_train_jobs.csv")[["id", "kind"]].values}
        q = q[[(i, k) not in done for i, k in zip(q.id, q.kind)]]
else:
    d = m[m.dev].sample(frac=1, random_state=3)
    d = d[d.groupby("source").cumcount() < d.source.map({"cv_sakura": 160, "thai_parliament": 70}).fillna(60)]
    v = m[(m.key < 7) & ~m.dev]
    v = pd.concat(
        [
            v[v.label == 1].groupby("family").sample(frac=1, random_state=1).groupby("family").head(25),
            v[v.label == 0].sample(frac=1, random_state=2).groupby("person").head(3),
        ]
    )
    q = pd.concat([d.assign(part="new"), v.assign(part="known")])
    q["second"] = (q.key < 7).astype(int)  # the last round of the ear has heard everybody else
    q = pd.concat([q.assign(n=0, kind="clean"), q.assign(n=1)]).reset_index(drop=True)
    q["kind"] = [k if n == 0 else draw(i, n) for i, n, k in zip(q.id, q.n, q.kind)]
q["start"] = [spot(i, n) for i, n in zip(q.id, q.n)]
q["length"] = 10
q = q.sample(frac=1, random_state=4)
q[
    [
        c
        for c in (
            "id",
            "file",
            "kind",
            "start",
            "length",
            "label",
            "system",
            "family",
            "source",
            "person",
            "lang",
            "part",
            "second",
        )
        if c in q
    ]
].to_csv(f"{B}/raw/v3/{what}_jobs.csv", index=False)
if (
    what == "clue_train"
):  # the same recordings once more without the phone line, for the question which clues survive it
    c = q.drop_duplicates("id").assign(kind="clean8k")
    c = pd.concat(
        [
            c[c.label == 1].sample(min(1300, int((c.label == 1).sum())), random_state=5),
            c[c.label == 0].sample(min(1300, int((c.label == 0).sum())), random_state=6),
        ]
    ).sample(frac=1, random_state=7)
    c[
        ["id", "file", "kind", "start", "length", "label", "system", "family", "source", "person", "lang"]
    ].to_csv(f"{B}/raw/v3/clue_clean_jobs.csv", index=False)
    print("clue_clean", len(c))
print(what, len(q), q.groupby("label").size().to_dict(), q.kind.value_counts().to_dict())
print(
    q.groupby(["label"] + (["part"] if "part" in q else []))
    .agg(families=("family", "nunique"), sources=("source", "nunique"), people=("person", "nunique"))
    .to_string()
)
