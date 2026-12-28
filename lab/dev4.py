"""A development check for version 4 with whole recordings: collections that the first training round never heard. (These are NOT the locked-away test recordings.)
usage: python dev4.py jobs                       writes street/dev4_jobs.csv
       python dev4.py show prefix [prefix ...]   compares the answers of several ears, for example: show earb_fusion4 ear_fusion4      (version 3, version 4 after round 1)
"""

import sys, glob, json, numpy as np, pandas as pd

sys.path.insert(0, "/voxguard/lab")
import ways, same_text4

B = "/voxguard"
R = f"{B}/raw/v3"
LEFT_AI = [
    "e4_ember",
    "clone_cartesia_natsec",
    "e3_shopfront",
    "ex_launches",
    "minimax_wolfcha",
    "fish_crackio",
    "inworld_erg",
    "gemini_nico",
    "openai_wallacast",
    "azure_sudar",
    "aura_dreamcut",
    "qwen_voxloop",
    "eleven_harbor",
    "copy_hoto",
]
LEFT_PERSON = [
    "bench_paid_copy:heygen_voice1",
    "bench_paid_copy:inworld_tts2",
    "bench_paid_copy:speechify_simba35",
]  # copies by three paid websites
LEFT_REAL = ["real_natsec", "cv_shield", "fs_allison", "cv_edemolt", "ami_cookbook", "lrac26_real"]


def jobs():
    m = pd.read_csv(f"{R}/master4.csv", low_memory=False)
    L = []
    for s in LEFT_AI + LEFT_REAL:
        q = m[(m.source == s) & (m.split == "train")]
        q = q.sample(min(len(q), 24 if s in LEFT_AI else 34), random_state=6)
        for i, r in enumerate(q.itertuples()):
            for k in ("clean", ("replay", "noisy")[i % 2], ("phone_good", "phone_bad")[(i // 2) % 2]):
                L.append(dict(id=r.id, file=r.file, kind=k, start=0.3, length=8))
    q = m[m.person.isin(LEFT_PERSON) & m.path.map(same_text4.sentence).isin(same_text4.HELD)]
    for i, r in enumerate(q.itertuples()):
        for k in ("clean", ("replay", "noisy")[i % 2], ("phone_good", "phone_bad")[(i // 2) % 2]):
            L.append(dict(id=r.id, file=r.file, kind=k, start=0.3, length=8))
    c = pd.read_csv(f"{B}/street/copies.csv")
    c = c[c.kind == "everyday"]
    for i, r in enumerate(c.itertuples()):
        for k in ("clean", ("replay", "noisy")[i % 2], ("phone_good", "phone_bad")[(i // 2) % 2]):
            L.append(dict(id=r.id, file=f"{B}/street/copies/{r.id}.flac", kind=k, start=0, length=8))
    pd.DataFrame(L).sample(frac=1, random_state=7).to_csv(f"{B}/street/dev4_jobs.csv", index=False)
    print(len(L), "sounds")


def table(p):
    d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{R}/{p}_[0-9].csv"))])
    d = d.merge(pd.read_csv(f"{B}/street/dev4_jobs.csv")[["id", "kind"]], on=["id", "kind"])
    d["source"] = d.id.str.replace(r"_\d+$", "", regex=True)
    d["label"] = (~d.source.isin(LEFT_REAL)).astype(int)
    d["way"] = d.kind.map(
        dict(
            clean="file",
            replay="loudspeaker",
            noisy="loud place",
            phone_good="good phone",
            phone_bad="bad phone",
        )
    )
    return d


def eer(s, y, w):
    o = np.argsort(-s, kind="stable")
    s, y, w = s[o], y[o], w[o]
    fa = np.cumsum(w * (y == 0)) / w[y == 0].sum()
    miss = 1 - np.cumsum(w * (y == 1)) / w[y == 1].sum()
    i = np.argmin(np.abs(fa - miss))
    return 100 * (fa[i] + miss[i]) / 2


def even(d):
    return (1 / d.groupby(["label", "source"]).id.transform("size")).values


def show(P):
    T = {p: table(p) for p in P}
    rows = []
    for w in ["all", "file", "loudspeaker", "loud place", "good phone", "bad phone"]:
        r = [w]
        for p, d in T.items():
            q = d if w == "all" else d[d.way == w]
            r.append(round(eer(q.value.values, q.label.values, even(q)), 1))
        rows.append(r)
    print("equal error rate, every collection counts the same")
    print(pd.DataFrame(rows, columns=["way"] + P).to_string(index=False))
    out = {}
    for p, d in T.items():
        t = np.quantile(d.value[d.label == 0], 0.95)
        out[p + " limit"] = (
            d[d.label == 1].groupby("source").value.apply(lambda s: round(100 * (s > t).mean()))
        )
        print(
            p,
            "limit for 5% false alarms:",
            round(t, 2),
            "| false alarms by collection:",
            (100 * (d[d.label == 0].value > t).groupby(d[d.label == 0].source).mean())
            .round()
            .astype(int)
            .to_dict(),
        )
    print("caught of 100 at 5% false alarms")
    print(pd.DataFrame(out).to_string())


if __name__ == "__main__":
    jobs() if sys.argv[1] == "jobs" else show(sys.argv[2:])
