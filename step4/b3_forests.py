"""Step 4, part 5. The four small classifiers: random forests on the frequency clues, the pitch clues, the timing clues and all 41 clues.

usage: python b3_forests.py choose            compares forest settings with training and validation people only, one AI system left out at a time
       python b3_forests.py train SPLITLEAF TRIES       trains the eight planned forests (four clue sets, clean-only and mixed) with the chosen settings
Fair weights: real and AI count the same, every AI system counts the same. A missing clue gets the middle value of the training rows.
Test people and the hold-out systems are dropped while the table is read."""

import sys, os, json, time, joblib, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier

sys.path.insert(0, "/voxguard/code")
import vg_features as vf

B = "/voxguard"
S = f"{B}/step4"
D = f"{B}/package/VoxGuard_Step4_Package/data"
PHONE = ("phone_ideal", "phone_rough")
SYSTEMS = ("zipvoice", "knnvc", "vits_vctk", "matcha_lj")
SETS = {
    "frequency": vf.CLUES["frequency"],
    "pitch": vf.CLUES["pitch"],
    "timing": vf.CLUES["timing"],
    "all": sum((vf.CLUES[k] for k in ("frequency", "pitch", "timing")), []),
}


def table(splits, hold_out=False):
    c = pd.concat([pd.read_csv(f"{S}/clues_{k}.csv") for k in (0, 1)])
    m = (
        pd.read_csv(f"{D}/clues_all_clips.csv", low_memory=False)
        .drop_duplicates("clip_id")
        .set_index("clip_id")[
            ["label", "split", "clip_type", "ai_system", "system_role", "person_group", "sex"]
        ]
    )
    c = c.join(m, on="clip_id")
    c["ai_system"] = c.ai_system.where(c.label == 1, "human")
    c = c[c.split.isin(splits)]
    return c if hold_out else c[c.system_role != "hold_out"]


def weights(t):
    w = np.zeros(len(t))
    s = t.ai_system.to_numpy()
    ai = [q for q in np.unique(s) if q != "human"]
    for q in np.unique(s):
        w[s == q] = (0.5 if q == "human" else 0.5 / len(ai)) / (s == q).sum()
    return w * len(t)


class Forest:
    def __init__(s, clues, leaf=10, tries=0.33, trees=300, seed=0):
        s.clues, s.rf = list(clues), RandomForestClassifier(
            trees,
            min_samples_leaf=leaf,
            max_features=max(1, int(round(tries * len(clues)))),
            n_jobs=1,
            random_state=seed,
        )

    def fit(s, t):
        s.fill = t[s.clues].median()
        s.rf.fit(t[s.clues].fillna(s.fill), t.label.astype(int), weights(t))
        return s

    def score(s, t):
        return s.rf.predict_proba(t[s.clues].fillna(s.fill))[:, 1]


def eer(y, s):
    o = np.argsort(-np.asarray(s), kind="stable")
    y = np.asarray(y)[o]
    fa = np.r_[0, np.cumsum(y == 0) / max(1, (y == 0).sum())]
    mi = 1 - np.r_[0, np.cumsum(y == 1) / max(1, (y == 1).sum())]
    i = np.argmin(np.abs(fa - mi))
    return 100 * (fa[i] + mi[i]) / 2


def per_clip(t, value="p"):  # a recording's score is the average over its pieces
    return t.groupby(["version", "clip_id", "ai_system", "person_group", "clip_type"], as_index=False).agg(
        label=("label", "first"), p=(value, "mean")
    )


def rounds(t, clues, recipe, folds=5, **kw):
    """One AI system left out at a time, and one fifth of the people left out at a time: every score is for an unheard system AND an unheard person."""
    people = np.array(sorted(t.person_group.unique()))
    np.random.default_rng(7).shuffle(people)
    part = {p: i % folds for i, p in enumerate(people)}
    f = t.person_group.map(part)
    out = []
    for s in SYSTEMS:
        for k in range(folds):
            tr = t[(f != k) & (t.ai_system != s)]
            tr = tr[tr.version == "clean"] if recipe == "clean" else tr
            te = t[(f == k) & t.ai_system.isin(["human", s])].copy()
            te["p"] = Forest(clues, **kw).fit(tr).score(te)
            te["out"] = s
            out.append(
                te[["version", "clip_id", "ai_system", "person_group", "clip_type", "label", "p", "out"]]
            )
    return pd.concat(out)


def summary(o):
    r = {}
    for s, q in o.groupby("out"):
        c = per_clip(q)
        for v in ("clean",) + PHONE:
            for ty in ("passage", "sentence"):
                z = c[(c.version == v) & (c.clip_type == ty)]
                r[s, v, ty] = eer(z.label, z.p) if z.label.nunique() == 2 else np.nan
    return pd.Series(r)


if __name__ == "__main__":
    t = table(["train", "val"])
    t = t[t.piece.str.startswith("p")]
    print(len(t), "pieces", t.clip_type.unique(), flush=True)
    if sys.argv[1] == "choose":
        res, t0 = [], time.time()
        for leaf in (3, 10, 30, 80):
            for tries in (0.15, 0.4):
                for name in SETS:
                    e = summary(rounds(t, SETS[name], "mix", leaf=leaf, tries=tries, trees=100))
                    long = e[[k for k in e.index if k[1] in PHONE and k[2] == "passage"]].mean()
                    short = e[[k for k in e.index if k[1] in PHONE and k[2] != "passage"]].mean()
                    res.append(
                        dict(
                            leaf=leaf,
                            tries=tries,
                            clues=name,
                            phone_long=long,
                            phone_short=short,
                            **{f"{k[0]}|{k[1]}|{k[2]}": v for k, v in e.items()},
                        )
                    )
                    print(
                        leaf,
                        tries,
                        name,
                        "phone, long recordings %.1f" % long,
                        "| short sentences %.1f" % short,
                        round(time.time() - t0),
                        "s",
                        flush=True,
                    )
        r = pd.DataFrame(res)
        r.to_csv(f"{S}/forest_settings.csv", index=False)
        print(
            r.pivot_table(index=["leaf", "tries"], columns="clues", values="phone_long")
            .round(1)
            .assign(mean=lambda q: q.mean(axis=1))
            .to_string()
        )
    else:
        leaf, tries = int(sys.argv[2]), float(sys.argv[3])
        os.makedirs(f"{S}/forests", exist_ok=True)
        tr = t[t.split == "train"]
        assert set(tr.split) == {"train"} and not set(tr.ai_system) & {"pocket", "kokoro", "kitten"}
        for name in SETS:
            for recipe in ("clean", "mix"):
                q = tr[tr.version == "clean"] if recipe == "clean" else tr
                joblib.dump(
                    Forest(SETS[name], leaf, tries).fit(q), f"{S}/forests/{name}_{recipe}.joblib", compress=3
                )
                print("trained", name, recipe, len(q), flush=True)
