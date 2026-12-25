"""Step 4, improvement rounds for the software's forest: the same 41 clues, more AI voices, and laptop recordings.
Whole families of related AI systems are left out together, so that "unheard" really means unheard.
usage: python b6_app_forest.py compare            validation-type scores (unheard system AND unheard person) for several recipes
"""

import sys, glob, time, numpy as np, pandas as pd

sys.path.insert(0, "/voxguard/step4")
import b3_forests as bf
from b3_forests import Forest, eer, SETS, S

FAMILY = {
    "zipvoice": ["zipvoice", "re_vocos24"],
    "knnvc": ["knnvc", "freevc"],
    "vits_vctk": [
        "vits_vctk",
        "melo",
        "freevc",
        "piper_cori",
        "piper_kristin",
        "piper_ljs",
        "piper_john",
        "piper_norman",
        "piper_libri",
    ],
    "matcha_lj": ["matcha_lj", "matcha_vocos", "re_hifigan"],
}
KEEP = ["clip_id", "piece", "version", "label", "ai_system", "person", "split", "sex"] + SETS["all"]


def table():
    a = bf.table(["train", "val"])
    a = a[a.piece.str.startswith("p") & a.version.isin(bf.PHONE)].rename(columns={"person_group": "person"})
    a["version"] = a.version.str.replace("phone_", "")
    b = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{S}/app/clues_[0-9].csv"))]).drop_duplicates(
        ["clip_id", "piece", "version"]
    )
    b = b[b.split.isin(["train", "val"])]
    t = pd.concat([a[KEEP], b[KEEP]], ignore_index=True)
    t["person"] = t.person.astype(str)
    t["long"] = t.clip_id.str.contains("_L_") | t.clip_id.str.startswith("M_")
    assert not set(t.ai_system) & {"pocket", "kokoro", "kitten"}
    return t


def rounds(t, clues, use, folds=4, versions=("ideal", "rough", "laptop"), **kw):
    """use: function that picks the training rows of a recipe. Scores: every base system once unheard, by people that are left out as well."""
    people = np.array(sorted(t.person.unique()))
    np.random.default_rng(7).shuffle(people)
    f = t.person.map({p: i % folds for i, p in enumerate(people)})
    out = []
    for s, fam in FAMILY.items():
        for k in range(folds):
            tr = use(t[(f != k) & ~t.ai_system.isin(fam)])
            te = t[(f == k) & t.ai_system.isin(["human", s])].copy()
            te["p"] = Forest(clues, **kw).fit(tr).score(te)
            te["out"] = s
            out.append(
                te[
                    [
                        "clip_id",
                        "piece",
                        "version",
                        "label",
                        "ai_system",
                        "person",
                        "split",
                        "long",
                        "out",
                        "p",
                    ]
                ]
            )
    return pd.concat(out)


def summary(o):
    r = {}
    for (s, v), q in o[o.long].groupby(["out", "version"]):
        c = q.groupby("clip_id").agg(label=("label", "first"), p=("p", "mean"))
        r[v, s] = eer(c.label, c.p)
    r = pd.Series(r)
    return (
        r,
        r[[k for k in r.index if k[0] in ("ideal", "rough")]].mean(),
        r[[k for k in r.index if k[0] == "laptop"]].mean(),
    )


if __name__ == "__main__":
    t = table()
    print(t.groupby(["ai_system", "version"]).size().unstack().to_string(), flush=True)
    base = ["human", "zipvoice", "knnvc", "vits_vctk", "matcha_lj"]
    R = {
        "base voices, phone copies": lambda q: q[q.ai_system.isin(base) & (q.version != "laptop")],
        "base voices, also laptop": lambda q: q[q.ai_system.isin(base)],
        "more voices, also laptop": lambda q: q,
    }
    t0 = time.time()
    for name, use in R.items():
        for leaf in (5, 20):
            o = rounds(t, SETS["all"], use, leaf=leaf, tries=0.25, trees=100)
            r, ph, lp = summary(o)
            print(
                f"{name} | smallest leaf {leaf} | phone {ph:.1f} laptop {lp:.1f} |",
                {f"{a} {b}": round(v, 1) for (a, b), v in r.items()},
                round(time.time() - t0),
                "s",
                flush=True,
            )
