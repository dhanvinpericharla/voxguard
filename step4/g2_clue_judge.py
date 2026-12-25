"""Step 4: the clue judge of the software. The same kind of forest on the same 41 clues as the planned All-clues model, but it also learns from the extra AI voices (rounds 1 and 7)
and the extra real people (round 6). Clues are measured on the phone line: once for a good recording, once for a damaged call.
Whole families of related AI systems are left out together, so that "unheard" really means unheard. Training people train, validation people judge.
usage: python g2_clue_judge.py compare                 errors for several recipes
       python g2_clue_judge.py train LEAF TRIES        forests/app.joblib and forests/app_no_<system>.joblib
"""

import sys, glob, time, joblib, numpy as np, pandas as pd

sys.path.insert(0, "/voxguard/step4")
import b3_forests as bf
from b3_forests import eer, SETS, S
from f6_ear_rounds import FAMILY
from f7_heads import share
from sklearn.ensemble import RandomForestClassifier

CLUES = SETS["all"]
KEEP = ["clip_id", "piece", "version", "label", "ai_system", "person", "split"] + CLUES


def table():
    a = bf.table(["train", "val"])
    a = a[a.piece.str.startswith("p") & a.version.isin(bf.PHONE)].rename(columns={"person_group": "person"})
    b = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{S}/app/clues_[0-9].csv"))]).drop_duplicates(
        ["clip_id", "piece", "version"]
    )
    b = b[b.split.isin(["train", "val"])]
    b["version"] = b.version.replace({"ideal": "phone_ideal", "rough": "phone_rough"})
    t = pd.concat([a[KEEP], b[KEEP]], ignore_index=True)
    t["person"] = t.person.astype(str)
    assert not set(t.ai_system) & {"pocket", "kokoro", "kitten"} and "test" not in set(t.split)
    return t


def fair(t):
    s = t.ai_system.to_numpy()
    ai = [q for q in np.unique(s) if q != "human"]
    tot = sum(share(q) for q in ai)
    w = np.zeros(len(t))
    for q in np.unique(s):
        w[s == q] = (0.5 if q == "human" else 0.5 * share(q) / tot) / (s == q).sum()
    return w * len(t)


class Judge:
    def __init__(s, leaf=30, tries=0.15, trees=300, clues=CLUES):
        s.clues, s.rf = list(clues), RandomForestClassifier(
            trees,
            min_samples_leaf=leaf,
            max_features=max(1, int(round(tries * len(clues)))),
            n_jobs=1,
            random_state=0,
        )

    def fit(s, t):
        s.fill = t[s.clues].median()
        s.rf.fit(t[s.clues].fillna(s.fill), t.label.astype(int), fair(t))
        return s

    def score(s, t):
        return s.rf.predict_proba(t[s.clues].fillna(s.fill))[:, 1]


def errors(v, p, systems):
    q = v.assign(p=p)
    q = q[q.clip_id.str.contains("_L_")]
    c = q.groupby(["version", "clip_id", "ai_system"], as_index=False).agg(
        label=("label", "first"), p=("p", "mean")
    )
    return {
        (a, s): float(eer(z.label, z.p))
        for a in ("phone_ideal", "phone_rough", "laptop")
        for s in systems
        for z in [c[(c.version == a) & c.ai_system.isin(["human", s])]]
        if z.label.nunique() == 2
    }


def show(name, u, e):
    m = lambda r, a: np.mean([v for (b, _), v in r.items() if b == a])
    print(
        name,
        "| unheard",
        " ".join(f"{a} {m(u, a):.1f}" for a in ("phone_ideal", "phone_rough", "laptop")),
        "| by system",
        " ".join(f"{s[:4]} {np.mean([v for (_, b), v in u.items() if b == s]):.0f}" for s in FAMILY),
        "| known",
        " ".join(f"{a} {m(e, a):.1f}" for a in ("phone_ideal", "phone_rough", "laptop")),
        flush=True,
    )


if __name__ == "__main__":
    t = table()
    tr, va = t[t.split == "train"], t[t.split == "val"]
    tr = tr[tr.version != "laptop"]
    print(
        tr.groupby("ai_system").clip_id.nunique().to_dict(),
        "| people",
        tr[tr.label == 0].person.nunique(),
        flush=True,
    )
    if sys.argv[1] == "compare":
        base = ["human", *FAMILY]
        old = set(bf.table(["train"]).clip_id)
        R = {
            "Steps 1-3 only": lambda q: q[q.clip_id.isin(old)],
            "+ voices": lambda q: q[(q.label == 1) | q.clip_id.isin(old)],
            "+ voices + people": lambda q: q,
        }
        for name, use in R.items():
            for leaf, tries in (
                ((30, 0.15),)
                if name != "+ voices + people"
                else ((30, 0.15), (10, 0.15), (10, 0.4), (4, 0.25))
            ):
                q = use(tr)
                u = {}
                for s, fam in FAMILY.items():
                    u.update(
                        errors(va, Judge(leaf, tries, 150).fit(q[~q.ai_system.isin(fam)]).score(va), [s])
                    )
                show(
                    f"{name}, leaf {leaf}, tries {tries}",
                    u,
                    errors(va, Judge(leaf, tries, 150).fit(q).score(va), list(FAMILY)),
                )
    else:
        leaf, tries = int(sys.argv[2]), float(sys.argv[3])
        u = {}
        J = Judge(leaf, tries).fit(tr)
        joblib.dump(J, f"{S}/forests/app.joblib", compress=3)
        e = errors(va, J.score(va), list(FAMILY))
        for s, fam in FAMILY.items():
            J = Judge(leaf, tries).fit(tr[~tr.ai_system.isin(fam)])
            joblib.dump(J, f"{S}/forests/app_no_{s}.joblib", compress=3)
            u.update(errors(va, J.score(va), [s]))
        show(f"clue judge, leaf {leaf}, tries {tries}", u, e)
