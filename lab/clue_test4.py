"""Which kinds of clues tell ready-made AI voices and AI COPIES of real people from real people? The 113 old clues in five groups and 46 new ones in two groups (lab/new_clues.py).
Only recordings of the practice group. Five rounds: the judge learns from four fifths of the people and voices and is checked with the last fifth.
usage: python clue_test4.py        reads raw/v3/clue4_jobs.csv, clue4_new_*.csv and clues_clue4_*.csv; writes street/clue_groups_copies.csv
"""

import sys, glob, numpy as np, pandas as pd

sys.path.insert(0, "/voxguard/lab")
from clue_judges import B, R, G, ALL
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold

COPY = ["bench service copies", "bench open copies", "everyday copies zipvoice", "elevenlabs copy"]
WAYS = (["clean"], ["phone_good", "phone_bad"], ["noisy", "replay"])


def read(name):
    return pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{R}/{name}_[0-9].csv"))]).drop_duplicates(
        ["id", "kind"]
    )


def scores(X, cols, seed=0, trees=200):
    F = X[cols]
    F = F.fillna(F.median())
    g = pd.factorize(X.person.astype(str))[0]
    y = X.label.values
    s = np.zeros(len(X))
    n = X.type.map(X.type.value_counts()).values
    w = np.where(X.type == "real", 2, 1) / n
    for tr, te in GroupKFold(5, shuffle=True, random_state=seed).split(F, y, g):
        m = RandomForestClassifier(trees, min_samples_leaf=5, random_state=seed).fit(
            F.iloc[tr], y[tr], sample_weight=w[tr]
        )
        s[te] = m.predict_proba(F.iloc[te])[:, 1]
    return s


def eer(s, y, w):
    o = np.argsort(-s, kind="stable")
    s, y, w = s[o], y[o], w[o]
    fa = np.cumsum(w * (y == 0)) / w[y == 0].sum()
    miss = 1 - np.cumsum(w * (y == 1)) / w[y == 1].sum()
    i = np.argmin(np.abs(fa - miss))
    return 100 * (fa[i] + miss[i]) / 2


def main():
    J = pd.read_csv(f"{R}/clue4_jobs.csv").drop_duplicates(["id", "kind"])
    N = read("clue4_new")
    X = J.merge(N, on=["id", "kind"]).merge(read("clues_clue4"), on=["id", "kind"]).reset_index(drop=True)
    X["type"] = np.where(X.label == 0, "real", np.where(X.family.isin(COPY), "copy", "ready-made"))
    print(len(X), "sounds", X.groupby("type").id.nunique().to_dict())
    rows = []
    room, texture = [c for c in N if c.startswith("room_")], [c for c in N if c.startswith("tex_")]
    for name, cols in [
        *G.items(),
        ("room (new)", room),
        ("texture (new)", texture),
        ("all 113 old clues", ALL),
        ("all 113 + 46 new", ALL + room + texture),
    ]:
        s = scores(X, cols)
        r = [name]
        for t in ("ready-made", "copy"):
            for K in WAYS:
                q = (X.kind.isin(K) & X.type.isin(["real", t])).values
                f = pd.Series(np.where(X.type[q] == "real", X.source[q], X.family[q]))
                r.append(round(eer(s[q], X.label.values[q], (1 / f.map(f.value_counts())).values), 1))
        rows.append(r)
        print(r, flush=True)
    pd.DataFrame(
        rows,
        columns=["group", "ready file", "ready phone", "ready room", "copy file", "copy phone", "copy room"],
    ).to_csv(f"{B}/street/clue_groups_copies.csv", index=False)


if __name__ == "__main__":
    main()
