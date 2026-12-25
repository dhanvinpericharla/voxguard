"""The clue judges: the same small classifier for every group of clues, and one for all clues together.
usage: python clue_judges.py compare            learns from clue_train, checks on recordings, people and systems that were not in it (fusion)
"""

import sys, glob, json, numpy as np, pandas as pd, warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, "/voxguard/lab")
B = "/voxguard"
R = f"{B}/raw/v3"
G = json.load(open(f"{B}/lab/clue_groups.json"))
ALL = sum(G.values(), [])


def read(name):
    d = pd.concat(
        [pd.read_csv(f) for f in sorted(glob.glob(f"{R}/clues_{name}_[0-9].csv"))], ignore_index=True
    )
    j = pd.read_csv(f"{R}/{name}_jobs.csv").drop_duplicates(["id", "kind"])
    d = d.merge(j.drop(columns=["file", "start", "length"]), on=["id", "kind"], how="inner")
    return d


def balance(d):
    """Real and AI weigh the same, and so does every AI family and every collection of real people (a little less for very small ones)."""
    g = np.where(d.label == 1, d.family, d.source)
    n = pd.Series(g, index=d.index).map(pd.Series(g).value_counts())
    w = (np.minimum(1, n / 60) / n).astype(float)
    t = w.groupby(d.label).transform("sum")
    return (w / t * len(d) / 2).values


def eer(s, y, w=None):
    s, y = np.asarray(s, float), np.asarray(y)
    w = np.ones(len(s)) if w is None else np.asarray(w, float)
    o = np.argsort(-s, kind="stable")
    s, y, w = s[o], y[o], w[o]
    last = np.r_[s[1:] != s[:-1], True]
    fa = (np.cumsum(w * (y == 0)) / w[y == 0].sum())[last]
    miss = (1 - np.cumsum(w * (y == 1)) / w[y == 1].sum())[last]
    fa, miss = np.r_[0, fa], np.r_[1, miss]
    i = np.argmax(fa >= miss)
    a, b = fa[i - 1] - miss[i - 1], fa[i] - miss[i]
    t = 0 if b == a else -a / (b - a)
    return 100 * (fa[i - 1] + t * (fa[i] - fa[i - 1]))


def flat(d):
    g = np.where(d.label == 1, d.family, d.source)
    n = pd.Series(g, index=d.index).map(pd.Series(g).value_counts())
    return (1 / n).values


def makers(seed=0):
    from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler, QuantileTransformer
    from sklearn.impute import SimpleImputer

    return {
        "forest leaf 30": lambda k: RandomForestClassifier(
            300, min_samples_leaf=30, max_features=max(1, round(0.15 * k)), n_jobs=2, random_state=seed
        ),
        "forest leaf 10": lambda k: RandomForestClassifier(
            300, min_samples_leaf=10, max_features=max(1, round(0.15 * k)), n_jobs=2, random_state=seed
        ),
        "boosted trees": lambda k: HistGradientBoostingClassifier(
            max_iter=250,
            learning_rate=0.04,
            max_leaf_nodes=12,
            min_samples_leaf=40,
            l2_regularization=5,
            max_features=0.3,
            random_state=seed,
        ),
        "straight line": lambda k: make_pipeline(
            QuantileTransformer(output_distribution="normal", n_quantiles=200),
            LogisticRegression(C=0.02, max_iter=500),
        ),
    }


def fill(tr):
    return tr[ALL].median()


def main():
    tr, te = read("clue_train"), read("fusion")
    f = fill(tr)
    print(len(tr), "to learn from,", len(te), "to check,", len(ALL), "clues")
    sets = {**G, "all": ALL}
    w = balance(tr)
    out = []
    for name, mk in makers().items():
        for s, C in sets.items():
            X, Z = tr[C].fillna(f[C]).values, te[C].fillna(f[C]).values
            m = mk(len(C))
            m.fit(
                X,
                tr.label.values,
                **(
                    {"logisticregression__sample_weight": w}
                    if name == "straight line"
                    else {"sample_weight": w}
                ),
            )
            p = m.predict_proba(Z)[:, 1]
            te[f"{name}|{s}"] = p
            for part in ("new", "known"):
                q = (te.part == part).values
                for k, c in (
                    ("everything", q),
                    ("phone", q & te.kind.isin(["phone_good", "phone_bad"]).values),
                    ("clean", q & (te.kind == "clean").values),
                ):
                    out.append((name, s, part, k, eer(p[c], te.label.values[c], flat(te[c]))))
        r = pd.DataFrame(out, columns=["judge", "clues", "part", "sound", "eer"])
        r = r[r.judge == name]
        print("\n" + name)
        print(
            r.pivot_table(index="clues", columns=["part", "sound"], values="eer", sort=False)
            .round(1)
            .to_string(),
            flush=True,
        )
    te.drop(columns=ALL).to_csv(f"{R}/clue_judges_fusion.csv", index=False)


if __name__ == "__main__":
    main()
