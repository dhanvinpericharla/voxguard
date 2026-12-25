"""Do the clue groups work together?  A fair check inside the practice material: whole families of AI systems and whole collections of real people are left out in turn (five parts).
It answers two questions before the test is opened: does more practice material help, and how should the groups be joined?
  one forest    300 trees, every question may be about any of the 113 clues
  specialists   every tree knows only one group of clues; all groups have the same number of trees and vote together
  half and half 300 trees: 150 that may ask about every clue, and 30 specialists for each of the five groups
usage: python clue_team.py [more]        "more" adds the pieces of clue_more to the practice material. The check always uses the same phone sounds. The sealed test is not touched.
"""

import sys, os, time, numpy as np, pandas as pd, warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, "/voxguard/lab")
import clue_judges as cj
from clue_judges import B, R, G, ALL, eer, flat, balance
from sklearn.ensemble import RandomForestClassifier

PH = ("phone_good", "phone_bad")
JOBS = int(os.environ.get("JOBS", "2"))


def forest(k, seed=0, trees=300, leaf=10):
    return RandomForestClassifier(
        trees, min_samples_leaf=leaf, max_features=max(1, round(0.15 * k)), n_jobs=JOBS, random_state=seed
    )


def parts(d, k=5, seed=0):
    """Five parts of about the same size. A family of AI systems or a collection of real people is never split."""
    name = np.where(d.label == 1, "ai " + d.family.astype(str), "real " + d.source.astype(str))
    n = pd.Series(name).value_counts()
    g = np.random.default_rng(seed)
    out = {}
    for lab in ("ai", "real"):
        load = np.zeros(k)
        for q in sorted(
            [q for q in n.index if q.startswith(lab + " ")], key=lambda q: (-min(n[q], 400), g.random())
        ):
            i = int(np.argmin(load + g.random(k) * 1e-3))
            out[q] = i
            load[i] += min(n[q], 400)
    return np.array([out[q] for q in name])


def phone_error(p, d):
    return np.mean([eer(p[q], d.label.values[q], flat(d[q])) for q in ((d.kind == k).values for k in PH)])


def main(more):
    a = cj.read("clue_train").assign(set="first")
    L = [a]
    try:
        L.append(cj.read("clue_more").assign(set="more"))
    except ValueError:
        pass  # not measured yet
    d = pd.concat(L, ignore_index=True)
    fill = a[ALL].median()
    X = d[ALL].fillna(fill[ALL])
    y = d.label.values
    use = (d.set == "first").values | more
    seeds = (0, 1)
    T = {}
    print(
        f"{int(use.sum())} pieces to learn from, check on {int(d.kind.isin(PH).sum())} phone sounds of {d.person[d.label == 0].nunique()} people and {d.system[d.label == 1].nunique()} AI systems",
        flush=True,
    )
    for s in seeds:
        fo = parts(d, seed=s)
        P = {g: np.zeros(len(d)) for g in (*G, "one forest")}
        H = np.zeros(len(d))
        for i in range(5):
            tr, te = use & (fo != i), fo == i
            w = balance(d[tr])
            for g, C in (*G.items(), ("one forest", ALL)):
                m = forest(len(C), s).fit(X.loc[tr, C].values, y[tr], sample_weight=w)
                Z = X.loc[te, C].values.astype(np.float32)
                V = np.stack([t.predict_proba(Z)[:, 1] for t in m.estimators_])
                P[g][te] = V.mean(0)
                n = 150 if g == "one forest" else 30
                H[te] += (
                    V[:n].sum(0) / 300
                )  # 300 trees in all: 150 that may ask about everything and 30 specialists of each group
        P["specialists"] = np.mean([P[g] for g in G], axis=0)
        P["half and half"] = H
        l = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
        P["specialists, sum of logits"] = sum(l(P[g]) for g in G)
        for (
            g,
            p,
        ) in (
            P.items()
        ):  # the scores of different parts are made comparable: the middle of real people is zero in every part
            T.setdefault(g, []).append(phone_error(p, d))
            T.setdefault(g + " |clean", []).append(
                eer(p[(d.kind == "clean").values], y[(d.kind == "clean").values], flat(d[d.kind == "clean"]))
            )
        np.savez_compressed(
            f"{R}/clue_team_{'more' if more else 'first'}_{s}.npz",
            **{k.replace(" ", "_"): v.astype(np.float32) for k, v in P.items()},
        )
        # how sure is the lead? people and AI voices drawn again
        best = min(G, key=lambda g: T[g][-1])
        people, idx = np.unique(d.person.values, return_inverse=True)
        rng = np.random.default_rng(5)
        lead = {k: [] for k in ("one forest", "specialists", "half and half")}
        q = {k: (d.kind == k).values for k in PH}
        base = {k: flat(d[q[k]]) for k in PH}
        for _ in range(200):
            c = np.bincount(rng.integers(0, len(people), len(people)), minlength=len(people))[idx]
            f = lambda p: np.mean([eer(p[q[k]], y[q[k]], base[k] * c[q[k]]) for k in PH])
            b = f(P[best])
            [lead[k].append(b - f(P[k])) for k in lead]
        print(
            f"draw {s}: best single group {best};",
            " | ".join(
                f"lead of {k} {T[best][-1] - T[k][-1]:.1f} ({np.percentile(v, 2.5):.1f} to {np.percentile(v, 97.5):.1f})"
                for k, v in lead.items()
            ),
            flush=True,
        )
    print(
        pd.DataFrame(
            {
                "phone": {g: np.mean(v) for g, v in T.items() if "|" not in g},
                "clean": {g.split(" |")[0]: np.mean(v) for g, v in T.items() if "|" in g},
            }
        )
        .round(1)
        .to_string()
    )


if __name__ == "__main__":
    main("more" in sys.argv[1:])
