"""Joins the two judges of version 4: the trained ear and the clue judge. Uses recordings that both never learned from (raw/v3/fusion4_jobs.csv).
part "new"    collections, websites and people that round 1 of the ear had never heard, and copies of everyday recordings: they decide about the share of the clues, the chance of AI and the limits
part "voices" single voices and people that no round has ever heard, from collections that are known: they move the values of the finished ear (round 3) to the scale of round 1
usage: python fuse4.py jobs                          writes raw/v3/fusion4_jobs.csv
       python fuse4.py join out.json [share]         reads raw/v3/ear_fusion4_*.csv (round 1), earb_fusion4_*.csv (version 3), ear_fusion4r3_*.csv (round 3, the finished ear), clues_fusion4_*.csv and the clue judge
"""

import sys, json, glob, os, joblib, numpy as np, pandas as pd

sys.path.insert(0, "/voxguard/lab")
import clue_judges as cj, dev4, ways
from clue_judges import B, R, ALL, eer
from sklearn.linear_model import LogisticRegression


def four_numbers(z, y, w):
    """The chance of AI: an S-shaped curve with a lowest and a highest value (four numbers, best fit to the truth). The lowest value says how often even the clearest "human" was an AI voice that both judges had never heard. So the page can never claim to be more certain than that."""
    from scipy.optimize import minimize

    def loss(q):
        a, b, l, h = q
        p = np.clip(l + (h - l) / (1 + np.exp(-(a * z + b))), 1e-6, 1 - 1e-6)
        return -np.average(y * np.log(p) + (1 - y) * np.log(1 - p), weights=w)

    r = min(
        (
            minimize(
                loss,
                [a, 0, l, h],
                bounds=[(0.2, 4), (-3, 3), (0.005, 0.25), (0.75, 0.995)],
                method="L-BFGS-B",
            )
            for a in (0.8, 1.3)
            for l in (0.02, 0.08)
            for h in (0.98, 0.93)
        ),
        key=lambda r: r.fun,
    )
    return [float(v) for v in r.x]


lo = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
sg = lambda z: 1 / (1 + np.exp(-z))
WAYS = ["clean", "replay", "noisy", "phone_good", "phone_bad"]


def jobs():
    m = pd.read_csv(f"{R}/master4.csv", low_memory=False).set_index("id", drop=False)
    a = pd.read_csv(f"{B}/street/dev4_jobs.csv")
    a["part"] = "new"
    c = pd.read_csv(f"{B}/street/copies.csv").set_index("id")
    L = []
    v = m[
        (m.split == "train")
        & (m.person.map(lambda p: ways.seed_of("val|" + str(p)) % 100) < 7)
        & ~m.source.isin(dev4.LEFT_AI + dev4.LEFT_REAL)
        & ~m.person.isin(dev4.LEFT_PERSON)
    ]
    ai = v[v.label == 1].groupby("family").sample(frac=1, random_state=1).groupby("family").head(14)
    h = (
        v[v.label == 0]
        .groupby("source")
        .sample(frac=1, random_state=1)
        .groupby("person")
        .head(3)
        .groupby("source")
        .head(24)
    )
    for i, r in enumerate(pd.concat([ai, h]).itertuples()):
        for k in (WAYS[i % 5], WAYS[(i + 2) % 5]):
            L.append(
                dict(
                    id=r.id,
                    file=r.file,
                    kind=k,
                    start=round((ways.seed_of("fusion4|" + r.id) % 1000) / 1000, 3),
                    length=8,
                    part="voices",
                )
            )
    q = pd.concat([a, pd.DataFrame(L)])
    q = q.merge(
        m[["label", "system", "family", "source", "person", "lang"]].reset_index(), on="id", how="left"
    )
    o = q.label.isna()
    q.loc[o, "label"] = 1
    q.loc[o, "family"] = "everyday copies " + q.id[o].map(c.maker)
    q.loc[o, "source"] = "street copies"
    q.loc[o, "system"] = q.id[o].map(c.maker)
    q.loc[o, "person"] = q.id[o]
    q["label"] = q.label.astype(int)
    q = q.sample(frac=1, random_state=5)
    q.to_csv(f"{R}/fusion4_jobs.csv", index=False)
    print(
        q.groupby(["part", "label"])
        .agg(
            sounds=("id", "size"),
            recordings=("id", "nunique"),
            families=("family", "nunique"),
            sources=("source", "nunique"),
            people=("person", "nunique"),
        )
        .to_string()
    )


def unit(d):
    return np.where(
        d.label == 1,
        np.where(
            d.source == "bench_paid_copy",
            d.person.astype(str),
            np.where(d.source == "street copies", d.family, d.source),
        ),
        d.source,
    )


def even(d):
    """Real and AI weigh the same, every collection or website the same (a little less for very small ones)."""
    g = pd.Series(unit(d), index=d.index)
    n = g.map(g.value_counts())
    w = (np.minimum(1, n / 25) / n).astype(float)
    return (w / w.groupby(d.label).transform("sum")).values


def cat(name):
    return pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{R}/{name}_[0-9].csv"))])


def join():
    d = cj.read("fusion4").merge(
        cat("ear_fusion4").rename(columns={"value": "ear"})[["id", "kind", "ear", "talk"]], on=["id", "kind"]
    )
    last = "ear_fusion4r3" if glob.glob(f"{R}/ear_fusion4r3_0.csv") else "earc_fusion4"
    two = bool(glob.glob(f"{R}/{last}_0.csv"))
    if two:
        d = d.merge(cat(last).rename(columns={"value": "ear2"})[["id", "kind", "ear2"]], on=["id", "kind"])
    f = joblib.load(f"{B}/models/ear4/clue_forest_limits.joblib")
    d["forest"] = lo(f["model"].predict_proba(d[ALL].fillna(f["fill"][ALL]).values)[:, 1])
    y = d.label.values
    new = (d.part == "new").values
    copy = (
        d.family.isin(["bench service copies", "elevenlabs copy"])
        | (d.source == "street copies")
        | (d.source == "clone_cartesia_natsec")
    ).values
    w = np.zeros(len(d))
    for q in (new, ~new):
        w[q] = even(d[q])
    fit = lambda X, q: LogisticRegression(C=1e3, max_iter=1000).fit(X[q], y[q], sample_weight=w[q] * q.sum())
    ke, kf = fit(d[["ear"]].values, new), fit(d[["forest"]].values, new)
    e = ke.coef_[0, 0] * d.ear.values + ke.intercept_[0]
    g = kf.coef_[0, 0] * d.forest.values + kf.intercept_[0]
    print(len(d), "sounds | slopes: ear", ke.coef_[0].round(3), "clues", kf.coef_[0].round(3))
    rows = []
    err = lambda z, q: eer(z[q], y[q], w[q] if q[~new].sum() == 0 or q[new].sum() == 0 else even(d[q]))
    for s in np.arange(0, 0.45, 0.05):
        z = s * g + (1 - s) * e
        r = (
            [round(s, 2), err(z, new)]
            + [err(z, new & (d.kind == k).values) for k in WAYS]
            + [err(z, new & (copy | (y == 0))), err(z, ~new)]
        )
        rows.append(r)
    print(
        pd.DataFrame(rows, columns=["share of clues", "all new", *WAYS, "copies", "known"])
        .round(2)
        .to_string(index=False)
    )
    s = float(sys.argv[3]) if len(sys.argv) > 3 else 0.1
    z = s * g + (1 - s) * e
    a, b, low, high = four_numbers(z[new], y[new], w[new])
    chance = lambda v: low + (high - low) * sg(a * v + b)
    print(f"chance of AI: {low:.3f} + {high - low:.3f} * S({a:.3f} z {b:+.3f})")
    E = [float(ke.coef_[0, 0]), float(ke.intercept_[0])]
    if two:  # the finished ear: same average for unheard real people and unheard AI voices as in round 1
        q = ~new
        m = lambda x, c: float(np.average(x[q & (y == c)], weights=w[q & (y == c)]))
        x1, x2 = d.ear.values, d.ear2.values
        al = (m(x1, 1) - m(x1, 0)) / (m(x2, 1) - m(x2, 0))
        be = m(x1, 0) - al * m(x2, 0)
        print(
            f"finished ear to the scale of round 1: {al:.3f} x {be:+.3f} | voices that no round had heard: errors round 1 {err(x1, q):.2f}, finished ear {err(x2, q):.2f}"
        )
        E = [E[0] * al, E[0] * be + E[1]]
        d["p2"] = chance(s * g + (1 - s) * (E[0] * x2 + E[1]))
    d["p"] = chance(z)
    P = d.p.values
    H = [
        ("new people", new & (y == 0)),
        ("new AI", new & (y == 1)),
        ("new copies", new & copy),
        ("known people", ~new & (y == 0)),
        ("known AI", ~new & (y == 1)),
    ]
    sh = lambda p, q, F, up: round(
        100 * float(np.average((p[q] >= F) if up else (p[q] <= F), weights=w[q])), 1
    )
    print("share of answers in %:", [n for n, _ in H], "| finished ear, voices nobody heard: people, AI")
    for F in (0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95):
        print(
            f"  fake from {F:.2f}",
            [sh(P, q, F, True) for _, q in H],
            "|",
            [sh(d.p2.values, q, F, True) for _, q in H[3:]] if two else "",
        )
    for F in (0.5, 0.4, 0.35, 0.3, 0.25, 0.2, 0.15, 0.1, 0.05, 0.03):
        print(
            f"  real up to {F:.2f}",
            [sh(P, q, F, False) for _, q in H],
            "|",
            [sh(d.p2.values, q, F, False) for _, q in H[3:]] if two else "",
        )
    print("is 10% really 10%? (new collections)")
    edges = [0, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 0.95, 0.98, 1.001]
    for x, t in zip(edges[:-1], edges[1:]):
        c = new & (P >= x) & (P < t)
        if c.sum() > 12:
            print(
                f"  said {x:.2f} to {t:.2f}: {int(c.sum())} sounds, average {np.average(P[c], weights=w[c]):.3f}, really AI {np.average(y[c], weights=w[c]):.3f}"
            )
    u = unit(d)
    print(
        "average chance of AI, new:",
        {
            n: (int((new & (u == n)).sum()), round(float(P[new & (u == n)].mean()), 2))
            for n in sorted(set(u[new]))
        },
    )
    d.drop(columns=ALL).to_csv(f"{R}/fusion4_table.csv", index=False)
    out = dict(
        mix=dict(forest=[float(kf.coef_[0, 0]), float(kf.intercept_[0])], ear=E, share=s),
        calibrate=dict(a=a, b=b, low=low, high=high),
        limits=dict(fake=0.65, real=0.35),
    )
    json.dump(out, open(sys.argv[2], "w"), indent=1)
    print(out)


if __name__ == "__main__":
    jobs() if sys.argv[1] == "jobs" else join()
