"""Joins the two judges: the trained ear and the clue judge. Uses recordings that both never learned from (raw/v3/fusion_jobs.csv).
The ear of round 2 had never heard the "new" sources, so it decides about the share, the chance of AI and the limits. The finished ear of round 3 has heard them; its values are moved to the scale of round 2 with people and voices that no round had heard.
usage: python fuse3.py out.json [share of the clues, for example 0.1]        reads raw/v3/ear_fusion_*.csv (round 2), earb_fusion_*.csv (round 3) and the clue judge
"""

import sys, json, glob, joblib, numpy as np, pandas as pd

sys.path.insert(0, "/voxguard/lab")
import clue_judges as cj
from clue_judges import B, R, ALL, eer, flat
from sklearn.linear_model import LogisticRegression

lo = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
sg = lambda z: 1 / (1 + np.exp(-z))
PH, CL, MI = ["phone_good", "phone_bad"], ["clean"], ["mic", "replay", "file"]


def cat(name):
    return pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{R}/{name}_[0-9].csv"))])


def table():
    d = (
        cj.read("fusion")
        .merge(
            cat("ear_fusion").rename(columns={"value": "ear"})[
                ["id", "kind", "ear", "talk", "seconds", "windows"]
            ],
            on=["id", "kind"],
        )
        .merge(
            cat("earb_fusion").rename(columns={"value": "ear3"})[["id", "kind", "ear3"]],
            on=["id", "kind"],
            how="left",
        )
    )
    f = joblib.load(f"{B}/models/ear3/clue_forest_limits.joblib")
    d["forest"] = lo(f["model"].predict_proba(d[ALL].fillna(f["fill"][ALL]).values)[:, 1])
    return d


def even(d):
    w = flat(d)
    y = d.label.values
    return np.where(y == 1, w / max(w[y == 1].sum(), 1e-9), w / max(w[y == 0].sum(), 1e-9))


def main():
    d = table()
    y = d.label.values
    w = even(d)
    part = d.part.values
    print(len(d), "sounds")
    fit = lambda X, q=slice(None): LogisticRegression(C=1e3, max_iter=1000).fit(
        X[q], y[q], sample_weight=w[q] * len(y)
    )
    ke, kf = fit(d[["ear"]].values), fit(d[["forest"]].values)
    e = ke.coef_[0, 0] * d.ear.values + ke.intercept_[0]
    f = kf.coef_[0, 0] * d.forest.values + kf.intercept_[0]
    print("slopes: ear", ke.coef_[0], "clues", kf.coef_[0])
    rows = []
    for s in np.arange(0, 0.55, 0.05):
        z = s * f + (1 - s) * e
        r = [round(s, 2)]
        for p in ("new", "known"):
            for K in (None, PH, CL, MI):
                q = (part == p) & (d.kind.isin(K).values if K else True)
                r.append(eer(z[q], y[q], even(d[q])))
        rows.append(r)
    t = pd.DataFrame(
        rows,
        columns=["share of clues"]
        + [f"{p} {k}" for p in ("new", "known") for k in ("all", "phone", "clean", "mic/file")],
    )
    print("ear of round 2, equal error rates:")
    print(t.round(2).to_string(index=False))
    t.to_csv(f"{R}/fusion_shares.csv", index=False)
    s = float(sys.argv[2]) if len(sys.argv) > 2 else 0.1
    z = s * f + (1 - s) * e
    k = fit(z[:, None])
    a, b = float(k.coef_[0, 0]), float(k.intercept_[0])
    both = d.ear3.notna().values
    v = even(d[both])
    yb = y[both]
    m = lambda x, c: float(np.average(x[yb == c], weights=v[yb == c]))
    x2, x3 = d.ear.values[both], d.ear3.values[both]
    al = (m(x2, 1) - m(x2, 0)) / (m(x3, 1) - m(x3, 0))
    be = m(x2, 0) - al * m(x3, 0)
    E = [float(ke.coef_[0, 0] * al), float(ke.coef_[0, 0] * be + ke.intercept_[0])]
    print(
        f"ear of round 3 to the scale of round 2: {al:.3f} x {be:+.3f} | {int(both.sum())} sounds of people that no round had heard: errors round 2 {eer(x2, yb, v):.2f}, round 3 {eer(x3, yb, v):.2f}"
    )
    d["p2"] = sg(a * z + b)
    d["z3"] = np.where(both, s * f + (1 - s) * (E[0] * d.ear3.values + E[1]), np.nan)
    d["p3"] = sg(a * d.z3 + b)
    q = d[both]
    print(
        f"both judges: round 2 {eer(d.p2[both], yb, v):.2f}, round 3 {eer(q.p3, yb, v):.2f}; on phone lines {[round(eer(q[c][q.kind.isin(PH)], q.label[q.kind.isin(PH)].values, even(q[q.kind.isin(PH)])), 2) for c in ('p2', 'p3')]}"
    )

    def share(p, q, F, up):
        return round(100 * float(np.average((p[q] >= F) if up else (p[q] <= F), weights=w[q])), 1)

    G = [
        ("new people", (y == 0) & (part == "new")),
        ("known people", (y == 0) & (part == "known")),
        ("new AI", (y == 1) & (part == "new")),
        ("known AI", (y == 1) & (part == "known")),
    ]
    print("share of answers in %, round 2:", [g for g, _ in G], "| round 3, voices nobody heard: people, AI")
    P2, P3 = d.p2.values, d.p3.values
    H = [(y == 0) & both, (y == 1) & both]
    for F in (0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9):
        print(
            f"  fake from {F:.2f}",
            [share(P2, g, F, True) for _, g in G],
            "|",
            [share(P3, g, F, True) for g in H],
        )
    for L in (0.5, 0.45, 0.4, 0.35, 0.3, 0.25, 0.2, 0.15, 0.1):
        print(
            f"  real up to {L:.2f}",
            [share(P2, g, L, False) for _, g in G],
            "|",
            [share(P3, g, L, False) for g in H],
        )
    g = np.where(y == 1, d.family, d.source)
    print(
        "average chance of AI, round 2:",
        {k: (int((g == k).sum()), round(float(P2[g == k].mean()), 2)) for k in sorted(set(g))},
    )
    T = d.talk.values
    for lo_, hi in ((0, 2), (2, 3), (3, 4), (4, 6), (6, 20)):
        c = (T >= lo_) & (T < hi)
        if c.sum() > 60 and len(set(y[c])) == 2:
            print(
                f"  {lo_} to {hi} s of talking: {int(c.sum())} sounds, error {eer(z[c], y[c], even(d[c])):.1f}"
            )
    out = dict(
        mix=dict(forest=[float(kf.coef_[0, 0]), float(kf.intercept_[0])], ear=E, share=s),
        calibrate=dict(a=a, b=b),
        round2=dict(ear=[float(ke.coef_[0, 0]), float(ke.intercept_[0])]),
    )
    d.drop(columns=ALL).to_csv(f"{R}/fusion_table.csv", index=False)
    json.dump(out, open(sys.argv[1], "w"), indent=1)
    print(out)


if __name__ == "__main__":
    main()
