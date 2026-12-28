"""Experiment 3: the results of the sealed test. Reads the measurements and writes every table. Nothing is chosen here: judges, shares and limits were frozen before.
usage: python final4.py test4        the sealed test; needs raw/v3/{ear,earb,clues}_test4_*.csv (ear = version 4, earb = version 3)
       python final4.py fusion4      rehearsal of this program with recordings that are not in the test (to find mistakes in the program)
Rules (written before the test was opened): equal error rate as in experiments 1 and 2; every AI collection and every website or program of the benchmark weighs the same, and every real person weighs the same.
(Experiment 2 gave every collection of real people the same weight. This time some collections hold only 2 to 4 people, so the person counts.) Intervals: real people, AI collections and their voices are drawn again 2,000 times.
"""

import sys, os, json, glob, joblib, numpy as np, pandas as pd

sys.path.insert(0, "/voxguard/lab")
sys.path.insert(0, "/voxguard/step4")
import vg_stats as vs, clue_judges as cj
from clue_judges import B, R, G, ALL
from site_forest import SiteForest

WAYS = ["clean", "replay", "noisy", "phone_good", "phone_bad"]
PARTS = ["known services", "unknown services", "unknown open programs", "copies"]
N = 2000
lo = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
sg = lambda z: 1 / (1 + np.exp(-z))


def cat(name):
    f = sorted(glob.glob(f"{R}/{name}_[0-9].csv"))
    assert f, name
    return pd.concat([pd.read_csv(q) for q in f], ignore_index=True).drop_duplicates(["id", "kind"])


def answer(D, ear, folder):
    """The answer of one version of the software: chance of AI and word. Everything comes from the files of the website: the clue judge, the share, the scale and the limits."""
    S = SiteForest(folder)
    f = lo(S(D))
    F = S.about
    m, c, l = F["mix"], F["calibrate"], F["limits"]
    both = m["share"] * (m["forest"][0] * f + m["forest"][1]) + (1 - m["share"]) * (
        m["ear"][0] * D[ear].values + m["ear"][1]
    )
    p = c.get("low", 0) + (c.get("high", 1) - c.get("low", 0)) * sg(c["a"] * both + c["b"])
    return f, both, p, np.where(p >= l["fake"], "fake", np.where(p <= l["real"], "real", "unsure"))


class Draw:
    """The same drawing for every table, so that two versions are always compared on the same people. Row 0: the data as they are. Rows 1 to 2,000: real people are drawn again; AI collections, websites and programs are drawn again, and inside them their voices."""

    def __init__(s, D):
        g = np.random.default_rng(1228)
        R_, A = D[D.label == 0], D[D.label == 1]
        draw = lambda names: (
            lambda k: (
                {p: i for i, p in enumerate(names)},
                np.vstack(
                    [np.ones(k), np.stack([np.bincount(g.integers(0, k, k), minlength=k) for _ in range(N)])]
                ),
            )
        )(len(names))
        s.people, s.P = draw(sorted(set(R_.person)))
        s.units, s.U = draw(sorted(set(A.unit)))
        s.voices, V = draw(sorted(set(A.unit + "|" + A.person)))
        s.V = np.ones_like(V)
        for u in s.units:  # voices of one collection, drawn again among themselves
            i = np.array([j for v, j in s.voices.items() if v.startswith(u + "|")])
            s.V[1:, i] = np.stack(
                [np.bincount(g.integers(0, len(i), len(i)), minlength=len(i)) for _ in range(N)]
            )

    def weights(s, d):
        """Every real person weighs the same, every AI collection, website and program weighs the same; real people and AI voices weigh 1 each."""
        out = np.zeros((N + 1, len(d)))
        y = d.label.values
        for q in (y == 0,):
            if q.any():
                p = d.person[q]
                out[:, q] = s.P[:, [s.people[i] for i in p]] / p.map(p.value_counts()).values
        q = np.where(y == 1)[0]
        if len(q):
            a = d.iloc[q]
            V = s.V[:, [s.voices[i] for i in a.unit + "|" + a.person]]
            for u in a.unit.unique():
                i = (a.unit == u).values
                t = V[:, i].sum(1, keepdims=True)
                out[:, q[i]] = s.U[:, [s.units[u]]] * np.where(
                    t > 0, V[:, i] / np.maximum(t, 1e-12), 1 / i.sum()
                )
        for c in (0, 1):
            i = y == c
            out[:, i] /= np.maximum(out[:, i].sum(1, keepdims=True), 1e-12)
        return out


def span(e):
    return dict(
        value=round(float(e[0]), 2),
        low=round(float(np.nanpercentile(e[1:], 2.5)), 2),
        high=round(float(np.nanpercentile(e[1:], 97.5)), 2),
    )


def main():
    P = sys.argv[1]
    out = f"{B}/results4" + ("" if P == "test4" else "_rehearsal")
    os.makedirs(out, exist_ok=True)
    J = pd.read_csv(f"{R}/{P}_jobs.csv").drop_duplicates(["id", "kind"])
    if P != "test4":
        J["unit"] = J.source
        J["person"] = J.person.astype(str)
        J["part"] = np.where(
            J.label == 0,
            "real people",
            np.where(
                J.family.str.contains("cop"),
                "copies",
                np.where(J.part == "new", "unknown services", "known services"),
            ),
        )
    clue = cat(f"clues_{P}")
    D = (
        J.drop(columns=["file", "start", "length"])
        .merge(
            cat(f"ear_{P}")[["id", "kind", "talk", "value"]].rename(columns={"value": "ear4"}),
            on=["id", "kind"],
        )
        .merge(cat(f"earb_{P}")[["id", "kind", "value"]].rename(columns={"value": "ear3"}), on=["id", "kind"])
        .merge(clue[["id", "kind"] + ALL], on=["id", "kind"])
    )
    print(len(J), "sounds,", len(D), "measured")
    D = D[D.talk >= 2].reset_index(drop=True)
    print(len(D), "with at least 2 seconds of talking")
    D["forest"], D["both4"], D["p4"], D["word4"] = answer(D, "ear4", f"{B}/site4/models")
    _, D["both3"], D["p3"], D["word3"] = answer(D, "ear3", f"{B}/site3/models")
    Q = joblib.load(f"{B}/models/ear4/clue_groups.joblib")
    for g, C in G.items():
        D[g] = lo(Q[g].predict_proba(D[C].fillna(Q["fill"][C]).values)[:, 1])
    D["person"] = D.person.astype(str)
    D["unit"] = D.unit.astype(str)
    X = Draw(D)
    H, T = {}, []
    for k in WAYS:  # ---- equal error rates
        for who in ["all"] + PARTS:
            d = D[(D.kind == k) & ((D.label == 0) | (who == "all") | (D.part == who))].reset_index(drop=True)
            y = d.label.values
            if not y.sum():
                continue
            w = X.weights(d)
            for s, col in [
                ("version 4", "both4"),
                ("version 3", "both3"),
                ("trained ear alone", "ear4"),
                ("all clues", "forest"),
            ] + [(g, g) for g in G]:
                H[k, who, s] = vs.curves(y, d[col].values, w)
                T.append(
                    dict(
                        sound=k,
                        ai=who,
                        judge=s,
                        **span(H[k, who, s]),
                        real=int((y == 0).sum()),
                        ai_recordings=int(y.sum()),
                        units=d.unit[y == 1].nunique(),
                    )
                )
            T.append(
                dict(
                    sound=k,
                    ai=who,
                    judge="version 3 minus version 4",
                    **span(H[k, who, "version 3"] - H[k, who, "version 4"]),
                )
            )
    T = pd.DataFrame(T)
    T.to_csv(f"{out}/errors.csv", index=False)
    A, Z = [], {}
    for k in WAYS:  # ---- answers in words
        for who in ["real people"] + PARTS + ["new services and programs", "all AI voices"]:
            d = D[
                (D.kind == k)
                & (
                    D.part.isin(["unknown services", "unknown open programs"])
                    if who.startswith("new")
                    else (D.part == who) if who != "all AI voices" else D.label == 1
                )
            ].reset_index(drop=True)
            if not len(d):
                continue
            w = X.weights(d)
            for v in (4, 3):
                r = {a: w @ (d[f"word{v}"].values == a) * 100 for a in ("real", "unsure", "fake")}
                Z[k, who, v] = r
                A.append(
                    dict(
                        sound=k,
                        who=who,
                        version=f"version {v}",
                        recordings=len(d),
                        voices=d.person.nunique(),
                        units=d.unit.nunique(),
                        **{a: round(float(e[0]), 1) for a, e in r.items()},
                        fake_low=span(r["fake"])["low"],
                        fake_high=span(r["fake"])["high"],
                    )
                )
    A = pd.DataFrame(A)
    A.to_csv(f"{out}/answers.csv", index=False)
    L = []
    for (l, p, s, k), d in D.groupby(["label", "part", "source", "kind"]):
        L.append(
            dict(
                label=l,
                part=p,
                collection=s,
                sound=k,
                recordings=len(d),
                voices=d.person.nunique(),
                **{
                    f"v{v}_{a}": round(100 * float((d[f"word{v}"] == a).mean()), 1)
                    for v in (4, 3)
                    for a in ("real", "unsure", "fake")
                },
                v4_chance=round(100 * float(d.p4.mean()), 1),
                v3_chance=round(100 * float(d.p3.mean()), 1),
            )
        )
    pd.DataFrame(L).to_csv(f"{out}/by_collection.csv", index=False)
    pd.DataFrame(
        [
            dict(
                part=p,
                unit=u,
                sounds=len(d),
                recordings=d.id.nunique(),
                v4_caught=round(100 * float((d.word4 == "fake").mean()), 1),
                v4_called_real=round(100 * float((d.word4 == "real").mean()), 1),
                v3_caught=round(100 * float((d.word3 == "fake").mean()), 1),
                v3_called_real=round(100 * float((d.word3 == "real").mean()), 1),
                v4_chance=round(100 * float(d.p4.mean()), 1),
            )
            for (p, u), d in D.groupby(["part", "unit"])
        ]
    ).to_csv(f"{out}/by_service.csv", index=False)
    K = []
    w = np.concatenate([X.weights(D[D.kind == k])[0] for k in WAYS])
    d = pd.concat([D[D.kind == k] for k in WAYS])
    e = [0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 0.95, 1.0001]
    for v in (4, 3):  # ---- is 90% really 90%?
        for a, b in zip(e[:-1], e[1:]):
            c = (d[f"p{v}"].values >= a) & (d[f"p{v}"].values < b)
            if c.sum() >= 15:
                K.append(
                    dict(
                        version=v,
                        from_=round(100 * a),
                        to=round(100 * min(b, 1)),
                        sounds=int(c.sum()),
                        said=round(100 * float(np.average(d[f"p{v}"].values[c], weights=w[c])), 1),
                        true=round(100 * float((w[c] * d.label.values[c]).sum() / w[c].sum()), 1),
                    )
                )
    pd.DataFrame(K).to_csv(f"{out}/confidence.csv", index=False)
    U = []
    for name, a, b in (("2 to 4 seconds", 2, 4), ("4 to 6 seconds", 4, 6), ("6 to 8 seconds", 6, 99)):
        for kinds, sel in (
            ("original file", ["clean"]),
            ("phone lines", ["phone_good", "phone_bad"]),
            ("everything", WAYS),
        ):
            z = D[(D.talk >= a) & (D.talk < b) & D.kind.isin(sel)].reset_index(drop=True)
            y = z.label.values
            if (y == 0).sum() >= 30 and y.sum() >= 30:
                w = X.weights(z)
                U.append(
                    dict(
                        talking=name,
                        sound=kinds,
                        real=int((y == 0).sum()),
                        ai=int(y.sum()),
                        **span(vs.curves(y, z.both4.values, w)),
                        **{
                            f"{n}_{a_}": round(100 * float(w[0][q] @ (z.word4.values[q] == a_)), 1)
                            for n, q in (("real", y == 0), ("ai", y == 1))
                            for a_ in ("real", "unsure", "fake")
                        },
                    )
                )
    pd.DataFrame(U).to_csv(f"{out}/by_talking.csv", index=False)
    # ---------------------------------------------------------------- hypotheses
    five = {v: sum(H[k, "all", f"version {v}"] for k in WAYS) / 5 for v in (4, 3)}
    res = {
        "H4": {
            **{
                k: dict(
                    version_4=span(H[k, "all", "version 4"]),
                    version_3=span(H[k, "all", "version 3"]),
                    better_by=span(H[k, "all", "version 3"] - H[k, "all", "version 4"]),
                )
                for k in WAYS
            },
            "average": dict(
                version_4=span(five[4]), version_3=span(five[3]), better_by=span(five[3] - five[4])
            ),
        }
    }
    res["H4"]["supported"] = bool(res["H4"]["average"]["better_by"]["low"] > 0)
    c = ["clean", "phone_good", "phone_bad"]
    m = {v: sum(Z[k, "copies", v]["fake"] for k in c) / 3 for v in (4, 3)}
    res["H5"] = dict(
        version_4=span(m[4]),
        version_3=span(m[3]),
        more_caught=span(m[4] - m[3]),
        supported=bool(span(m[4] - m[3])["low"] > 0),
    )
    ph = {
        s: (H["phone_good", "all", s] + H["phone_bad", "all", s]) / 2
        for s in ["all clues", *G, "version 4", "trained ear alone"]
    }
    best = min(G, key=lambda g: ph[g][0])
    lead = span(ph[best] - ph["all clues"])
    res["H1"] = dict(
        phone_error={k: span(v) for k, v in ph.items()},
        best_single_group=best,
        lead_of_all_clues=lead,
        supported=bool(lead["low"] > 0),
    )
    json.dump(res, open(f"{out}/hypotheses.json", "w"), indent=1)
    D[
        [
            "id",
            "kind",
            "label",
            "part",
            "unit",
            "source",
            "talk",
            "p4",
            "word4",
            "p3",
            "word3",
            "ear4",
            "ear3",
            "forest",
            *G,
        ]
    ].round(4).to_csv(f"{out}/every_recording.csv", index=False)
    print(
        T[T.judge.isin(["version 4", "version 3", "all clues", "trained ear alone", *G]) & (T.ai == "all")]
        .pivot_table(index="judge", columns="sound", values="value", sort=False)
        .round(1)
        .to_string()
    )
    print(A.drop(columns=["voices", "units"]).to_string(index=False))
    print(json.dumps(res, indent=0)[:4000])
    print(pd.DataFrame(K).to_string(index=False))


if __name__ == "__main__":
    main()
