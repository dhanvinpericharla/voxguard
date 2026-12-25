"""Experiment 2: the results of the sealed test. Reads the measurements and writes every table. Nothing is chosen here: judges, shares and limits are frozen in site3/models and models/ear3.
usage: python final3.py test            the sealed test; needs raw/v3/{ear_test,clues_test,old_test}_*.csv
       python final3.py fusion          rehearsal of this program with recordings that are not in the test (to find mistakes in the program)
Rules (written before the test was opened): equal error rate as in experiment 1; every AI system weighs the same and every collection of real people weighs the same; intervals by drawing people and AI voices again 2,000 times.
"""

import sys, os, json, glob, joblib, numpy as np, pandas as pd

sys.path.insert(0, "/voxguard/lab")
sys.path.insert(0, "/voxguard/step4")
import vg_stats as vs, clue_judges as cj
from clue_judges import B, R, G, ALL

PART = sys.argv[1] if len(sys.argv) > 1 else "fusion"
OUT = f"{B}/results3" + ("" if PART == "test" else "_rehearsal")
os.makedirs(OUT, exist_ok=True)
lo = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
sg = lambda z: 1 / (1 + np.exp(-z))
NEW = "openspeech"


def cat(name):
    f = sorted(glob.glob(f"{R}/{name}_[0-9].csv"))
    return (
        pd.concat([pd.read_csv(q) for q in f], ignore_index=True)
        if f
        else pd.DataFrame(columns=["id", "kind", "word", "p", "value", "talk"])
    )


def groups(d):
    return np.where(d.label == 1, d.system, "human")


def W(d, n=2000):
    """Weights: real people: every collection the same; AI: every system the same. Rows: the data as they are, then people and voices drawn again."""
    people, idx = np.unique(d.person.values, return_inverse=True)
    g = np.random.default_rng(1224)
    C = np.vstack(
        [
            np.ones(len(people)),
            (
                np.stack(
                    [
                        np.bincount(g.integers(0, len(people), len(people)), minlength=len(people))
                        for _ in range(n)
                    ]
                )
                if n
                else np.zeros((0, len(people)))
            ),
        ]
    )[:, idx].astype(float)
    key = np.where(d.label == 1, "ai " + d.system.astype(str), "real " + d.source.astype(str))
    out = np.zeros_like(C)
    for k in np.unique(key):
        q = key == k
        t = C[:, q].sum(1, keepdims=True)
        out[:, q] = np.where(t > 0, C[:, q] / np.maximum(t, 1e-12), 0)
    for y in (0, 1):
        q = d.label.values == y
        out[:, q] /= np.maximum(out[:, q].sum(1, keepdims=True), 1e-12)
    return out


def span(e):
    return dict(
        value=round(float(e[0]), 2),
        low=round(float(np.nanpercentile(e[1:], 2.5)), 2),
        high=round(float(np.nanpercentile(e[1:], 97.5)), 2),
    )


def show(e):
    s = span(e)
    return f"{s['value']:.1f} ({s['low']:.1f} to {s['high']:.1f})"


def main():
    M = json.load(open(f"{B}/site3/models/voxguard.json"))
    J = pd.read_csv(f"{R}/{PART}_jobs.csv").drop_duplicates(["id", "kind"])
    ear, clue, old = (
        cat("earb_fusion" if PART == "fusion" else f"ear_{PART}"),
        cat(f"clues_{PART}"),
        cat(f"old_{PART}"),
    )
    D = J.drop(columns=["file", "start", "length", "old"], errors="ignore").merge(
        ear.rename(columns={"value": "ear"}), on=["id", "kind"]
    )
    D = D.merge(clue.drop(columns=["duration_s"]), on=["id", "kind"], how="left")
    D = D.merge(
        old.rename(columns={"word": "old_word", "value": "old", "p": "old_p", "talk": "old_talk"}),
        on=["id", "kind"],
        how="left",
    )
    F = joblib.load(f"{B}/models/ear3/clue_forest.joblib")
    X = D[ALL].fillna(F["fill"][ALL])
    D["all clues"] = lo(F["model"].predict_proba(X.values)[:, 1])
    P = joblib.load(f"{B}/models/ear3/clue_groups.joblib")
    for g, C in G.items():
        D[g] = lo(P[g].predict_proba(D[C].fillna(F["fill"][C]).values)[:, 1])
    m, c = M["mix"], M["calibrate"]
    D["both"] = m["share"] * (m["forest"][0] * D["all clues"] + m["forest"][1]) + (1 - m["share"]) * (
        m["ear"][0] * D.ear + m["ear"][1]
    )
    D["p"] = sg(c["a"] * D.both + c["b"])
    D["word"] = np.where(
        D.p >= M["limits"]["fake"], "fake", np.where(D.p <= M["limits"]["real"], "real", "unsure")
    )
    D = D[D.talk >= 2].reset_index(drop=True)
    D["new"] = (D.source == NEW) if PART == "test" else (D.part == "new") & (D.label == 1)
    D.drop(columns=ALL).to_csv(f"{OUT}/every_recording.csv", index=False)
    T, H = [], {}
    for kind in ("clean", "phone_good", "phone_bad", "file", "mic", "replay"):
        for who, q in (
            ("all", D.kind == kind),
            ("unknown AI models", (D.kind == kind) & ((D.label == 0) | D.new)),
            ("known services, new recordings", (D.kind == kind) & ((D.label == 0) | ~D.new)),
        ):
            d = D[q].reset_index(drop=True)
            w = W(d)
            y = d.label.values
            for s in ("both", "ear", "all clues", *G):
                e = vs.curves(y, d[s].values, w)
                H[kind, who, s] = e
                T.append(
                    dict(
                        sound=kind,
                        ai=who,
                        judge=s,
                        **span(e),
                        real=int((y == 0).sum()),
                        people=d.person[y == 0].nunique(),
                        ai_recordings=int((y == 1).sum()),
                        systems=d.system[y == 1].nunique(),
                    )
                )
            z = d[d.old.notna()].reset_index(drop=True)
            if len(z):
                wz = W(z)
                a, b = vs.curves(z.label.values, z.old.values, wz), vs.curves(
                    z.label.values, z.both.values, wz
                )
                T.append(
                    dict(
                        sound=kind,
                        ai=who,
                        judge="version 2 (only recordings it accepts)",
                        **span(a),
                        real=int((z.label == 0).sum()),
                        ai_recordings=int((z.label == 1).sum()),
                    )
                )
                T.append(dict(sound=kind, ai=who, judge="version 3 on the same recordings", **span(b)))
                T.append(dict(sound=kind, ai=who, judge="version 2 minus version 3", **span(a - b)))
    T = pd.DataFrame(T)
    T.to_csv(f"{OUT}/errors.csv", index=False)
    S = []
    for kind, d in D.groupby("kind"):
        for who, q in (
            ("real people", d.label == 0),
            ("known services, new recordings", (d.label == 1) & ~d.new),
            ("unknown AI models", (d.label == 1) & d.new),
        ):
            for v, col in (("version 3", "word"), ("version 2", "old_word")):
                z = d[q]
                g = np.where(z.label == 1, z.system, z.source)
                w = 1 / pd.Series(g).map(pd.Series(g).value_counts()).values
                w = w / w.sum()
                a = z[col].fillna("none").values
                S.append(
                    dict(
                        sound=kind,
                        who=who,
                        version=v,
                        recordings=len(z),
                        **{k: round(100 * w[a == k].sum(), 1) for k in ("real", "unsure", "fake")},
                        no_answer=round(100 * w[~np.isin(a, ["real", "unsure", "fake"])].sum(), 1),
                    )
                )
    S = pd.DataFrame(S)
    S.to_csv(f"{OUT}/answers.csv", index=False)
    # ---------------------------------------------------------------- both versions on the same recordings, single collections and models, length of talking, confidence
    share = lambda a, w: {
        k: round(100 * float(w[a == k].sum() / max(w.sum(), 1e-12)), 1) for k in ("real", "unsure", "fake")
    }
    even = (
        lambda z: 1
        / pd.Series(np.where(z.label == 1, z.system.astype(str), z.source.astype(str)))
        .map(pd.Series(np.where(z.label == 1, z.system.astype(str), z.source.astype(str))).value_counts())
        .values
    )
    O = D[D.old_word.notna()]
    V2 = []
    for kind, d in O.groupby("kind"):
        for who, q in (
            ("real people", d.label == 0),
            ("AI voices", d.label == 1),
            ("known services, new recordings", (d.label == 1) & ~d.new),
            ("unknown AI models", (d.label == 1) & d.new),
        ):
            z = d[q]
            if len(z):
                w = even(z)
                V2 += [
                    dict(
                        sound=kind,
                        who=who,
                        version=v,
                        recordings=len(z),
                        **share(z[c].values, w),
                        refused=round(
                            100 * float(w[~z[c].isin(["real", "unsure", "fake"]).values].sum() / w.sum()), 1
                        ),
                    )
                    for v, c in (("version 2", "old_word"), ("version 3", "word"))
                ]
    pd.DataFrame(V2).to_csv(f"{OUT}/versions.csv", index=False)
    if len(O):
        c0 = O[O.kind == "clean"]
        g = lambda who, v: next(
            r for r in V2 if r["sound"] == "clean" and r["who"] == who and r["version"] == v
        )
        json.dump(
            dict(
                ai=int((c0.label == 1).sum()),
                real=int((c0.label == 0).sum()),
                clean=dict(
                    ai_v2_fake=g("AI voices", "version 2")["fake"],
                    ai_v2_real=g("AI voices", "version 2")["real"],
                    ai_v3_fake=g("AI voices", "version 3")["fake"],
                    ai_v3_real=g("AI voices", "version 3")["real"],
                    real_v2_fake=g("real people", "version 2")["fake"],
                    real_v3_fake=g("real people", "version 3")["fake"],
                    real_v2_refused=g("real people", "version 2")["refused"],
                    ai_v2_refused=g("AI voices", "version 2")["refused"],
                ),
            ),
            open(f"{OUT}/version2.json", "w"),
            indent=1,
        )
    pd.DataFrame(
        [
            dict(
                label=int(l),
                collection=c,
                sound=k,
                recordings=len(z),
                voices=z.person.nunique(),
                systems=z.system.nunique(),
                **share(z.word.values, np.ones(len(z))),
                average_chance_of_ai=round(100 * float(z.p.mean()), 1),
            )
            for (l, c, k), z in D.groupby(["label", "source", "kind"])
        ]
    ).to_csv(f"{OUT}/by_collection.csv", index=False)
    if PART == "test":
        pd.DataFrame(
            [
                dict(
                    model=m,
                    sound=k,
                    recordings=len(z),
                    **share(z.word.values, np.ones(len(z))),
                    average_chance_of_ai=round(100 * float(z.p.mean()), 1),
                )
                for (m, k), z in D[D.new].groupby(["system", "kind"])
            ]
        ).to_csv(f"{OUT}/by_unknown_model.csv", index=False)
    L = []
    for name, a, b in (
        ("2 to 4 seconds", 2, 4),
        ("4 to 6 seconds", 4, 6),
        ("6 to 8 seconds", 6, 8),
        ("8 seconds and more", 8, 99),
    ):
        for kinds, sel in (
            ("original file", ["clean"]),
            ("phone lines", ["phone_good", "phone_bad"]),
            ("everything", list(D.kind.unique())),
        ):
            z = D[(D.talk >= a) & (D.talk < b) & D.kind.isin(sel)].reset_index(drop=True)
            if (z.label == 0).sum() >= 30 and (z.label == 1).sum() >= 30:
                e = vs.curves(z.label.values, z.both.values, W(z))
                L.append(
                    dict(
                        talking=name,
                        sound=kinds,
                        real=int((z.label == 0).sum()),
                        ai=int((z.label == 1).sum()),
                        **span(e),
                        **{
                            f"real_{k}": v
                            for k, v in share(z.word.values[z.label == 0], even(z[z.label == 0])).items()
                        },
                        **{
                            f"ai_{k}": v
                            for k, v in share(z.word.values[z.label == 1], even(z[z.label == 1])).items()
                        },
                    )
                )
    pd.DataFrame(L).to_csv(f"{OUT}/by_talking.csv", index=False)
    K = []
    for who, q in (
        ("known services", (D.label == 0) | ~D.new),
        ("unknown AI models", (D.label == 0) | D.new),
        ("all", D.label >= 0),
    ):
        z = D[q]
        w = W(z.reset_index(drop=True), 0)[0]
        y = z.label.values
        e = [0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 0.95, 1.0001]
        for a, b in zip(e[:-1], e[1:]):
            c = (z.p.values >= a) & (z.p.values < b)
            if c.sum() >= 15:
                K.append(
                    dict(
                        ai=who,
                        from_=round(100 * a),
                        to=round(100 * min(b, 1)),
                        sounds=int(c.sum()),
                        said=round(100 * float(np.average(z.p.values[c], weights=w[c])), 1),
                        true=round(100 * float((w[c] * y[c]).sum() / w[c].sum()), 1),
                    )
                )
    pd.DataFrame(K).to_csv(f"{OUT}/confidence.csv", index=False)
    # ---------------------------------------------------------------- hypothesis 1
    res = {}
    for who in ("all", "unknown AI models", "known services, new recordings"):
        ph = {
            s: (H["phone_good", who, s] + H["phone_bad", who, s]) / 2
            for s in ("both", "ear", "all clues", *G)
        }
        best = min(G, key=lambda k: ph[k][0])
        res[who] = dict(
            phone_error={k: span(v) for k, v in ph.items()},
            best_single_group=best,
            lead_of_all_clues=span(ph[best] - ph["all clues"]),
            good_line=dict(
                best=min(G, key=lambda k: H["phone_good", who, k][0]),
                lead=span(
                    H["phone_good", who, min(G, key=lambda k: H["phone_good", who, k][0])]
                    - H["phone_good", who, "all clues"]
                ),
            ),
            lead_of_the_software_over_the_best_group=span(ph[best] - ph["both"]),
            lead_of_the_software_over_the_ear_alone=span(ph["ear"] - ph["both"]),
            rise_clean_to_phone={k: span(ph[k] - H["clean", who, k]) for k in ph},
        )
    json.dump(res, open(f"{OUT}/hypotheses.json", "w"), indent=1)
    print(
        T[T.judge.isin(["both", "ear", "all clues", *G])]
        .pivot_table(index=["ai", "judge"], columns="sound", values="value", sort=False)
        .round(1)
        .to_string()
    )
    print(T[T.judge.str.startswith("version")].to_string(index=False))
    print(S.to_string(index=False))
    print(json.dumps(res["all"], indent=0)[:3000])


if __name__ == "__main__":
    main()
