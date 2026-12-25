"""Step 4, last part: the software's model. Two judges, one answer.
  clue judge    a forest on the 41 clues, measured on the phone line (g2_clue_judge.py)
  trained ear   the beginning of Whisper base.en with a last step trained by us (g0_ear_model.py), listening to the full sound
How much each judge counts, how sure the answer is, and where "likely real" and "likely fake" begin are all set here, with VALIDATION people only.
Half of the evidence comes from rounds in which the AI system and its relatives were left out of training, so the limits also have to work for AI systems that nobody has heard before.

How much the clue judge counts is not fitted: look_share.py showed that the ear alone would do. The clue judge gets the largest share that costs less than half a point of accuracy (share=).

usage: python g1_app_model.py look  FINAL unheard=zipvoice:NAME,knnvc:NAME,... [share=0.15]      only shows the numbers
       python g1_app_model.py write FINAL unheard=...                                also writes site/models/
"""

import sys, os, glob, json, joblib, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, "/voxguard/step4")
import b3_forests as bf, vg_stats as vs
from b3_forests import SETS, S
from g2_clue_judge import Judge

CLUES = SETS["all"]
VERSIONS = ("clean", "web", "laptop", "phone_ideal", "phone_rough")
BASE = ("zipvoice", "knnvc", "vits_vctk", "matcha_lj")
CLUE_VERSION = {
    "clean": "phone_ideal",
    "web": "phone_ideal",
    "phone_ideal": "phone_ideal",
    "phone_rough": "phone_rough",
    "laptop": "laptop",
    "call": "call",
}  # the clues are always measured on the phone line
lg = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
sig = lambda v: 1 / (1 + np.exp(-v))


def clue_rows():
    """Clues of the validation people (all versions) and of the 29 real callers that may be looked at."""
    a = bf.table(["val"])
    a = a[a.piece.str.startswith("p") & a.version.isin(bf.PHONE)][
        ["clip_id", "piece", "version", "label"] + CLUES
    ]
    b = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{S}/app/clues_[0-9].csv"))]).drop_duplicates(
        ["clip_id", "piece", "version"]
    )
    return pd.concat(
        [
            a,
            b[b.version.isin(["laptop", "call"]) & b.split.isin(["val", "call"])][
                ["clip_id", "piece", "version", "label"] + CLUES
            ],
        ],
        ignore_index=True,
    )


def ear_rows(name):
    e = pd.read_csv(f"{S}/ears/{name}.val.csv", dtype={"person": str}).rename(columns={"value": "ear"})
    return e[e.version.isin(CLUE_VERSION)]


def join(e, c, forest):
    c = c.assign(tree=lg(forest.score(c)))[["clip_id", "piece", "version", "tree"]].rename(
        columns={"version": "cv"}
    )
    e = e.assign(cv=e.version.map(CLUE_VERSION))
    return e.merge(c, on=["clip_id", "piece", "cv"], how="left")


def recordings(t):
    return t.groupby(["version", "clip_id", "ai_system", "person", "split"], as_index=False).agg(
        label=("label", "first"), seconds=("seconds", "first"), ear=("ear", "mean"), tree=("tree", "mean")
    )


def fair(q):  # real = AI, every AI system the same, every version the same
    w = np.zeros(len(q))
    for v in q.version.unique():
        for s in q.ai_system.unique():
            k = ((q.version == v) & (q.ai_system == s)).to_numpy()
            w[k] = (0.5 if s == "human" else 0.5 / (q.ai_system.nunique() - 1)) / max(1, k.sum())
    return w / w.sum() * len(q)


def eer(q, col):
    return vs.eer(q.label, q[col], q.ai_system, q.person, 0)[0]


def gather(final, unheard):
    c = clue_rows()
    judge = joblib.load(f"{S}/forests/app.joblib")
    known = recordings(join(ear_rows(final), c, judge))
    U = []
    for s, name in unheard.items():
        f = joblib.load(f"{S}/forests/app_no_{s}.joblib")
        q = recordings(join(ear_rows(name), c, f))
        U.append(q[(q.split == "val") & q.ai_system.isin(["human", s])].assign(out=s))
    return known, pd.concat(U, ignore_index=True), judge


def main(mode, final, unheard, fixed=None):
    known, U, judge = gather(final, unheard)
    least = 4.0
    calls = known[known.split == "call"]
    known = known[(known.split == "val") & (known.seconds >= least) & known.ai_system.isin(["human", *BASE])]
    U = U[U.seconds >= least]
    lost = U.tree.isna().sum(), known.tree.isna().sum(), calls.tree.isna().sum()
    print("recordings without clues (cut differently after the room was added), left out:", lost)
    assert max(lost) < 12
    known, U, calls = (q[q.tree.notna()].reset_index(drop=True) for q in (known, U, calls))
    # 1. errors of each judge alone
    print("Equal errors of 100, recordings of 4 s or longer, validation people")
    T = []
    for title, q, systems in (("unheard", U, unheard), ("known", known, BASE)):
        for v in VERSIONS:
            for s in systems:
                z = q[
                    (q.version == v) & q.ai_system.isin(["human", s]) & ((q.out == s) if "out" in q else True)
                ]
                T.append(dict(rounds=title, version=v, system=s, ear=eer(z, "ear"), clues=eer(z, "tree")))
    T = pd.DataFrame(T)
    print(T.groupby(["rounds", "version"])[["ear", "clues"]].mean().round(1).to_string())
    print(T.groupby(["rounds", "system"])[["ear", "clues"]].mean().round(1).to_string())
    # 2. how much each judge counts: one weighted sum, fitted on half known and half unheard rounds
    kn = known[known.ai_system.isin(["human", *BASE])]
    Q = pd.concat([U.drop(columns="out"), kn], ignore_index=True)
    w = np.r_[fair(U) / len(U), fair(kn) / len(kn)]
    w = w / w.sum() * len(Q)
    c_t, s_t, c_e, s_e = Q.tree.mean(), Q.tree.std(), Q.ear.mean(), Q.ear.std()
    X = np.c_[(Q.tree - c_t) / s_t, (Q.ear - c_e) / s_e]
    lr = LogisticRegression(C=100).fit(X, Q.label, sample_weight=w)
    a_t, a_e = lr.coef_[0]
    print("weights: clue judge %.3f, trained ear %.3f" % (a_t, a_e))
    share = float(np.clip(a_t, 0, None) / (np.clip(a_t, 0, None) + a_e))
    share = max(share, 0.0) if fixed is None else fixed
    for q in (known, U, calls):
        q["value"] = share * (q.tree - c_t) / s_t + (1 - share) * (q.ear - c_e) / s_e
    Q["value"] = share * X[:, 0] + (1 - share) * X[:, 1]
    cal = LogisticRegression(C=100).fit(Q[["value"]].to_numpy(), Q.label, sample_weight=w)
    A, B = float(cal.coef_[0, 0]), float(cal.intercept_[0])
    for q in (known, U, calls, Q):
        q["p"] = sig(A * q.value + B)
    T["both"] = [
        eer(z, "value")
        for r in T.itertuples()
        for q in [U if r.rounds == "unheard" else known]
        for z in [
            q[
                (q.version == r.version)
                & q.ai_system.isin(["human", r.system])
                & ((q.out == r.system) if "out" in q else True)
            ]
        ]
    ]
    print("share of the clue judge %.2f" % share)
    print(T.groupby(["rounds", "version"])[["ear", "clues", "both"]].mean().round(1).to_string())
    print(T.groupby("rounds")[["ear", "clues", "both"]].mean().round(1).to_string())
    # 3. limits: at most 10 of 100 real recordings may be called fake, and at most 10 of 100 AI recordings of unheard systems may be called real
    real = known[known.label == 0]
    wr = np.zeros(len(real))
    for v in VERSIONS:
        k = (real.version == v).to_numpy()
        wr[k] = 1 / k.sum()
    ai = U[U.label == 1]
    wa = np.zeros(len(ai))
    for v in VERSIONS:
        for s in ai.ai_system.unique():
            k = ((ai.version == v) & (ai.ai_system == s)).to_numpy()
            wa[k] = 1 / k.sum()

    def quantile(x, w, q):
        o = np.argsort(x)
        return float(np.asarray(x)[o][np.searchsorted(np.cumsum(w[o]) / w.sum(), q)])

    fake, real_limit = quantile(real.p.to_numpy(), wr, 0.90), quantile(ai.p.to_numpy(), wa, 0.10)
    print("limits before rounding: fake from %.3f, real up to %.3f" % (fake, real_limit))
    lo, hi = min(fake, real_limit), max(fake, real_limit)
    limits = (
        dict(fake=round(max(hi, 0.5), 2), real=round(min(lo, 0.5), 2))
        if fake > real_limit
        else dict(fake=0.5, real=0.5)
    )
    word = lambda p: np.where(p >= limits["fake"], "fake", np.where(p <= limits["real"], "real", "unsure"))
    for q in (known, U, calls):
        q["word"] = word(q.p)

    def table(q, by):
        z = q.groupby(by).word.value_counts(normalize=True).unstack(fill_value=0) * 100
        return z.reindex(columns=["real", "unsure", "fake"], fill_value=0).round(0).astype(int)

    print("limits", limits)
    print(
        table(
            known.assign(kind=np.where(known.label == 1, "AI, known system", "real person")),
            ["kind", "version"],
        ).to_string()
    )
    print(table(U[U.label == 1], ["ai_system", "version"]).to_string())
    print(
        "real phone calls (29 people that may be looked at)",
        table(calls, ["version"]).to_string(),
        len(calls),
    )
    Q["bin"] = pd.cut(Q.p, [0, 0.1, 0.25, 0.4, 0.6, 0.75, 0.9, 1])
    Q["w"] = w
    print(
        Q.groupby("bin", observed=True)
        .apply(
            lambda z: pd.Series(
                dict(n=len(z), said=np.average(z.p, weights=z.w), true=np.average(z.label, weights=z.w))
            )
        )
        .round(2)
        .to_string()
    )
    hum = bf.table(["train"])
    hum = hum[
        (hum.label == 0)
        & hum.version.isin(bf.PHONE)
        & hum.piece.str.startswith("p")
        & (hum.clip_type == "passage")
    ]
    human = {c: [float(f"{v:.6g}") for v in np.nanpercentile(hum[c], [2, 10, 50, 90, 98])] for c in CLUES}
    meta = dict(
        version=2,
        made=pd.Timestamp.now(tz="America/New_York").strftime("%Y-%m-%d %H:%M"),
        human=human,
        mix=dict(forest=[1 / s_t, -c_t / s_t], ear=[1 / s_e, -c_e / s_e], share=share),
        calibrate=dict(a=A, b=B),
        limits=limits,
    )
    if mode == "write":
        import d1_export, d3_ear_export

        d1_export.save(judge.rf, judge.clues, judge.fill, meta)
        T_ = dict(np.load(f"{S}/ears/{final}.npz"))
        d3_ear_export.save(
            {k: v for k, v in T_.items() if not k.startswith("head") and k != "depth"},
            T_["head.mean"],
            T_["head.spread"],
            T_["head_b"],
            depth=T_["depth"] if "depth" in T_ else (2,),
        )
        os.makedirs(f"{S}/results_app", exist_ok=True)
        T.to_csv(f"{S}/results_app/validation_errors.csv", index=False)
        known.to_csv(f"{S}/results_app/validation_known.csv", index=False)
        U.to_csv(f"{S}/results_app/validation_unheard.csv", index=False)
        calls.to_csv(f"{S}/results_app/calls_look_now.csv", index=False)
        json.dump(
            dict(
                final=final, unheard=unheard, **{k: meta[k] for k in ("mix", "calibrate", "limits", "made")}
            ),
            open(f"{S}/results_app/app_model.json", "w"),
            indent=1,
        )


if __name__ == "__main__":
    main(
        sys.argv[1],
        sys.argv[2],
        dict(q.split(":") for q in sys.argv[3].split("=", 1)[1].split(",")),
        float(sys.argv[4].split("=")[1]) if len(sys.argv) > 4 else None,
    )
