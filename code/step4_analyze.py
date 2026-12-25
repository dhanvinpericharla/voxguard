"""Patterns: how well does each single clue separate real from AI, on clean audio and after the phone line?   (No model is trained here.)
Rules fixed in the research plan: speaker-resampled 95 % intervals; Benjamini-Hochberg correction; "clear" and "survives" as defined there.
"""

import sys, glob, json, numpy as np, pandas as pd
from scipy.stats import mannwhitneyu, spearmanr

sys.path.insert(0, "/voxguard/code")
from vg_features import CLUES

B = "/voxguard"
T = f"{B}/tables"
rng = np.random.default_rng(2026)
GROUP = {c: g for g, cs in CLUES.items() for c in cs}
ALL = list(GROUP)
BREATH = ["breath_per_min", "breath_s_mean", "breath_pause_share"]
VERS = ["clean", "phone_ideal", "phone_real"]
FAMILY = dict(
    zipvoice="clone, text-to-speech (flow matching)",
    pocket="clone, text-to-speech (latent language model)",
    knnvc="clone, voice conversion (nearest neighbour)",
    vits_vctk="multi-voice text-to-speech (VITS)",
    kokoro="fixed-voice text-to-speech (StyleTTS 2 type)",
    kitten="fixed-voice text-to-speech (tiny StyleTTS 2 type)",
    matcha_lj="fixed-voice text-to-speech (flow matching)",
    human="human",
)
SEEN = [
    "zipvoice",
    "knnvc",
    "vits_vctk",
    "matcha_lj",
]  # proposed for training; pocket, kokoro, kitten stay unseen


def master():
    F = pd.concat([pd.read_csv(f) for f in glob.glob(f"{T}/_features_*.csv")]).drop_duplicates(
        ["clip_id", "version"]
    )
    R = pd.read_csv(f"{T}/real_selection.csv", dtype={"spk": str})
    A = pd.read_csv(f"{T}/ai_plan.csv", dtype={"text_spk": str, "clone_of": str})
    H = pd.read_csv(f"{T}/real_calls.csv")
    q = (
        pd.concat([pd.read_csv(f) for f in glob.glob(f"{T}/_asr_clean_*.csv")])
        .drop_duplicates("clip_id")
        .set_index("clip_id")
        .asr.fillna("")
    )  # words heard in the finished clean copy
    from vg_asr import wer

    A["asr"] = A.clip_id.map(q)
    A = A[A.asr.notna()].copy()
    A["wer"] = [wer(t, a) for t, a in zip(A.text, A.asr)]
    R["wer"] = [wer(t, a) for t, a in zip(R.text, R.clip_id.map(q).fillna(""))]
    m = pd.concat(
        [
            R.assign(
                label=0, generator="human", text_from=R.clip_id, text_spk=R.part + R.spk, voice=R.part + R.spk
            )[
                [
                    "clip_id",
                    "label",
                    "part",
                    "generator",
                    "voice",
                    "text_from",
                    "text_spk",
                    "sex",
                    "split",
                    "text",
                    "wer",
                ]
            ],
            A.assign(label=1, text_spk=A.part + A.text_spk)[
                [
                    "clip_id",
                    "label",
                    "part",
                    "generator",
                    "voice",
                    "text_from",
                    "text_spk",
                    "sex",
                    "split",
                    "text",
                    "wer",
                ]
            ],
            H.assign(
                label=0,
                part="H",
                generator="human",
                voice=H.spk,
                text_from=H.clip_id,
                text_spk=H.spk,
                sex="",
                split="reference",
                wer=np.nan,
            )[
                [
                    "clip_id",
                    "label",
                    "part",
                    "generator",
                    "voice",
                    "text_from",
                    "text_spk",
                    "sex",
                    "split",
                    "text",
                    "wer",
                ]
            ],
        ]
    )
    m["family"] = m.generator.map(FAMILY)
    v = pd.concat(
        [pd.DataFrame([json.loads(l) for l in open(f)]) for f in glob.glob(f"{T}/_versions_*.jsonl")]
    ).drop_duplicates("clip_id")
    v = v.drop(columns=["seed", "burst", "noise_pos"]).rename(
        columns=lambda q: q if q in ("clip_id", "dur_clean") else "call_" + q
    )
    d = F.merge(m, on="clip_id").merge(v, on="clip_id", how="left")
    # Which clips stay? Decided once, on the clean copy, with the same rules for real and AI clips, so all versions of a clip stay together.
    w = pd.read_csv(f"{T}/edge_check.csv")
    cut = set(w[(w.lost_start > 0) | (w.lost_end > 0)].clip_id)
    q = d[d.version == "clean"]
    why = pd.Series("", q.clip_id)
    why[(~(q.voiced_s >= 0.5)).to_numpy()] = "under half a second of voiced sound"
    why[(why == "").to_numpy() & (~(q.wer <= 0.25)).to_numpy()] = "more than 25% of the words wrong"
    why[(why == "").to_numpy() & why.index.isin(cut)] = "first or last word cut by the trimming"
    good = set(why[why == ""].index)
    orphan = (q.label == 1).to_numpy() & ~q.text_from.isin(good).to_numpy() & (why == "").to_numpy()
    why[orphan] = "its real twin was left out"
    good = set(why[why == ""].index)
    d["left_out_because"] = d.clip_id.map(why).fillna("")
    d["keep"] = d.clip_id.isin(good) | ((d.version == "real_call") & (d.voiced_s >= 0.5))
    d["generator_role"] = np.where(
        d.generator == "human", "human", np.where(d.generator.isin(SEEN), "seen", "unseen")
    )
    return d


def ranks_auc(x, y, c, W=None):
    """AUC of 'AI is higher', with optional bootstrap weights W (B x clusters). c: cluster index of each clip."""
    o = np.argsort(x, kind="mergesort")
    xs, ys, cs = x[o], y[o], c[o]
    new = np.r_[True, xs[1:] != xs[:-1]]
    g = np.cumsum(new) - 1
    ng = g[-1] + 1

    def one(w):
        r = np.bincount(g, w * (ys == 0), ng)
        a = np.bincount(g, w * (ys == 1), ng)
        below = np.cumsum(r) - r
        return (a * (below + 0.5 * r)).sum() / (a.sum() * r.sum() + 1e-12)

    base = one(np.ones(len(xs)))
    return base if W is None else (base, np.array([one(w[cs]) for w in W]))


def eer(x, y):
    """Error rate of a one-clue threshold where missed fakes = false alarms. Equal values can never be split by a threshold, so only distinct values count."""
    v, k = np.unique(x, return_inverse=True)
    P, N = y.sum(), len(y) - y.sum()
    miss = np.r_[0, np.cumsum(np.bincount(k, y, len(v))) / P]
    alarm = 1 - np.r_[0, np.cumsum(np.bincount(k, 1 - y, len(v))) / N]  # flag "AI" above the cut
    i = np.argmax(miss >= alarm)
    d0, d1 = alarm[i - 1] - miss[i - 1], miss[i] - alarm[i]
    w = d0 / (d0 + d1)
    e = miss[i - 1] * (1 - w) + miss[i] * w
    return min(e, 1 - e)


def table(d, clues=ALL, B_=600, parts=("L", "V")):
    rows = []
    for ver, dv in d[d.keep & d.part.isin(parts)].groupby("version"):
        for c in clues:
            au, bo, pv, n0, n1, er = [], [], [], 0, 0, []
            for p in (("L",) if GROUP[c] == "timing" else parts):
                e = dv[(dv.part == p) & dv[c].notna()]
                if e.label.nunique() < 2 or len(e) < 40:
                    continue
                k = pd.factorize(e.text_spk)[0]
                nc = k.max() + 1
                W = np.stack([np.bincount(rng.integers(0, nc, nc), minlength=nc) for _ in range(B_)]).astype(
                    float
                )
                x, y = e[c].to_numpy(float), e.label.to_numpy()
                a, b = ranks_auc(x, y, k, W)
                au.append(a)
                bo.append(b)
                pv.append(mannwhitneyu(x[y == 1], x[y == 0]).pvalue)
                n0 += (y == 0).sum()
                n1 += (y == 1).sum()
                er.append(eer(x, y))
            if not au:
                continue
            a, b = np.mean(au), np.mean(bo, 0)
            lo, hi = np.percentile(b, [2.5, 97.5])
            z = -2 * np.sum(np.log(np.maximum(pv, 1e-300)))
            from scipy.stats import chi2

            rows.append(
                dict(
                    version=ver,
                    clue=c,
                    group=GROUP[c],
                    n_real=n0,
                    n_ai=n1,
                    auc=a,
                    lo=lo,
                    hi=hi,
                    delta=2 * a - 1,
                    eer=np.mean(er),
                    p=chi2.sf(z, 2 * len(pv)),
                )
            )
    o = pd.DataFrame(rows)
    from statsmodels.stats.multitest import multipletests

    o["q"] = multipletests(o.p, method="fdr_bh")[1]
    return o


def by_generator(d, ver, clues=ALL):
    """Each generator against the human recordings of exactly the same sentences."""
    e = d[d.keep & (d.version == ver)]
    H = e[e.label == 0]
    rows = []
    for g, a in e[e.label == 1].groupby("generator"):
        for c in clues:
            r = []
            for p in (("L",) if GROUP[c] == "timing" else ("L", "V")):
                u = a[(a.part == p) & a[c].notna()]
                v = H[H.clip_id.isin(u.text_from) & H[c].notna()]
                if len(u) >= 15 and len(v) >= 15:
                    r.append(
                        (
                            ranks_auc(
                                np.r_[u[c], v[c]].astype(float),
                                np.r_[np.ones(len(u)), np.zeros(len(v))].astype(int),
                                np.zeros(len(u) + len(v), int),
                            ),
                            len(u),
                        )
                    )
            if r:
                rows.append(
                    dict(
                        version=ver,
                        generator=g,
                        clue=c,
                        group=GROUP[c],
                        auc=np.average([z[0] for z in r], weights=[z[1] for z in r]),
                        n_ai=sum(z[1] for z in r),
                    )
                )
    return pd.DataFrame(rows)


def verdicts(S, G):
    """Apply the two rules frozen in the plan."""
    P = S.pivot(index="clue", columns="version", values=["auc", "lo", "hi", "q", "eer"])
    g = G[G.version == "clean"].pivot(index="clue", columns="generator", values="auc")
    o = []
    for c in ALL:
        if c not in P.index:
            continue
        a = P.loc[c, ("auc", "clean")]
        s = np.sign(a - 0.5)
        same = ((g.loc[c].dropna() - 0.5) * s > 0).mean()
        r = dict(
            clue=c, group=GROUP[c], direction="higher in AI" if s > 0 else "lower in AI", same_direction=same
        )
        r["clear"] = bool(abs(a - 0.5) >= 0.10 and P.loc[c, ("q", "clean")] < 0.01 and same >= 2 / 3)
        for v in VERS:
            r["auc_" + v] = P.loc[c, ("auc", v)]
            r["eer_" + v] = P.loc[c, ("eer", v)]
        for v in VERS[1:]:
            b, lo, hi = P.loc[c, ("auc", v)], P.loc[c, ("lo", v)], P.loc[c, ("hi", v)]
            r["kept_" + v] = (b - 0.5) / (a - 0.5) if a != 0.5 else np.nan
            r["survives_" + v] = bool((b - 0.5) * s > 0 and (lo > 0.5 or hi < 0.5) and r["kept_" + v] >= 0.5)
        o.append(r)
    return pd.DataFrame(o)


if __name__ == "__main__":
    d = master()
    d.to_pickle(f"{T}/_master.pkl")
    u = d[d.version.isin(["clean", "real_call"])]
    print(
        u.groupby(["label", "part", "generator"])
        .agg(
            clips=("clip_id", "size"),
            kept=("keep", "sum"),
            hours=("duration_s", lambda x: round(x.sum() / 3600, 2)),
            people=("voice", "nunique"),
        )
        .to_string()
    )
    S = table(d)
    G = pd.concat([by_generator(d, v) for v in VERS])
    V = verdicts(S, G)
    S.to_csv(f"{T}/clue_separation.csv", index=False)
    G.to_csv(f"{T}/clue_by_generator.csv", index=False)
    V.to_csv(f"{T}/clue_verdicts.csv", index=False)
    print(
        V.sort_values("auc_clean", key=lambda x: -abs(x - 0.5))[
            [
                "clue",
                "group",
                "direction",
                "same_direction",
                "clear",
                "auc_clean",
                "auc_phone_ideal",
                "auc_phone_real",
                "kept_phone_ideal",
                "kept_phone_real",
                "survives_phone_ideal",
                "survives_phone_real",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )
