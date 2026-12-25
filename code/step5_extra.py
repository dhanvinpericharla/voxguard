"""Step 5 (still no model). Follow-up views of the same numbers:
fingerprint  how strongly a clue marks each AI system, averaged over the seven systems (added after the plan, so marked exploratory)
damage       the same strength when only ONE kind of phone damage is applied
length       the same strength for 4 s and 10 s windows
robustness, overlap between clues, leakage audit, real calls against simulated calls, clean-to-phone agreement
"""

import sys, glob, numpy as np, pandas as pd

sys.path.insert(0, "/voxguard/code")
from step4_analyze import ranks_auc, ALL, GROUP, T, VERS
from vg_labels import NAME, GEN_ORDER

rng = np.random.default_rng(77)
d = pd.read_pickle(f"{T}/_master.pkl")
d = d[d.keep]
V = pd.read_csv(f"{T}/clue_verdicts.csv")
CLEAR = V[V.clear].clue.tolist()


def auc(x, y):
    k = np.isfinite(x)
    x, y = x[k], y[k]
    return ranks_auc(x, y, np.zeros(len(x), int)) if 8 <= y.sum() and 8 <= (1 - y).sum() else np.nan


def boot(e, c, B=400):
    e = e[e[c].notna()]
    k = pd.factorize(e.text_spk)[0]
    n = k.max() + 1
    W = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(B)]).astype(float)
    return ranks_auc(e[c].to_numpy(float), e.label.to_numpy(), k, W)


# ---------------------------------------------------------------- fingerprint strength
def matched(e, g, c, B=0, shuffle=False):
    """AUC of one AI system against the human recordings of exactly the same sentences (long passages and short sentences weighted by size)."""
    out, w = [], []
    for p in (("L",) if GROUP[c] == "timing" else ("L", "V")):
        a = e[(e.generator == g) & (e.part == p)]
        h = e[(e.label == 0) & (e.part == p) & e.clip_id.isin(a.text_from)]
        q = pd.concat([a, h])
        q = q[q[c].notna()]
        if (q.label == 1).sum() < 15 or (q.label == 0).sum() < 15:
            continue
        if shuffle:
            q = q.assign(label=rng.permutation(q.label.to_numpy()))
        out.append(boot(q, c, B) if B else (auc(q[c].to_numpy(float), q.label.to_numpy()), None))
        w.append((q.label == 1).sum())
    if not out:
        return np.nan, None
    w = np.array(w) / sum(w)
    return sum(o[0] * k for o, k in zip(out, w)), (sum(o[1] * k for o, k in zip(out, w)) if B else None)


E = {v: d[(d.version == v) & d.part.isin(["L", "V"])] for v in VERS}
DIR, rows, null = {}, [], []
for c in ALL:
    r = {}
    for v in VERS:
        m = [matched(E[v], g, c, 200) for g in GEN_ORDER]
        a = np.array([x[0] for x in m])
        b = np.stack([x[1] if x[1] is not None else np.full(200, np.nan) for x in m])
        if v == "clean":
            DIR[c] = np.sign(a - 0.5)
        s = DIR[c][:, None] * 2 * (b - 0.5)
        r[v] = np.nanmean(DIR[c] * 2 * (a - 0.5))
        q = np.nanmean(s, 0)
        rows.append(
            dict(
                clue=c,
                group=GROUP[c],
                version=v,
                strength=r[v],
                lo=np.percentile(q, 2.5),
                hi=np.percentile(q, 97.5),
                systems_strong=int(np.nansum(np.abs(a - 0.5) >= 0.2)),
                kept=r[v] / r["clean"],
            )
        )
    null.append(np.nanmean([2 * abs(matched(E["clean"], g, c, 0, True)[0] - 0.5) for g in GEN_ORDER]))
FP = pd.DataFrame(rows)
FP["chance_level"] = float(np.mean(null))
FP.to_csv(f"{T}/fingerprint_strength.csv", index=False)
print("chance level of the strength score", round(float(np.mean(null)), 3))
P = FP.pivot(index="clue", columns="version", values=["strength", "kept"])
print(P.sort_values(("strength", "clean"), ascending=False).round(2).to_string())
TOP = FP[FP.version == "clean"].sort_values("strength", ascending=False).clue.head(18).tolist()
USE = list(dict.fromkeys(CLEAR + TOP))
# ---------------------------------------------------------------- robustness of the pooled result
CLONE = ["zipvoice", "pocket", "knnvc"]
rows = []
for v in ("clean", "phone_real"):
    e = E[v]
    SUB = {
        "All clips": e,
        "Audiobook passages": e[e.part == "L"],
        "Studio sentences": e[e.part == "V"],
        "Women": e[e.sex == "F"],
        "Men": e[e.sex == "M"],
        "Cloned voices": e[(e.label == 0) | e.generator.isin(CLONE)],
        "Stock voices": e[(e.label == 0) | ~e.generator.isin(CLONE)],
        "Training talkers": e[e.split == "train"],
        "Test talkers": e[e.split == "test"],
    }
    for n, s in SUB.items():
        for c in USE:
            q = s[s.part == "L"] if GROUP[c] == "timing" else s
            rows.append(
                dict(
                    version=v,
                    subset=n,
                    clue=c,
                    auc=auc(q[c].to_numpy(float), q.label.to_numpy()) if len(q) else np.nan,
                )
            )
pd.DataFrame(rows).to_csv(f"{T}/clue_robustness.csv", index=False)
# ---------------------------------------------------------------- one damage at a time; clip length
S = pd.concat([pd.read_csv(f) for f in glob.glob(f"{T}/_side_*.csv")]).drop_duplicates(
    ["clip_id", "experiment", "condition"]
)
meta = d[d.version == "clean"].drop_duplicates("clip_id").set_index("clip_id")
S = S[S.clip_id.isin(meta.index)].copy()
for c in ("label", "text_spk", "generator", "part"):
    S[c] = S.clip_id.map(meta[c])


def strength(e, c, B=0):
    """Every AI system against all real clips of the subset, with the direction fixed by the full clean data."""
    h = e[(e.label == 0) & e[c].notna()]
    a, b = [], []
    for g in GEN_ORDER:
        q = pd.concat([e[(e.generator == g) & e[c].notna()], h])
        if (q.label == 1).sum() < 8:
            a.append(np.nan)
            b.append(np.full(max(B, 1), np.nan))
            continue
        z = boot(q, c, B) if B else (auc(q[c].to_numpy(float), q.label.to_numpy()), np.array([np.nan]))
        a.append(z[0])
        b.append(z[1])
    s = np.nanmean(DIR[c] * 2 * (np.array(a) - 0.5))
    return (s, np.nanmean(DIR[c][:, None] * 2 * (np.stack(b) - 0.5), 0)) if B else s


D = S[S.experiment == "damage"]
ids = set(D.clip_id)
base = E["clean"][E["clean"].clip_id.isin(ids)]
rows = []
for c in ALL:
    s0 = strength(base, c)
    for q, e in D.groupby("condition"):
        s1 = strength(e, c)
        rows.append(
            dict(
                condition=q,
                clue=c,
                group=GROUP[c],
                strength_clean=s0,
                strength=s1,
                kept=s1 / s0,
                n_real=int((e.label == 0).sum()),
                n_ai=int((e.label == 1).sum()),
            )
        )
pd.DataFrame(rows).to_csv(f"{T}/damage_effect.csv", index=False)
print("damage set:", len(base[base.label == 0]), "real,", len(base[base.label == 1]), "AI")
L = S[S.experiment == "length"]
ids = set(L.clip_id)
rows = []
for v in ("clean", "phone_real"):
    for w in ("4 s", "10 s", "whole"):
        e = L[L.condition == f"{v} {w}"] if w != "whole" else E[v][E[v].clip_id.isin(ids)]
        for c in ALL:
            s, b = strength(e, c, 150)
            rows.append(
                dict(
                    version=v,
                    window=w,
                    clue=c,
                    group=GROUP[c],
                    strength=s,
                    lo=np.nanpercentile(b, 2.5),
                    hi=np.nanpercentile(b, 97.5),
                    n_real=int((e.label == 0).sum()),
                    n_ai=int((e.label == 1).sum()),
                )
            )
LN = pd.DataFrame(rows)
LN.to_csv(f"{T}/length_effect.csv", index=False)
print("length set:", LN.n_real.max(), "real,", LN.n_ai.max(), "AI")
# ---------------------------------------------------------------- overlap between clues, inside each class, realistic phone audio
e = E["phone_real"]
e = e[e.part == "L"]
R = np.mean([e[e.label == k][ALL].rank().corr().to_numpy() for k in (0, 1)], 0)
pd.DataFrame(R, ALL, ALL).to_csv(f"{T}/clue_overlap.csv")
# ---------------------------------------------------------------- leakage audit
K = pd.read_csv(f"{T}/_leakage.csv")
K = K.merge(
    d[["clip_id", "version", "label", "text_spk", "part", "duration_s", "audit_background_db"]],
    on=["clip_id", "version"],
)
K = K[K.part.isin(["L", "V"])]
rows = []
IT = {
    "Loudness of the talk": "level_db",
    "Peak level": "peak_db",
    "Silence before the first word": "lead_s",
    "Silence after the last word": "trail_s",
    "Quietest moments of the clip": "floor_db",
    "Background level in pauses": "audit_background_db",
    "Clip length": "duration_s",
}
for v in ("clean", "phone_real"):
    for n, c in IT.items():
        r = [
            boot(q, c)
            for q in (K[(K.version == v) & (K.part == p) & K[c].notna()] for p in ("L", "V"))
            if q.label.nunique() == 2 and q.label.value_counts().min() > 40
        ]
        a = np.mean([x[0] for x in r])
        b = np.mean([x[1] for x in r], 0)
        rows.append(dict(item=n, version=v, auc=a, lo=np.percentile(b, 2.5), hi=np.percentile(b, 97.5)))
pd.DataFrame(rows).to_csv(f"{T}/leakage_audit.csv", index=False)
print(pd.DataFrame(rows).round(3).to_string(index=False))
# ---------------------------------------------------------------- pauses for each system; real calls against simulated calls
q = d[(d.part == "L")]
g = (
    q[q.version.isin(["clean", "phone_real"])]
    .groupby(["version", "generator"])[
        [
            "speech_seg_mean",
            "speech_seg_sd",
            "speech_prop",
            "micro_per_min",
            "macro_per_min",
            "pause_max_s",
            "breath_per_min",
            "breath_pause_share",
            "f0_range_st",
        ]
    ]
    .mean()
)
g["clips"] = q.groupby(["version", "generator"]).size()
g.reset_index().to_csv(f"{T}/timing_by_generator.csv", index=False)
print(g.round(2).to_string())
C = d[(d.version == "real_call") | ((d.label == 0) & d.version.isin(["phone_ideal", "phone_real"]))].copy()
C.loc[C.part == "V", [c for c in ALL if GROUP[c] == "timing"]] = np.nan
M = C.groupby("version")[ALL + ["audit_background_db"]].median().T
M.columns = [f"{x}" for x in M.columns]
M.index.name = "clue"
M.reset_index().to_csv(f"{T}/real_calls_vs_simulated.csv", index=False)
print(M.round(2).to_string())
# ---------------------------------------------------------------- does the phone copy still give the same number? (real people only)
W = d[(d.label == 0) & d.part.isin(["L", "V"])].pivot(index="clip_id", columns="version", values=ALL)
part = d[d.version == "clean"].drop_duplicates("clip_id").set_index("clip_id").part.reindex(W.index)
rows = []
for c in ALL:
    k = (part == "L") if GROUP[c] == "timing" else part.notna()
    for v in ("phone_ideal", "phone_real"):
        a, b = W[c]["clean"][k], W[c][v][k]
        j = a.notna() & b.notna()
        rows.append(
            dict(
                clue=c,
                group=GROUP[c],
                version=v,
                n=int(j.sum()),
                median_clean=a[j].median(),
                median_phone=b[j].median(),
                median_shift=(b[j] - a[j]).median(),
                rank_agreement=a[j].corr(b[j], method="spearman"),
            )
        )
Q = pd.DataFrame(rows)
Q.to_csv(f"{T}/clue_transfer.csv", index=False)
print(
    Q.pivot(index="clue", columns="version", values=["median_shift", "rank_agreement"])
    .reindex(ALL)
    .round(2)
    .to_string()
)
# ---------------------------------------------------------------- strongest single clues of each system
g = pd.read_csv(f"{T}/clue_by_generator.csv")
g["s"] = (g.auc - 0.5).abs()
b = g[g.version == "phone_real"].set_index(["generator", "clue"]).auc
rows = []
for n, e in g[g.version == "clean"].groupby("generator"):
    for r in e.sort_values("s", ascending=False).head(8).itertuples():
        rows.append(
            dict(generator=n, clue=r.clue, auc_clean=r.auc, auc_phone_real=b.get((n, r.clue), np.nan))
        )
pd.DataFrame(rows).to_csv(f"{T}/best_clues_by_generator.csv", index=False)
print(pd.DataFrame(rows).round(2).to_string(index=False))
print("DONE")
