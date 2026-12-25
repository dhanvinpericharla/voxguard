"""Collect every count that the two reports quote, straight from the tables, into docgen/numbers.json."""

import json, glob, os, sys, numpy as np, pandas as pd

sys.path.insert(0, "/voxguard/code")
from vg_labels import GEN_ORDER, NAME

B = "/voxguard"
T = f"{B}/tables"
d = pd.read_pickle(f"{T}/_master.pkl")
R = pd.read_csv(f"{T}/real_selection.csv", dtype={"spk": str})
c = d[(d.version == "clean")]
k = c[c.keep]
ai, re = k[k.label == 1], k[k.label == 0]
f = lambda n: f"{int(n):,}"
V = pd.read_csv(f"{T}/clue_verdicts.csv")
S = pd.read_csv(f"{T}/clue_separation.csv")
H = d[(d.version == "real_call") & d.keep]
rk = R[R.clip_id.isin(re.clip_id)]
N = dict(
    date="December 23, 2026 (updated December 24)",
    ai_total=f(len(ai)),
    real_total=f(len(re)),
    clips_total=f(len(k)),
    ai_share=round(100 * len(ai) / len(k)),
    hours=round(k.duration_s.sum() / 3600, 1),
    hours_ai=round(ai.duration_s.sum() / 3600, 1),
    hours_real=round(re.duration_s.sum() / 3600, 1),
    people=int(re.voice.nunique()),
    files_total=f(3 * len(k) + len(H)),
    values_total=f(d.loc[d.keep, V.clue.tolist()].notna().sum().sum()),
    gen={g: f((ai.generator == g).sum()) for g in GEN_ORDER},
    gen_L={g: int(((ai.generator == g) & (ai.part == "L")).sum()) for g in GEN_ORDER},
    gen_V={g: int(((ai.generator == g) & (ai.part == "V")).sum()) for g in GEN_ORDER},
    gen_voices={g: int(ai[ai.generator == g].voice.nunique()) for g in GEN_ORDER},
    ai_made=f(c[c.label == 1].clip_id.nunique()),
    real_made=f(c[c.label == 0].clip_id.nunique()),
    ai_dropped=f((~c[c.label == 1].keep).sum()),
    real_dropped=f((~c[c.label == 0].keep).sum()),
    wer_median=round(100 * float(ai.wer.median()), 1),
    wer_zero=round(100 * float((ai.wer == 0).mean())),
    L_real=f((re.part == "L").sum()),
    V_real=f((re.part == "V").sum()),
    L_ai=f((ai.part == "L").sum()),
    V_ai=f((ai.part == "V").sum()),
    L_spk=int(re[re.part == "L"].voice.nunique()),
    V_spk=int(re[re.part == "V"].voice.nunique()),
    len_L=[round(x, 1) for x in re[re.part == "L"].duration_s.quantile([0.05, 0.5, 0.95])],
    len_V=[round(x, 1) for x in re[re.part == "V"].duration_s.quantile([0.05, 0.5, 0.95])],
    libri_test=f((rk.subset == "test-clean").sum()),
    libri_test_spk=int(rk[rk.subset == "test-clean"].spk.nunique()),
    libri_mini=f(((rk.part == "L") & (rk.subset != "test-clean")).sum()),
    libri_mini_spk=int(rk[(rk.part == "L") & (rk.subset != "test-clean")].spk.nunique()),
    vctk=f((rk.part == "V").sum()),
    vctk_spk=int(rk[rk.part == "V"].spk.nunique()),
    harper=f(H.clip_id.nunique()),
    harper_spk=int(H.voice.nunique()),
    harper_h=round(H.duration_s.sum() / 3600, 1),
    noise_files=int(d.call_noise.dropna().nunique()),
    split={
        s: dict(
            real=int((re.split == s).sum()),
            ai=int((ai.split == s).sum()),
            people=int(re[re.split == s].voice.nunique()),
        )
        for s in ("train", "val", "test")
    },
    sex={s: dict(real=int((re.sex == s).sum()), ai=int((ai.sex == s).sum())) for s in ("F", "M")},
    twins=int(ai.text_from.nunique()),
    n_clear=int(V.clear.sum()),
    n_ideal=int((V.clear & V.survives_phone_ideal).sum()),
    n_realistic=int((V.clear & V.survives_phone_real).sum()),
    extra_changes=[],
)
r3 = lambda x: (
    None
    if x is None or (isinstance(x, float) and not np.isfinite(x))
    else (
        round(float(x), 4)
        if isinstance(x, (float, np.floating))
        else (int(x) if isinstance(x, np.integer) else (bool(x) if isinstance(x, np.bool_) else x))
    )
)


def rec(f, idx=None):
    t = pd.read_csv(f) if os.path.exists(f) else pd.DataFrame()
    return [{k: r3(v) for k, v in q.items()} for q in t.to_dict("records")]


N["verdicts"] = {q["clue"]: q for q in rec(f"{T}/clue_verdicts.csv")}
sep = rec(f"{T}/clue_separation.csv")
N["sep"] = {
    v: {q["clue"]: q for q in sep if q["version"] == v} for v in ("clean", "phone_ideal", "phone_real")
}
g = rec(f"{T}/clue_by_generator.csv")
N["bygen"] = {
    v: {n: {q["clue"]: q["auc"] for q in g if q["version"] == v and q["generator"] == n} for n in GEN_ORDER}
    for v in ("clean", "phone_ideal", "phone_real")
}
for n, fn in dict(
    leak="leakage_audit",
    robust="clue_robustness",
    damage="damage_effect",
    length="length_effect",
    transfer="clue_transfer",
    best="best_clues_by_generator",
    timing="timing_by_generator",
    fingerprint="fingerprint_strength",
    pauses_check="validation_pauses",
    breath_check="validation_breaths",
    voice_check="validation_voice",
    calls="real_calls_vs_simulated",
).items():
    N[n] = rec(f"{T}/{fn}.csv")
from vg_labels import LABEL, GEN

N["label"] = {k: dict(name=v[0], unit=v[1], means=v[2]) for k, v in LABEL.items()}
N["gname"] = GEN
N["med"] = {
    v: {
        str(l): {
            c: r3(
                d[
                    d.keep
                    & (d.version == v)
                    & (d.label == l)
                    & d.part.isin(["L", "V"] if V.set_index("clue").group[c] != "timing" else ["L"])
                ][c].median()
            )
            for c in V.clue
        }
        for l in (0, 1)
    }
    for v in ("clean", "phone_ideal", "phone_real")
}
LP = (
    d[d.keep & (d.version == "clean") & (d.part == "L")]
    .groupby("label")[
        [
            "speech_seg_mean",
            "speech_seg_sd",
            "speech_prop",
            "micro_per_min",
            "macro_per_min",
            "pause_max_s",
            "breath_per_min",
            "breath_pause_share",
        ]
    ]
    .mean()
)
N["pauses"] = {n: {c: r3(LP.loc[k, c]) for c in LP} for k, n in ((0, "real"), (1, "ai"))}
o = pd.read_csv(f"{T}/clue_overlap.csv", index_col=0)
N["overlap"] = {a: {b: r3(o.loc[a, b]) for b in o} for a in o.index}
gg_ = V.set_index("clue").group
pr_ = sorted(
    [
        (a, b, float(o.loc[a, b]), "-".join(sorted((gg_[a], gg_[b]))))
        for i, a in enumerate(o.index)
        for b in o.columns[i + 1 :]
        if gg_[a] != gg_[b]
    ],
    key=lambda z: -abs(z[2]),
)
N["cross"] = dict(
    small=round(100 * float(np.mean([abs(z[2]) < 0.3 for z in pr_]))),
    pairs=len(pr_),
    **{
        k.replace("-", "_"): dict(a=z[0], b=z[1], r=round(z[2], 2))
        for k in ("frequency-pitch", "frequency-timing", "pitch-timing")
        for z in [next(z for z in pr_ if z[3] == k)]
    },
)
print("cross-group overlap", N["cross"])
q = pd.read_csv(f"{T}/damage_effect.csv")
N["damage_n"] = dict(real=int(q.n_real.max()), ai=int(q.n_ai.max()))
q = pd.read_csv(f"{T}/length_effect.csv")
N["length_n"] = dict(real=int(q.n_real.max()), ai=int(q.n_ai.max()))
from step4_analyze import ranks_auc


def _w(c, q):
    q = q[q[c].notna()]
    return float(
        np.mean(
            [
                ranks_auc(e[c].to_numpy(float), e.label.to_numpy(), np.zeros(len(e), int))
                for _, e in q.groupby("part")
            ]
        )
    )


W0 = d[d.keep & (d.version == "clean") & d.part.isin(["L", "V"])]
N["wide"] = {
    c: dict(
        all=round(_w(c, W0), 3),
        **{
            g: round(
                _w(
                    c,
                    pd.concat(
                        [
                            W0[W0.generator == g],
                            W0[(W0.label == 0) & W0.clip_id.isin(W0[W0.generator == g].text_from)],
                        ]
                    ),
                ),
                3,
            )
            for g in GEN_ORDER
        },
    )
    for c in ("wide_50_300", "wide_3400_5500", "wide_5500_7900")
}
print(N["wide"])
q = pd.read_csv(f"{T}/fingerprint_strength.csv").pivot(index="clue", columns="version", values="strength")
k_ = q.phone_real / q.clean
order_ = V.clue.tolist()
skip = {"f0_mean", "f2_mean", "f2_sd"}
q = c[c.keep & (c.split == "test") & (c.part == "L")]
_p = lambda s: [int((q[q.label == k].duration_s >= s).sum()) for k in (0, 1)]


def _joined(g, s=30):  # pieces of 30 s when passages of one voice are joined
    n = 0
    for _, e in g.groupby(["generator", "voice"]):
        t_ = 0
        for x in e.duration_s:
            t_ += x
            if t_ >= s:
                n += 1
                t_ = 0
    return n


N["calls"] = dict(
    people=int(q[q.label == 0].text_spk.nunique()),
    s4=_p(4),
    s10=_p(10),
    s30=[_joined(q[q.label == k]) for k in (0, 1)],
    min100=int(5 * round((100 * (q.duration_s.mean() + 2) / 60) / 5)),
)
print("step 6", N["calls"])
N["sets"] = json.load(open(f"{T}/clue_sets.json"))
print(
    N["sets"]
)  # picked by step6b_pick_clue_sets.py without test people and hold-out systems (corrected Dec 24)
N["why"] = {
    k: {"real": int((g.label == 0).sum()), "ai": int((g.label == 1).sum())}
    for k, g in c[c.left_out_because != ""].groupby("left_out_because")
}
N["drop_voiced"] = sum(N["why"].get("under half a second of voiced sound", {}).values())
print("left out", N["why"], N["ai_dropped"], N["real_dropped"])
h_ = d[d.keep & (d.label == 0) & (d.part == "L")]
q_ = lambda v, c: h_[h_.version == v][c].dropna()
N["shift"] = dict(
    shimmer_clean=round(float(q_("clean", "shimmer_apq5").median()), 1),
    shimmer_rough=round(float(q_("phone_real", "shimmer_apq5").median()), 1),
    flagged=round(
        100 * float((q_("phone_real", "shimmer_apq5") > q_("clean", "shimmer_apq5").quantile(0.95)).mean())
    ),
)
print(N["shift"])
e_ = (
    pd.read_csv(f"{T}/edge_check.csv")
    .merge(k[["clip_id", "generator"]], on="clip_id")
    .groupby("generator")[["missing", "words"]]
    .sum()
)
e_ = 100 * e_.missing / e_.words
N["missing_max"] = round(float(e_.drop("human").max()), 1)
N["missing_real"] = round(float(e_["human"]), 1)
print("missing words, %", e_.round(2).to_dict())
N["files_kept"] = f(d.keep.sum())
N["audio_note"] = (
    "In separate zip files: clean (16 kHz FLAC), ideal phone and rough phone (8 kHz G.711 WAV). File names match the clip_id column"
)
json.dump(N, open(f"{B}/docgen/numbers.json", "w"), indent=1)
print(
    json.dumps(
        {
            k: v
            for k, v in N.items()
            if not isinstance(v, (list, dict)) or k in ("gen", "split", "sex", "gen_voices", "len_L", "len_V")
        }
    )
)
