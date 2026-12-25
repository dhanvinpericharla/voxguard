"""Independent check of the finished package: recompute the scores with another library, check every audio file, and test the claims made in the report."""

import sys, os, glob, json, numpy as np, pandas as pd, soundfile as sf
from sklearn.metrics import roc_auc_score

B = "/voxguard"
P = f"{B}/package/VoxGuard_Step4_Package"
ok = lambda n, c, x="": print(("PASS " if c else "FAIL ") + n, x)
t = pd.read_csv(f"{P}/data/clues_all_clips.csv", low_memory=False)
m = pd.read_csv(f"{P}/data/clip_manifest.csv", low_memory=False)
dic = pd.read_csv(f"{P}/data/clue_dictionary.csv")
r = pd.read_csv(f"{P}/results/score_all_41_clues.csv")
g = pd.read_csv(f"{P}/results/score_by_ai_system.csv")
N = json.load(open(f"{B}/docgen/numbers.json"))
grp = dic.set_index("column").group
ok("41 clues in the dictionary and in the table", len(dic) == 41 and set(dic.column) <= set(t.columns))
ok("one row per clip and version", not t.duplicated(["clip_id", "version"]).any(), len(t))
c = t[t.version != "real_call"].groupby("clip_id").version.nunique()
ok("every clip has three versions", (c == 3).all(), len(c))
ok("no person in two groups", (t[t.label == 0].groupby("person_group").split.nunique() == 1).all())


def auc(q, k):
    q = q[q[k].notna()]
    return roc_auc_score(q.label, q[k]) if q.label.nunique() == 2 else np.nan


w = 0
for v in ("clean", "phone_ideal", "phone_rough"):
    q = t[t.version == v]
    for k in dic.column:
        a = np.nanmean(
            [
                auc(q[q.clip_type == p], k)
                for p in (("passage",) if grp[k] == "timing" else ("passage", "sentence"))
            ]
        )
        w = max(w, abs(a - r[(r.version == v) & (r.clue == k)].auc.iloc[0]))
ok("all 123 scores recomputed with scikit-learn", w < 1e-5, f"largest difference {w:.1e}")
w = 0
for v in ("clean", "phone_rough"):
    q = t[t.version == v]
    for s in q[q.label == 1].ai_system.unique():
        for k in ("pause_mean_s", "f0_range_st", "shimmer_apq5", "band_1500_2500", "f1_speed"):
            z = []
            for p in (("passage",) if grp[k] == "timing" else ("passage", "sentence")):
                a = q[(q.ai_system == s) & (q.clip_type == p) & q[k].notna()]
                h = q[(q.label == 0) & q.clip_id.isin(a.text_from) & q[k].notna()]
                if len(a) >= 15 and len(h) >= 15:
                    z.append(
                        (roc_auc_score(np.r_[np.ones(len(a)), np.zeros(len(h))], np.r_[a[k], h[k]]), len(a))
                    )
            w = max(
                w,
                abs(
                    np.average([x[0] for x in z], weights=[x[1] for x in z])
                    - g[(g.version == v) & (g.generator == s) & (g.clue == k)].auc.iloc[0]
                ),
            )
ok("scores by AI system recomputed", w < 1e-5, f"largest difference {w:.1e}")
f = lambda x: int(str(x).replace(",", ""))
q = t[t.version == "clean"]
ok(
    "counts in the report",
    (f(N["real_total"]), f(N["ai_total"])) == ((q.label == 0).sum(), (q.label == 1).sum()),
    (N["real_total"], N["ai_total"]),
)
ok("rows in the report", f(N["files_kept"]) == len(t), len(t))
k = m[(m.kind == "AI voice")].merge(
    m[m.kind == "real person"][
        ["clip_id"] + [c for c in m.columns if c.startswith("rough_")] + ["text", "sex", "split"]
    ],
    left_on="text_from",
    right_on="clip_id",
    suffixes=("", "_twin"),
)
ok(
    "twins share words, sex, group and phone damage",
    all(
        (k[c].fillna("") == k[c + "_twin"].fillna("")).all()
        for c in [
            "text",
            "sex",
            "split",
            "rough_noise",
            "rough_snr_db",
            "rough_codec",
            "rough_loss",
            "rough_level_db",
            "rough_buffer_per_min",
        ]
    ),
    len(k),
)
kept = set(m[(m.kind == "real person") & (m.keep == True)].clip_id)
q = m[(m.kind == "AI voice") & (m.keep == True)]
ok("every AI clip has its real twin in the set", q.text_from.isin(kept).all(), len(q))
q = m[m.kind != "real phone call"]
ok(
    "a reason for every clip left out, and none for the others",
    ((q.keep == True) == q.left_out_because.isna()).all(),
    q.left_out_because.value_counts().to_dict(),
)
ok(
    "kept clips obey the word rule",
    (q[q.keep == True].word_error_rate <= 0.25).all(),
    round(q[q.keep == True].word_error_rate.max(), 3),
)
bad = []
n = 0
dur = {}
for v, sr0, st in (("clean", 16000, "PCM_16"), ("phone_ideal", 8000, "ULAW"), ("phone_real", 8000, "ULAW")):
    for p in glob.glob(f"{B}/audio/{v}/*.*"):
        i = sf.info(p)
        n += 1
        dur[(v, os.path.splitext(os.path.basename(p))[0])] = i.duration
        if i.samplerate != sr0 or i.channels != 1 or i.subtype != st or i.duration < 1:
            bad.append(p)
ok("format of every audio file", not bad, f"{n} files")
e = max(abs(d - dur[("phone_ideal", k[1])]) for k, d in dur.items() if k[0] == "clean")
ok("ideal copy as long as the clean one", e < 0.002, f"{e:.4f} s")
e = np.array([dur[("phone_real", k[1])] - d for k, d in dur.items() if k[0] == "clean"])
print(
    "     rough copy minus clean length: median %.3f s, 99th percentile %.2f s"
    % (np.median(e), np.percentile(abs(e), 99))
)
short = []
for p in glob.glob(f"{B}/audio/ai_raw/*.wav"):  # was any clip copied before it was completely written?
    c = os.path.basename(p)[:-4]
    if ("clean", c) in dur and os.path.getmtime(p) > os.path.getmtime(f"{B}/audio/clean/{c}.flac"):
        short.append(c)
ok("no AI clip was processed before it was finished", not short, short[:5])
print(
    "     longest cut from raw to clean:",
    round(
        max(
            sf.info(p).duration - dur.get(("clean", os.path.basename(p)[:-4]), 1e9)
            for p in glob.glob(f"{B}/audio/ai_raw/*.wav")
        ),
        2,
    ),
    "s",
)
FP = {(x["version"], x["clue"]): x for x in N["fingerprint"]}
V = N["verdicts"]
K = lambda c: FP[("phone_real", c)]["kept"]
cl = [x for x in V.values() if x["clear"]]
D = {(x["condition"], x["clue"]): x["kept"] for x in N["damage"]}
G = N["bygen"]
ok(
    "claim: every clear clue is about pauses and survives",
    all(
        x["clue"]
        in (
            "pause_max_s",
            "pause_mean_s",
            "pause_sd_s",
            "macro_per_min",
            "speech_prop",
            "micro_per_min",
            "pause_per_min",
        )
        and x["survives_phone_real"]
        for x in cl
    ),
    [x["clue"] for x in cl],
)
ok(
    "claim: fine detail loses more than half",
    all(
        K(c) < 0.5
        for c in ("f1_speed", "shimmer_apq5", "shimmer_local", "jitter_local", "jitter_rap", "breath_s_mean")
    ),
    [
        round(K(c), 2)
        for c in (
            "f1_speed",
            "shimmer_apq5",
            "shimmer_local",
            "jitter_local",
            "jitter_rap",
            "breath_s_mean",
            "breath_per_min",
            "hnr_mean",
        )
    ],
)
ok(
    "claim: pauses, pitch movement and energy balance keep more than half",
    all(
        K(c) > 0.5
        for c in (
            "pause_mean_s",
            "pause_max_s",
            "f0_slope_st_s",
            "f0_range_st",
            "band_1500_2500",
            "band_2500_3400",
            "tilt_db_oct",
        )
    ),
)
ok(
    "claim: chatter hurts pauses, line faults do not",
    D[("+ noise 5 dB", "pause_mean_s")] < 0.3
    and min(
        D[(q, "pause_mean_s")]
        for q in (
            "+ packet loss 3%",
            "+ packet loss 10%",
            "+ buffering 8/min",
            "+ GSM mobile codec",
            "+ Opus 12 kbit/s",
        )
    )
    > 0.75,
)
ok(
    "claim: kNN-VC timing is a coin flip",
    abs(G["clean"]["knnvc"]["pause_mean_s"] - 0.5) < 0.05,
    G["clean"]["knnvc"]["pause_mean_s"],
)
R_ = {(x["version"], x["subset"], x["clue"]): x["auc"] for x in N["robust"]}
ok(
    "claim: same direction for women, men, training and test talkers",
    all(
        (R_[(v, s, c["clue"])] - 0.5) * (c["auc_clean"] - 0.5) > 0
        for c in cl
        for v in ("clean", "phone_real")
        for s in ("Women", "Men", "Training talkers", "Test talkers")
    ),
)
ok(
    "claim: four systems pause less, three do not",
    all(G["clean"][s]["pause_max_s"] < 0.40 for s in ("vits_vctk", "matcha_lj", "kitten", "pocket"))
    and all(abs(G["clean"][s]["pause_max_s"] - 0.5) < 0.05 for s in ("zipvoice", "kokoro", "knnvc")),
)
ok(
    "claim: giveaways survive",
    G["phone_real"]["zipvoice"]["shimmer_apq5"] > 0.7
    and G["phone_real"]["pocket"]["band_2500_3400"] < 0.4
    and G["phone_real"]["vits_vctk"]["pause_max_s"] < 0.2,
)
ok(
    "claim: weaker for cloned than for stock voices",
    all(
        abs(R_[("phone_real", "Cloned voices", c["clue"])] - 0.5)
        < abs(R_[("phone_real", "Stock voices", c["clue"])] - 0.5)
        for c in cl
    ),
)
ok(
    "claim: timing stands apart, most cross-group pairs are small",
    abs(N["cross"]["frequency_timing"]["r"]) < 0.3
    and abs(N["cross"]["pitch_timing"]["r"]) < 0.3
    and N["cross"]["small"] >= 90,
    N["cross"],
)
ok(
    "claim: groups overlap little",
    all(
        abs(N["overlap"][a][b]) < 0.2
        for a in ("pause_mean_s", "pause_max_s")
        for b in ("f0_range_st", "f0_slope_st_s", "band_1500_2500", "tilt_db_oct")
    ),
    [N["overlap"]["pause_mean_s"]["f0_range_st"], N["overlap"]["f0_range_st"]["band_1500_2500"]],
)
Q = lambda s, c, v="clean": round(G[v][s][c], 2)
print(
    "     giveaways",
    {
        s: [(c, Q(s, c), Q(s, c, "phone_real")) for c in cs]
        for s, cs in dict(
            vits_vctk=("pause_max_s", "f0_range_st"),
            matcha_lj=("f0_slope_st_s", "pause_max_s"),
            kitten=("shimmer_apq5", "rolloff85", "f0_range_st"),
            zipvoice=("shimmer_apq5", "micro_per_min"),
            pocket=("band_2500_3400", "pause_mean_s"),
            kokoro=("f1_speed", "f0_slope_st_s"),
            knnvc=("f0_range_st", "jitter_rap"),
        ).items()
    },
)
