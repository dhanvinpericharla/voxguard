# Draws every result figure of the report from the finished tables. Run inside a cell that has loaded the figure helpers.
import importlib, glob, json, os, sys, numpy as np, pandas as pd, matplotlib.pyplot as plt

sys.path.insert(0, "/voxguard/code")
import vg_labels, vg_figs as F

importlib.reload(vg_labels)
importlib.reload(F)
apply_figure_style(sizes=(9, 8, 7))
T = "/voxguard/tables"
FG = "/voxguard/figures/"
rd = lambda n: pd.read_csv(f"{T}/{n}.csv")
S_, V_, G_, FP, DM, LN, LK, OV = (
    rd(n)
    for n in (
        "clue_separation",
        "clue_verdicts",
        "clue_by_generator",
        "fingerprint_strength",
        "damage_effect",
        "length_effect",
        "leakage_audit",
        "clue_overlap",
    )
)
OV = OV.set_index(OV.columns[0])
D_ = pd.read_pickle(f"{T}/_master.pkl")
D_ = D_[D_.keep]
N = json.load(open("/voxguard/docgen/numbers.json"))


def put(fig, name):
    fig.savefig(FG + name + ".png")
    print(name, end=" | ")
    check_figure(fig, FG + name + ".png", final_width_in=7.2, min_pt=7, pictures=False)
    plt.close(fig)


ONLY = globals().get("ONLY_FIGS") or [
    "study_map",
    "spectrograms",
    "all_clues",
    "by_system",
    "phone_loss",
    "damage",
    "distributions",
    "barcode",
    "clip_length",
    "overlap",
    "leakage",
]
rank = FP[FP.version == "clean"].set_index("clue").strength
order = lambda cs: [
    c
    for g, _ in F.GROUPS
    for c in sorted([c for c in cs if V_.set_index("clue").group[c] == g], key=lambda c: -rank[c])
]
TOPC = [
    "band_1500_2500",
    "band_2500_3400",
    "rolloff85",
    "flux_mean",
    "f1_speed",
    "f0_range_st",
    "f0_slope_st_s",
    "jitter_rap",
    "shimmer_apq5",
    "hnr_mean",
    "pause_max_s",
    "pause_mean_s",
    "macro_per_min",
    "micro_per_min",
    "breath_per_min",
]
PH = FP[FP.version == "phone_real"].set_index("clue").strength
# Shows: Report figures: study map, spectrograms, scores of all clues, scores by AI system, loss on the phone line, single damages, value ranges, pause time lines, clip length, overlap and leakage check, for real people and seven AI systems.
# Methods:
# 1. Scores are AUC values: the chance that a random AI clip has the higher value; averages of audiobook passages and studio sentences, timing from passages only.
# 2. Intervals resample the people who wrote or read each sentence group; clips with failed synthesis or under half a second of voiced sound are left out.
# 3. By system, each AI clip is compared with the human recordings of exactly the same sentences.
# 4. Strength is the average over the seven systems of twice the distance of the score from 0.5, with each direction fixed on clean audio.
# 5. Single damages and 4 s or 10 s windows use a balanced subset of the passages.
if "study_map" in ONLY:
    put(
        F.fig_design(
            dict(
                real=[
                    f"{N['L_real']} audiobook passages",
                    f"{N['V_real']} studio sentences",
                    f"{N['people']} people",
                ],
                ai=[f"{N['ai_total']} clips, same words", "7 open voice systems", "each with open licenses"],
                clean=["16 kHz, equal loudness"],
                ideal=["300-3,400 Hz, 8 kHz,", "G.711 codec"],
                realistic=["+ noise, lost packets,", "buffering, 2nd codec"],
                clues=[
                    "Frequency (18): energy bands,",
                    "spectrum shape, formants",
                    "Pitch (11): average, variation,",
                    "jitter, shimmer, clearness",
                    "Timing (12): pauses, speech",
                    "runs, breaths",
                ],
                ref=[f"{N['harper']} turns from real phone", "calls test the simulated line"],
            )
        ),
        "study_map",
    )
if "spectrograms" in ONLY:
    A = pd.read_csv(f"{T}/ai_plan.csv")
    q = (
        D_[
            (D_.version == "clean")
            & (D_.generator == "zipvoice")
            & (D_.part == "L")
            & D_.duration_s.between(8, 10.5)
        ]
        .merge(A[["clip_id", "clone_of", "text_spk"]], on="clip_id", suffixes=("", "_p"))
        .sort_values("clip_id")
    )
    r = q.iloc[min(2, len(q) - 1)]
    put(
        F.fig_spectrograms(r.text_from, r.clip_id, ("Real person", "AI voice (ZipVoice), same words")),
        "spectrograms",
    )
if "all_clues" in ONLY:
    put(F.fig_all_clues(S_), "all_clues")
if "by_system" in ONLY:
    put(F.fig_generators(G_, TOPC), "by_system")
if "phone_loss" in ONLY:
    put(F.fig_fingerprint(FP), "phone_loss")
if "damage" in ONLY:
    put(
        F.fig_damage(
            DM,
            TOPC,
            [
                "8 kHz only",
                "300-3,400 Hz band",
                "band + G.711",
                "+ noise 20 dB",
                "+ noise 10 dB",
                "+ noise 5 dB",
                "+ packet loss 3%",
                "+ packet loss 10%",
                "+ buffering 8/min",
                "+ GSM mobile codec",
                "+ Opus 12 kbit/s",
            ],
        ),
        "damage",
    )
if "distributions" in ONLY:
    put(
        F.fig_ranges(
            D_[D_.part == "L"],
            ["pause_max_s", "f0_range_st", "f0_slope_st_s", "band_2500_3400", "shimmer_apq5", "f1_speed"],
        ),
        "distributions",
    )
if "barcode" in ONLY:
    q = D_[(D_.version == "clean") & (D_.label == 1) & (D_.part == "L") & D_.duration_s.between(12, 19)]
    h = D_[(D_.version == "clean") & (D_.label == 0)].set_index("clip_id").duration_s
    q = q[q.text_from.map(h).between(12, 20)]
    pr = [
        (g, *q[q.generator == g].sample(1, random_state=2026)[["text_from", "clip_id"]].iloc[0])
        for g in F.GEN_ORDER
        if (q.generator == g).any()
    ]
    put(F.fig_barcode(pr), "barcode")
if "clip_length" in ONLY:
    put(
        F.fig_length(
            LN,
            sorted(
                [c for c in rank.index if PH[c] > 0.12 and c not in ("f0_mean", "f2_mean", "f2_sd")],
                key=lambda c: -PH[c],
            ),
        ),
        "clip_length",
    )
if "overlap" in ONLY:
    put(F.fig_overlap(OV, TOPC), "overlap")
if "leakage" in ONLY:
    put(F.fig_leakage(LK), "leakage")
