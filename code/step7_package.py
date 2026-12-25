"""Build the data package for Step 4. The internal name phone_real becomes phone_rough everywhere, so nobody mistakes it for a real call."""

import os, sys, glob, json, shutil, hashlib, re, numpy as np, pandas as pd, soundfile as sf, soxr

sys.path.insert(0, "/voxguard/code")
from vg_labels import LABEL, GEN
from vg_features import CLUES

B = "/voxguard"
T = f"{B}/tables"
P = f"{B}/package/VoxGuard_Step4_Package"
shutil.rmtree(P, ignore_errors=True)
for s in ("data", "results", "code", "models", "noise", "docs", "figures", "examples"):
    os.makedirs(f"{P}/{s}")
ren = (
    lambda t: t.replace("phone_real", "phone_rough")
    .replace("only_real", "only_REAL")
    .replace("only_REAL", "only_real")
)
ALL = sum(CLUES.values(), [])
PART = dict(L="passage", V="sentence", H="real_call")
d = pd.read_pickle(f"{T}/_master.pkl")
d["version"] = d.version.map(ren)
d["clip_type"] = d.part.map(PART)
d["ai_system"] = d.generator
d["system_role"] = d.generator_role.map(dict(human="human", seen="train_on_this", unseen="hold_out"))
d["person_group"] = d.text_spk
full = d[
    [
        "clip_id",
        "version",
        "label",
        "split",
        "clip_type",
        "ai_system",
        "system_role",
        "voice",
        "text_from",
        "person_group",
        "sex",
        "keep",
        "duration_s",
        "voiced_s",
    ]
    + ALL
    + ["wide_50_300", "wide_3400_5500", "wide_5500_7900"]
].copy()
num = full.select_dtypes("number").columns
full[num] = full[num].round(6)
use = full[full.keep].drop(columns="keep")
use = use.sort_values(["clip_id", "version"])
use.to_csv(f"{P}/data/clues_all_clips.csv", index=False)
drop = full[~full.keep & full.version.isin(["clean", "real_call"])]
# one row per clip: where it came from and what was done to it
R = pd.read_csv(f"{T}/real_selection.csv", dtype=str)
A = pd.read_csv(f"{T}/ai_plan.csv", dtype=str)
H = pd.read_csv(f"{T}/real_calls.csv", dtype=str)
m = d.drop_duplicates("clip_id").set_index("clip_id")
cut = lambda p: p.split("/raw/")[-1] if isinstance(p, str) else p
r = pd.DataFrame(
    dict(
        clip_id=R.clip_id,
        kind="real person",
        dataset=np.where(
            R.part == "V",
            "VCTK (16 kHz copy in MS-SNSD)",
            np.where(R.subset == "test-clean", "LibriSpeech test-clean", "Mini LibriSpeech train-clean-5"),
        ),
        original_file=R.path.map(cut),
        license="CC BY 4.0",
        ai_system="",
        imitates="",
        reference_files="",
        text=R.text,
        words_heard=R.clip_id.map(
            pd.concat([pd.read_csv(f) for f in glob.glob(f"{T}/_asr_clean_*.csv")])
            .drop_duplicates("clip_id")
            .set_index("clip_id")
            .asr
        ),
    )
)
SRC = dict(
    zipvoice="k2-fsa/ZipVoice (Apache 2.0)",
    pocket="kyutai-labs/pocket-tts (weights CC BY 4.0)",
    knnvc="bshall/knn-vc (MIT)",
    vits_vctk="jaywalnut310/vits (MIT)",
    kokoro="hexgrad/kokoro (Apache 2.0)",
    kitten="KittenML/KittenTTS (Apache 2.0)",
    matcha_lj="shivammehta25/Matcha-TTS (MIT)",
)
q = (
    pd.concat([pd.read_csv(f) for f in glob.glob(f"{T}/_asr_clean_*.csv")])
    .drop_duplicates("clip_id")
    .set_index("clip_id")
    .asr
)
a = pd.DataFrame(
    dict(
        clip_id=A.clip_id,
        kind="AI voice",
        dataset="made for VoxGuard, December 2026",
        original_file=[cut(x) if g == "knnvc" else "" for x, g in zip(A.src, A.generator)],
        license=A.generator.map(SRC),
        ai_system=A.generator.map(GEN),
        imitates=A.clone_of,
        reference_files=A.ref.map(
            lambda p: "|".join(cut(x) for x in p.split("|")) if isinstance(p, str) else ""
        ),
        text=A.text,
        words_heard=A.clip_id.map(q),
    )
)
h = pd.DataFrame(
    dict(
        clip_id=H.clip_id,
        kind="real phone call",
        dataset="HarperValleyBank",
        original_file="harper-valley/data/audio/"
        + H.role
        + "/"
        + H.call
        + ".wav, "
        + H.start_ms
        + "-"
        + H.end_ms
        + " ms",
        license="CC BY 4.0",
        ai_system="",
        imitates="",
        reference_files="",
        text=H.text,
        words_heard="",
    )
)
M = pd.concat([r, a, h])
M = M[M.clip_id.isin(m.index)].copy()
for c in ("split", "sex", "voice", "text_from", "wer", "keep", "left_out_because"):
    M[c] = M.clip_id.map(m[c])
for c in [c for c in d.columns if c.startswith("call_")]:
    M[c.replace("call_", "rough_")] = M.clip_id.map(m[c])
M["wer"] = M.wer.astype(float).round(3)
M = M.rename(columns=dict(wer="word_error_rate"))
M.sort_values("clip_id").to_csv(f"{P}/data/clip_manifest.csv", index=False)
pd.DataFrame(
    [
        dict(column=k, clue=v[0], group=g, unit=v[1], meaning=v[2])
        for g, cs in CLUES.items()
        for k in cs
        for v in [LABEL[k]]
    ]
).to_csv(f"{P}/data/clue_dictionary.csv", index=False)
for f, n in dict(
    clue_separation="score_all_41_clues",
    clue_verdicts="plan_rules_applied",
    clue_by_generator="score_by_ai_system",
    fingerprint_strength="phone_line_loss",
    damage_effect="one_damage_at_a_time",
    length_effect="clip_length",
    clue_robustness="score_by_subgroup",
    clue_overlap="clue_overlap",
    leakage_audit="leakage_audit",
    clue_transfer="clean_to_phone_agreement",
    best_clues_by_generator="giveaways_by_ai_system",
    timing_by_generator="pauses_by_ai_system",
    real_calls_vs_simulated="real_calls_against_simulated",
    ltas="average_spectra",
    validation_voice="ruler_known_voices",
    validation_pauses="ruler_pauses",
    validation_breaths="ruler_breaths",
    validation_breath_labels="ruler_breath_labels",
    validation_pitch_cross="ruler_second_pitch_program",
    clue_sets_strength_training_only="clue_strength_training_people_only",
).items():
    if os.path.exists(f"{T}/{f}.csv"):
        open(f"{P}/results/{n}.csv", "w").write(ren(open(f"{T}/{f}.csv").read()))
KEEP = [
    "vg_features.py",
    "vg_phone.py",
    "vg_labels.py",
    "vg_figs.py",
    "vg_tts.py",
    "vg_asr.py",
    "vg_knnvc.py",
    "step1a_select_real.py",
    "step1c_plan_ai_clips.py",
    "step1d_generate.py",
    "step1e_real_calls.py",
    "step2_build_versions.py",
    "step3_measure.py",
    "step3b_damage_and_length.py",
    "step3c_leakage.py",
    "check_edges.py",
    "step4_analyze.py",
    "step5_extra.py",
    "step6b_pick_clue_sets.py",
    "validate_voice.py",
    "validate_pauses.py",
    "validate_breaths.py",
    "tune_pauses.py",
    "tune_pitch_phone.py",
    "check_pitch_recipe.py",
    "breath_sheets.py",
]
os.makedirs(f"{P}/code/as_run")
for f in KEEP:
    shutil.copy(f"{B}/code/{f}", f"{P}/code/as_run/{f}")
for f in ("vg_features.py", "vg_phone.py"):  # portable copies: same code, model found next to the package
    s = ren(open(f"{B}/code/{f}").read()).replace(
        'VAD_ONNX = "/voxguard/models/silero/silero_vad.onnx"',
        'import os\nVAD_ONNX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "silero_vad.onnx")',
    )
    open(f"{P}/code/{f}", "w").write(s)
open(f"{P}/code/process_folder.py", "w").write(ren(open(f"{B}/package/code/process_folder.py").read()))
shutil.copy(f"{B}/package/code/requirements.txt", f"{P}/code/requirements.txt")
[shutil.copy(f"{B}/package/code/{f}", f"{P}/code/") for f in ("check_install.py", "load_for_step4.py")]
shutil.copy(f"{B}/package/README.md", f"{P}/README.md")
shutil.copy(f"{B}/models/silero/silero_vad.onnx", f"{P}/models/silero_vad.onnx")
shutil.copy(f"{B}/models/SHA256SUMS.txt", f"{P}/models/fingerprints_of_all_downloaded_models.txt")
KIND = r"/(AirConditioner|AirportAnnouncements|Babble|CopyMachine|Munching|NeighborSpeaking|ShuttingDoor|SqueakyChair|Typing|VacuumCleaner|WasherDryer)_[12]\.wav$"
for f in sorted(glob.glob(f"{B}/raw/ms-snsd/noise_train/*.wav")):
    if re.search(KIND, f):
        x, sr = sf.read(f)
        sf.write(
            f"{P}/noise/{os.path.basename(f)}",
            soxr.resample(x if x.ndim == 1 else x[:, 0], sr, 8000)[: 8000 * 60],
            8000,
            subtype="PCM_16",
        )
for f in sorted(glob.glob(f"{B}/docs/*")):
    shutil.copy(f, f"{P}/docs/")
# dated record of every run (Rule 5.4), taken from the automatic log of the workspace
if os.path.exists("/voxguard/results/log.md"):
    o_ = []
    for l in open("/voxguard/results/log.md").read().split("```text")[1].split("```")[0].splitlines():
        z = re.match(r"(\d\d:\d\d)  cell (\d+) · (\w+)(?: on \S+)? · (.*?) — (.*)", l)
        if z:
            o_.append(f"| {z[1]} | {z[2]} | {ren(z[5])} | {z[4].replace(' (code_error)', '')} |")
        elif re.match(r"— \d{4}-\d\d-\d\d —", l):
            o_.append(f"| **{l.strip('— ')}** | | | |")
        elif "rebuilt with" in l or ": built" in l:
            o_.append(f"| {l[:5]} | | Software environment set up or changed | |")
    open(f"{P}/docs/01_Dated_work_log.md", "w").write(
        "# Dated work log (Rule 5.4)\n\nEvery program run so far, in order, with its start time (Eastern time). Failed and cancelled runs are listed too. All runs were started by Claude, the AI assistant. The scripts are in code/as_run. Changes to the plan are in Appendix D of the findings report.\n\nBefore the first run: plan frozen 18:13:56, first download 18:20:10.\n\n| Start | Run | What was done | Time it took |\n|---|---|---|---|\n| **2026-12-23** | | | |\n"
        + "\n".join(o_)
        + "\n"
    )
for f in glob.glob(f"{B}/figures/*.png"):
    shutil.copy(f, f"{P}/figures/")
ex = [c for c in ("R_L_1089-134686-0000",) if os.path.exists(f"{B}/audio/clean/{c}.flac")] + use[
    (use.label == 1) & (use.version == "clean") & (use.clip_type == "passage")
].groupby("ai_system").head(1).clip_id.tolist()[:3]
for c in ex:
    [
        shutil.copy(
            f"{B}/audio/{v}/{c}.{'flac' if v == 'clean' else 'wav'}",
            f"{P}/examples/{c}__{ren(v)}.{'flac' if v == 'clean' else 'wav'}",
        )
        for v in ("clean", "phone_ideal", "phone_real")
    ]
use[use.clip_id.isin(ex)].to_csv(f"{P}/examples/expected_values.csv", index=False)
L_ = f"{P}/code/load_for_step4.py"
t_ = open(L_).read()
a_ = t_.index('SETS["phone_proof_core"] = [')
b_ = t_.index("\n", a_)
open(L_, "w").write(
    t_[:a_]
    + 'SETS["phone_proof_core"] = '
    + json.dumps(json.load(open(f"{B}/docgen/numbers.json"))["sets"]["core"])
    + t_[b_:]
)
print("rows", len(use), "clips", use.clip_id.nunique(), "manifest", len(M), "dropped", len(drop))
print(
    {
        k: sum(os.path.getsize(os.path.join(a, f)) for a, _, fs in os.walk(f"{P}/{k}") for f in fs) // 1000
        for k in os.listdir(P)
    },
    "kB",
)
