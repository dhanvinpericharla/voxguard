"""Zip the finished package and the audio of the kept clips. phone_real is renamed phone_rough, so nobody mistakes it for a real call."""

import os, sys, zipfile, pandas as pd, soundfile as sf

B = "/voxguard"
O = f"{B}/out"
P = f"{B}/package/VoxGuard_Step4_Package"
PARTS = {k: v for k, v in (a.split("=") for a in sys.argv[1:])}
t = pd.read_csv(
    f"{P}/data/clues_all_clips.csv", usecols=["clip_id", "version", "split", "label"], low_memory=False
)


def pack(name, items, level=0):
    f = f"{O}/{name}.zip"
    os.path.exists(f) and os.remove(f)
    with zipfile.ZipFile(
        f, "w", zipfile.ZIP_DEFLATED if level else zipfile.ZIP_STORED, compresslevel=level or None
    ) as z:
        for src, dst in items:
            z.write(src, dst)
    print(name, len(items), "files", round(os.path.getsize(f) / 1e6, 1), "MB", flush=True)


note = f"{B}/package/AUDIO_README.txt"
open(note, "w").write(
    "VoxGuard audio\n\nFile names match the clip_id column of clues_all_clips.csv in the Step 4 data package.\nR_ = real person, A_ = AI-made voice. AI clips are synthetic: always say so, and never post cloned voices online.\n\nclean        16 kHz FLAC, equal loudness, 0.10 s of quiet at each end\nphone_ideal  8 kHz G.711 WAV, 300-3,400 Hz\nphone_rough  8 kHz G.711 WAV, plus noise, lost packets, buffering and extra codecs\nreal_call    8 kHz FLAC, turns from recorded phone calls (HarperValleyBank), reference only\n\nReal speech: LibriSpeech, Mini LibriSpeech, CSTR VCTK Corpus and HarperValleyBank, all CC BY 4.0, changed by us\n(cut, resampled, set to equal loudness, sent through a simulated phone line).\nBackground noise: Freesound CC0 recordings from MS-SNSD.\nFull credits: VoxGuard_Sources_and_Citations.docx\n"
)
SRC = dict(
    clean=("clean", "flac"),
    phone_ideal=("phone_ideal", "wav"),
    phone_rough=("phone_real", "wav"),
    real_call=("real_call", "flac"),
)


def files(v, q=t):
    d, e = SRC[v]
    return [(f"{B}/audio/{d}/{c}.{e}", f"{v}/{c}.{e}") for c in q[q.version == v].clip_id]


if "package" in PARTS:
    pack(
        "VoxGuard_Step4_Data_Package",
        [
            (os.path.join(a, f), os.path.relpath(os.path.join(a, f), os.path.dirname(P)))
            for a, _, fs in os.walk(P)
            for f in sorted(fs)
            if "__pycache__" not in a
        ],
        6,
    )
if "raw" in PARTS:  # the AI clips exactly as the voice systems made them (Rule 5.4), lossless
    os.makedirs(f"{B}/audio/ai_raw_flac", exist_ok=True)
    L = sorted(f for f in os.listdir(f"{B}/audio/ai_raw") if f.endswith(".wav"))
    for f in L:
        q = f"{B}/audio/ai_raw_flac/{f[:-4]}.flac"
        if not os.path.exists(q):
            x, sr = sf.read(f"{B}/audio/ai_raw/{f}", dtype="int16")
            sf.write(q, x, sr, subtype="PCM_16")
            assert (sf.read(q, dtype="int16")[0] == x).all()
    n2 = f"{B}/package/ORIGINALS_README.txt"
    open(n2, "w").write(
        "VoxGuard: the 2,400 AI clips exactly as the voice systems produced them, before trimming, loudness matching and the phone copies.\nKeep this as your raw-data archive (fair rule 5.4). Step 4 does not need it. Clips that were left out of the dataset are included.\nAll of it is synthetic speech. Never post cloned voices online.\nThe real originals can be downloaded again: clip_manifest.csv names every source file, and the sources document pins the exact versions.\n"
    )
    [
        pack(
            f"VoxGuard_Audio_4{a}_AI_Originals_{n}",
            [(n2, "READ_ME.txt")]
            + [
                (f"{B}/audio/ai_raw_flac/{f[:-4]}.flac", f"ai_originals/{f[:-4]}.flac")
                for f in L
                if any(f"_{g}_" in f for g in ("zipvoice", "pocket", "knnvc")) == c
            ],
        )
        for a, n, c in (("a", "Cloned", True), ("b", "Stock", False))
    ]
if "audio" in PARTS:
    [
        pack(
            f"VoxGuard_Audio_1a_Clean_Train_{n}",
            [(note, "READ_ME.txt")] + files("clean", t[(t.split == "train") & (t.label == k)]),
        )
        for k, n in ((0, "Real"), (1, "AI"))
    ]
    "rest" in PARTS or sys.exit()
    pack(
        "VoxGuard_Audio_1b_Clean_Val_Test",
        [(note, "READ_ME.txt")] + files("clean", t[t.split.isin(["val", "test"])]),
    )
    pack("VoxGuard_Audio_2_Ideal_Phone", [(note, "READ_ME.txt")] + files("phone_ideal"), 6)
    pack(
        "VoxGuard_Audio_3_Rough_Phone", [(note, "READ_ME.txt")] + files("phone_rough") + files("real_call"), 6
    )
