"""More recordings of real people, collected on December 25 because the first check showed false alarms on kinds of recordings that the program had never heard (a podcast, a parliament).
Mostly everyday recordings: phones, laptops, offices, traffic, kitchens, volunteers reading at home, other languages.
Cisco's 2026 recordings go into the sealed TEST (group "lrac26_*"), everything else into the training.
usage: python collect_real2.py        writes raw/v3/clips/<key>/*.flac and raw/v3/index/<key>.csv like collect.py
"""

import os, re, sys, csv, io, subprocess, numpy as np, soundfile as sf

sys.argv = [sys.argv[0]]
sys.path.insert(0, "/voxguard/lab")
import collect as C

R = C.R
CISCO = "cisco/multilingual-speech-testing"
D = f"{C.T}/{CISCO.replace('/', '_')}"
git = ["git", "-c", "core.quotepath=off", "-C", D]


def show(f):
    return list(
        csv.DictReader(
            io.StringIO(subprocess.run([*git, "show", "HEAD:" + f], capture_output=True, text=True).stdout)
        )
    )


P25, P26 = "LRAC-2025-test-data", "LRAC-2026-test-data/blind-test-set"
GROUPS = {
    "lrac25_real": (f"{P25}/blind-test-set/track_1/realworld", None),
    "lrac25_noisy": (f"{P25}/blind-test-set/track_2/noisy", None),
    "lrac25_room": (f"{P25}/blind-test-set/track_2/reverberant", None),
    "lrac25_clean": (f"{P25}/blind-test-set/track_1/clean", None),
    "lrac25_books": (f"{P25}/open-test-set/track_1/clean", lambda r: r["speech_src_license"] == "CC BY 4.0"),
    "lrac26_real": (f"{P26}/realworld_eng", None),
    "lrac26_clean": (f"{P26}/clean_eng", None),
    "lrac25_spanish": (f"{P26}/clean_spa", None),
    "lrac25_mandarin": (f"{P26}/clean_cmn", None),
}


def lrac():
    commit = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    ids = {
        q.split("\t", 1)[1]: q.split()[2]
        for q in subprocess.run([*git, "ls-tree", "-r", "HEAD"], capture_output=True, text=True).stdout.split(
            "\n"
        )
        if q
    }
    for k, (d, keep) in GROUPS.items():
        if os.path.exists(f"{R}/index/{k}.csv"):
            continue
        M = [r for r in show(f"{d}/meta.csv") if keep is None or keep(r)]
        F = [f"{d}/{r['filename']}" for r in M]
        W = f"{R}/work_{k}"
        os.makedirs(W, exist_ok=True)
        os.makedirs(f"{R}/clips/{k}", exist_ok=True)
        subprocess.run(
            [
                *git,
                "-c",
                "fetch.negotiationAlgorithm=noop",
                "-c",
                "gc.auto=0",
                "-c",
                "maintenance.auto=false",
                "fetch",
                "origin",
                "--no-tags",
                "--no-write-fetch-head",
                "--filter=blob:none",
                "--stdin",
            ],
            input="\n".join(sorted({ids[f] for f in F if f in ids})) + "\n",
            capture_output=True,
            text=True,
        )
        subprocess.run(
            [*git, "-c", "gc.auto=0", f"--work-tree={W}", "checkout", "HEAD", "--", *F], capture_output=True
        )
        rows = []
        for r, f in zip(M, F):
            p = f"{W}/{f}"
            if not os.path.exists(p):
                continue
            y, t = C.trim(C.load(p))
            if y is None or t < 1.5:
                continue
            n = f"{k}_{len(rows):05d}"
            lic = r.get("license") or r.get("license_x") or r.get("speech_src_license")
            src = (
                r.get("srcFilename")
                or r.get("srcFilename_x")
                or r.get("source_dataset")
                or r.get("speech_dataset")
            )
            y = y[: 14 * 16000]
            sf.write(
                f"{R}/clips/{k}/{n}.flac", np.clip(y * min(1, 0.98 / (np.abs(y).max() + 1e-9)), -1, 1), 16000
            )
            rows.append(
                dict(
                    id=n,
                    key=k,
                    label=0,
                    system="human",
                    voice=r.get("speaker_id") or r["filename"],
                    lang="other" if k.endswith(("spanish", "mandarin")) else "en",
                    seconds=round(len(y) / 16000, 2),
                    talk=round(t, 2),
                    format="pcm",
                    repo=CISCO,
                    commit=commit[:12],
                    path=f"{f} (from: {src})",
                    license=lic,
                )
            )
        w = csv.DictWriter(open(f"{R}/index/{k}.csv", "w", newline=""), fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
        subprocess.run(["rm", "-rf", W])
        print(k, len(M), "->", len(rows), flush=True)


OTHERS = [
    (
        "luganda",
        "AI-Lab-Makerere/Data4Good",
        r"^Validated Luganda.*/audio/.*\.mp3$",
        "human",
        "CC0",
        dict(cap=160, lang="other"),
    ),
    (
        "armenian",
        "jhdeov/armenian-intonation",
        r"^data/data-moderate-issues/noise-mild/(EA|WA)/(?P<v>sp\d+)_.*\.wav$",
        "human",
        "CC BY 4.0",
        dict(cap=498, lang="other", join=True),
    ),
    (
        "sarawak",
        "sarahjuan/sarawakmalay",
        r"^wav/(?P<v>SM_[A-Z]+_[A-Za-z0-9]+)_\d+\.wav$",
        "human",
        "CC0",
        dict(cap=37, lang="other"),
    ),
    ("rh_kathleen", "rhasspy/dataset-voice-kathleen", r"^data/.*\.wav$", "human", "CC0", dict(cap=30)),
    ("rh_cathy", "rhasspy/dataset-voice-cathy", r"^data/.*\.wav$", "human", "CC0", dict(cap=30)),
    (
        "rh_nathalie",
        "rhasspy/dataset-voice-nathalie",
        r"\.(wav|flac)$",
        "human",
        "CC0",
        dict(cap=30, lang="other"),
    ),
    (
        "rh_kerstin",
        "rhasspy/dataset-voice-kerstin",
        r"\.(wav|flac)$",
        "human",
        "CC0",
        dict(cap=30, lang="other"),
    ),
    (
        "rh_flemish",
        "rhasspy/dataset-voice-flemishguy",
        r"\.(wav|flac)$",
        "human",
        "CC0",
        dict(cap=30, lang="other"),
    ),
    (
        "openscience",
        "mxochicale/open-science-stories-2021",
        r"^story/media/audio/.*\.ogg$",
        "human",
        "CC0",
        dict(cap=8, parts=2),
    ),
    (
        "eliot_books",
        "GeorgeEliotArchive/AudioBooks",
        r"^LibriVox/.*\.mp3$",
        "human",
        "LibriVox recordings, public domain (the collection: CC BY-NC-SA 4.0)",
        dict(cap=60, parts=4),
    ),
]
if __name__ == "__main__":
    lrac()
    for q in OTHERS:
        if os.path.exists(f"{R}/index/{q[0]}.csv"):
            continue
        d = f"{C.T}/{q[1].replace('/', '_')}"
        if not os.path.isdir(d):
            subprocess.run(
                [
                    "git",
                    "clone",
                    "-q",
                    "--depth",
                    "1",
                    "--filter=blob:none",
                    "--no-checkout",
                    f"https://github.com/{q[1]}",
                    d,
                ],
                env=dict(os.environ, GIT_TERMINAL_PROMPT="0"),
            )
        L = (
            subprocess.run(["git", "-C", d, "show", "HEAD:LICENSE"], capture_output=True, text=True)
            .stdout[:80]
            .replace("\n", " ")
        )
        print(q[0], "| license file:", L, flush=True)
        try:
            C.one(*q)
        except Exception as e:
            print(q[0], "FAILED", repr(e)[:200], flush=True)
        if q[0] == "eliot_books":
            subprocess.run(["rm", "-rf", d])  # these files are big
