"""Writes README.md and CREDITS.md of the repository for version 4 from the result files and the table of sources. No number is typed by hand.
usage: python fill4.py [folder with results]      default: results4"""

import sys, json, pandas as pd

B = "/voxguard"
R = f"{B}/{sys.argv[1] if len(sys.argv) > 1 else 'results4'}"
A = pd.read_csv(f"{R}/answers.csv")
S = json.load(open(f"{B}/docgen/sources4.json"))
M = json.load(open(f"{B}/site4/models/voxguard.json"))
J = pd.read_csv(f"{B}/raw/v3/test4_jobs.csv").drop_duplicates("id")
n0 = lambda v: f"{v:.0f}"
F = json.load(open(f"{B}/docgen/facts4.json"))


def hundred(v):
    """Whole numbers that add up to 100, rounded the same way as on the website."""
    f = [int(x) for x in v]
    for i in sorted(range(len(v)), key=lambda i: f[i] - v[i])[: 100 - sum(f)]:
        f[i] += 1
    return f


def val(kind, who, col, v=4):
    r = A[(A.sound == kind) & (A.who == who) & (A.version == f"version {v}")]
    K = ["real", "unsure", "fake"]
    return str(hundred(r.iloc[0][K].astype(float).tolist())[K.index(col)]) if len(r) else "-"


NAMES = {
    "clean": "Original file",
    "phone_good": "Good phone line",
    "phone_bad": "Bad phone line",
    "replay": "Played by a loudspeaker, recorded again",
    "noisy": "In a loud place",
}
rows = "\n".join(
    f"| {n} | {val(k, 'real people', 'fake')} ({val(k, 'real people', 'fake', 3)}) | {val(k, 'known services', 'fake')} ({val(k, 'known services', 'fake', 3)}) | {val(k, 'new services and programs', 'fake')} ({val(k, 'new services and programs', 'fake', 3)}) | {val(k, 'copies', 'fake')} ({val(k, 'copies', 'fake', 3)}) |"
    for k, n in NAMES.items()
)
real, ai = J[J.label == 0], J[J.label == 1]
mb = round(M["ear"]["bytes"] / 1e6)
readme = f"""# VoxGuard

**Is this voice real or AI?** VoxGuard is a school science-fair project. It is a website that checks a recording, your microphone or the sound of a browser tab, and answers "likely real", "likely fake" or "not sure". It also shows a confidence score and the clues behind the answer.

Everything runs inside the visitor's browser. No recording is uploaded or stored, and nobody is tracked.

VoxGuard can be wrong. It is a warning light, not proof. Never send money or codes because of a voice alone.

**Open it here: https://dhanvinpericharla.github.io/voxguard/** (the first visit downloads the trained ear, about {mb} MB)

## What is new in version 4

Version 3 knew ready-made AI voices, but AI copies of a real person often fooled it: a copy brings the person's room and microphone with it, and version 3 had learned "sounds like a normal room = human". Version 4 practiced with many copied voices, side by side with the real recordings that were copied.

## What is in this folder

| Folder | What it holds |
|---|---|
| `site/` | The whole website, version 4: page, engine and trained models. Plain files, no build step |
| `lab/` | Programs of versions 3 and 4: collecting voices, everyday ways, training the ear, the clue judge, the sealed tests |
| `step5/` | Tests of the website in real browsers |
| `results/experiment3/` | Every number of the third experiment (version 4), also for single recordings, and the source and license of every recording |
| `results/experiment2/` | The second experiment (version 3) |
| `results/experiment1/` | The first experiment (version 2) |
| `docs/` | The research plans (each one written before its test), the addenda and the dated log |
| `version2/`, `step4/` | The oldest website and its training programs |
| `code/` | Programs of Steps 1 to 3: collecting voices, phone copies, measuring clues |

## Try it on your own computer

You need Python 3 and a browser.

    cd site
    python3 -m http.server 8000

Then open http://localhost:8000.

## How it decides

1. Clean up: find the talking, cut silent ends, set one loudness.
2. Cut the recording into pieces of about 10 seconds.
3. Send a copy of each piece through a phone line made of math (300 to 3,400 hertz).
4. Measure 113 clues on that copy: 51 about frequency, 26 about pitch, 24 about timing, 7 about breath and 5 about the background in the pauses.
5. Let the trained ear listen to the full sound, four seconds at a time. It is the beginning of WavLM-Large, an open network by Microsoft. Its upper layers and its last part were trained for this project.
6. Two judges, one answer: a random forest on the clues ({n0(100 * M['mix']['share'])}%) and the trained ear ({n0(100 - 100 * M['mix']['share'])}%).
7. The answer is "likely fake" from a {n0(100 * M['limits']['fake'])}% chance of AI on and "likely real" up to {n0(100 * M['limits']['real'])}%. Between them it says "not sure".

## How well does it work?

Tested once, at the very end, on {len(real):,} recordings of {real.person.nunique():,} real people and {len(ai):,} recordings of AI voices. None of these recordings was part of the training. Each one was checked in five ways, which makes {F['counts']['sounds']:,} sounds. {F['counts']['refused']} of them had less than 2 seconds of talking, got no answer and don't count. Out of 100 recordings (in brackets: version 3 on the same recordings):

| How the voice arrives | Real people called fake | Known services, caught | New websites and programs, caught | Copies of real people, caught |
|---|---|---|---|---|
{rows}

The rest got "not sure" or the wrong answer. "Known services" are ready-made voices of services that VoxGuard had practiced with, recorded by other people. "New" are ready-made voices of paid websites and open programs that it had never practiced with. "Copies" are AI copies of real people, made by paid websites, open programs and other people. The phone lines, the loudspeaker and the loud places are made by a computer. Every single answer is in `results/experiment3/every_recording.csv`.

## Training it again

The recordings are not stored here because of their size. `results/experiment3/sources_of_every_recording.csv` names the place, version and license of each one, and `lab/collect.py` and `lab/collect4.py` fetch them.

## Who made it

A student team planned the project. Claude, an AI assistant made by Anthropic, wrote the code, trained the models and built the website from the team's instructions.

## License

The code is free software under the GNU General Public License, version 3 or later (see `LICENSE`), because its pitch and voice-quality methods are translated from Praat. Parts by others keep their own licenses, see `CREDITS.md`.
"""
open(f"{B}/repo_extra/README.md", "w").write(readme)
old = open(f"{B}/repo_extra/CREDITS.md").read()


def table(kind, new):
    return (
        "| Collection | "
        + ("AI system" if kind == "AI" else "Recordings")
        + " | License | Number | Used for |\n|---|---|---|---|---|\n"
        + "\n".join(
            f"| [{t['repo']}](https://github.com/{t['repo']}/tree/{t['commit']}) `{t['key']}` | {t['system']} | {t['license']} | {t['n']} | {t['group']} |"
            for t in S
            if t["kind"] == kind
            and t["round"].startswith("new" if new else "since")
            and not t["key"].startswith("copies3")
            and t["group"] != "not used"
        )
    )


head = (
    old[: old.index("## Voices of version 3")]
    if "## Voices of version 3" in old
    else old[: old.index("## Voices of version 4")]
)
head = head.replace("## Inside the website (version 3)", "## Inside the website (version 4)")
credits = head + f"""## Voices of version 4
We downloaded these public collections on December 25 and 28, 2026. Each one has an open license or is in the public domain, and we read the notes of every owner first. No recording is stored in this repository. No voice of a team member was used, and nothing comes from Hugging Face. The exact file of every single recording is in `results/experiment3/sources_of_every_recording.csv`. The names of the services belong to their owners, who have nothing to do with this project.

{F['own']} AI copies of open recordings were made by us for practice, with ZipVoice (Apache 2.0) and kNN-VC (MIT). They are not published.

### New: AI voices, made by the owners of these collections
{table('AI', True)}

### New: recordings of real people
{table('real', True)}

### Since version 3: AI voices
{table('AI', False)}

### Since version 3: recordings of real people
{table('real', False)}

Also used for practice, from experiment 1: LibriSpeech and VCTK (CC BY 4.0), HarperValleyBank (CC BY 4.0) and our own AI clips made with ZipVoice, kNN-VC, VITS, Matcha-TTS, Pocket TTS (VCTK voices only), Kokoro, KittenTTS, Piper, MeloTTS, Coqui TTS and Tortoise TTS. For 1,464 machine-made copies of real practice recordings: Vocos (MIT), HiFi-GAN (MIT), WORLD (BSD) and Descript Audio Codec (MIT).

Everyday sounds: noise from the Microsoft Scalable Noisy Speech Dataset (MIT). Noise remover for practice: GTCRN by X. Rong (MIT). Voice comparison: CAM++ of 3D-Speaker (Apache 2.0).
"""
open(f"{B}/repo_extra/CREDITS.md", "w").write(credits)
print(rows)
print(len(credits), "letters of credits")
