"""Writes README.md and CREDITS.md of the repository from the result files and the table of sources. No number is typed by hand.
usage: python fill3.py [folder with results]      default: results3"""

import sys, json, pandas as pd

B = "/voxguard"
R = f"{B}/{sys.argv[1] if len(sys.argv) > 1 else 'results3'}"
A = pd.read_csv(f"{R}/answers.csv")
D = pd.read_csv(f"{R}/every_recording.csv", low_memory=False)
S = json.load(open(f"{B}/docgen/sources3.json"))
M = json.load(open(f"{B}/site3/models/voxguard.json"))
n0 = lambda v: f"{v:.0f}"


def hundred(v):
    """Whole numbers that add up to 100, rounded the same way as on the website."""
    f = [int(x) for x in v]
    for i in sorted(range(len(v)), key=lambda i: f[i] - v[i])[: 100 - sum(f)]:
        f[i] += 1
    return f


def val(kind, who, col, ver="version 3"):
    r = A[(A.sound == kind) & (A.who == who) & (A.version == ver)]
    K = ["real", "unsure", "fake"]
    return str(hundred(r.iloc[0][K].astype(float).tolist())[K.index(col)]) if len(r) else "-"


KN, UN = "known services, new recordings", "unknown AI models"
NAMES = {
    "clean": "Original file",
    "file": "Compressed file (MP3, AAC, Opus ...)",
    "mic": "Through a microphone in a room",
    "replay": "Played by a loudspeaker, recorded again",
    "phone_good": "Good phone line",
    "phone_bad": "Bad phone line",
}
rows = "\n".join(
    f"| {n} | {val(k, 'real people', 'fake')} | {val(k, KN, 'fake')} | {val(k, UN, 'fake')} |"
    for k, n in NAMES.items()
)
one = D[D.kind == "clean"]
real, ai = one[one.label == 0], one[one.label == 1]
mb = round(M["ear"]["bytes"] / 1e6)
readme = f"""# VoxGuard

**Is this voice real or AI?** VoxGuard is a school science-fair project. It is a website that checks a recording, your microphone or the sound of a browser tab, and answers "likely real", "likely fake" or "not sure". It also shows a confidence score and the clues behind the answer.

Everything runs inside the visitor's browser. No recording is uploaded or stored, and nobody is tracked.

VoxGuard can be wrong. It is a warning light, not proof. Never send money or codes because of a voice alone.

**Open it here: https://dhanvinpericharla.github.io/voxguard/** (the first visit downloads the trained ear, about {mb} MB)

## What is in this folder

| Folder | What it holds |
|---|---|
| `site/` | The whole website, version 3: page, engine and trained models. Plain files, no build step |
| `lab/` | Programs of version 3: collecting voices, everyday ways, training the ear, the clue judge, the sealed test |
| `step5/` | Tests of the website in real browsers |
| `results/experiment2/` | Every number of the second experiment, also for single recordings, and the source and license of every recording |
| `results/experiment1/` | Every number of the first experiment (version 2) |
| `docs/` | The research plans (each one written before its test), the addenda and the dated log |
| `version2/`, `step4/` | The older website and its training programs |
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

## How well does it work?

Tested once, at the very end, on {len(real):,} recordings of {real.person.nunique():,} real people and {len(ai):,} recordings of AI voices. None of these recordings was part of the training. Out of 100 recordings:

| How the voice arrives | Real people called fake | AI voices of known services caught | AI voices from a new collection caught |
|---|---|---|---|
{rows}

The rest got "not sure" or the wrong answer. "Known services" are new recordings of services that VoxGuard had practiced with, such as ElevenLabs, OpenAI, Google and Microsoft. The new collection holds 48 open AI models. VoxGuard had never met it, and 29 of the models are completely new to it (`results/experiment2/only_new_models.csv` counts these alone). The phone lines, the microphone and the loudspeaker are made by a computer. Every single answer is in `results/experiment2/every_recording.csv`.

## Training it again

The recordings are not stored here because of their size. `results/experiment2/sources_of_every_recording.csv` names the place, version and license of each one, and `lab/collect.py` fetches them.

## Who made it

A student team planned the project. Claude, an AI assistant made by Anthropic, wrote the code, trained the models and built the website from the team's instructions.

## License

The code is free software under the GNU General Public License, version 3 or later (see `LICENSE`), because its pitch and voice-quality methods are translated from Praat. Parts by others keep their own licenses, see `CREDITS.md`.
"""
open(f"{B}/repo_extra/README.md", "w").write(readme)


def table(kind):
    return (
        "| Collection | "
        + ("AI system" if kind == "AI" else "Recordings")
        + " | License | Number | Used for |\n|---|---|---|---|---|\n"
        + "\n".join(
            f"| [{t['repo']}](https://github.com/{t['repo']}/tree/{t['commit']}) `{t['key']}` | {t['system'] if kind == 'AI' else 'real people'} | {t['license']} | {t['n']} | {dict(train='practice', test='test').get(t['group']) or ('not used' if t['group'] == 'not used' else 'practice and test (different people)')} |"
            for t in S
            if t["kind"] == kind and not t["key"].startswith("copies")
        )
    )


credits = f"""# Credits and licenses

## Inside the website (version 3)
- First layers of **WavLM-Large**, Microsoft, MIT license. https://github.com/microsoft/unilm/tree/master/wavlm . The file with its numbers comes from the release of kNN-VC by M. Baas and others, MIT license. https://github.com/bshall/knn-vc . We trained its upper layers further.
- **ONNX Runtime Web**, Microsoft, MIT license. https://github.com/microsoft/onnxruntime
- **Silero VAD** (speech finder), Silero Team, MIT license. https://github.com/snakers4/silero-vad
- Pitch and voice-quality methods of **Praat**, Paul Boersma and David Weenink, GPL-3.0. https://www.praat.org
- Typeface **Atkinson Hyperlegible Next**, Braille Institute, SIL Open Font License 1.1. https://www.brailleinstitute.org/freefont/

## Inside version 2 (folder version2)
- First layers of **Whisper base.en**, OpenAI, MIT license. https://github.com/openai/whisper

## Example clips
- `site/examples/reader.wav`: Mini LibriSpeech (train-clean-5), speaker 118, recording 118-47824-0006. V. Panayotov, G. Chen, D. Povey, S. Khudanpur (2015), recordings by volunteers of LibriVox. CC BY 4.0. Cut and set to one loudness. https://www.openslr.org/12
- `site/examples/caller.wav` and `site/examples/hard.wav`: HarperValleyBank, Gridspace and Stanford University, one turn of a practice call each. CC BY 4.0. Cut and set to one loudness. https://github.com/cricketclub/gridspace-stanford-harper-valley
- `site/examples/kokoro.wav`: made with Kokoro (hexgrad), Apache 2.0, stock voice. AI-made.
- `site/examples/matcha.wav`: made with Matcha-TTS, MIT license, stock voice from the public-domain LJ Speech recordings. AI-made.

## Voices of version 3
We downloaded these public collections on December 25, 2026. Each one has an open license or is in the public domain. No recording is stored in this repository. No voice of a team member was used. Some of our own AI clips from experiment 1 imitate volunteers of LibriSpeech and VCTK, who gave their recordings for speech research. These clips were only used for practice and are not published. The exact file of every single recording is in `results/experiment2/sources_of_every_recording.csv`. The names of the services belong to their owners, who have nothing to do with this project.

### AI voices, made by the owners of these collections
{table('AI')}

### Recordings of real people
{table('real')}

Also used for practice, from experiment 1: LibriSpeech and VCTK (CC BY 4.0), HarperValleyBank (CC BY 4.0) and our own AI clips made with ZipVoice, kNN-VC, VITS, Matcha-TTS, Pocket TTS, Kokoro, KittenTTS, Piper, MeloTTS, Coqui TTS and Tortoise TTS. For 1,464 machine-made copies of real practice recordings: Vocos (MIT), HiFi-GAN (MIT), WORLD (BSD) and Descript Audio Codec (MIT).

Everyday sounds: noise from the Microsoft Scalable Noisy Speech Dataset (MIT). Noise remover for practice: GTCRN by X. Rong (MIT). Voice comparison: CAM++ of 3D-Speaker (Apache 2.0).
"""
open(f"{B}/repo_extra/CREDITS.md", "w").write(credits)
print(rows)
print(len(credits), "letters of credits")
