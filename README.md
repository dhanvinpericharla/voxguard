# VoxGuard

**Is this voice real or AI?** VoxGuard is a school science-fair project. It is a website that checks a recording, your microphone or the sound of a browser tab, and answers "likely real", "likely fake" or "not sure". It also shows a confidence score and the clues behind the answer.

Everything runs inside the visitor's browser. No recording is uploaded or stored, and nobody is tracked.

VoxGuard can be wrong. It is a warning light, not proof. Never send money or codes because of a voice alone.

**Open it here: https://dhanvinpericharla.github.io/voxguard/** (the first visit downloads the trained ear, about 71 MB)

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
6. Two judges, one answer: a random forest on the clues (10%) and the trained ear (90%).

## How well does it work?

Tested once, at the very end, on 752 recordings of 560 real people and 756 recordings of AI voices. None of these recordings was part of the training. Out of 100 recordings:

| How the voice arrives | Real people called fake | AI voices of known services caught | AI voices from a new collection caught |
|---|---|---|---|
| Original file | 1 | 97 | 99 |
| Compressed file (MP3, AAC, Opus ...) | 2 | 95 | 99 |
| Through a microphone in a room | 4 | 90 | 97 |
| Played by a loudspeaker, recorded again | 6 | 92 | 94 |
| Good phone line | 2 | 96 | 100 |
| Bad phone line | 8 | 91 | 94 |

The rest got "not sure" or the wrong answer. "Known services" are new recordings of services that VoxGuard had practiced with, such as ElevenLabs, OpenAI, Google and Microsoft. The new collection holds 48 open AI models. VoxGuard had never met it, and 29 of the models are completely new to it (`results/experiment2/only_new_models.csv` counts these alone). The phone lines, the microphone and the loudspeaker are made by a computer. Every single answer is in `results/experiment2/every_recording.csv`.

## Training it again

The recordings are not stored here because of their size. `results/experiment2/sources_of_every_recording.csv` names the place, version and license of each one, and `lab/collect.py` fetches them.

## Who made it

A student team planned the project. Claude, an AI assistant made by Anthropic, wrote the code, trained the models and built the website from the team's instructions.

## License

The code is free software under the GNU General Public License, version 3 or later (see `LICENSE`), because its pitch and voice-quality methods are translated from Praat. Parts by others keep their own licenses, see `CREDITS.md`.
