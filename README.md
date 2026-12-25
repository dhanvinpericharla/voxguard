# VoxGuard

**Is this voice real or AI?** VoxGuard is a school science-fair project. It is a website that checks a recording, or your microphone, and answers "likely real", "likely fake" or "not sure". It also shows a confidence score and the clues behind the answer.

Everything runs inside the visitor's browser. No recording is uploaded or stored, and nobody is tracked.

VoxGuard can be wrong. It is a warning light, not proof. Never send money or codes because of a voice alone.

**Open it here: https://dhanvinpericharla.github.io/voxguard/**

## What is in this folder

| Folder | What it holds |
|---|---|
| `site/` | The whole website: page, engine and trained models. Plain files, no build step |
| `step4/` | Programs that prepared the sounds, trained the models and tested them |
| `step5/` | Tests of the website in a real browser |
| `code/` | Programs of Steps 1 to 3: collecting voices, phone copies, measuring 41 clues |
| `results/` | Every number of the final test, also for single recordings |
| `docs/` | The research plan (written before training), its addendum and the dated log |

## Try it on your own computer

You need Python 3 and a browser.

    cd site
    python3 -m http.server 8000

Then open http://localhost:8000.

## How it decides

1. Clean up: find the talking, cut silent ends, set one loudness.
2. Cut the recording into pieces of about 10 seconds.
3. Send a copy of each piece through a phone line made of math (300 to 3,400 hertz).
4. Measure 41 clues on that copy: 18 about frequency, 11 about pitch and voice quality, 12 about timing.
5. Let the trained ear look at a picture of the full sound. It starts with the first layers of OpenAI's Whisper (base.en). The last part was trained for this project.
6. Two judges, one answer: a random forest on the clues, and the trained ear.

## How well does it work?

Tested once, at the very end, on 2,622 recordings of 28 people who were never part of the training. Out of 100 recordings:

| Kind of recording | Real people called fake | Known kinds of AI voices caught | New kinds of AI voices caught |
|---|---|---|---|
| Good recording | 2 | 93 | 80 |
| Good phone line | 7 | 91 | 65 |
| Bad phone line | 13 | 78 | 39 |

The rest got "not sure" or the wrong answer. Of 152 turns from real phone calls none was called fake. Every single answer is in `results/`.

## Training it again

The training programs need the sound files of Steps 1 to 3. They are not stored here because of their size. `docs/` says where every recording came from.

## Who made it

A student team planned the project. Claude, an AI assistant made by Anthropic, wrote the code, trained the models and built the website from the team's instructions.

## License

The code is free software under the GNU General Public License, version 3 or later (see `LICENSE`), because its pitch and voice-quality methods are translated from Praat. Parts by others keep their own licenses, see `CREDITS.md`.
