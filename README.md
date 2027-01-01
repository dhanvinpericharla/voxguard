# SoundJudge

**Is this voice real or AI?** SoundJudge is a school science-fair project. It is a website that checks a recording, your microphone or the sound of a browser tab, and answers "likely real", "likely fake" or "not sure". It also shows a confidence score and the clues behind the answer.

Everything runs inside the visitor's browser. No recording is uploaded or stored, and nobody is tracked.

SoundJudge can be wrong. It is a warning light, not proof. Never send money or codes because of a voice alone.

Until January 1, 2027, this project was called VoxGuard. The research plans, the log and the older programs keep that name, because they are dated or belong to the tested version.

**Open it here: https://dhanvinpericharla.github.io/soundjudge/** (the first visit downloads the trained ear, about 71 MB)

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
4. Measure 4 kinds of voice clues on that copy: frequency, pitch, timing and breath. As an extra check, measure the background in the pauses. `site/words.js` lists every single measurement.
5. Let the trained ear listen to the full sound, four seconds at a time. It is the beginning of WavLM-Large, an open network by Microsoft. Its upper layers and its last part were trained for this project.
6. Two judges, one answer: a random forest on the clues (10%) and the trained ear (90%).
7. The answer is "likely fake" from a 60% chance of AI on and "likely real" up to 25%. Between them it says "not sure".

## How well does it work?

Tested once, at the very end, on 344 recordings of 230 real people and 485 recordings of AI voices. None of these recordings was part of the training. Each one was checked in five ways, which makes 4,145 sounds. 300 of them had less than 2 seconds of talking, got no answer and don't count. Out of 100 recordings (in brackets: version 3 on the same recordings):

| How the voice arrives | Real people called fake | Known services, caught | New websites and programs, caught | Copies of real people, caught |
|---|---|---|---|---|
| Original file | 1 (3) | 96 (92) | 93 (90) | 87 (62) |
| Good phone line | 4 (4) | 93 (87) | 90 (85) | 86 (71) |
| Bad phone line | 7 (7) | 85 (82) | 75 (79) | 71 (77) |
| Played by a loudspeaker, recorded again | 3 (6) | 84 (82) | 83 (80) | 65 (63) |
| In a loud place | 5 (6) | 80 (73) | 70 (71) | 64 (52) |

The rest got "not sure" or the wrong answer. "Known services" are ready-made voices of services that SoundJudge had practiced with, recorded by other people. "New" are ready-made voices of paid websites and open programs that it had never practiced with. "Copies" are AI copies of real people, made by paid websites, open programs and other people. The phone lines, the loudspeaker and the loud places are made by a computer. Every single answer is in `results/experiment3/every_recording.csv`.

## Training it again

The recordings are not stored here because of their size. `results/experiment3/sources_of_every_recording.csv` names the place, version and license of each one, and `lab/collect.py` and `lab/collect4.py` fetch them.

## Who made it

A student team planned the project. Claude, an AI assistant made by Anthropic, wrote the code, trained the models and built the website from the team's instructions.

## License

The code is free software under the GNU General Public License, version 3 or later (see `LICENSE`), because its pitch and voice-quality methods are translated from Praat. Parts by others keep their own licenses, see `CREDITS.md`.
