# VoxGuard: Research Plan for Methodology Steps 4-5
Status: written BEFORE any model was trained (Fair Rule 5.1). It continues the plan for Steps 1-3 and its Addendum 1.
Drafted by an AI research assistant (Claude) from the team's written methodology and the team's Step 4-5 instructions of December 24, 2026.
The Adult Sponsor's review is still open. The team and the Adult Sponsor read it, correct it and sign it with the real date they sign.

## 1. Purpose
Step 3 showed that no single clue catches every AI voice. The best one still gets 38 of 100 rough phone clips wrong. Each AI system gives itself away in its own way, and pauses share little with pitch and frequency. So a model that combines the clues should do better, and this plan tests that.
Earlier studies set the scale: 24.7% error with six pitch and voice-quality numbers (Warren et al. 2025) and 21.4% with 36 markers (Stanek et al. 2026), both without phone audio.

## 2. Question and hypotheses (team's wording)
- Question: Can a low-cost device detect AI deepfaked voices during phone calls by combining frequency, pitch, and timing patterns that deepfakes fail to replicate?
- Hypothesis 1: combined clues detect AI voices on phone-quality audio better than any single clue group.
- Hypothesis 2: the combined model loses less accuracy on phone audio than a full-frequency model.
- Engineering goal: a public website that takes a recording or the microphone and answers "likely real", "likely fake" or "not sure", with a confidence score and the clues behind it.

## 3. Data
- Only the dataset of Steps 1-3: 2,495 clips of 126 real people and 2,346 AI clips, each in three versions (clean, ideal phone, rough phone). No team voices. No new recordings of people.
- The split stays as published: 78 training people, 17 validation people, 31 test people.
- Training uses four AI systems: ZipVoice, kNN-VC, VITS, Matcha-TTS. Pocket TTS, Kokoro and KittenTTS are never used for training or for any choice.
- Clips are cut into pieces of about 10 seconds. A leftover of 4 seconds or more is its own piece, a shorter one joins the piece before it. A recording's score is the average over its pieces.
- 436 turns from real phone calls (HarperValleyBank, 58 people) are never trained on. They only show how often a real caller is called fake. 29 of these people may be looked at during the work. The other 29 are looked at once, at the end.

## 4. Models
| Model | What it gets | Type |
|---|---|---|
| Frequency | 18 clues | random forest |
| Pitch | 11 clues | random forest, same settings |
| Timing | 12 clues | random forest, same settings |
| All clues | all 41 clues | random forest, same settings |
| Spectrogram | picture of the full sound, 0-8,000 Hz | small neural network, under 150,000 settings |

- Every model is trained twice: once on clean audio only, once on all three versions mixed. That makes ten models.
- One extra candidate for the software: the average of the All-clues model and the Spectrogram model.
- Real and AI speech weigh the same in training, and so does each AI system. A missing clue is filled with the training middle value. Loudness and clip length are not given to the models.

## 5. Choosing settings
- Settings are chosen with training and validation people only: tree size, clues tried per split, network size, training length, and random changes to the audio during training.
- To imitate a voice system that nobody has heard before, one of the four training systems at a time is left out of training and used for scoring. The score for a choice is the average error on both phone versions over these four rounds.
- The software gets the candidate with the lowest such score.
- Improvement rounds are allowed until the validation score stops getting better. Allowed changes: settings, random audio changes, and more open-license AI systems or published recordings in the TRAINING group. Not allowed: looking at test scores, moving people between groups, or using the three hold-out systems. Every round is written into the dated log.
- If training data is added, the ten planned models are still trained on the original data, so that the hypotheses are tested as planned.

## 6. Final test (once)
- When everything is fixed, all models are scored one time on the 31 test people: clean, ideal phone and rough phone, with the AI systems they know and the three they do not know. All results are reported, good or bad.
- Main score: equal error rate (EER) on recordings of 8 seconds or longer. 95% intervals come from 2,000 resamples of PEOPLE, because clips of one person are not independent. Short sentences are reported on their own.
- Hypothesis 1 is supported if the All-clues model has a lower phone error (average of ideal and rough) than each single group, and the 95% interval of its lead over the best single group does not include zero.
- Hypothesis 2 is supported if the rise in error from clean to rough phone is smaller for the All-clues model than for the Spectrogram model, both trained on clean audio, and the 95% interval of the difference does not include zero. The mixed recipe is reported beside it.
- Also reported: false alarms and misses of the software's own answers, false alarms on real phone calls, results for women and men, and time per recording.

## 7. Software
- A website. The whole analysis runs inside the visitor's browser. No recording is uploaded or stored, there is no account and no tracking.
- Same steps as the dataset: clean-up, 10-second pieces, phone line, 41 clues, models. The website's measuring code must give the same numbers as the dataset's code before it is used.
- "Likely fake" and "likely real" limits are set on validation people so that at most 10 of 100 recordings on each side get the wrong word, even for a voice system the model has not heard. Everything between is "not sure". The confidence score is adjusted on validation people so that 80% means right about 80 times out of 100.
- It refuses recordings with under 4 seconds of talking and says why.
- Tests before release: the same answers as the training code, good files, broken files, silence, music, very long and very short files, phone and laptop screens.

## 8. AI and computational tools
Claude writes the code, trains and tests the models, builds the website and drafts the reports. Python, scikit-learn, PyTorch, NumPy, Praat's published methods (GPL license), Silero VAD (MIT license). The team completes the Appendix A disclosure and must be able to explain every step.

## 9. Risk assessment
| Hazard | Who | Likelihood / severity | Control |
|---|---|---|---|
| A scam call is called "likely real" and someone trusts it | visitors | Medium / High | the page shows its error rate, says it is not proof, and advises calling back on a known number |
| A real person is called fake | visitors, callers | Medium / Medium | "not sure" zone, false alarms limited and reported |
| Private recordings leak | visitors | Low / High | audio never leaves the device; nothing is stored |
| Cloned voices are misused | corpus speakers | Low / High | the website offers only stock AI voices as examples, labelled as AI-made; no clones are posted |
| Test people leak into training | results | Low / High | groups fixed by person, checked by code before every training run |
| Wrong or invented numbers from AI help | judges, team | Medium / Medium | every number comes from saved code and data |

Overall level proposed: Low, because no person takes part. The Adult Sponsor / review committee decides.

## 10. Review needed
- Adult Sponsor review of this plan.
- Rule 8.1 counts testing a website with other people as human research. The link may be public, but asking other people to test it, or writing down their results, needs written IRB approval first (Rule 8.2). Building and testing with published recordings does not involve people.
- Step 6 (real calls) is not part of this plan.

## 11. Schedule
Plan frozen at the time recorded beside this file, then training, validation, the single final test, the website and the reports. Later changes go into a dated addendum (Rule 5.2).

## 12. Sources
Warren et al. 2025 (arXiv 2502.14726); Stanek et al. 2026 (arXiv 2610.18934); Kulangareth et al. 2024 (JMIR Biomedical Engineering 9:e56245). Dataset licenses and credits: VoxGuard sources document.
