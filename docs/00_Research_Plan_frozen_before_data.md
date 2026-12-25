# VoxGuard: Research Plan for Methodology Steps 1-3

Status: written BEFORE any audio was downloaded or generated (Fair Rule 5.1).
Drafted by an AI research assistant (Claude) from the team's own written question, objective, hypotheses and seven-step methodology.
The team and the Adult Sponsor still have to read it, correct it and sign it with the real date they sign.

## 1. Project overview
- Title: VoxGuard: An AI-Powered Edge Device for Real-Time Voice Clone Detection in Phone Calls
- Students, school, Adult Sponsor: [team to fill in]
- This plan covers only Steps 1-3 (collect audio, make phone-quality copies, measure the clues). Steps 4-7 are not started.

## 2. Background and rationale
Earlier studies tested pitch, pauses or breath one at a time, mostly on clean recordings. The team found little work that tests them together on phone-quality audio.
Key sources: Warren et al. 2025 (pitch, jitter, shimmer); Kulangareth et al. 2024 (pauses); Layton et al. 2024 (breath); Sukhdeve et al. 2026 (first formant under phone codecs).

## 3. Question, objective, hypothesis (team's wording)
- Question: Can a low-cost device detect AI deepfaked voices during phone calls by combining frequency, pitch, and timing patterns that deepfakes fail to replicate?
- What Steps 1-3 must answer: which clues differ between real and AI speech, and which of those differences are still there after the audio has been through a phone line?

## 4. Methods

### 4.1 Real speech (public research corpora, no new recordings of people)
| Code | Source | Use | License |
|---|---|---|---|
| L | LibriSpeech test-clean + Mini LibriSpeech train-clean-5 (68 speakers) | multi-sentence passages | CC BY 4.0; underlying LibriVox audio is public domain |
| V | CSTR VCTK 0.92 (up to 110 speakers), recorded for the "Voice Cloning Toolkit" | short studio sentences | CC BY 4.0 |
| H | Gridspace-Stanford Harper Valley (59 speakers) | REAL phone calls; checks that our phone simulation looks like a real line. Never cloned. | CC BY 4.0 |

### 4.2 AI speech (generated for this project; always labelled synthetic, Rule 4.5)
- Several open voice generators from different technical families: text-to-speech cloning, voice conversion, multi-speaker text-to-speech, and modern fixed-voice text-to-speech.
- A generator is used only if its code AND weights license allow this use. If its terms demand consent for cloning, it may only clone VCTK speakers (recorded for a voice cloning toolkit).
- Every AI clip says the same words as a real clip, so differences cannot come from the text. Cloned voices use a different recording of the same speaker as the reference.
- Each AI clip is checked with speech recognition. Clips whose word error rate is above 25% are thrown out as failed syntheses.

### 4.3 Three versions of every clip
1. clean: 16 kHz, same loudness, same silence trimming for both classes.
2. phone_ideal: 300-3,400 Hz, 8 kHz, G.711 mu-law (the team's definition).
3. phone_real: phone_ideal plus things that happen on calls: background noise (5-25 dB signal-to-noise ratio), packet loss in bursts (0-5%) with concealment, buffering stalls, and a mobile speech codec on about half the clips.
Damage settings are drawn at random WITHOUT looking at the real/AI label and saved for every clip.
A smaller set gets each kind of damage alone, to see which damage breaks which clue.

### 4.4 Clues
- Frequency: energy in bands, spectral shape, first formant (F1) statistics.
- Pitch: average, variation, jitter, shimmer, harmonics-to-noise ratio.
- Timing: the five pause features of Kulangareth et al. (micropause 0.1-0.5 s, macropause 0.5 s or more), pause lengths, breaths per minute, breath length.
- Same settings for real and AI and for clean and phone audio.

### 4.5 Checking the measuring code
- Synthetic signals with known pitch, jitter, shimmer, formants and pauses.
- A second, independent pitch program.
- Published word alignments as the answer key for pauses.
- Spectrogram inspection of a random sample of detected breaths.

## 5. AI and computational tools
Claude (planning, code, analysis, drafting). Open voice generators (to make the synthetic class). Praat/Parselmouth, NumPy, SciPy, pandas. Team will complete the Appendix A disclosure.

## 6. Analysis fixed in advance
- Unit: clip. Confidence intervals resample SPEAKERS, not clips, because clips from one person are not independent.
- For each clue: AUC (0.5 = useless, 1.0 = perfect), Cliff's delta, Mann-Whitney test with Benjamini-Hochberg correction. Single-clue error rate (EER) at the best threshold. No classifier is trained in Steps 1-3.
- "Clear pattern": AUC at least 0.60 (either direction), corrected q < 0.01, and the same direction in at least two thirds of the generators.
- "Survives the phone line": on phone audio the clue keeps the same direction, its 95% interval excludes 0.5, and it keeps at least half of its clean separation (AUC distance from 0.5).
- Everything measured is reported, including clues that fail.
- Audit for shortcuts that would fool a model (loudness, clip length, silence at the ends, background level).

## 7. Risk assessment
| Hazard | Who | Likelihood / severity | Control |
|---|---|---|---|
| Cloned voices misused to impersonate someone | corpus speakers | Low / High | corpora made for this use; no names; files labelled synthetic; no public posting of clones |
| Privacy | corpus speakers | Low / Medium | speaker numbers only |
| Wrong or invented results from AI help | judges, team | Medium / Medium | every number comes from saved code and data; citations opened and checked |
| Physical hazards | team | none | computer work only |
Overall level proposed: Low. The Adult Sponsor / review committee decides.

## 8. Review needed
- Steps 1-3 as done here: public data only, no contact with people.
- NOT started and NOT covered: recording or cloning team members' voices, and test calls. Rule 8.1 counts studies where the student is the participant, so written IRB approval (and parent permission for anyone under 18) must come first (Rules 8.2, 8.3).

## 9. Schedule
Plan frozen, then data collection, on the timestamp recorded beside this file. Changes go into a dated addendum (Rule 5.2).

## 10. Size
Minimum 1,000 real and 1,000 AI clips; target 2,500 or more of each, limited by computing time.
Speakers and at least two generators are set aside so Step 4 can test on voices and generators it never saw.
