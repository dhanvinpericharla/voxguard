# VoxGuard: dated log of Steps 4 and 5
Times are Eastern time, taken from the computer's clock. Rule 5.4: written while the work was done.

## December 24, 2026
- 13:46  Research plan for Steps 4-5 frozen. No model existed yet.
- 13:51-14:06  The measuring code of Step 3 was written again in JavaScript, so that a web browser can run it (sound mathematics, pitch and voice quality after Praat's published methods, speech finder, phone line, clean-up).
- 13:55-14:03  Check 1: 180 sound files measured with both programs. All 41 clues agree; the largest leftover difference is 1.2% of the usual spread of one clue. Check 2: 44 original recordings through the whole chain; same lengths, clue correlations 0.998 or better in the middle case.
  Problem: the "clearness" clue was slightly off. Cause: a shortcut in our copy of the method. Fix: shortcut removed.
- 14:09  All clips cut into pieces of about 10 seconds (9,343 pieces per version, 436 real-call pieces).
  Problem: the first run stopped on long clips under 5 seconds. Fix: extra cuts only for clips of 5 seconds or more.
- 14:14-14:20  Sound pictures (spectrograms) made for all clips.
- 14:20  First look with training and validation people only: small forests hardly recognise an AI system that was left out of training (error 48 to 55 of 100 for all 41 clues). Four AI systems are too few to learn "AI" in general. Decision: improvement round 1 adds more open AI voices to the training group, as the plan allows.
- 14:25  Speed test of the spectrogram network: about 0.8 seconds per learning step on this small computer.
- 14:27-17:32  Improvement round 1 (the end time was first written as 15:50; corrected at 17:50 from the file times): extra AI voices for training and validation people's sentences: Piper (five single voices from public-domain recordings and a 904-voice model), MeloTTS, Matcha-TTS with another sound generator, FreeVC voice conversion, and real recordings re-made by six sound generators (for the network only). Not used because of license doubts: Piper arctic and aru, Inflect, Supertonic, Microsoft AEC recordings.
  Problem: two sound makers were very slow. Fix: they get random stretches of 5.5 seconds.
- 14:33  Improvement round 2 prepared: every training sound also as a laptop microphone in a room would hear it, straight from the talker or from a call on a small loudspeaker. The room is drawn from the sentence, never from the real/AI label.
- 14:36-14:58  Website written: engine, worker, page, strip chart, microphone. Tested with a stand-in model: 37 of 37 checks passed (11 kinds of files, silent, broken, too short, 12 minutes long, microphone, five screen sizes, nothing sent out).
  Problem: a script that redraws the small pictures deleted four of five steps on its second run. Fix: it now rewrites the whole list.
- 14:59  Scoring rules and the final-test script written before any test person was scored.
- 15:01  First comparison of software forests written. Result later the same afternoon (training and validation people, one AI system and its relatives left out): with phone quality all 41 clues together are wrong 53 to 54 times out of 100 for an unheard AI system. That is guessing. The settings of the forest hardly change it.
- 15:18  Every training and validation sound saved the way the website will see it (good recording, damaged phone call, laptop microphone).
- 15:20-16:30  Small sound-picture networks trained from zero, phone line only. Known AI systems: 0 to 32 errors of 100. Unheard systems: 41 to 56. Same problem as the forests: with four AI systems a network learns those four, not "AI".
- 15:52-16:37  Improvement round 3: does a network that already knows speech give a better start? Tested with a simple weighted sum on top, 900 training pieces: HuBERT (MIT license), Whisper tiny and base (MIT), a speaker network (Apache 2.0). Best and cheapest: the second inner block of Whisper base. Unheard systems 33.6 errors of 100 on phone sound, known systems 17.9.
- 16:37  Same test on clean sound with all tones up to 8,000 Hz: unheard 26.7, known 6.6. The high tones that a phone line cuts off carry much of the evidence. Decision: in the software the clue judge measures on the phone line as planned, and the "trained ear" listens to the full sound.
- 16:55  The first two blocks of Whisper base.en rebuilt in our own code for the web browser (C, compiled to WebAssembly, 12.5 KB). Answers differ from the original network by 0.02%; with numbers stored in 8 bits by 1%.
- 16:59-17:28  All training and validation sounds shown to those two blocks in five versions: clean, saved as a web file (MP3, AAC, Opus), laptop microphone, good phone, damaged phone.
- 17:31  Weighted sum on top, only the AI systems of Steps 1-3. Unheard systems: clean 26.0, web 28.3, laptop 30.3, good phone 26.5, damaged phone 36.5 errors of 100. Known: 4.2, 5.8, 12.3, 8.8, 16.7.
- 17:43  The same with the extra voices of round 1 in training. Unheard: clean 20.4, web 21.9, laptop 27.6, good phone 21.0, damaged phone 29.2. More kinds of AI voices in training help with kinds that were never heard. Exception: when the whole VITS family is left out (VITS, Piper, MeloTTS, FreeVC), its voices are missed almost half of the time.
- 17:47  Improvement round 4 starts: the two Whisper blocks themselves go on learning from our training sounds (fine-tuning).
- 17:58  Forest settings chosen: smallest leaf 30 pieces, 15% of the clues per question. Eight settings were compared; the average error for unheard AI systems on phone sound went from 50.3 to 48.4 of 100, so the setting hardly matters.
- 17:59  The eight planned forests trained (3,049 clean pieces, or 9,147 pieces for the mixed recipe). Test people were not touched.
- 17:47-18:21  Improvement round 4, fine-tuning: two tries, stopped. After 750 steps the known systems were heard worse than before (kNN-VC 15 instead of 10, VITS 18 instead of 11 errors of 100 on clean sound) and the unheard one only slightly better (14 instead of 17). This computer is too small for the many steps that fine-tuning needs. Decision: the Whisper blocks stay as they are, only the last step (a weighted sum) is trained.
- 18:11  First round of the planned spectrogram model without ZipVoice: 14 errors of 100 on clean sound, but 50 on phone sound. So a picture of the full sound can catch an unheard system, and the phone line takes that away.
- 18:19  Nine ways to add up the inner numbers compared (weighted sum, twins as pairs, and others). None beats the plain weighted sum.
- 18:15  Improvement round 5: 600 more re-made voices from four fast sound generators (HiFi-GAN v2 and v3, Vocos 22 and 24 kHz), and a new version of every second sentence: after a noise remover (GTCRN, MIT license), as phones and meeting programs use them. It is applied to real and AI voices alike.
- 18:24  Improvement round 6: 106 more real people for the training group (768 recordings from the LibriSpeech parts dev-clean, dev-other and test-other, CC BY 4.0). Every file was compared with a second independent copy. 346 of the recordings also get a re-made AI twin.
- 19:01  What rounds 1, 5 and 6 brought, measured with a weighted sum on Whisper's second block (errors of 100, average of five kinds of recordings):
  without extra voices: unheard 29, known 13. With extra voice systems: unheard 23, known 10. With 106 more people as well: unheard 22.6, known 9.1.
  Re-made voices made it worse (VITS unheard 36 without them, 44 to 46 with them). Decision: they get no weight. New voice systems help, copies of real recordings do not.
- 18:39-19:38  Improvement round 7: eleven more kinds of computer voices for the training group. Eight single voices from the open Coqui project (Glow-TTS, SpeedySpeech, FastPitch, OverFlow, Neural HMM, three Tacotron voices), the voice cloner Tortoise, and two old talking programs (Flite, eSpeak NG).
  Problems: some model files pointed to folders of their makers; fixed by hand. Two sentences were too short for one system; left out. Tortoise needs about 40 seconds for a 3-second sentence, so it speaks only short sentences.
- 19:07  First complete chain with real models (version 0): clue judge, trained ear, weights, limits, export to the website. Files that the page had to open or refuse: all 37 browser tests passed.
  First look at 228 turns of 29 real callers: 1% called fake, 17% not sure, 82% real.
  The clue judge gets only 4% of the weight, because its clues hardly recognise AI systems it never met. Next step: teach it with the extra voices too.
- 19:50  Problem: the speech recognizer checked the 564 new clips and understood nothing in two of the eleven voices (SpeedySpeech and Neural HMM, 100% wrong words). Cause: we had paired them with a sound generator (UnivNet) that expects a different kind of picture. Fix: both voices made again with HiFi-GAN and checked again. Without this check, noise would have been called "AI voice" in training.
- 20:27  The clue judge learns from all extra voices and people too (24 kinds of AI voices, 184 people). Errors of 100 for an AI system it never met: 35 instead of 50. For the four systems of Steps 1-3: 27 instead of 19, because it now has to share its attention.
- 20:35  The ear with all voices: unheard 21.7, known 11.7.
- 20:38  Both judges joined. The clue judge adds nothing that the ear does not already hear: a fitted weight would be zero. A share of up to 20% costs nothing either (unheard 22.0 with 0%, 22.3 with 20%; known 11.8 and 11.7).
  Decision: the clue judge gets 20%. The project is about clues that people can understand, so they should have a say as long as they do no harm.
- 20:40  Improvement round 9: the weighted sum may read all three layers of the network, not only the last one. Unheard 20.1 instead of 21.7, known 8.0 instead of 11.7. It costs no extra computing time, because the lower layers are computed anyway. Kept.
- 20:12  Improvement round 8 started: 64 small detectors that look at every moment on their own, so that a short event is not washed out by the average. First results at 20:55: ZipVoice left out 25 instead of 28 errors of 100, kNN-VC left out the same as before.
- 21:16  Test of a bigger version of the detectors that reads all three layers: worse with an unheard system (29 instead of 24 errors of 100 for ZipVoice, on half of the data). It learned the known systems by heart. Dropped; the detectors keep reading the last layer only.
- 21:18  All five rounds of the detectors done: unheard 19.0, known 6.4. Joined with the weighted sum over three layers, half and half: unheard 18.1, known 6.0. That is the best ear so far (before rounds 8 and 9: 21.7 and 11.7). Good recordings: 1 error of 100 for known systems, 10 for unheard ones.
- 21:17  Publishing: the GitHub connection may not create a new repository, and the web host takes files only from there. The team was asked to create an empty repository (10 seconds of work).
- 21:20  A second team of detectors starts with another lottery. Averages of several training runs are usually steadier than one.
- 21:33  The second team of detectors (128 instead of 64, other lottery) is no better: ZipVoice left out 26 errors of 100 alone and 23.8 together with the rest, against 23.0 without it. Dropped. The validation error has stopped falling, so the improvement rounds end here, as the plan says.
- 21:34  Final ear of the software: half weighted sum over three layers, half the 64 detectors of round 8.
- 21:34  The clues of the test people's recordings are being measured. No model looks at them yet.
- 21:35  Clue judge trained again with the same tree settings as the planned forests (smallest leaf 30). The file is three times smaller and the page loads faster; the errors change by less than one point.
- 21:36  Clue judge's share, looked up in steps of 5%. Cost in points of error (unheard, known): 10% costs 0.0 and 0.3, 15% costs 0.5 and 0.7, 20% costs 0.8 and 0.9. Rule: the largest share that costs less than half a point in both columns. Decision: 10%. This replaces the 20% of 20:38, which was found with the older and weaker ear.
- 21:40  Website against training code with the final model: 60 validation recordings, 90 pieces. Same number of pieces every time, same word for 57, the other three lie close to a limit. The chance of AI differs by 1 point in the middle case and by 8 at most.
- 21:43  Settings of the planned spectrogram model compared in two rounds (ZipVoice and kNN-VC left out, 1,200 learning steps each). Phone error on the left-out system: 45.8 of 100 with random changes of microphone colour and hiss, 47.8 without. Decision: with random changes, and 2,500 steps for the two final models, because the training error was still falling after 1,200.
- 21:44  The planned candidates for the software side by side, in the two rounds without ZipVoice and without kNN-VC (phone error, validation people): All clues 48.4, Spectrogram 45.5, average of both 46.0, the two judges 27.0. The software keeps the two judges.
- 21:45  Addendum to the plan frozen. Everything about the models is decided. The test people have not been opened.
- 22:06  First final spectrogram model (mixed sound) trained. 22:06-22:10  All 41 browser tests passed with the final model: 11 kinds of files, 10 kinds of bad files, a 12-minute file, the microphone, five screen sizes, nothing sent out, no program errors.
  Note for honesty: the browser test also pressed the four example buttons, so four test recordings were heard by the software a few minutes before the final test. The models were frozen at 21:45, and nothing was changed because of it. One of the four was wrong: the Kokoro voice, a new kind of AI, was called "likely real".
- 22:12  Second final spectrogram model (clean sound) trained. All ten planned models are ready.
- 22:13  Rehearsal of the final test with the 17 validation people and the known AI systems. The scripts work. 22:16  Rehearsal of the software test with 114 validation recordings. It works too.
- 22:17  Fingerprints (SHA-256) of all models, of the website's engine and of the test programs saved in docs/06_Fingerprints_before_the_test.txt. Now the test people are opened.
- 22:17-22:19  FINAL TEST of the ten planned models on the 31 test people. It ran once.
  Phone error (average of good and bad phone line, models trained on mixed sound, all seven AI systems): All clues 36.8, timing 36.3, pitch 41.4, frequency 48.9, Spectrogram 23.6 of 100.
  Hypothesis 1 is NOT supported: all clues together are not better than timing alone (difference -0.6, 95% interval -6.9 to 6.3). With known AI systems only, all clues lead by 5.0 (-0.1 to 9.2). With hidden systems the clue models guess.
  Hypothesis 2 is supported: from clean sound to a bad phone line the error of the Spectrogram model rises by 36.4 points more (27.7 to 45.1). But the Spectrogram model still makes fewer mistakes in every comparison.
- 22:19  FINAL TEST of the software itself started.
- 22:20-22:23  The website goes online in the team's own GitHub repository (https://github.com/dhanvinpericharla/voxguard, public, no names inside) with GitHub's free hosting: https://dhanvinpericharla.github.io/voxguard/. A small workflow unpacks every upload and publishes the folder "site".
- 22:27  Test in a second browser engine: WebKit, the engine inside Safari and every iPhone browser. 23 of 23 checks passed: the page and the models load, the four examples run, 11 kinds of files open, 6 kinds of bad files are explained, no program errors.
- 22:29  CORRECTION of the note of 22:06. The Kokoro example is not called "likely real". Chrome, WebKit and the test program all give the same answer: "not sure" (36% AI). The browser test had read the page too early and saw the answer of the clip before. The test program now waits for the right answer. The models were not involved.
- 22:30  The same 23 checks in Firefox 162: all passed, with the same answers. So the page works in the three browser engines that exist: Chrome and Edge, Firefox, Safari and iPhone.
- 22:31-22:34  Microphone tested in Firefox and WebKit too. Problem: without a working sound card the page waited forever at "Listening: 0 seconds". Fix: after five seconds without sound the page says so. The page also wakes up the sound system of phones, plays sound when an iPhone's silent switch is on, and tells people with very old browsers which version they need. Only the page changed, not the engine and not the models.
- 23:04  FINAL TEST of the software is done (45 minutes). It ran once, with the website's own program files: 2,676 recordings (892 in three versions) and 208 turns of the 29 callers that nobody had looked at. 54 recordings and 56 turns had less than 4 seconds of talking and were refused.
  Answers, out of 100 (likely real / not sure / likely fake):
  Good recording: real people 88/10/2, known AI systems 1/6/93, new AI systems 5/15/80.
  Good phone line: real people 79/14/7, known 2/7/91, new 10/25/65.
  Bad phone line: real people 65/22/13, known 4/18/78, new 25/36/39.
  Equal error rate, all seven systems: 6.5, 12.8 and 23.2 of 100. Known systems 4.7, 8.3, 17.4. New systems 7.5, 15.5, 32.3.
  Real phone calls: 152 turns of 28 people, 135 "likely real", 17 "not sure", none "likely fake".
  Two of the 28 test people caused 70 of the 97 false alarms.
  For comparison: the planned spectrogram model is better on good recordings (4.3 against 6.5), the software is better on phone lines (12.8 against 16.8 and 23.2 against 30.4).
  Nothing in the model was changed after this test.
- 23:06  The numbers were put on the website (step5/score_page.py) and into the section "What it can't do".
- 23:07-23:10  All browser tests once more with the finished page: Chrome 41 of 41, Firefox 23 of 23, WebKit 23 of 23.
- 23:11-23:13  Second upload. The page with the results is online and was checked in a separate browser.
- 23:12  The page now reloads itself when a newer version of the website arrives, as long as nobody is using it.
- 23:16  CORRECTION of the note of 22:17. "Fewer mistakes in every comparison" is true for recordings of 8 seconds or longer. For short sentences of hidden AI systems on a bad phone line, all clues together did better than the Spectrogram model (36.7 against 44.3 errors of 100).
- 23:17  Independent recount with new code that shares nothing with the scoring programs: all shares of "likely real", "not sure" and "likely fake" agree within 0.04 points, all 90 error rates of the planned models and all 9 of the software within 0.2 points. No person is in two groups. Every training program refuses to start if a test person or a hidden AI system is in its data.
- 23:20  Offline test (step5/offline_test.mjs): without internet the page still opens and checks a recording. A new version replaces the old one by itself, but not while somebody is reading a result.
