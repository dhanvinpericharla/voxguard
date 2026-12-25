# VoxGuard: Research Plan for Experiment 2
Written on December 25, 2026, 9:37 AM Eastern time, BEFORE the new test recordings were opened (Fair Rules 5.1 and 5.2). The plans of December 23 and 24 and all results of experiment 1 stay as they are.
Drafted by Claude for the team. The team and the Adult Sponsor still have to read it. Sign it with the real date.

## 1. Why a second experiment
The team tried version 2 of the website with its own deepfake voices and real voices, and it failed. We looked for the reason (log, December 25, 00:25): version 2 had learned from 24 older or smaller AI systems. Of 84 voices from ElevenLabs, a popular service, it called 74 "likely real". It also refused every recording with less than 4 seconds of talking.
Experiment 1 also gave a clear answer to Hypothesis 1: not supported. We do not change that result and we do not count it again. This is a new experiment with new data, new people, new AI systems and new clues.

## 2. Question
Can software that listens to a phone call flag AI voices by combining frequency, pitch, timing, breath and background clues with a trained ear? And which clues still work after the phone line?

## 3. Hypotheses
- H1 (the same sentence as before): On phone-quality sound, all clue groups together find AI voices better than the best single clue group.
  Groups: frequency (51 clues), pitch (26), timing (24), breath (7), background (5). Every group and the combination get the same kind of small classifier and the same training recordings. Measure: equal error rate, average of the good and the bad phone line. Supported if the lead of "all clues" over the best single group is above zero and its 95% interval does not touch zero. What we expect: in our checks inside the practice material the lead was small, about 2 points, so this can go either way.
- H1b: The finished software (all clues and the trained ear) makes fewer errors on phone sound than the best single clue group. Same measure and same rule.
- H3: Version 3 makes fewer errors than version 2 on the same recordings, in each of these: original file, good phone line, bad phone line. Same rule, for every one of the three. Only recordings with at least 4 seconds of talking count here, because version 2 refuses shorter ones.
H2 (losing less through the phone line than a full-frequency model) was supported in experiment 1 and is not tested again. We report how much every group and the software lose.

## 4. Data
Every recording has an open license. The place, version and license of each one is in the tables that belong to this experiment. No team member's voice was used. No copied voice will be published. Everything that is AI-made is labeled as AI.
- Training: 8,633 recordings of 62 AI systems and services, 2,865 real recordings that were rebuilt by a machine and count as AI, and 9,125 recordings of 2,887 real people. The ear practiced with about 29,200 pieces of 2 to 4 seconds in 4,036 steps. The clue judges learned from 13,169 pieces of up to 10 seconds. The people of experiment 1 may be used for training now, because that experiment is over.
- Test, AI voices: 760 recordings from 13 collections that were not used for training (at most 60 of each collection, drawn from their names, and all of "openspeech"). 266 of them are from "openspeech", a public collection with about 50 open AI models. The program has never met this collection. The other 494 are new recordings of services that the program knows from other collections: ElevenLabs, OpenAI, Microsoft, Google, Qwen, Kokoro and XTTS.
- Test, real people: 794 recordings of 586 people from nine collections (2 to 8 of each person, at most 160 of each collection): Common Voice in four collections, LibriSpeech, speakers of English as a second language, meetings, and two sets of Cisco's speech tests of 2026 (everyday devices in several languages). Recordings of a training person who sounds like a test person were thrown out of the training.
- What was touched before: "openspeech" was never opened. From the other 12 collections of AI voices and from the English learners, some recordings were in a small pilot that only decided how many layers the ear has. Version 2 was tried on 84 recordings from six of these collections to find out why it failed. No recording of the test was used for training, for choosing clues, or for setting limits. Because of this, results for "openspeech" are always shown on their own.
- Taken out before the test: three collections (81 recordings) whose owners do not say clearly that a machine made the files. "Recorded questions" and voice samples for copying may be real people.

## 5. What is done with every test recording
Each of the 1,554 recordings is checked four times: as it is, on a good phone line (300 to 3,400 Hz, 8,000 numbers a second, G.711), on a bad phone line (noise, lost pieces, weaker microphone) and in one of three other ways, drawn from its name: as a compressed file, through a microphone in a room, or played by a loudspeaker and recorded again.
Length: 151 longer recordings are heard for 4, 10 and 30 seconds of the same call, cut exactly as the website cuts.
Version 2 is slow, so it hears an even share of the test: 2 recordings of every unknown AI model, up to 14 of every other AI collection and up to 30 of every collection of real people (528 recordings, drawn from their names), each as it is, on the good and on the bad phone line.
The network of the ear is calculated by a faster program than in the browser, with exactly the rounded numbers of the website's file. A sample of the test recordings also runs through the website's own program, and we report how often the word is the same.

## 6. What is frozen
- The groups (raw/v3/master.csv) and the two lists of test sounds.
- The trained ear: 71 MB, website file with 4-bit and 8-bit numbers.
- The clue judge and the group judges: random forests with 300 trees, at least 10 recordings in every leaf, 113 clues.
- How both judges are joined: the ear counts 90%, the clues 10%.
- The limits: "likely fake" from 65% on, "likely real" up to 35%, "not sure" between them. They were set with recordings that the judges had not learned from.
- The website's engine and the programs that make the phone lines and count the results.
Fingerprints (SHA-256) of all these files are in docs/08.

## 7. What we report
- Equal error rate (EER) with 95% intervals (people and AI voices drawn again 2,000 times). Every AI system weighs the same and every collection of real people weighs the same.
- How often the software says "likely real", "not sure" and "likely fake" for real people, for known services and for unknown AI models. False alarms are real people who are called "likely fake".
- Clean sound against phone sound for every clue group and for the best single clues.
- 4, 10 and 30 seconds. Computing time.
- Version 2 on the same recordings.
- Everything, also if a hypothesis is not supported or the software does badly somewhere.

## 8. Rules
The test runs once. After it, no judge, share or limit is changed. If something breaks for a technical reason, it is written into the log and only the broken part is run again with the same frozen files. If we ever train a version 4, these test recordings may not be used to judge it as if they were new.

## 9. Limits that we know now
- The AI voices come from public software projects. Criminals may use other systems, or mix real and copied sound.
- "Phone line", "bad phone line" and "replay" are made by a computer. A test with real calls and other people needs the approval of the Institutional Review Board first (Fair Rule 8).
- The ear started as WavLM, which Microsoft trained on many hours of public recordings without the labels "real" and "AI". Some test people may be among them.
- No detector is perfect. The answer is a warning light, not proof.
