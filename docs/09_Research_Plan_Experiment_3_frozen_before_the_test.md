# VoxGuard: Research Plan for Experiment 3
Written on December 28, 2026, 9:58 AM Eastern time, BEFORE the new test recordings were opened (Fair Rules 5.1 and 5.2). All earlier plans and all results of experiments 1 and 2 stay as they are.
Drafted by Claude for the team. The team and the Adult Sponsor still have to read it. Sign it with the real date.

## 1. Why a third experiment
The team tried version 3 of the website with common deepfake websites. Several AI voices were called about 98% human. We looked for the reason before we changed anything (log, December 27 and 28).
- The website works as planned: 48 original AI files got the same word on the page as in our test program.
- Version 3 knows ready-made AI voices well. It caught 99 of 100 from 17 well-known services.
- Version 3 does not know AI COPIES of a real person's recording. It caught only 45 of 100 from 11 of the same services and called 36 human. It caught none of 6 copies made by ElevenLabs v4.
- The cause: in our practice material every recording with a room, noise or a cheap microphone was a real person, and every copied voice was a clean audiobook voice. So the ear learned "sounds like a normal room = human". A copy of an everyday recording brings the room with it.
This is a new experiment with new data, a new training and new locked-away recordings. The recordings of the test of experiment 2 are used up. They are practice material now.

## 2. Question
Can software that listens to a phone call flag AI voices of today's services, also when the voice is a copy of a real person? And does it help to use all clues together?

## 3. Hypotheses
- H4: Version 4 makes fewer errors than version 3 on the same locked-away recordings. Measure: equal error rate (EER), average of the five ways original file, loudspeaker, loud place, good phone line and bad phone line. Supported if the difference is above zero and its 95% interval does not touch zero. We also report every single way. (Why the average: a rehearsal with practice recordings showed that the interval of a single way reaches 2 to 5 points to both sides. Five clear leads at the same time could hardly ever be shown with this number of recordings.)
- H5: Version 4 catches more COPIED voices than version 3. Measure: how many copies of real people get the answer "likely fake", average of the original file, the good and the bad phone line. Supported if the difference is above zero and its 95% interval does not touch zero.
- H1 again (the same sentence as before): On phone-quality sound, all clue groups together find AI voices better than the best single clue group. It was not supported in experiments 1 and 2. We test it a third time because the voices and the clues are new, and we will always report all three results together. Groups: frequency (51 clues), pitch (26), timing (24), breath (7), background (5). Every group and the combination get the same kind of small classifier and the same practice recordings. Measure: equal error rate, average of the good and the bad phone line. Supported if the lead of "all clues" over the best single group is above zero and its 95% interval does not touch zero. What we expect: a small lead of all clues together, about 1 to 3 points, that may again be too small to be clear. (In the rehearsal with practice recordings all clues made 24.8 errors of 100 and the best single group, pitch, 27.5. The interval of this lead reached from 1.2 points below zero to 8.5 above).

## 4. Data
Every recording has an open license. The place, version and license of each one is in the source tables. No team member's voice was used. No copied voice will be published. Nothing comes from Hugging Face.
- Practice: 19,303 AI recordings and 11,748 real recordings of 3,835 people. New: today's services with many different voices; copies of two people who agreed to it, made by 11 paid websites and about 60 open programs; copies that nine people published of their own voice (made with ElevenLabs, Cartesia and two open programs); and 639 copies of everyday recordings of 559 people that we made with two open programs. In the practice every one of our copies has a partner: the real recording that was copied, heard in the same way. So the room and the microphone give nothing away.
- Locked away, AI voices: 485 recordings from 27 collections. Sixteen collections were drawn by lot from all collections of known services. Voxtral, ByteDance, 16 less known paid websites and 11 open programs of a public benchmark were never practiced with. In this benchmark all websites and programs say the same six sentences. Two of them were kept out of the practice, and the test uses only these two. 105 of the recordings are copies of real people.
- Locked away, real people: 344 recordings of 230 people from 10 collections: Common Voice (everyday microphones), 60 people who say digits, telephone announcers, speakers of Dendi from Benin, and voice actors of an open game. Practice recordings that sound like one of these people were thrown out of the practice.
- What was touched before: the locked recordings were downloaded and cut into pieces by a program. Nobody and no detector listened to them.
- Known weak spots of the data: the two people of the benchmark are also in the practice (their real voices and copies by other programs), so for them the website or program and the sentence are new, but not the person. Two other sets of copies come from other people (a blogger and students in Toulouse). There the person is new, too. Known services offer a list of ready-made voices. Some of these voices are in the practice and in the test, with other sentences. The results for websites and programs that were never practiced with show how VoxGuard copes without this help.

## 5. What is done with every test recording
Each recording is checked five times: as it is, played by a loudspeaker and recorded again, in a loud place, on a good phone line (300 to 3,400 Hz, 8,000 numbers a second, G.711) and on a bad phone line (noise, lost pieces, weaker microphone). At most 16 recordings of every AI collection and 4 of one voice, 4 of every website or program of the benchmark, 24 of each of the two other sets of copies, and at most 20 of one real person (almost everybody has only one). The recordings are drawn from their names, not by us. Version 3 hears exactly the same sounds.

## 6. What is frozen
- The groups (raw/v3/master4.csv) and the list of test sounds.
- The trained ear of version 4: 71 MB, website file with 4-bit and 8-bit numbers.
- The clue judge and the group judges: random forests with 300 trees, 113 clues.
- How both judges are joined: the ear counts 90%, the clues 10%.
- The limits: "likely fake" from 60% on, "likely real" up to 25%, "not sure" between them. They were set with recordings that the judges had not learned from.
- The website's engine and the programs that make the phone lines and count the results.
Fingerprints (SHA-256) of all these files are in docs/10.

## 7. What we report
- Equal error rate with 95% intervals (real people, AI collections and their voices drawn again 2,000 times). Every AI collection, website and program weighs the same. Every real person weighs the same. (Experiment 2 gave every collection of real people the same weight. This time some collections hold only 2 to 4 people, so we count people. The results of every collection are reported, too.)
- How often the software says "likely real", "not sure" and "likely fake": for real people, for known services, for unknown services and for copies of real people, each in all five ways.
- The same for version 3.
- Clean sound against phone sound for every clue group.
- Everything, also if a hypothesis is not supported or the software does badly somewhere.

## 8. Rules
The test runs once. After it, no judge, share or limit is changed. If something breaks for a technical reason, it is written into the log and only the broken part is run again with the same frozen files. If we ever train a version 5, these recordings may not be used to judge it as if they were new.

## 9. Limits that we know now
- New voice programs appear every month. A program that is very different from all that VoxGuard has heard can still fool it.
- "Phone line", "loudspeaker" and "loud place" are made by a computer. A test with real calls and other people needs the approval of the Institutional Review Board first (Fair Rule 8).
- Both programs that made our own copies are open programs. The paid websites do not give away how they work, and for copies made by them we only had recordings of a few people.
- No detector is perfect, and we do not promise one. The answer is a warning light, not proof.
