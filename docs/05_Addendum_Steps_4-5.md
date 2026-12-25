# VoxGuard: Addendum to the Research Plan for Steps 4-5
Written on December 24, 2026, 21:45 Eastern time, BEFORE the test people were opened (Fair Rule 5.2). The plan of 13:46 stays as it is. This page says what became more exact and what was added while the models were trained and compared on validation people.
Drafted by Claude for the team. The Adult Sponsor's review is still open. Sign it with the real date.

## 1. What did not change
The question, the two hypotheses, the ten planned models, the groups of people, the three hidden AI systems (Pocket TTS, Kokoro, KittenTTS) and the single final test. The ten planned models are trained only on the data of Steps 1-3.

## 2. What became more exact
- Equal error rate: real and AI recordings weigh the same, and every AI system weighs the same. A recording's score is the average over its pieces. The main number uses all seven AI systems together, on recordings of 8 seconds or longer. Known and hidden systems are also reported apart.
- Hypothesis 1 is judged with the models trained on the mix of clean and phone sound, because that is how a phone detector would be trained. The models trained on clean sound are reported beside them. Hypothesis 2 is judged with the models trained on clean sound, as planned.
- Settings of the planned forests: 300 trees, smallest leaf 30 pieces, 15% of the clues per question (best of eight settings; the score changed by only two points between them).
- Settings of the planned spectrogram model: 87,593 numbers, 2,500 learning steps with 64 pictures each, small random gaps in the pictures. Random changes of microphone colour and hiss are added during training: with them the phone error on the left-out system was 45.8, without them 47.8.
- Because of the slow computer the spectrogram settings were compared in two of the four leave-one-out rounds (ZipVoice and kNN-VC), not in all four.

## 3. What the software uses, and why it is not one of the planned candidates
The plan said that the software gets the candidate with the lowest phone error on AI systems that were left out of training. In the two rounds without ZipVoice and without kNN-VC (validation people, 50 = guessing): All clues 48.4, Spectrogram 45.5, average of both 46.0, two judges 27.0. Over all four rounds: All clues 48.4, two judges 22.7. So the software uses the two judges:
- Clue judge: a random forest on the 41 clues with the planned settings. It counts 10%.
- Trained ear: the picture layer and the first two blocks of OpenAI's Whisper base.en (MIT license), unchanged, plus a last part trained by us: a weighted sum over all three layers and 64 small detectors that look at single moments. It counts 90% and listens to the full sound, while the clues are measured on the phone line.
- The share of the clue judge is the largest one that costs less than half a point of error.

## 4. Extra training material for the software only (allowed by section 5 of the plan)
- 106 more real people (768 recordings) from LibriSpeech dev-clean, dev-other and test-other, CC BY 4.0. None of them is in the validation or test group.
- 20 more kinds of AI voices made with open systems: Piper (six), MeloTTS, FreeVC, Matcha-TTS with another sound generator, Coqui TTS (eight), Tortoise, Flite, eSpeak NG. The hidden systems were not used.
- Copies of the training sounds as a web file, through a laptop microphone in a room, on two phone lines and, for every second sentence, after a noise remover.

## 5. A limit we already know
Whisper was trained by OpenAI on many hours of public recordings. Some public-domain audiobooks may be among them, and so may people from our test group. Whisper never got the labels "real" and "AI", so it cannot know the answers. But its first layers may know these recordings.

## 6. What the final test of the software reports
The website's own program runs once on every test recording of 4 seconds or longer, in three versions (clean, good phone, bad phone). Reported: how often it says "likely real", "not sure" and "likely fake" for real people, known and hidden AI systems; equal error rates; women and men; short and long recordings; the turns of the 29 real callers that nobody has looked at; computing time. Limits: "likely fake" from 56%, "likely real" up to 21%, set on validation people.

## 7. Example clips on the website
Four clips are chosen by a fixed rule, not by result: the first recording in alphabetical order of 9 to 18 seconds from the test group, for a reader, a phone caller (without name, number or address), Kokoro and Matcha-TTS. No copied voice of a real person is published.
