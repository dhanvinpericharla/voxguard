# Credits and licenses

## Inside the website (version 4)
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

## Voices of version 4
We downloaded these public collections on December 25 and 28, 2026. Each one has an open license or is in the public domain, and we read the notes of every owner first. No recording is stored in this repository. No voice of a team member was used, and nothing comes from Hugging Face. The exact file of every single recording is in `results/experiment3/sources_of_every_recording.csv`. The names of the services belong to their owners, who have nothing to do with this project.

639 AI copies of open recordings were made by us for practice, with ZipVoice (Apache 2.0) and kNN-VC (MIT). They are not published.

### New: AI voices, made by the owners of these collections
| Collection | AI system | License | Number | Used for |
|---|---|---|---|---|
| [lukemun/dreamcut](https://github.com/lukemun/dreamcut/tree/530f722bc66c) `aura_dreamcut` | Deepgram | Apache-2.0 | 90 | practice |
| [Dhanikesh-Karunanithi/Sudar](https://github.com/Dhanikesh-Karunanithi/Sudar/tree/58c5375890e9) `azure_sudar` | Microsoft (Azure, Edge, MAI) | Apache-2.0 | 21 | practice |
| [5uck1ess/tts-bench](https://github.com/5uck1ess/tts-bench/tree/12282604b6c3) `bench_open` | open programs of the benchmark, ready-made voices | MIT | 518 | practice |
| [5uck1ess/tts-bench](https://github.com/5uck1ess/tts-bench/tree/12282604b6c3) `bench_open_copy` | open programs of the benchmark, copies of a person | MIT | 413 | practice |
| [5uck1ess/tts-bench](https://github.com/5uck1ess/tts-bench/tree/12282604b6c3) `bench_paid` | paid voice websites of the benchmark, ready-made voices | MIT | 300 | practice |
| [5uck1ess/tts-bench](https://github.com/5uck1ess/tts-bench/tree/12282604b6c3) `bench_paid_copy` | paid voice websites of the benchmark, copies of a person | MIT | 198 | practice |
| [dedy45/livetik](https://github.com/dedy45/livetik/tree/e029664e2d70) `cartesia_livetik` | Cartesia | MIT | 7 | practice |
| [HarperZ9/flywheel](https://github.com/HarperZ9/flywheel/tree/85f1c278c81a) `cartesia_rowan` | Cartesia | MIT | 51 | practice |
| [Udodov666/rsmine](https://github.com/Udodov666/rsmine/tree/e62f19828716) `cartesia_rsmine` | Cartesia | MIT | 9 | practice |
| [at-src/skylinecalls](https://github.com/at-src/skylinecalls/tree/b41832da6987) `cartesia_skyline` | Cartesia | MIT | 39 | final test of experiment 3 |
| [masterfung/natsec-hackathon](https://github.com/masterfung/natsec-hackathon/tree/50b033c538be) `clone_cartesia_natsec` | Cartesia, copy of a person | MIT | 20 | practice |
| [Enzo77360/THALES_2025](https://github.com/Enzo77360/THALES_2025/tree/1ccbeeffa75b) `copies_thales` | copies by open programs | MIT | 36 | final test of experiment 3 |
| [anton-abyzov/specweave](https://github.com/anton-abyzov/specweave/tree/aeca028b516d) `copy_abyzov` | ElevenLabs v4, copy of a person | MIT | 68 | practice |
| [AntonEbsen/antonebsen.dk](https://github.com/AntonEbsen/antonebsen.dk/tree/e5b9ddebb4aa) `copy_anton` | ElevenLabs, copy of a person | GPL-3.0 | 4 | practice |
| [Aryainguz/cardbox](https://github.com/Aryainguz/cardbox/tree/63da6fb273f3) `copy_cardbox` | copies by open programs | MIT | 6 | practice |
| [fernando-moretes/aws-builder-workshops](https://github.com/fernando-moretes/aws-builder-workshops/tree/7d00b9eae1fb) `copy_fernando` | copies by open programs | MIT | 79 | practice |
| [hoto1000/hoto-lol](https://github.com/hoto1000/hoto-lol/tree/fb212ea46308) `copy_hoto` | ElevenLabs, copy of a person | MIT | 16 | practice |
| [melafrit/template_cours](https://github.com/melafrit/template_cours/tree/0b6547fc8b6e) `copy_melafrit` | ElevenLabs v4, copy of a person | MIT / CC-BY-4.0 | 36 | practice |
| [DesignMaster-Solutions/metagraph-watch](https://github.com/DesignMaster-Solutions/metagraph-watch/tree/b27ee8cf3498) `copy_metagraph` | copies by open programs | MIT | 9 | practice |
| [IgorVaryvoda/new-varyvoda.com](https://github.com/IgorVaryvoda/new-varyvoda.com/tree/8677471ba83d) `copy_varyvoda` | ElevenLabs v4, copy of a person | Apache-2.0 | 58 | final test of experiment 3 |
| [yanndebray/programming-GPTs](https://github.com/yanndebray/programming-GPTs/tree/0a20829e75ef) `copy_yann` | ElevenLabs, copy of a person | MIT | 4 | practice |
| [falvarez1/alchemists-descent](https://github.com/falvarez1/alchemists-descent/tree/6cc3b9147351) `e3_alchemists` | ElevenLabs v3 | MIT | 149 | practice |
| [jcv99/Altres-Ulls](https://github.com/jcv99/Altres-Ulls/tree/7dbf312d2f8d) `e3_altres` | ElevenLabs v3 | MIT | 90 | practice |
| [lukasluecke/living-hokkaido](https://github.com/lukasluecke/living-hokkaido/tree/c83a9fc5c681) `e3_hokkaido` | ElevenLabs v3 | MIT | 65 | final test of experiment 3 |
| [diko0071/remotion-video-skills](https://github.com/diko0071/remotion-video-skills/tree/34dbc3b5e7c0) `e3_remotion` | ElevenLabs v3 | MIT | 109 | practice |
| [RAK2315/shopfront-agent](https://github.com/RAK2315/shopfront-agent/tree/1ef7e62c7485) `e3_shopfront` | ElevenLabs v3 | MIT | 39 | practice |
| [TimothyVang/verdict-dfir](https://github.com/TimothyVang/verdict-dfir/tree/12f6749e5a66) `e3_verdict` | ElevenLabs v3 | Apache-2.0 | 36 | final test of experiment 3 |
| [aiqadam/video-kit](https://github.com/aiqadam/video-kit/tree/37c25ea93fe6) `e3_videokit` | ElevenLabs v3 | MIT | 41 | final test of experiment 3 |
| [lukemun/dreamcut](https://github.com/lukemun/dreamcut/tree/530f722bc66c) `e4_dreamcut` | ElevenLabs v4 | Apache-2.0 | 21 | practice |
| [KorbiQWeidinger/ember-isle](https://github.com/KorbiQWeidinger/ember-isle/tree/23efc1663881) `e4_ember` | ElevenLabs v4 | MIT | 95 | practice |
| [fltman/kalmar-wasteland](https://github.com/fltman/kalmar-wasteland/tree/9511649e189f) `e4_kalmar` | ElevenLabs v4 | MIT | 6 | practice |
| [Imaginative-Prompting/lexicommons](https://github.com/Imaginative-Prompting/lexicommons/tree/2130fd21e18d) `e4_lexicommons` | ElevenLabs v4 | AGPL-3.0 | 14 | practice |
| [cdomotor-g/MegaNet](https://github.com/cdomotor-g/MegaNet/tree/f6929695c3e2) `e4_meganet` | ElevenLabs v4 | MIT | 48 | practice |
| [kitlangton/psychopomp](https://github.com/kitlangton/psychopomp/tree/a32d347d5bf5) `e4_psychopomp` | ElevenLabs v4 | MIT | 78 | practice |
| [spatney/rayfin-fabricator](https://github.com/spatney/rayfin-fabricator/tree/8034dba652dc) `e4_rayfin` | ElevenLabs v4 | MIT | 118 | practice |
| [victorbrodsky/scope](https://github.com/victorbrodsky/scope/tree/9fc6b3a9bfd2) `e4_scope` | ElevenLabs v4 | AGPL-3.0 | 51 | practice |
| [makquella/wardly](https://github.com/makquella/wardly/tree/071a20a10086) `e4_wardly` | ElevenLabs v4 | MIT | 5 | practice |
| [ZacharyZcR/WhitefirePass](https://github.com/ZacharyZcR/WhitefirePass/tree/918d70a31f48) `e4_whitefire` | ElevenLabs v4 | MIT | 88 | practice |
| [designfuchen/word-atlas](https://github.com/designfuchen/word-atlas/tree/707b47553548) `e4_wordatlas` | ElevenLabs v4 | CC-BY-4.0 | 160 | practice |
| [JuanLara18/portfolio](https://github.com/JuanLara18/portfolio/tree/8b5e29d4a77f) `edge_juanlara` | Microsoft (Azure, Edge, MAI) | MIT | 60 | practice |
| [sei-studio/sei](https://github.com/sei-studio/sei/tree/df3f5ddef35b) `ef_sei` | ElevenLabs Flash | AGPL-3.0 | 64 | practice |
| [paulbenard01/Bayeux-Tapestry](https://github.com/paulbenard01/Bayeux-Tapestry/tree/bf6cf3032d13) `em_bayeux` | ElevenLabs v2 | MIT | 90 | final test of experiment 3 |
| [Shruichan/virtual-bee-swarm](https://github.com/Shruichan/virtual-bee-swarm/tree/44519bde2da5) `ex_bee` | ElevenLabs | MIT | 85 | practice |
| [ieasybooks/launches](https://github.com/ieasybooks/launches/tree/c09252cb2e7f) `ex_launches` | ElevenLabs | MIT | 102 | practice |
| [1aGh/maude](https://github.com/1aGh/maude/tree/1b306f8f07fd) `ex_maude` | ElevenLabs | MIT | 29 | final test of experiment 3 |
| [agentsea/nautilo](https://github.com/agentsea/nautilo/tree/1485dff43441) `ex_nautilo` | ElevenLabs | MIT | 27 | practice |
| [Rahat-ch/ollie](https://github.com/Rahat-ch/ollie/tree/99da3725c152) `ex_ollie` | ElevenLabs | MIT | 107 | final test of experiment 3 |
| [ma3u/wer-sagt-ja](https://github.com/ma3u/wer-sagt-ja/tree/1e8a6c8ec1e6) `ex_wersagt` | ElevenLabs | AGPL-3.0 | 80 | final test of experiment 3 |
| [RafalOfficial/Crackio](https://github.com/RafalOfficial/Crackio/tree/627f95eaa40b) `fish_crackio` | Fish Audio | MIT | 29 | practice |
| [fishaudio/docs](https://github.com/fishaudio/docs/tree/2a28e91aaee9) `fish_docs` | Fish Audio | CC-BY-4.0 | 20 | practice |
| [moai-james/google-interview-warmup-clone](https://github.com/moai-james/google-interview-warmup-clone/tree/b379ffc9a8fe) `fish_interview` | Fish Audio | MIT | 100 | final test of experiment 3 |
| [cookabc/Kachi](https://github.com/cookabc/Kachi/tree/a193e62f30ab) `fish_kachi` | Fish Audio | AGPL-3.0 | 46 | practice |
| [skroski/open-ads](https://github.com/skroski/open-ads/tree/f8e18d2c1ce7) `fish_openads` | Fish Audio | GPL-2.0 | 48 | final test of experiment 3 |
| [lukemun/dreamcut](https://github.com/lukemun/dreamcut/tree/530f722bc66c) `gemini_dreamcut` | Google Gemini | Apache-2.0 | 30 | final test of experiment 3 |
| [Laticent/feybon](https://github.com/Laticent/feybon/tree/22d86d70e71c) `gemini_feybon` | Google Gemini | AGPL-3.0 | 30 | final test of experiment 3 |
| [gary542/kindvoice-aac](https://github.com/gary542/kindvoice-aac/tree/b33bba011160) `gemini_kindvoice` | Google Gemini | MIT | 70 | practice |
| [stagewise-io/klex](https://github.com/stagewise-io/klex/tree/1340cd06732c) `gemini_klex` | Google Gemini | Apache-2.0 | 148 | practice |
| [M1rw/MindPal](https://github.com/M1rw/MindPal/tree/53e510177661) `gemini_mindpal` | Google Gemini | MIT | 24 | practice |
| [nicochase/hermes-gemini-live-inline](https://github.com/nicochase/hermes-gemini-live-inline/tree/6f05da456cef) `gemini_nico` | Google Gemini | MIT | 30 | practice |
| [opus-pro/storytake](https://github.com/opus-pro/storytake/tree/6f3cb97d6b44) `gemini_storytake` | Google Gemini | AGPL-3.0 | 30 | practice |
| [Hrishvith/scam_sentinel](https://github.com/Hrishvith/scam_sentinel/tree/e2a1a0c2fa33) `gnani_sentinel` | Gnani | MIT | 94 | practice |
| [lukemun/dreamcut](https://github.com/lukemun/dreamcut/tree/530f722bc66c) `grok_dreamcut` | xAI Grok | Apache-2.0 | 5 | final test of experiment 3 |
| [lukemun/dreamcut](https://github.com/lukemun/dreamcut/tree/530f722bc66c) `heygen_dreamcut` | HeyGen | Apache-2.0 | 10 | final test of experiment 3 |
| [isc/web-erg](https://github.com/isc/web-erg/tree/0982d32eb6c1) `inworld_erg` | Inworld | MIT | 77 | practice |
| [meetlkg/meetlkg](https://github.com/meetlkg/meetlkg/tree/b087bbdb240d) `inworld_meetlkg` | Inworld | Unlicense | 101 | practice |
| [qinyu-cyber/yam-live-scenes](https://github.com/qinyu-cyber/yam-live-scenes/tree/f3d142fae2d2) `inworld_yam` | Inworld | MIT | 36 | final test of experiment 3 |
| [meetlkg/meetlkg](https://github.com/meetlkg/meetlkg/tree/b087bbdb240d) `kokoro_meetlkg` | Kokoro | Unlicense | 40 | practice |
| [5uck1ess/tts-bench](https://github.com/5uck1ess/tts-bench/tree/12282604b6c3) `locked_open` | open programs of the benchmark, ready-made voices | MIT | 144 | final test of experiment 3 |
| [5uck1ess/tts-bench](https://github.com/5uck1ess/tts-bench/tree/12282604b6c3) `locked_open_copy` | open programs of the benchmark, copies of a person | MIT | 118 | final test of experiment 3 |
| [5uck1ess/tts-bench](https://github.com/5uck1ess/tts-bench/tree/12282604b6c3) `locked_paid` | paid voice websites of the benchmark, ready-made voices | MIT | 267 | final test of experiment 3 |
| [5uck1ess/tts-bench](https://github.com/5uck1ess/tts-bench/tree/12282604b6c3) `locked_paid_copy` | paid voice websites of the benchmark, copies of a person | MIT | 207 | final test of experiment 3 |
| [lukemun/dreamcut](https://github.com/lukemun/dreamcut/tree/530f722bc66c) `mai_dreamcut` | Microsoft (Azure, Edge, MAI) | Apache-2.0 | 97 | practice |
| [h1bomb/anatomy-presentation](https://github.com/h1bomb/anatomy-presentation/tree/2e69503f8ae2) `minimax_anatomy` | MiniMax | ISC | 110 | practice |
| [lukemun/dreamcut](https://github.com/lukemun/dreamcut/tree/530f722bc66c) `minimax_dreamcut` | MiniMax | Apache-2.0 | 45 | final test of experiment 3 |
| [oil-oil/wolfcha](https://github.com/oil-oil/wolfcha/tree/c8b52ff1e087) `minimax_wolfcha` | MiniMax | Apache-2.0 | 41 | practice |
| [thanvi47/ByteminusVoiceStudio](https://github.com/thanvi47/ByteminusVoiceStudio/tree/09f79bd04bf3) `mithi_byteminus` | Mithi | GPL-3.0 | 20 | practice |
| [taylorparsons/interview-practice-app](https://github.com/taylorparsons/interview-practice-app/tree/f5a4e8696025) `openai_interview` | OpenAI | MIT | 10 | practice |
| [stagewise-io/klex](https://github.com/stagewise-io/klex/tree/1340cd06732c) `openai_klex` | OpenAI | Apache-2.0 | 140 | practice |
| [YourStreamingTools/BotOfTheSpecter](https://github.com/YourStreamingTools/BotOfTheSpecter/tree/9d38a8bd2856) `openai_specter` | OpenAI | AGPL-3.0 | 11 | final test of experiment 3 |
| [wjeroen/wallacast](https://github.com/wjeroen/wallacast/tree/2f0e7a4f9295) `openai_wallacast` | OpenAI | MIT | 7 | practice |
| [thanvi47/ByteminusVoiceStudio](https://github.com/thanvi47/ByteminusVoiceStudio/tree/09f79bd04bf3) `parler_byteminus` | Parler | GPL-3.0 | 66 | final test of experiment 3 |
| [sitor-ai/frametell](https://github.com/sitor-ai/frametell/tree/2fe598de06fc) `seed_frametell` | ByteDance Seed | AGPL-3.0 | 21 | final test of experiment 3 |
| [eddie19822/Video-make-money](https://github.com/eddie19822/Video-make-money/tree/4386a7a37bd0) `seed_vlog` | ByteDance Seed | MIT | 10 | final test of experiment 3 |
| [lukemun/dreamcut](https://github.com/lukemun/dreamcut/tree/530f722bc66c) `voxtral_dreamcut` | Mistral Voxtral | Apache-2.0 | 30 | final test of experiment 3 |
| [techfreaque/next-vibe](https://github.com/techfreaque/next-vibe/tree/3d452b375d9d) `next-vibe` | one sentence by voices of Amazon Polly, Deepgram, ElevenLabs, Google Gemini, Inworld, Kokoro, Microsoft (Azure, Edge, MAI), MiniMax, OpenAI, Orpheus, Qwen3-TTS, xAI Grok | MIT | 1869 | practice |

### New: recordings of real people
| Collection | Recordings | License | Number | Used for |
|---|---|---|---|---|
| [TowardSpring/Whisper-Any2Chinese](https://github.com/TowardSpring/Whisper-Any2Chinese/tree/4abb50e82467) `cv_mini` | real people | CC0 (Common Voice) | 192 | final test of experiment 3 |
| [common-voice/common-voice-asr](https://github.com/common-voice/common-voice-asr/tree/958848c4302c) `cv_official` | real people | CC0 (Common Voice) | 99 | final test of experiment 3 |
| [gp1234/voiceshield_team](https://github.com/gp1234/voiceshield_team/tree/e962cdf8abbe) `cv_shield` | real people | CC0 (Common Voice) | 60 | practice |
| [Enzo77360/THALES_2025](https://github.com/Enzo77360/THALES_2025/tree/1ccbeeffa75b) `cv_thales` | real people | CC0 (Common Voice) | 6 | final test of experiment 3 |
| [Jamiil92/Dendi-of-Parakou-multi-speaker-speech-dataset](https://github.com/Jamiil92/Dendi-of-Parakou-multi-speaker-speech-dataset/tree/f7a17d289c2a) `dendi` | real people | CC0-1.0 | 127 | final test of experiment 3 |
| [soerenab/AudioMNIST](https://github.com/soerenab/AudioMNIST/tree/630d7dab4c04) `digits_mnist` | real people | MIT | 114 | final test of experiment 3 |
| [freeswitch/freeswitch-sounds](https://github.com/freeswitch/freeswitch-sounds/tree/e575f18d90ec) `fs_allison` | real people | CC-BY-3.0 | 49 | practice |
| [freeswitch/freeswitch-sounds](https://github.com/freeswitch/freeswitch-sounds/tree/e575f18d90ec) `fs_callie` | real people | CC-BY-3.0 | 42 | final test of experiment 3 |
| [freeswitch/freeswitch-sounds](https://github.com/freeswitch/freeswitch-sounds/tree/e575f18d90ec) `fs_elena` | real people | CC-BY-3.0 | 47 | practice |
| [freeswitch/freeswitch-sounds](https://github.com/freeswitch/freeswitch-sounds/tree/e575f18d90ec) `fs_jakob` | real people | CC-BY-3.0 | 30 | final test of experiment 3 |
| [freeswitch/freeswitch-sounds](https://github.com/freeswitch/freeswitch-sounds/tree/e575f18d90ec) `fs_june` | real people | CC-BY-3.0 | 41 | final test of experiment 3 |
| [freeswitch/freeswitch-sounds](https://github.com/freeswitch/freeswitch-sounds/tree/e575f18d90ec) `fs_karina` | real people | CC-BY-3.0 | 45 | practice |
| [freeswitch/freeswitch-sounds](https://github.com/freeswitch/freeswitch-sounds/tree/e575f18d90ec) `fs_kirill` | real people | CC-BY-3.0 | 47 | practice |
| [freeswitch/freeswitch-sounds](https://github.com/freeswitch/freeswitch-sounds/tree/e575f18d90ec) `fs_mario` | real people | CC-BY-3.0 | 41 | practice |
| [freeswitch/freeswitch-sounds](https://github.com/freeswitch/freeswitch-sounds/tree/e575f18d90ec) `fs_vika` | real people | CC-BY-3.0 | 46 | final test of experiment 3 |
| [0ad/0ad](https://github.com/0ad/0ad/tree/61a3b9507d97) `game_0ad` | real people | CC-BY-SA-3.0 | 31 | final test of experiment 3 |
| [5uck1ess/tts-bench](https://github.com/5uck1ess/tts-bench/tree/12282604b6c3) `real_benchref` | real people | MIT | 10 | practice |
| [masterfung/natsec-hackathon](https://github.com/masterfung/natsec-hackathon/tree/50b033c538be) `real_natsec` | real people | MIT | 8 | practice |

### Since version 3: AI voices
| Collection | AI system | License | Number | Used for |
|---|---|---|---|---|
| [oytunirl/xtts-vs-bark](https://github.com/oytunirl/xtts-vs-bark/tree/4b5de2c05479) `bark_b` | bark | MIT | 9 | practice |
| [devnen/Chatterbox-TTS-Server](https://github.com/devnen/Chatterbox-TTS-Server/tree/915ae289340e) `chatterbox_devnen` | devnen_voices | MIT | 28 | practice |
| [isHeSatoshi/pipecat-voice-tau2-retail](https://github.com/isHeSatoshi/pipecat-voice-tau2-retail/tree/c9201bfb649a) `chatterbox_tau2` | chatterbox | MIT | 241 | practice |
| [milansimek/voxloop](https://github.com/milansimek/voxloop/tree/0a1ccdeb0534) `chirp_voxloop` | Google Chirp 3 HD | MIT | 120 | practice |
| [apoorvdarshan/compilm](https://github.com/apoorvdarshan/compilm/tree/9b71cd49b252) `compilm` | ElevenLabs | MIT | 1 | practice |
| [GeorgeEliotArchive/AudioBooks](https://github.com/GeorgeEliotArchive/AudioBooks/tree/) `copies4` | 6 systems | LibriVox recordings, public domain (the collection: CC BY-NC-SA 4.0) | 200 | practice |
| [hi-paris/CosyVoice2-EU](https://github.com/hi-paris/CosyVoice2-EU/tree/52318d6944cb) `cosy2_eu` | cosyvoice2 | Apache-2.0 | 32 | practice |
| [devnen/Dia-TTS-Server](https://github.com/devnen/Dia-TTS-Server/tree/14c8db426b4d) `dia_devnen` | devnen_voices | MIT | 43 | practice |
| [digitalsamba/agent-video-toolkit](https://github.com/digitalsamba/agent-video-toolkit/tree/4a9b3b4f2420) `digitalsamba` | digitalsamba_tts | MIT | 44 | practice |
| [thenauan/book-studio](https://github.com/thenauan/book-studio/tree/d10efc74f115) `edge_bookstudio` | Microsoft neural voices | MIT | 131 | practice |
| [shariqbaig/oil-podcast-generator](https://github.com/shariqbaig/oil-podcast-generator/tree/99a3b77b0751) `edge_oilpodcast` | Microsoft neural voices | MIT | 150 | practice |
| [yaph/tts-samples](https://github.com/yaph/tts-samples/tree/04e0298f7a30) `edge_yaph` | Microsoft neural voices | MIT | 318 | practice |
| [emollick/audiologs](https://github.com/emollick/audiologs/tree/01f2b389042f) `eleven_audiologs` | ElevenLabs | MIT | 57 | practice |
| [artemiimillier/englesy](https://github.com/artemiimillier/englesy/tree/ef41c042cf8e) `eleven_englesy` | ElevenLabs | MIT | 600 | practice |
| [phlppgdfry/harborvoice-ai](https://github.com/phlppgdfry/harborvoice-ai/tree/c992a9220365) `eleven_harbor` | ElevenLabs | MIT | 53 | practice |
| [ruloCode/hermes-os](https://github.com/ruloCode/hermes-os/tree/d47b505d2263) `eleven_hermes` | ElevenLabs | MIT | 32 | practice |
| [HeyAnurAI/voice](https://github.com/HeyAnurAI/voice/tree/8e85ed208ce5) `eleven_heyanur` | ElevenLabs | Apache-2.0 | 75 | practice |
| [WSP001/SirJames-A2A-Studio](https://github.com/WSP001/SirJames-A2A-Studio/tree/541cb677f6cc) `eleven_sirjames` | ElevenLabs | MIT | 212 | practice |
| [aegisfleet/voice-visual-novel](https://github.com/aegisfleet/voice-visual-novel/tree/8aff242189b9) `eve_en` | aegis_tts | MIT | 65 | practice |
| [laurentftech/Podcast_generator](https://github.com/laurentftech/Podcast_generator/tree/cd1c1a341454) `gemini_podcast` | Google Gemini | MIT | 34 | practice |
| [kuralle/syrinx](https://github.com/kuralle/syrinx/tree/c567fac9404b) `gemini_syrinx` | Google Gemini | MIT | 28 | practice |
| [zinojeng/gemini-tts](https://github.com/zinojeng/gemini-tts/tree/d2ba9cce9ded) `gemini_zinojeng` | Google Gemini | MIT | 31 | practice |
| [AutoArk/GPA](https://github.com/AutoArk/GPA/tree/3ec1efb402d8) `gpa` | gpa | Apache-2.0 | 14 | practice |
| [mos-ks/jetson-tts-benchmark](https://github.com/mos-ks/jetson-tts-benchmark/tree/d7f4311861bf) `jetson` | jetson_mix | MIT | 48 | practice |
| [Core4ce/voice-auditions](https://github.com/Core4ce/voice-auditions/tree/f225c1df541a) `kokoro_auditions` | Kokoro | MIT | 108 | practice |
| [Lyrapower/earth-online-guide](https://github.com/Lyrapower/earth-online-guide/tree/4c9ae56fd06a) `kokoro_ddj` | Kokoro | MIT | 186 | practice |
| [DanWahlin/kraken-isles](https://github.com/DanWahlin/kraken-isles/tree/28b2ac40d0b5) `kraken` | ElevenLabs and Azure | MIT | 299 | practice |
| [levante-framework/levante_translations](https://github.com/levante-framework/levante_translations/tree/f15d5e72973e) `levante_en` | ElevenLabs and PlayHT | MIT | 124 | practice |
| [levante-framework/levante_translations](https://github.com/levante-framework/levante_translations/tree/f15d5e72973e) `levante_other` | ElevenLabs and PlayHT | MIT | 70 | practice |
| [loudreader/loudkit](https://github.com/loudreader/loudkit/tree/5f245dd75b5a) `loudr1` | loudr_1 | Apache-2.0 | 70 | practice |
| [E0NIA/vaeil](https://github.com/E0NIA/vaeil/tree/0982d6d15983) `maya2_vaeil` | maya2_clone | Apache-2.0 | 74 | practice |
| [wang-h/natural-ai-podcast](https://github.com/wang-h/natural-ai-podcast/tree/be2243d86c9b) `minimax` | minimax | MIT | 2 | practice |
| [mirli-ai/soundbox](https://github.com/mirli-ai/soundbox/tree/7d250b85321f) `mirli` | mirli_mix | MIT | 28 | practice |
| [LAION-AI/moss-8b-voice-acting](https://github.com/LAION-AI/moss-8b-voice-acting/tree/53621cf088a1) `moss_laion` | moss_tts_8b | Apache-2.0 | 384 | practice |
| [ZuodaoTech/everyone-can-use-english](https://github.com/ZuodaoTech/everyone-can-use-english/tree/3d7991320469) `openai_1000h` | OpenAI | GPL-3.0 | 10 | practice |
| [renatoteodoro/ADA](https://github.com/renatoteodoro/ADA/tree/e78bb3ea4d82) `openai_ada` | OpenAI | MIT | 20 | practice |
| [rustykuntz/clideck](https://github.com/rustykuntz/clideck/tree/163381bc6acc) `openai_clideck` | OpenAI Realtime | MIT | 10 | practice |
| [openai/openai-cookbook](https://github.com/openai/openai-cookbook/tree/0ce02037dd0a) `openai_cookbook` | OpenAI | MIT | 33 | practice |
| [sudomichael/openspeech](https://github.com/sudomichael/openspeech/tree/86f48f547ba3) `openspeech` | 48 systems | license of each model, see data/models.json there | 266 | practice |
| [0daycloud/openvoicecs-bench](https://github.com/0daycloud/openvoicecs-bench/tree/a2c700b25da1) `ovcs` | ovcs_tts | Apache-2.0 | 120 | practice |
| [pipecat-ai/pipecat-examples](https://github.com/pipecat-ai/pipecat-examples/tree/d1d860fde68c) `pipecat_clips` | ElevenLabs | BSD-2-Clause | 12 | practice |
| [sankrantisrikar/outage-agent](https://github.com/sankrantisrikar/outage-agent/tree/c39e0bf49b23) `piper_outage` | piper | MIT | 27 | practice |
| [eugnmueller-87/PODCAST-STUDIO](https://github.com/eugnmueller-87/PODCAST-STUDIO/tree/0561be470227) `podcast_studio` | elevenlabs_edge | MIT | 212 | practice |
| [souzatharsis/podcastfy](https://github.com/souzatharsis/podcastfy/tree/053b54a0917e) `podcastfy` | podcastfy_mix | Apache-2.0 | 144 | practice |
| [avimar/freeswitch-sounds-polly](https://github.com/avimar/freeswitch-sounds-polly/tree/7b5d4f932097) `polly_neural` | Amazon Polly | MIT | 146 | practice |
| [avimar/freeswitch-sounds-polly](https://github.com/avimar/freeswitch-sounds-polly/tree/7b5d4f932097) `polly_standard` | Amazon Polly | MIT | 45 | practice |
| [Rajkumar2002-Rk/voice-agent-qa](https://github.com/Rajkumar2002-Rk/voice-agent-qa/tree/db419e9223be) `qa_say` | qa_tts | MIT | 19 | practice |
| [joaoelian204/fabelira](https://github.com/joaoelian204/fabelira/tree/751f24611035) `qwen_fabelira` | Qwen3-TTS | MIT | 60 | practice |
| [gabriele-mastrapasqua/qwen3-tts](https://github.com/gabriele-mastrapasqua/qwen3-tts/tree/ef339be58a77) `qwen_gabriele` | Qwen3-TTS | MIT | 65 | practice |
| [newgrit1004/qwen3-tts-triton](https://github.com/newgrit1004/qwen3-tts-triton/tree/c64873e6a792) `qwen_triton` | Qwen3-TTS | Apache-2.0 | 92 | practice |
| [milansimek/voxloop](https://github.com/milansimek/voxloop/tree/0a1ccdeb0534) `qwen_voxloop` | Qwen3-TTS | MIT | 86 | practice |
| [nihalnihalani/reel-creation](https://github.com/nihalnihalani/reel-creation/tree/648d78c39f2f) `reel_creation` | ElevenLabs | MIT | 26 | practice |
| [E0NIA/vaeil](https://github.com/E0NIA/vaeil/tree/0982d6d15983) `s2s_vaeil` | live phone agents (Gemini, GPT, Grok) | Apache-2.0 | 187 | practice |
| [CamSalda/the-finance-and-economics-papers-podcast](https://github.com/CamSalda/the-finance-and-economics-papers-podcast/tree/1b749b0270a3) `salda_podcast` | kokoro_qwen_mix | CC BY 4.0 | 176 | practice |
| [oytunirl/xtts-vs-bark](https://github.com/oytunirl/xtts-vs-bark/tree/4b5de2c05479) `seedvc_c` | seed_vc | MIT | 9 | practice |
| [OlegChe77/glasvo](https://github.com/OlegChe77/glasvo/tree/f5f485bbac78) `silero_en` | silero_v3 | MIT | 118 | practice |
| [OlegChe77/glasvo](https://github.com/OlegChe77/glasvo/tree/f5f485bbac78) `silero_ru` | silero_v3 | MIT | 20 | practice |
| [Danncode10/text-to-audio](https://github.com/Danncode10/text-to-audio/tree/deed3a024038) `text_to_audio` | elevenlabs_openai | MIT | 31 | practice |
| [neonbjb/tortoise-tts](https://github.com/neonbjb/tortoise-tts/tree/8a2563ecabe9) `tortoise` | tortoise | Apache-2.0 | 172 | practice |
| [SomehowLiving/Voxie](https://github.com/SomehowLiving/Voxie/tree/cff94f359336) `voxie` | voxie_mix | Apache-2.0 | 142 | practice |
| [bhavik-mangla/voxparity-bench](https://github.com/bhavik-mangla/voxparity-bench/tree/5a84994e204b) `voxparity` | voxparity_tts | Apache-2.0 | 81 | practice |
| [oytunirl/xtts-vs-bark](https://github.com/oytunirl/xtts-vs-bark/tree/4b5de2c05479) `xtts_bark_a` | XTTS v2 | MIT | 7 | practice |
| [al1ve1t/xttsv2_esd_train](https://github.com/al1ve1t/xttsv2_esd_train/tree/b83bcf5684a1) `xtts_esd` | XTTS v2 | MIT | 64 | practice |
| [Leohub3000/xtts-rpi](https://github.com/Leohub3000/xtts-rpi/tree/a693af1a2ed5) `xtts_rpi` | XTTS v2 | MIT | 58 | practice |
| [moonshine-ai/moonshine](https://github.com/moonshine-ai/moonshine/tree/d8d8fa29d05c) `zipvoice_moon` | zipvoice | MIT | 15 | practice |

### Since version 3: recordings of real people
| Collection | Recordings | License | Number | Used for |
|---|---|---|---|---|
| [openai/openai-cookbook](https://github.com/openai/openai-cookbook/tree/0ce02037dd0a) `ami_cookbook` | real people | CC BY 4.0 (AMI Meeting Corpus) | 138 | practice |
| [jhdeov/armenian-intonation](https://github.com/jhdeov/armenian-intonation/tree/24e239cd78ac) `armenian` | real people | CC BY 4.0 | 92 | practice |
| [omkar-nitsure/Accent-Adaptation-Codebooks](https://github.com/omkar-nitsure/Accent-Adaptation-Codebooks/tree/197bef65f4a2) `cv_accents` | real people | CC0 (Mozilla Common Voice) | 37 | practice |
| [JonathanDoanePhD/audio-word-count-modeling](https://github.com/JonathanDoanePhD/audio-word-count-modeling/tree/84c5227f1bff) `cv_doane` | real people | CC0 (Mozilla Common Voice) | 2654 | practice |
| [raphael-ph/spectrogram-dreamer](https://github.com/raphael-ph/spectrogram-dreamer/tree/6d27459e612f) `cv_dreamer` | real people | CC0 (Mozilla Common Voice) | 89 | practice |
| [Edemolt/PronunciationApp](https://github.com/Edemolt/PronunciationApp/tree/a2255edc094b) `cv_edemolt` | real people | CC0 (Mozilla Common Voice) | 218 | practice |
| [MDS09-2025/SLR-model](https://github.com/MDS09-2025/SLR-model/tree/b628cba336c7) `cv_mds09` | real people | CC0 (Mozilla Common Voice) | 97 | practice |
| [ckyang1124/SAKURA](https://github.com/ckyang1124/SAKURA/tree/a1fdb146f638) `cv_sakura` | real people | CC0 (Mozilla Common Voice) | 530 | practice |
| [ckyang1124/SAKURA](https://github.com/ckyang1124/SAKURA/tree/a1fdb146f638) `cv_sakura_xx` | real people | CC0 (Mozilla Common Voice) | 398 | practice |
| [GeorgeEliotArchive/AudioBooks](https://github.com/GeorgeEliotArchive/AudioBooks/tree/ae834dbefe6c) `eliot_books` | real people | LibriVox recordings, public domain (the collection: CC BY-NC-SA 4.0) | 240 | practice |
| [rajas-workbench/speech-recognition](https://github.com/rajas-workbench/speech-recognition/tree/263d54bf52a0) `libri_dev` | real people | CC BY 4.0 (LibriSpeech) | 678 | practice |
| [lorenzosmusic/podcast](https://github.com/lorenzosmusic/podcast/tree/2ef0f70c83bb) `lorenzo_podcast` | real people | CC BY-SA 4.0 | 66 | practice |
| [cisco/multilingual-speech-testing](https://github.com/cisco/multilingual-speech-testing/tree/935c7ec90592) `lrac25_books` | real people | CC BY 4.0 | 204 | practice |
| [cisco/multilingual-speech-testing](https://github.com/cisco/multilingual-speech-testing/tree/935c7ec90592) `lrac25_clean` | real people | CC-BY | 90 | practice |
| [cisco/multilingual-speech-testing](https://github.com/cisco/multilingual-speech-testing/tree/935c7ec90592) `lrac25_mandarin` | real people | CC-BY-SA 4.0 | 30 | practice |
| [cisco/multilingual-speech-testing](https://github.com/cisco/multilingual-speech-testing/tree/935c7ec90592) `lrac25_noisy` | real people | CC-BY-SA-4.0 | 99 | practice |
| [cisco/multilingual-speech-testing](https://github.com/cisco/multilingual-speech-testing/tree/935c7ec90592) `lrac25_real` | real people | CC-BY-SA-4.0 | 90 | practice |
| [cisco/multilingual-speech-testing](https://github.com/cisco/multilingual-speech-testing/tree/935c7ec90592) `lrac25_room` | real people | CC-BY-SA-4.0 | 60 | practice |
| [cisco/multilingual-speech-testing](https://github.com/cisco/multilingual-speech-testing/tree/935c7ec90592) `lrac25_spanish` | real people | CC-BY-SA 4.0 | 30 | practice |
| [cisco/multilingual-speech-testing](https://github.com/cisco/multilingual-speech-testing/tree/935c7ec90592) `lrac26_clean` | real people | CC-BY-SA 4.0 | 60 | practice |
| [cisco/multilingual-speech-testing](https://github.com/cisco/multilingual-speech-testing/tree/935c7ec90592) `lrac26_real` | real people | CC-BY-SA 4.0 | 90 | practice |
| [AI-Lab-Makerere/Data4Good](https://github.com/AI-Lab-Makerere/Data4Good/tree/2f2d2aeed879) `luganda` | real people | CC0 | 111 | practice |
| [jimbozhang/speechocean762](https://github.com/jimbozhang/speechocean762/tree/613968e3b0b7) `ocean762` | real people | free for commercial and non-commercial use (README) | 898 | practice |
| [mxochicale/open-science-stories-2021](https://github.com/mxochicale/open-science-stories-2021/tree/63a9a02ffe6d) `openscience` | real people | CC0 | 10 | practice |
| [rhasspy/dataset-voice-cathy](https://github.com/rhasspy/dataset-voice-cathy/tree/c51cb971036a) `rh_cathy` | real people | CC0 | 29 | practice |
| [rhasspy/dataset-voice-flemishguy](https://github.com/rhasspy/dataset-voice-flemishguy/tree/2576e9c8e5b6) `rh_flemish` | real people | CC0 | 30 | practice |
| [rhasspy/dataset-voice-kathleen](https://github.com/rhasspy/dataset-voice-kathleen/tree/c51cb971036a) `rh_kathleen` | real people | CC0 | 29 | practice |
| [rhasspy/dataset-voice-kerstin](https://github.com/rhasspy/dataset-voice-kerstin/tree/f73127135cf8) `rh_kerstin` | real people | CC0 | 30 | practice |
| [rhasspy/dataset-voice-nathalie](https://github.com/rhasspy/dataset-voice-nathalie/tree/3b3e91f39d13) `rh_nathalie` | real people | CC0 | 26 | practice |
| [sarahjuan/sarawakmalay](https://github.com/sarahjuan/sarawakmalay/tree/4caa110fa8da) `sarawak` | real people | CC0 | 37 | practice |
| [ppnplus/thai-parliament-speech-dataset](https://github.com/ppnplus/thai-parliament-speech-dataset/tree/1d59d34ef0cf) `thai_parliament` | real people | CC0 | 100 | practice |

Also used for practice, from experiment 1: LibriSpeech and VCTK (CC BY 4.0), HarperValleyBank (CC BY 4.0) and our own AI clips made with ZipVoice, kNN-VC, VITS, Matcha-TTS, Pocket TTS (VCTK voices only), Kokoro, KittenTTS, Piper, MeloTTS, Coqui TTS and Tortoise TTS. For 1,464 machine-made copies of real practice recordings: Vocos (MIT), HiFi-GAN (MIT), WORLD (BSD) and Descript Audio Codec (MIT).

Everyday sounds: noise from the Microsoft Scalable Noisy Speech Dataset (MIT). Noise remover for practice: GTCRN by X. Rong (MIT). Voice comparison: CAM++ of 3D-Speaker (Apache 2.0).
