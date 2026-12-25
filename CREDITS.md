# Credits and licenses

## Inside the website (version 3)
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

## Voices of version 3
We downloaded these public collections on December 25, 2026. Each one has an open license or is in the public domain. No recording is stored in this repository. No voice of a team member was used. Some of our own AI clips from experiment 1 imitate volunteers of LibriSpeech and VCTK, who gave their recordings for speech research. These clips were only used for practice and are not published. The exact file of every single recording is in `results/experiment2/sources_of_every_recording.csv`. The names of the services belong to their owners, who have nothing to do with this project.

### AI voices, made by the owners of these collections
| Collection | AI system | License | Number | Used for |
|---|---|---|---|---|
| [oytunirl/xtts-vs-bark](https://github.com/oytunirl/xtts-vs-bark/tree/4b5de2c05479) `bark_b` | bark | MIT | 9 | practice |
| [devnen/Chatterbox-TTS-Server](https://github.com/devnen/Chatterbox-TTS-Server/tree/915ae289340e) `chatterbox_devnen` | devnen_voices | MIT | 28 | practice |
| [isHeSatoshi/pipecat-voice-tau2-retail](https://github.com/isHeSatoshi/pipecat-voice-tau2-retail/tree/c9201bfb649a) `chatterbox_tau2` | chatterbox | MIT | 241 | practice |
| [milansimek/voxloop](https://github.com/milansimek/voxloop/tree/0a1ccdeb0534) `chirp_voxloop` | Google Chirp 3 HD | MIT | 120 | practice |
| [apoorvdarshan/compilm](https://github.com/apoorvdarshan/compilm/tree/9b71cd49b252) `compilm` | ElevenLabs | MIT | 1 | practice |
| [hi-paris/CosyVoice2-EU](https://github.com/hi-paris/CosyVoice2-EU/tree/52318d6944cb) `cosy2_eu` | cosyvoice2 | Apache-2.0 | 32 | practice |
| [devnen/Dia-TTS-Server](https://github.com/devnen/Dia-TTS-Server/tree/14c8db426b4d) `dia_devnen` | devnen_voices | MIT | 43 | practice |
| [digitalsamba/agent-video-toolkit](https://github.com/digitalsamba/agent-video-toolkit/tree/4a9b3b4f2420) `digitalsamba` | digitalsamba_tts | MIT | 44 | practice |
| [thenauan/book-studio](https://github.com/thenauan/book-studio/tree/d10efc74f115) `edge_bookstudio` | Microsoft neural voices | MIT | 131 | test |
| [shariqbaig/oil-podcast-generator](https://github.com/shariqbaig/oil-podcast-generator/tree/99a3b77b0751) `edge_oilpodcast` | Microsoft neural voices | MIT | 150 | practice |
| [yaph/tts-samples](https://github.com/yaph/tts-samples/tree/04e0298f7a30) `edge_yaph` | Microsoft neural voices | MIT | 318 | practice |
| [emollick/audiologs](https://github.com/emollick/audiologs/tree/01f2b389042f) `eleven_audiologs` | ElevenLabs | MIT | 57 | test |
| [artemiimillier/englesy](https://github.com/artemiimillier/englesy/tree/ef41c042cf8e) `eleven_englesy` | ElevenLabs | MIT | 600 | practice |
| [phlppgdfry/harborvoice-ai](https://github.com/phlppgdfry/harborvoice-ai/tree/c992a9220365) `eleven_harbor` | ElevenLabs | MIT | 53 | test |
| [ruloCode/hermes-os](https://github.com/ruloCode/hermes-os/tree/d47b505d2263) `eleven_hermes` | ElevenLabs | MIT | 32 | practice |
| [HeyAnurAI/voice](https://github.com/HeyAnurAI/voice/tree/8e85ed208ce5) `eleven_heyanur` | ElevenLabs | Apache-2.0 | 75 | practice |
| [WSP001/SirJames-A2A-Studio](https://github.com/WSP001/SirJames-A2A-Studio/tree/541cb677f6cc) `eleven_sirjames` | ElevenLabs | MIT | 212 | practice |
| [aegisfleet/voice-visual-novel](https://github.com/aegisfleet/voice-visual-novel/tree/8aff242189b9) `eve_en` | aegis_tts | MIT | 65 | practice |
| [laurentftech/Podcast_generator](https://github.com/laurentftech/Podcast_generator/tree/cd1c1a341454) `gemini_podcast` | Google Gemini | MIT | 34 | test |
| [kuralle/syrinx](https://github.com/kuralle/syrinx/tree/c567fac9404b) `gemini_syrinx` | Google Gemini | MIT | 28 | practice |
| [zinojeng/gemini-tts](https://github.com/zinojeng/gemini-tts/tree/d2ba9cce9ded) `gemini_zinojeng` | Google Gemini | MIT | 31 | test |
| [AutoArk/GPA](https://github.com/AutoArk/GPA/tree/3ec1efb402d8) `gpa` | gpa | Apache-2.0 | 14 | practice |
| [mos-ks/jetson-tts-benchmark](https://github.com/mos-ks/jetson-tts-benchmark/tree/d7f4311861bf) `jetson` | jetson_mix | MIT | 48 | practice |
| [Core4ce/voice-auditions](https://github.com/Core4ce/voice-auditions/tree/f225c1df541a) `kokoro_auditions` | Kokoro | MIT | 108 | test |
| [Lyrapower/earth-online-guide](https://github.com/Lyrapower/earth-online-guide/tree/4c9ae56fd06a) `kokoro_ddj` | Kokoro | MIT | 186 | practice |
| [DanWahlin/kraken-isles](https://github.com/DanWahlin/kraken-isles/tree/28b2ac40d0b5) `kraken` | ElevenLabs and Azure | MIT | 299 | practice |
| [levante-framework/levante_translations](https://github.com/levante-framework/levante_translations/tree/f15d5e72973e) `levante_en` | ElevenLabs and PlayHT | MIT | 124 | practice |
| [levante-framework/levante_translations](https://github.com/levante-framework/levante_translations/tree/f15d5e72973e) `levante_other` | ElevenLabs and PlayHT | MIT | 70 | practice |
| [loudreader/loudkit](https://github.com/loudreader/loudkit/tree/5f245dd75b5a) `loudr1` | loudr_1 | Apache-2.0 | 70 | practice |
| [E0NIA/vaeil](https://github.com/E0NIA/vaeil/tree/0982d6d15983) `maya2_vaeil` | maya2_clone | Apache-2.0 | 74 | practice |
| [dqsq2e2/mimo-tts](https://github.com/dqsq2e2/mimo-tts/tree/61506160d386) `mimo` | mimo_tts | MIT | 51 | not used |
| [wang-h/natural-ai-podcast](https://github.com/wang-h/natural-ai-podcast/tree/be2243d86c9b) `minimax` | minimax | MIT | 2 | practice |
| [mirli-ai/soundbox](https://github.com/mirli-ai/soundbox/tree/7d250b85321f) `mirli` | mirli_mix | MIT | 28 | practice |
| [LAION-AI/moss-8b-voice-acting](https://github.com/LAION-AI/moss-8b-voice-acting/tree/53621cf088a1) `moss_laion` | moss_tts_8b | Apache-2.0 | 384 | practice |
| [ZuodaoTech/everyone-can-use-english](https://github.com/ZuodaoTech/everyone-can-use-english/tree/3d7991320469) `openai_1000h` | OpenAI | GPL-3.0 | 10 | practice |
| [renatoteodoro/ADA](https://github.com/renatoteodoro/ADA/tree/e78bb3ea4d82) `openai_ada` | OpenAI | MIT | 20 | practice |
| [rustykuntz/clideck](https://github.com/rustykuntz/clideck/tree/163381bc6acc) `openai_clideck` | OpenAI Realtime | MIT | 10 | test |
| [openai/openai-cookbook](https://github.com/openai/openai-cookbook/tree/0ce02037dd0a) `openai_cookbook` | OpenAI | MIT | 33 | test |
| [sudomichael/openspeech](https://github.com/sudomichael/openspeech/tree/86f48f547ba3) `openspeech` | 48 systems | license of each model, see data/models.json there | 266 | test |
| [0daycloud/openvoicecs-bench](https://github.com/0daycloud/openvoicecs-bench/tree/a2c700b25da1) `ovcs` | ovcs_tts | Apache-2.0 | 120 | practice |
| [pipecat-ai/pipecat-examples](https://github.com/pipecat-ai/pipecat-examples/tree/d1d860fde68c) `pipecat_clips` | ElevenLabs | BSD-2-Clause | 12 | test |
| [sankrantisrikar/outage-agent](https://github.com/sankrantisrikar/outage-agent/tree/c39e0bf49b23) `piper_outage` | piper | MIT | 27 | practice |
| [eugnmueller-87/PODCAST-STUDIO](https://github.com/eugnmueller-87/PODCAST-STUDIO/tree/0561be470227) `podcast_studio` | elevenlabs_edge | MIT | 212 | practice |
| [souzatharsis/podcastfy](https://github.com/souzatharsis/podcastfy/tree/053b54a0917e) `podcastfy` | podcastfy_mix | Apache-2.0 | 144 | practice |
| [avimar/freeswitch-sounds-polly](https://github.com/avimar/freeswitch-sounds-polly/tree/7b5d4f932097) `polly_neural` | Amazon Polly | MIT | 146 | practice |
| [avimar/freeswitch-sounds-polly](https://github.com/avimar/freeswitch-sounds-polly/tree/7b5d4f932097) `polly_standard` | Amazon Polly | MIT | 45 | practice |
| [Rajkumar2002-Rk/voice-agent-qa](https://github.com/Rajkumar2002-Rk/voice-agent-qa/tree/db419e9223be) `qa_say` | qa_tts | MIT | 19 | practice |
| [joaoelian204/fabelira](https://github.com/joaoelian204/fabelira/tree/751f24611035) `qwen_fabelira` | Qwen3-TTS | MIT | 60 | practice |
| [gabriele-mastrapasqua/qwen3-tts](https://github.com/gabriele-mastrapasqua/qwen3-tts/tree/ef339be58a77) `qwen_gabriele` | Qwen3-TTS | MIT | 65 | practice |
| [newgrit1004/qwen3-tts-triton](https://github.com/newgrit1004/qwen3-tts-triton/tree/c64873e6a792) `qwen_triton` | Qwen3-TTS | Apache-2.0 | 92 | practice |
| [milansimek/voxloop](https://github.com/milansimek/voxloop/tree/0a1ccdeb0534) `qwen_voxloop` | Qwen3-TTS | MIT | 86 | test |
| [nihalnihalani/reel-creation](https://github.com/nihalnihalani/reel-creation/tree/648d78c39f2f) `reel_creation` | ElevenLabs | MIT | 26 | test |
| [E0NIA/vaeil](https://github.com/E0NIA/vaeil/tree/0982d6d15983) `s2s_vaeil` | live phone agents (Gemini, GPT, Grok) | Apache-2.0 | 187 | practice |
| [CamSalda/the-finance-and-economics-papers-podcast](https://github.com/CamSalda/the-finance-and-economics-papers-podcast/tree/1b749b0270a3) `salda_podcast` | kokoro_qwen_mix | CC BY 4.0 | 176 | practice |
| [oytunirl/xtts-vs-bark](https://github.com/oytunirl/xtts-vs-bark/tree/4b5de2c05479) `seedvc_c` | seed_vc | MIT | 9 | practice |
| [OlegChe77/glasvo](https://github.com/OlegChe77/glasvo/tree/f5f485bbac78) `silero_en` | silero_v3 | MIT | 118 | practice |
| [OlegChe77/glasvo](https://github.com/OlegChe77/glasvo/tree/f5f485bbac78) `silero_ru` | silero_v3 | MIT | 20 | practice |
| [adventists-ai/sophon-realtime](https://github.com/adventists-ai/sophon-realtime/tree/a236102c1afa) `sophon` | live phone agents (Gemini, GPT, Grok) | Apache-2.0 | 18 | not used |
| [Danncode10/text-to-audio](https://github.com/Danncode10/text-to-audio/tree/deed3a024038) `text_to_audio` | elevenlabs_openai | MIT | 31 | practice |
| [neonbjb/tortoise-tts](https://github.com/neonbjb/tortoise-tts/tree/8a2563ecabe9) `tortoise` | tortoise | Apache-2.0 | 172 | practice |
| [SomehowLiving/Voxie](https://github.com/SomehowLiving/Voxie/tree/cff94f359336) `voxie` | voxie_mix | Apache-2.0 | 142 | practice |
| [bhavik-mangla/voxparity-bench](https://github.com/bhavik-mangla/voxparity-bench/tree/5a84994e204b) `voxparity` | voxparity_tts | Apache-2.0 | 81 | practice |
| [oytunirl/xtts-vs-bark](https://github.com/oytunirl/xtts-vs-bark/tree/4b5de2c05479) `xtts_bark_a` | XTTS v2 | MIT | 7 | practice |
| [al1ve1t/xttsv2_esd_train](https://github.com/al1ve1t/xttsv2_esd_train/tree/b83bcf5684a1) `xtts_esd` | XTTS v2 | MIT | 64 | practice |
| [Leohub3000/xtts-rpi](https://github.com/Leohub3000/xtts-rpi/tree/a693af1a2ed5) `xtts_rpi` | XTTS v2 | MIT | 58 | test |
| [moonshine-ai/moonshine](https://github.com/moonshine-ai/moonshine/tree/d8d8fa29d05c) `zipvoice_moon` | zipvoice | MIT | 15 | practice |
| [Zyphra/ZONOS3-Mini](https://github.com/Zyphra/ZONOS3-Mini/tree/9d9dfaae33f8) `zonos3` | zonos3_voices | MIT | 12 | not used |

### Recordings of real people
| Collection | Recordings | License | Number | Used for |
|---|---|---|---|---|
| [openai/openai-cookbook](https://github.com/openai/openai-cookbook/tree/0ce02037dd0a) `ami_cookbook` | real people | CC BY 4.0 (AMI Meeting Corpus) | 138 | test |
| [jhdeov/armenian-intonation](https://github.com/jhdeov/armenian-intonation/tree/24e239cd78ac) `armenian` | real people | CC BY 4.0 | 92 | practice |
| [omkar-nitsure/Accent-Adaptation-Codebooks](https://github.com/omkar-nitsure/Accent-Adaptation-Codebooks/tree/197bef65f4a2) `cv_accents` | real people | CC0 (Mozilla Common Voice) | 37 | test |
| [JonathanDoanePhD/audio-word-count-modeling](https://github.com/JonathanDoanePhD/audio-word-count-modeling/tree/84c5227f1bff) `cv_doane` | real people | CC0 (Mozilla Common Voice) | 2654 | practice |
| [raphael-ph/spectrogram-dreamer](https://github.com/raphael-ph/spectrogram-dreamer/tree/6d27459e612f) `cv_dreamer` | real people | CC0 (Mozilla Common Voice) | 89 | test |
| [Edemolt/PronunciationApp](https://github.com/Edemolt/PronunciationApp/tree/a2255edc094b) `cv_edemolt` | real people | CC0 (Mozilla Common Voice) | 218 | test |
| [MDS09-2025/SLR-model](https://github.com/MDS09-2025/SLR-model/tree/b628cba336c7) `cv_mds09` | real people | CC0 (Mozilla Common Voice) | 97 | test |
| [ckyang1124/SAKURA](https://github.com/ckyang1124/SAKURA/tree/a1fdb146f638) `cv_sakura` | real people | CC0 (Mozilla Common Voice) | 530 | practice |
| [ckyang1124/SAKURA](https://github.com/ckyang1124/SAKURA/tree/a1fdb146f638) `cv_sakura_xx` | real people | CC0 (Mozilla Common Voice) | 398 | practice |
| [GeorgeEliotArchive/AudioBooks](https://github.com/GeorgeEliotArchive/AudioBooks/tree/ae834dbefe6c) `eliot_books` | real people | LibriVox recordings, public domain (the collection: CC BY-NC-SA 4.0) | 240 | practice |
| [rajas-workbench/speech-recognition](https://github.com/rajas-workbench/speech-recognition/tree/263d54bf52a0) `libri_dev` | real people | CC BY 4.0 (LibriSpeech) | 678 | test |
| [lorenzosmusic/podcast](https://github.com/lorenzosmusic/podcast/tree/2ef0f70c83bb) `lorenzo_podcast` | real people | CC BY-SA 4.0 | 66 | practice |
| [cisco/multilingual-speech-testing](https://github.com/cisco/multilingual-speech-testing/tree/935c7ec90592) `lrac25_books` | real people | CC BY 4.0 | 204 | practice |
| [cisco/multilingual-speech-testing](https://github.com/cisco/multilingual-speech-testing/tree/935c7ec90592) `lrac25_clean` | real people | CC-BY | 90 | practice |
| [cisco/multilingual-speech-testing](https://github.com/cisco/multilingual-speech-testing/tree/935c7ec90592) `lrac25_mandarin` | real people | CC-BY-SA 4.0 | 30 | practice |
| [cisco/multilingual-speech-testing](https://github.com/cisco/multilingual-speech-testing/tree/935c7ec90592) `lrac25_noisy` | real people | CC-BY-SA-4.0 | 99 | practice |
| [cisco/multilingual-speech-testing](https://github.com/cisco/multilingual-speech-testing/tree/935c7ec90592) `lrac25_real` | real people | CC-BY-SA-4.0 | 90 | practice |
| [cisco/multilingual-speech-testing](https://github.com/cisco/multilingual-speech-testing/tree/935c7ec90592) `lrac25_room` | real people | CC-BY-SA-4.0 | 60 | practice |
| [cisco/multilingual-speech-testing](https://github.com/cisco/multilingual-speech-testing/tree/935c7ec90592) `lrac25_spanish` | real people | CC-BY-SA 4.0 | 30 | practice |
| [cisco/multilingual-speech-testing](https://github.com/cisco/multilingual-speech-testing/tree/935c7ec90592) `lrac26_clean` | real people | CC-BY-SA 4.0 | 60 | test |
| [cisco/multilingual-speech-testing](https://github.com/cisco/multilingual-speech-testing/tree/935c7ec90592) `lrac26_real` | real people | CC-BY-SA 4.0 | 90 | test |
| [AI-Lab-Makerere/Data4Good](https://github.com/AI-Lab-Makerere/Data4Good/tree/2f2d2aeed879) `luganda` | real people | CC0 | 111 | practice |
| [jimbozhang/speechocean762](https://github.com/jimbozhang/speechocean762/tree/613968e3b0b7) `ocean762` | real people | free for commercial and non-commercial use (README) | 898 | practice and test (different people) |
| [mxochicale/open-science-stories-2021](https://github.com/mxochicale/open-science-stories-2021/tree/63a9a02ffe6d) `openscience` | real people | CC0 | 10 | practice |
| [rhasspy/dataset-voice-cathy](https://github.com/rhasspy/dataset-voice-cathy/tree/c51cb971036a) `rh_cathy` | real people | CC0 | 29 | practice |
| [rhasspy/dataset-voice-flemishguy](https://github.com/rhasspy/dataset-voice-flemishguy/tree/2576e9c8e5b6) `rh_flemish` | real people | CC0 | 30 | practice |
| [rhasspy/dataset-voice-kathleen](https://github.com/rhasspy/dataset-voice-kathleen/tree/c51cb971036a) `rh_kathleen` | real people | CC0 | 29 | practice |
| [rhasspy/dataset-voice-kerstin](https://github.com/rhasspy/dataset-voice-kerstin/tree/f73127135cf8) `rh_kerstin` | real people | CC0 | 30 | practice |
| [rhasspy/dataset-voice-nathalie](https://github.com/rhasspy/dataset-voice-nathalie/tree/3b3e91f39d13) `rh_nathalie` | real people | CC0 | 26 | practice |
| [sarahjuan/sarawakmalay](https://github.com/sarahjuan/sarawakmalay/tree/4caa110fa8da) `sarawak` | real people | CC0 | 37 | practice |
| [ppnplus/thai-parliament-speech-dataset](https://github.com/ppnplus/thai-parliament-speech-dataset/tree/1d59d34ef0cf) `thai_parliament` | real people | CC0 | 100 | practice |

Also used for practice, from experiment 1: LibriSpeech and VCTK (CC BY 4.0), HarperValleyBank (CC BY 4.0) and our own AI clips made with ZipVoice, kNN-VC, VITS, Matcha-TTS, Pocket TTS, Kokoro, KittenTTS, Piper, MeloTTS, Coqui TTS and Tortoise TTS. For 1,464 machine-made copies of real practice recordings: Vocos (MIT), HiFi-GAN (MIT), WORLD (BSD) and Descript Audio Codec (MIT).

Everyday sounds: noise from the Microsoft Scalable Noisy Speech Dataset (MIT). Noise remover for practice: GTCRN by X. Rong (MIT). Voice comparison: CAM++ of 3D-Speaker (Apache 2.0).
