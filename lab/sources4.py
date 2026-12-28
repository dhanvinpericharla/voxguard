"""New voices for version 4 (experiment 3): today's services, December 2026. Same form as sources.py.
Rules: public GitHub collection with an open license; the owner's notes were read first; the owner says or his program shows that a machine made the sounds. Nothing from Hugging Face.
"copies": a machine copied a person's voice (made and published by the owner of the collection). Used only for measuring and learning, never published by us.
Left out because the open license does not clearly cover the voices: first-word, Gita, duong-ve-sai-gon, pushkar_portfolio, daily-fret, state-of-voice-agents, anetto.dev, video-studio, world-of-claudecraft, dsh_laivox, foltio, the ElevenLabs clips in storytake, Night-Nine (non-commercial).
Left out because the words belong to a commercial game: spoken-wow, sf1-port, plantsgame, por. Left out because the owner does not want AI companies to use it: franken_tts, hackstudio-lite.
"""

P = r"\.(mp3|wav|m4a|ogg)$"
AI = [
    # ---- scored by version 3 on December 28 before the split was made: only for practice
    (
        "e4_rayfin",
        "spatney/rayfin-fabricator",
        r"^scripts/videos/public/audio/lessons/.*/vo/.*\.mp3$",
        "eleven_v4",
        "MIT",
        dict(cap=120),
    ),
    (
        "e4_kalmar",
        "fltman/kalmar-wasteland",
        r"^public/audio/voice-.*\.mp3$",
        "eleven_v4",
        "MIT",
        dict(cap=30),
    ),
    (
        "e4_lexicommons",
        "Imaginative-Prompting/lexicommons",
        r"^public/audio/starter-word-order/(?P<v>ido|emma)/.*\.mp3$",
        "eleven_v4",
        "CC-BY-4.0",
        dict(cap=82, lang="other", join=True),
    ),
    (
        "e4_ember",
        "KorbiQWeidinger/ember-isle",
        r"^src/town/voices/.*\.mp3$|^public/boss/audio/line-.*\.mp3$",
        "eleven_v4",
        "MIT",
        dict(cap=120),
    ),
    (
        "clone_cartesia_natsec",
        "masterfung/natsec-hackathon",
        r"^fixtures/user/clone_cartesia_\d+\.wav$",
        "cartesia",
        "MIT",
        dict(cap=24),
    ),
    # ---- ElevenLabs
    (
        "e4_psychopomp",
        "kitlangton/psychopomp",
        r"^scenes/pr-walkthrough/narration/.*\.(mp3|wav)$|^scenes/.*/audio/voices/.*\.mp3$|^scenes/high-council/media/.*\.mp3$",
        "eleven_v4",
        "MIT",
        dict(cap=80),
    ),
    (
        "e4_wardly",
        "makquella/wardly",
        r"^films/wardly-next-step/audio/vo/vo\d+\.wav$",
        "eleven_v4",
        "MIT",
        dict(cap=12),
    ),
    (
        "e4_meganet",
        "cdomotor-g/MegaNet",
        r"^data/(explainers|bulletins)/voice/.*\.mp3$",
        "eleven_v4",
        "MIT",
        dict(cap=35, parts=2),
    ),
    (
        "e4_scope",
        "victorbrodsky/scope",
        r"^tour/audio-segments/small/mp3/.*\.mp3$",
        "eleven_v4",
        "AGPL-3.0",
        dict(cap=51),
    ),
    (
        "e4_whitefire",
        "ZacharyZcR/WhitefirePass",
        r"^public/audio/voice/(?P<v>[a-z]+)/.*\.(mp3|ogg|opus|webm|m4a|wav)$",
        "eleven_v4",
        "MIT",
        dict(cap=170, lang="other", join=True),
    ),
    (
        "e4_dreamcut",
        "lukemun/dreamcut",
        r"^public/voice-previews/elevenlabs-v4/(?P<v>.*)\.mp3$",
        "eleven_v4",
        "Apache-2.0",
        dict(cap=21),
    ),
    (
        "e4_wordatlas",
        "designfuchen/word-atlas",
        r"^public/atlas/audio/(?P<v>ex2?)/.*\.mp3$",
        "eleven_v4",
        "CC-BY-4.0",
        dict(cap=160),
    ),
    (
        "e3_verdict",
        "TimothyVang/verdict-dfir",
        r"^scripts/make-demo-video/public/audio/.*\.mp3$",
        "eleven_v3",
        "Apache-2.0",
        dict(cap=36),
    ),
    (
        "e3_hokkaido",
        "lukasluecke/living-hokkaido",
        r"^public/audio/voice/(?!ja/).*\.mp3$",
        "eleven_v3",
        "MIT",
        dict(cap=80),
    ),
    (
        "e3_alchemists",
        "falvarez1/alchemists-descent",
        r"^public/audio/(voice|duel)/.*\.mp3$|^audition/(voices|announcer)/.*\.mp3$",
        "eleven_v3",
        "MIT",
        dict(cap=170),
    ),
    (
        "e3_remotion",
        "diko0071/remotion-video-skills",
        r"^public/vo/(?P<v>[^/]+)/.*\.mp3$",
        "eleven_v3",
        "MIT",
        dict(cap=110),
    ),
    (
        "e3_altres",
        "jcv99/Altres-Ulls",
        r"^public/narrator/consequences/(?P<v>es|ca)/.*\.mp3$|^content/.*\.mp3$",
        "eleven_v3",
        "MIT",
        dict(cap=90, lang="other"),
    ),
    (
        "e3_shopfront",
        "RAK2315/shopfront-agent",
        r"^video/public/voice/.*\.mp3$",
        "eleven_v3",
        "MIT",
        dict(cap=43),
    ),
    (
        "e3_videokit",
        "aiqadam/video-kit",
        r"^videos/[^/]+/assets/voice/(?P<v>en|ru|uz)/.*\.mp3$",
        "eleven_v3",
        "MIT",
        dict(cap=60, lang=r"/en/"),
    ),
    (
        "em_bayeux",
        "paulbenard01/Bayeux-Tapestry",
        r"^public/audio/narration/(?P<v>en|fr)/.*\.mp3$",
        "eleven_v2",
        "MIT",
        dict(cap=90, lang=r"/en/"),
    ),
    (
        "ex_maude",
        "1aGh/maude",
        r"^scripts/video/final/public/(v5|intro2|introv2)/audio/vo/vo-\d+\.mp3$",
        "eleven_other",
        "MIT",
        dict(cap=30),
    ),
    (
        "ex_launches",
        "ieasybooks/launches",
        r"^faqieh/audio/vo/.*/(?P<v>en|ar)/.*\.(mp3|wav)$",
        "eleven_other",
        "MIT",
        dict(cap=110, lang=r"/en/"),
    ),
    (
        "ef_sei",
        "sei-studio/sei",
        r"^src/renderer/public/voice-previews/(?P<v>[A-Za-z0-9]{20})-[a-z]+\.mp3$",
        "eleven_flash",
        "AGPL-3.0",
        dict(cap=330, lang=r"-en\.mp3", join=True),
    ),
    ("ex_ollie", "Rahat-ch/ollie", r"^public/voice/.*\.mp3$", "eleven_other", "MIT", dict(cap=110)),
    (
        "ex_bee",
        "Shruichan/virtual-bee-swarm",
        r"^unity/VirtualBeeSwarm/Assets/Resources/BeeswaxLines/.*\.mp3$|^bee-scout/hive/lines/scout_audio/.*\.mp3$",
        "eleven_other",
        "MIT",
        dict(cap=100),
    ),
    (
        "ex_wersagt",
        "ma3u/wer-sagt-ja",
        r"^public/audio/(frage|loesung)-.*\.mp3$",
        "eleven_other",
        "AGPL-3.0",
        dict(cap=80, lang="other"),
    ),
    (
        "ex_nautilo",
        "agentsea/nautilo",
        r"^packages/server/src/onboarding/audio/(?P<v>en|es)/.*\.mp3$",
        "eleven_other",
        "MIT",
        dict(cap=35, lang=r"/en/"),
    ),
    # ---- other services
    (
        "cartesia_skyline",
        "at-src/skylinecalls",
        r"^public/demo-audio/(?P<v>guide|line-[a-z]+)-\d+\.mp3$",
        "cartesia",
        "MIT",
        dict(cap=73),
    ),
    (
        "cartesia_rsmine",
        "Udodov666/rsmine",
        r"^public/tts-demo/(?P<v>.*)\.wav$",
        "cartesia",
        "MIT",
        dict(cap=9, lang="other"),
    ),
    (
        "cartesia_livetik",
        "dedy45/livetik",
        r"^apps/controller/static/tts-samples/cartesia-.*\.wav$",
        "cartesia",
        "MIT",
        dict(cap=9, lang="other"),
    ),
    (
        "minimax_anatomy",
        "h1bomb/anatomy-presentation",
        r"^public/audio/(?P<v>en|zh)/.*\.mp3$",
        "minimax",
        "ISC",
        dict(cap=110, lang=r"/en/"),
    ),
    (
        "minimax_wolfcha",
        "oil-oil/wolfcha",
        r"^public/audio/narrator/(?P<v>en|zh)/.*\.mp3$",
        "minimax",
        "Apache-2.0",
        dict(cap=54, lang=r"/en/"),
    ),
    (
        "minimax_dreamcut",
        "lukemun/dreamcut",
        r"^public/voice-previews/minimax-speech-2\.8/(?P<v>.*)\.mp3$",
        "minimax",
        "Apache-2.0",
        dict(cap=45, lang=r"English"),
    ),
    (
        "fish_docs",
        "fishaudio/docs",
        r"^(snippets/drama-3|samples)/.*\.mp3$",
        "fish",
        "CC-BY-4.0",
        dict(cap=24, parts=2, lang=r"(english|samples/)"),
    ),
    (
        "fish_openads",
        "skroski/open-ads",
        r"^web/public/open-help/v2/.*\.mp3$",
        "fish",
        "GPL-2.0",
        dict(cap=48, lang="other"),
    ),
    (
        "fish_interview",
        "moai-james/google-interview-warmup-clone",
        r"^public/voice_files/(?P<v>en|zh)_.*\.mp3$",
        "fish",
        "MIT",
        dict(cap=100, lang=r"/en_"),
    ),
    (
        "fish_kachi",
        "cookabc/Kachi",
        r"^public/audio/.*-(?P<v>gb|us)\.mp3$",
        "fish",
        "AGPL-3.0",
        dict(cap=300, join=True),
    ),
    (
        "fish_crackio",
        "RafalOfficial/Crackio",
        r"^public/assets/(voice/previews|voice/models|voices)/(?P<v>.*)\.mp3$",
        "fish",
        "MIT",
        dict(cap=40),
    ),
    (
        "inworld_meetlkg",
        "meetlkg/meetlkg",
        r"^static/voice-inworld/.*\.mp3$",
        "inworld",
        "Unlicense",
        dict(cap=102),
    ),
    (
        "inworld_yam",
        "qinyu-cyber/yam-live-scenes",
        r"^public/audio/prebaked/.*\.mp3$",
        "inworld",
        "MIT",
        dict(cap=36),
    ),
    (
        "inworld_erg",
        "isc/web-erg",
        r"^public/audio/(?P<v>[0-9a-f-]+)/.*\.mp3$",
        "inworld",
        "MIT",
        dict(cap=100),
    ),
    (
        "gemini_dreamcut",
        "lukemun/dreamcut",
        r"^public/voice-previews/gemini-3\.8-tts/(?P<v>.*)\.mp3$",
        "gemini",
        "Apache-2.0",
        dict(cap=30),
    ),
    (
        "gemini_klex",
        "stagewise-io/klex",
        r"^apps/website/public/voice-previews/(en|de)/(?P<v>gemini-[^/]+/[^/]+)\.mp3$",
        "gemini",
        "Apache-2.0",
        dict(cap=170, lang=r"/en/"),
    ),
    (
        "gemini_nico",
        "nicochase/hermes-gemini-live-inline",
        r"^assets/voice-previews/(?P<v>.*)\.mp3$",
        "gemini",
        "MIT",
        dict(cap=30),
    ),
    (
        "gemini_feybon",
        "Laticent/feybon",
        r"^docs/public/voice-samples/gemini/(?P<v>.*)\.mp3$",
        "gemini",
        "AGPL-3.0",
        dict(cap=30),
    ),
    (
        "gemini_storytake",
        "opus-pro/storytake",
        r"^presets/voice-over/previews/preview-gemini-(?P<v>.*)\.mp3$",
        "gemini",
        "AGPL-3.0",
        dict(cap=30),
    ),
    (
        "gemini_kindvoice",
        "gary542/kindvoice-aac",
        r"^public/audio/.*\.mp3$",
        "gemini",
        "MIT",
        dict(cap=300, join=True),
    ),
    (
        "gemini_mindpal",
        "M1rw/MindPal",
        r"^frontend/assets/voice-previews/(?P<v>.*)\.mp3$",
        "gemini",
        "MIT",
        dict(cap=24, lang="other"),
    ),
    (
        "openai_klex",
        "stagewise-io/klex",
        r"^apps/website/public/voice-previews/(en|de)/(?P<v>gpt-[^/]+/[^/]+)\.mp3$",
        "openai",
        "Apache-2.0",
        dict(cap=150, lang=r"/en/"),
    ),
    (
        "openai_wallacast",
        "wjeroen/wallacast",
        r"^frontend/public/voice-previews/gpt_4o_mini_tts--(?P<v>.*)\.mp3$",
        "openai",
        "MIT",
        dict(cap=12),
    ),
    (
        "openai_interview",
        "taylorparsons/interview-practice-app",
        r"^app/static/voices/(?P<v>.*)-preview\.mp3$",
        "openai",
        "MIT",
        dict(cap=10),
    ),
    (
        "openai_specter",
        "YourStreamingTools/BotOfTheSpecter",
        r"^cdn/help/tts/(?P<v>[a-z]+)_sample\.wav$",
        "openai",
        "AGPL-3.0",
        dict(cap=12),
    ),
    (
        "mai_dreamcut",
        "lukemun/dreamcut",
        r"^public/voice-previews/mai-voice-2\.1/(?P<v>.*)\.mp3$",
        "microsoft",
        "Apache-2.0",
        dict(cap=97, lang=r"/en-"),
    ),
    (
        "azure_sudar",
        "Dhanikesh-Karunanithi/Sudar",
        r"^sudar-learn/public/audio/voice-previews/(?P<v>.*)\.mp3$",
        "microsoft",
        "Apache-2.0",
        dict(cap=21, lang=r"/en-"),
    ),
    (
        "edge_juanlara",
        "JuanLara18/portfolio",
        r"^front/public/blog/audio(-es)?/(?P<v>[^/]+)/.*\.mp3$",
        "microsoft",
        "MIT",
        dict(cap=60, lang=r"/audio/"),
    ),
    (
        "aura_dreamcut",
        "lukemun/dreamcut",
        r"^public/voice-previews/aura-2/(?P<v>.*)\.mp3$",
        "deepgram",
        "Apache-2.0",
        dict(cap=90, lang=r"-en\.mp3"),
    ),
    (
        "parler_byteminus",
        "thanvi47/ByteminusVoiceStudio",
        r"^public/voice-previews/v1/parler-(?P<v>[A-Za-z]+)\..*\.mp3$",
        "parler",
        "GPL-3.0",
        dict(cap=68),
    ),
    (
        "mithi_byteminus",
        "thanvi47/ByteminusVoiceStudio",
        r"^public/voice-previews/v1/mithi-(?P<v>.*)\.mp3$",
        "mithi",
        "GPL-3.0",
        dict(cap=20, lang="other"),
    ),
    ("kokoro_meetlkg", "meetlkg/meetlkg", r"^static/voice/.*\.mp3$", "kokoro", "Unlicense", dict(cap=40)),
    # ---- first planned as services without any practice; the benchmark below then brought HeyGen, Murf and xAI into the practice, so only Voxtral and ByteDance stay unknown
    (
        "murf_asha",
        "imRahul05/asha-saathi",
        r"^public/voice-samples/(?P<v>.*)\.mp3$",
        "murf",
        "MIT",
        dict(cap=27, lang=r"/en-"),
    ),
    (
        "heygen_dreamcut",
        "lukemun/dreamcut",
        r"^public/voice-previews/heygen-voice-1/(?P<v>.*)\.mp3$",
        "heygen",
        "Apache-2.0",
        dict(cap=10),
    ),
    (
        "voxtral_dreamcut",
        "lukemun/dreamcut",
        r"^public/voice-previews/voxtral-tts-3/(?P<v>.*)\.mp3$",
        "voxtral",
        "Apache-2.0",
        dict(cap=30, lang=r"/(en|gb)_"),
    ),
    (
        "grok_dreamcut",
        "lukemun/dreamcut",
        r"^public/voice-previews/grok-voice-1/(?P<v>.*)\.mp3$",
        "grok",
        "Apache-2.0",
        dict(cap=5),
    ),
    (
        "seed_frametell",
        "sitor-ai/frametell",
        r"^packages/voice/samples/(?P<v>.*)\.mp3$",
        "bytedance",
        "AGPL-3.0",
        dict(cap=21, lang=r"/en_"),
    ),
    (
        "seed_vlog",
        "eddie19822/Video-make-money",
        r"^server/data/voice-previews/seed-tts-2\.0/(?P<v>.*)\.mp3$",
        "bytedance",
        "MIT",
        dict(cap=10, lang="other"),
    ),
    # ---- copies of Common Voice speakers made by students in Toulouse with three open copying programs
    (
        "copies_thales",
        "Enzo77360/THALES_2025",
        r"^I_Augmentation_Strategies/III_TTS_samples/(?P<v>en|fr)/(CoquiTTS|Fish_speech|FishSpeech|ZipVoice)/.*\.(wav|mp3)$",
        "copies_open",
        "MIT",
        dict(cap=36, lang=r"/en/"),
    ),
]
HUMAN = [
    (
        "real_natsec",
        "masterfung/natsec-hackathon",
        r"^fixtures/user/real_\d+\.wav$",
        "human",
        "MIT",
        dict(cap=20),
    ),
    (
        "cv_official",
        "common-voice/common-voice-asr",
        r"^Common-voice-asr/data/raw/mini_cv/(?P<v>common_voice_en_\d+)\.mp3$",
        "human",
        "CC0 (Common Voice)",
        dict(cap=205),
    ),
    (
        "cv_mini",
        "TowardSpring/Whisper-Any2Chinese",
        r"^data/(en|ug)_mini/data/[a-z]+/(?P<v>common_voice_(en|ug)_\d+)\.mp3$",
        "human",
        "CC0 (Common Voice)",
        dict(cap=200, lang=r"_en_"),
    ),
    (
        "cv_shield",
        "gp1234/voiceshield_team",
        r"^code/assets/audio/original_audio/(?P<v>common_voice_en_\d+)\.mp3$",
        "human",
        "CC0 (Common Voice)",
        dict(cap=60),
    ),
    (
        "cv_thales",
        "Enzo77360/THALES_2025",
        r"^I_Augmentation_Strategies/III_TTS_samples/(en|fr)/Originaux/(?P<v>.*)\.(mp3|wav)$",
        "human",
        "CC0 (Common Voice)",
        dict(cap=6, lang=r"/en/"),
    ),
    (
        "digits_mnist",
        "soerenab/AudioMNIST",
        r"^data/(?P<v>\d\d)/\d_\d\d_[01]\.wav$",
        "human",
        "MIT",
        dict(cap=1200, join=True),
    ),
    (
        "dendi",
        "Jamiil92/Dendi-of-Parakou-multi-speaker-speech-dataset",
        r"^dataset/(?P<v>male|female)/.*\.wav$",
        "human",
        "CC0-1.0",
        dict(cap=240, lang="other", join=True),
    ),
    # telephone announcements spoken by professional speakers in studios (FreeSWITCH; the set of Allison Smith is from 2017, the others are older: all before the copying programs of today)
    (
        "fs_allison",
        "freeswitch/freeswitch-sounds",
        r"^en/us/allison/(?P<v>ivr|voicemail|conference|misc|time)/(48000|44000)/.*\.wav$",
        "human",
        "CC-BY-3.0",
        dict(cap=170, join=True),
    ),
    (
        "fs_callie",
        "freeswitch/freeswitch-sounds",
        r"^en/us/callie/(?P<v>ivr|voicemail|conference|misc|time)/(48000|44000)/.*\.wav$",
        "human",
        "CC-BY-3.0",
        dict(cap=170, join=True),
    ),
    (
        "fs_june",
        "freeswitch/freeswitch-sounds",
        r"^(en|fr)/ca/june/(?P<v>ivr|voicemail|conference|misc|time)/(48000|44000)/.*\.wav$",
        "human",
        "CC-BY-3.0",
        dict(cap=170, join=True, lang="other"),
    ),
    (
        "fs_karina",
        "freeswitch/freeswitch-sounds",
        r"^pt/BR/karina/(?P<v>ivr|voicemail|conference|misc|time)/(48000|44000)/.*\.wav$",
        "human",
        "CC-BY-3.0",
        dict(cap=170, join=True, lang="other"),
    ),
    (
        "fs_mario",
        "freeswitch/freeswitch-sounds",
        r"^es/ar/mario/(?P<v>ivr|voicemail|conference|misc|time)/(48000|44000)/.*\.wav$",
        "human",
        "CC-BY-3.0",
        dict(cap=170, join=True, lang="other"),
    ),
    (
        "fs_elena",
        "freeswitch/freeswitch-sounds",
        r"^ru/RU/elena/(?P<v>ivr|voicemail|conference|misc|time)/(48000|44000)/.*\.wav$",
        "human",
        "CC-BY-3.0",
        dict(cap=170, join=True, lang="other"),
    ),
    (
        "fs_kirill",
        "freeswitch/freeswitch-sounds",
        r"^ru/RU/kirill/(?P<v>ivr|voicemail|conference|misc|time)/(48000|44000)/.*\.wav$",
        "human",
        "CC-BY-3.0",
        dict(cap=170, join=True, lang="other"),
    ),
    (
        "fs_vika",
        "freeswitch/freeswitch-sounds",
        r"^ru/RU/vika/(?P<v>ivr|voicemail|conference|misc|time)/(48000|44000)/.*\.wav$",
        "human",
        "CC-BY-3.0",
        dict(cap=170, join=True, lang="other"),
    ),
    (
        "fs_jakob",
        "freeswitch/freeswitch-sounds",
        r"^sv/se/jakob/(?P<v>ivr|voicemail|conference|misc|time)/(48000|44000)/.*\.wav$",
        "human",
        "CC-BY-3.0",
        dict(cap=170, join=True, lang="other"),
    ),
    (
        "game_0ad",
        "0ad/0ad",
        r"^binaries/data/mods/public/audio/voice/(?P<v>[a-z]+)/civ/.*\.ogg$",
        "human",
        "CC-BY-SA-3.0",
        dict(cap=200, lang="other", join=True),
    ),
]
# ---------------- a public benchmark of speech programs (github.com/5uck1ess/tts-bench, MIT license, branch gh-pages; found on December 28, 00:42)
# It holds 33 paid services and about 110 open programs that all say the same sentences, each in a ready-made voice and many also as a copy of a person who agreed to be copied (two different people: one for the services, one for the open programs).
# Only programs with an open license are used (Apache, MIT, GPL, AGPL, CC BY, OpenRAIL); 40 programs with "non-commercial", "research" or other special licenses are left out.
BENCH = "5uck1ess/tts-bench_pages"
OPEN = "audio8 audio8_fast audio8_realistic auroratts chotu flock_goldfinch flock_junco hojo_40m hojo_80m inflect_micro inflect_nano kittentts kittentts08 kokoro kokoro_turbo luxtts maya1 melotts ming ming_tiny orpheus parler phonon_31m piper pocket pocket_18m qwentts qwentts_06b_custom qwentts_fast ribt sanotts_amy sanotts_heart_nano scyllasband soprano supertonic supratts tinyvoca vaniq velvet_small vibevoice vibevoice_15b vibevoice_7b zonos3_mini zonos3_small chatterbox chatterbox_turbo cosyvoice dia dots_tts firered3 longcat_1b longcat_3p5b mars5 metavoice miotts_06b miratts moss_tts moss_tts_v15 moss_tts_nano neutts_air neutts_nano openvoice sesame sopro sopro_streaming step_editx styletts2 voxcpm voxmel_03b voxmel_06b zipvoice zonos zonos2".split()
FRESH = dict(
    audio8=["audio8", "audio8_fast", "audio8_realistic"],
    auroratts=["auroratts"],
    dots=["dots_tts"],
    firered=["firered3"],
    flock=["flock_goldfinch", "flock_junco"],
    hojo=["hojo_40m", "hojo_80m"],
    longcat=["longcat_1b", "longcat_3p5b"],
    luxtts=["luxtts"],
    ming=["ming", "ming_tiny"],
    miotts=["miotts_06b"],
    miratts=["miratts"],
    ribt=["ribt"],
    scyllasband=["scyllasband"],
    sopro=["sopro", "sopro_streaming"],
    step=["step_editx"],
    supratts=["supratts"],
    voxcpm=["voxcpm"],
    voxmel=["voxmel_03b", "voxmel_06b"],
    mars5=["mars5"],
    metavoice=["metavoice"],
)  # programs that no other collection of ours has


def lot_open(n=9, seed="VoxGuard experiment 3, December 28, 2026"):
    import hashlib

    f = sorted(FRESH, key=lambda k: hashlib.sha256(f"{seed}|{k}".encode()).hexdigest())[:n]
    return sorted(sum([FRESH[k] for k in f], []))


OPEN_TEST = lot_open()
OPEN_LEARN = [k for k in OPEN if k not in OPEN_TEST]
PAID_LEARN = "eleven_v4 eleven_v4_turbo heygen_voice1 speechify_simba35 murf_falcon21 fish_drama3 fish_s3_pro minimax_speech28hd resemble_ultra cartesia_sonic36 gemini38_flash_tts inworld_tts2 openai_gpt4o_mini_tts openai_realtime21 mai_voice21 deepgram_flux_tts xai_tts".split()  # the best-known websites: VoxGuard should know them, so they are for practice. (Other recordings of most of them are in the locked test, from other collections.)
PAID_TEST = "assemblyai_tts1 async_flash15 bland_speech3 boson_higgs31 giggy_tts gradium_tts palabra_tts phonic_merritt rime_coda smallest_lightning31pro soniox_tts2 spero_v1 stepaudio3_tts voicefinder_voyager1 voxtral3_tts vui_luna".split()  # the other 16 services stay locked away: VoxGuard never practices with them
any_of = lambda L: "(?P<v>" + "|".join(sorted(L, key=len, reverse=True)) + ")"
loc = lambda L, k: rf"^(linux|windows)-{k}/{any_of(L)}_(cpu|cuda|mps)_p\d+\.wav$"
hos = lambda L, k: rf"^hosted/{any_of(L)}/{k}/p\d+_t\d+\.(wav|mp3)$"
AI += [
    ("bench_open", BENCH, loc(OPEN_LEARN, "default"), "bench open", "MIT", dict(cap=520, lang=r"_p[1-4]\.")),
    (
        "bench_open_copy",
        BENCH,
        loc(OPEN_LEARN, "cloning"),
        "bench open copies",
        "MIT",
        dict(cap=420, lang=r"_p[1-4]\."),
    ),
    (
        "bench_paid",
        BENCH,
        hos(PAID_LEARN, "default"),
        "bench services",
        "MIT",
        dict(cap=400, lang=r"p[1-4]_"),
    ),
    (
        "bench_paid_copy",
        BENCH,
        hos(PAID_LEARN, "cloning"),
        "bench service copies",
        "MIT",
        dict(cap=400, lang=r"p[1-4]_"),
    ),
    ("locked_open", BENCH, loc(OPEN_TEST, "default"), "bench open", "MIT", dict(cap=400, lang=r"_p[1-4]\.")),
    (
        "locked_open_copy",
        BENCH,
        loc(OPEN_TEST, "cloning"),
        "bench open copies",
        "MIT",
        dict(cap=400, lang=r"_p[1-4]\."),
    ),
    (
        "locked_paid",
        BENCH,
        hos(PAID_TEST, "default"),
        "bench services",
        "MIT",
        dict(cap=400, lang=r"p[1-4]_"),
    ),
    (
        "locked_paid_copy",
        BENCH,
        hos(PAID_TEST, "cloning"),
        "bench service copies",
        "MIT",
        dict(cap=400, lang=r"p[1-4]_"),
    ),
    # two more people who published a copy of their own voice (ElevenLabs), and voices from India in a scam-call trainer: for practice
    (
        "copy_hoto",
        "hoto1000/hoto-lol",
        r"^audio/where-power-and-identity-cross\.mp3$",
        "eleven copy",
        "MIT",
        dict(cap=1, parts=16),
    ),
    (
        "copy_anton",
        "AntonEbsen/antonebsen.dk",
        r"^public/assets/audio/.*\.mp3$",
        "eleven copy",
        "GPL-3.0",
        dict(cap=4, parts=10, lang=r"-en\.mp3"),
    ),
    (
        "gnani_sentinel",
        "Hrishvith/scam_sentinel",
        r"^frontend/audio/(scenes|practice|scams|report)/.*-(?P<v>en|hi|kn)(-\d+)?\.mp3$",
        "gnani",
        "MIT",
        dict(cap=110, lang=r"-en(-\d+)?\.mp3"),
    ),
    # a blogger who lets a copy of his own voice (ElevenLabs v4) read his posts ("The blog reads itself now, in my voice", October 20, 2026)
    (
        "copy_varyvoda",
        "IgorVaryvoda/new-varyvoda.com",
        r"^static/audio/posts/.*\.mp3$",
        "eleven_v4 copy",
        "Apache-2.0",
        dict(cap=29, parts=2),
    ),
]
HUMAN += [
    (
        "real_benchref",
        BENCH,
        r"^(?P<v>hosted|linux-cloning)/_reference\.wav$",
        "human",
        "MIT",
        dict(cap=2, parts=9),
    )
]  # the two people who were copied: their real recordings


# ---------------- found on December 28 between 06:50 and 07:20, after the test was drawn: everything here is only for practice.
# Six people who published a copy of their own voice, one more Cartesia voice, and one sentence in up to ten languages by 389 voices of eleven services.
# Found, but not used, because the owner's notes do not clearly allow it: kraken-isles (a game with 30 voices of the ElevenLabs "Voice Library": only the code is MIT), sustainable-builder (the author's own copied voice, "not for reuse without permission"), adeonir.dev (the text of the site is not open), prashishh/xyz (the license belongs to the template), Fractal_Reality (special license with duties), MengTo/Skills (the voice belongs to an example person).
def _show(repo, path):
    import subprocess

    return subprocess.run(
        ["git", "-C", f"/voxguard/raw/v3/trees/{repo.replace('/', '_')}", "show", f"HEAD:{path}"],
        capture_output=True,
        text=True,
    ).stdout


_table = {}


def vibe(service):
    """The files of next-vibe have a number made from voice, language and sentence; this finds the voice again (same sum as in the project: FNV-1a, 64 bits)."""

    def who(f):
        import re

        if "vibe" not in _table:
            r = "techfreaque/next-vibe"
            d = "src/vibe/agent/text-to-speech/voice-samples/"
            text = dict(re.findall(r'^  ([a-z]{2}): "(.*)",$', _show(r, d + "constants.ts"), re.M))
            T = _table["vibe"] = {}
            for voice, langs in re.findall(
                r'"?([a-z][A-Za-z0-9_.-]+)"?:\s*"([a-z ]+)"', _show(r, d + "manifest.ts")
            ):
                for l in langs.split():
                    h = 0xCBF29CE484222325
                    for b in f"{voice}\n{l}\n{text[l]}".encode():
                        h = ((h ^ b) * 0x100000001B3) % 2**64
                    T[f"public/voice-samples/vs-{h:016x}.mp3"] = (voice, "en" if l == "en" else "other")
        a = _table["vibe"].get(f)
        return a if a and a[0].startswith(service) else None

    return who


VIBE = ("techfreaque/next-vibe", r"^public/voice-samples/vs-[0-9a-f]+\.mp3$")
LATE = [
    (
        "copy_abyzov",
        "anton-abyzov/specweave",
        r"^(docs-site/remotion/join-tutorial/public/vo|video/opus55-projects/assets/vo)/.*\.mp3$",
        "eleven_v4 copy",
        "MIT",
        dict(cap=80),
    ),
    (
        "copy_melafrit",
        "melafrit/template_cours",
        r"^site/assets/media/(voix|podcasts)/.*\.mp3$",
        "eleven_v4 copy",
        "MIT / CC-BY-4.0",
        dict(cap=8, parts=12, lang=r"[-.]en\.mp3"),
    ),
    (
        "copy_yann",
        "yanndebray/programming-GPTs",
        r"^data/audio/enYann-.*\.mp3$",
        "eleven copy",
        "MIT",
        dict(cap=1, parts=5),
    ),
    (
        "copy_cardbox",
        "Aryainguz/cardbox",
        r"^site/media/cardbox-explainer\.mp4$",
        "copies_open",
        "MIT",
        dict(cap=1, parts=6),
    ),
    (
        "copy_fernando",
        "fernando-moretes/aws-builder-workshops",
        r"^website/public/media/.*\.(en|pt)\.(mp3|mp4)$",
        "copies_open",
        "MIT",
        dict(cap=10, parts=8, lang=r"\.en\."),
    ),
    (
        "copy_metagraph",
        "DesignMaster-Solutions/metagraph-watch",
        r"^video/demo\.mp4$",
        "copies_open",
        "MIT",
        dict(cap=1, parts=16),
    ),
    (
        "cartesia_rowan",
        "HarperZ9/flywheel",
        r"^desktop/assets/rowan/action-cues/cartesia-rowan-complete-pack/audio/.*\.wav$",
        "cartesia",
        "MIT",
        dict(cap=186, join=True),
    ),
] + [
    (f"vibe_{n}", *VIBE, fam, "MIT", dict(cap=2000, who=vibe(n)))
    for n, fam in (
        ("deepgram", "deepgram"),
        ("elevenlabs", "eleven_other"),
        ("mai", "microsoft"),
        ("inworld", "inworld"),
        ("minimax", "minimax"),
        ("gemini", "gemini"),
        ("openai", "openai"),
        ("qwen3", "qwen3"),
        ("orpheus", "orpheus-tts"),
        ("xai", "xai"),
        ("polly", "amazon"),
        ("kokoro", "kokoro"),
    )
]  # not taken: the 30 Voxtral voices, because Voxtral stays unknown to VoxGuard until the test
AI += LATE
# ---------------- which AI collections stay locked away for the final test? Drawn by lot, before anybody or any program listened to them.
GROUPS = dict(
    eleven=[
        "e4_psychopomp",
        "e4_wardly",
        "e4_meganet",
        "e4_scope",
        "e4_whitefire",
        "e4_dreamcut",
        "e4_wordatlas",
        "e3_verdict",
        "e3_hokkaido",
        "e3_alchemists",
        "e3_remotion",
        "e3_altres",
        "e3_shopfront",
        "e3_videokit",
        "em_bayeux",
        "ex_maude",
        "ex_launches",
        "ef_sei",
        "ex_ollie",
        "ex_bee",
        "ex_wersagt",
        "ex_nautilo",
    ],
    cartesia=["cartesia_skyline", "cartesia_rsmine", "cartesia_livetik"],
    minimax=["minimax_anatomy", "minimax_wolfcha", "minimax_dreamcut"],
    fish=["fish_docs", "fish_openads", "fish_interview", "fish_kachi", "fish_crackio"],
    inworld=["inworld_meetlkg", "inworld_yam", "inworld_erg"],
    gemini=[
        "gemini_dreamcut",
        "gemini_klex",
        "gemini_nico",
        "gemini_feybon",
        "gemini_storytake",
        "gemini_kindvoice",
        "gemini_mindpal",
    ],
    openai=["openai_klex", "openai_wallacast", "openai_interview", "openai_specter"],
    others=[
        "mai_dreamcut",
        "azure_sudar",
        "edge_juanlara",
        "aura_dreamcut",
        "parler_byteminus",
        "mithi_byteminus",
        "kokoro_meetlkg",
    ],
)
MANY = dict(eleven=7, cartesia=1, minimax=1, fish=2, inworld=1, gemini=2, openai=1, others=1)


def lot(seed="VoxGuard experiment 3, December 28, 2026"):
    import hashlib

    h = lambda k: hashlib.sha256(f"{seed}|{k}".encode()).hexdigest()
    return sorted(k for g, v in GROUPS.items() for k in sorted(v, key=h)[: MANY[g]])


NEW = ["murf_asha", "heygen_dreamcut", "voxtral_dreamcut", "grok_dreamcut", "seed_frametell", "seed_vlog"]
COPIES = ["copies_thales", "copy_varyvoda"]
LOCKED = ["locked_open", "locked_open_copy", "locked_paid", "locked_paid_copy"]
TEST_AI = lot() + NEW + COPIES + LOCKED
UNKNOWN = [
    "voxtral_dreamcut",
    "seed_frametell",
    "seed_vlog",
] + LOCKED  # services and programs that VoxGuard never practiced with
TEST_HUMAN = [
    "cv_official",
    "cv_mini",
    "cv_thales",
    "digits_mnist",
    "dendi",
    "fs_callie",
    "fs_june",
    "fs_vika",
    "fs_jakob",
    "game_0ad",
]  # collections of real people that stay locked away; the others (real_natsec, real_benchref, cv_shield, fs_allison, fs_karina, fs_mario, fs_elena, fs_kirill) are for practice
if __name__ == "__main__":
    assert len({q[0] for q in AI}) == len(AI) and all(
        k in {q[0] for q in AI} for v in GROUPS.values() for k in v
    )
    print(len(AI), "AI collections,", len(HUMAN), "of real people")
    print("locked away, drawn by lot:", lot())
    print("locked away, services never practiced with:", NEW, "| copies made by others:", COPIES)
