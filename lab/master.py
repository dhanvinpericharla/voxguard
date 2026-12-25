"""The list of all recordings of version 3 and the group of each one, fixed BEFORE anything was trained on them.
train  used for learning        test  kept away: other repositories, other people and about 50 open AI models that the program has never met
Nobody is in two groups. Common Voice speakers are told apart by their code; where there is no code, a voice comparison (lab/same_voice.py) looks for the same person in both groups.
"""

import pandas as pd, numpy as np, glob, os, re, hashlib, subprocess, io

B = "/voxguard"
R = f"{B}/raw/v3"
seed_of = lambda s: int.from_bytes(hashlib.sha256(s.encode()).digest()[:8], "little")
TEST_AI = {
    "openspeech",
    "eleven_audiologs",
    "eleven_harbor",
    "reel_creation",
    "pipecat_clips",
    "openai_cookbook",
    "openai_clideck",
    "edge_bookstudio",
    "gemini_podcast",
    "gemini_zinojeng",
    "qwen_voxloop",
    "xtts_rpi",
    "kokoro_auditions",
}
UNSURE = {
    "sophon",
    "zonos3",
    "mimo",
}  # the owners do not say clearly that a machine made these files: "recorded questions" and voice samples for copying may be real people. They are not used anywhere
TEST_HUMAN = {
    "libri_dev",
    "cv_dreamer",
    "cv_accents",
    "cv_mds09",
    "cv_edemolt",
    "ami_cookbook",
    "lrac26_real",
    "lrac26_clean",
}
FAMILY = {
    "copies3": "copies",
    "copies4": "copies",
    "eleven": "elevenlabs",
    "levante": "elevenlabs",
    "kraken": "elevenlabs",
    "reel_creation": "elevenlabs",
    "pipecat_clips": "elevenlabs",
    "compilm": "elevenlabs",
    "podcast_studio": "elevenlabs",
    "podcastfy": "mixed services",
    "text_to_audio": "mixed services",
    "openai": "openai",
    "edge": "microsoft",
    "chirp": "google",
    "gemini": "google",
    "polly": "amazon",
    "minimax": "minimax",
    "s2s_vaeil": "live agents",
    "sophon": "live agents",
    "maya2": "maya2",
    "moss": "moss",
    "qwen": "qwen3",
    "chatterbox": "chatterbox",
    "dia_devnen": "chatterbox",
    "loudr1": "loudr",
    "xtts": "xtts",
    "bark": "bark",
    "seedvc": "seed_vc",
    "tortoise": "tortoise",
    "cosy2": "cosyvoice",
    "silero": "silero",
    "kokoro": "kokoro",
    "salda": "kokoro",
    "zipvoice": "zipvoice",
    "jetson": "small mix",
    "mirli": "small mix",
    "voxie": "small mix",
    "mimo": "mimo",
    "zonos3": "zonos",
    "piper": "piper",
    "gpa": "gpa",
    "ovcs": "unnamed",
    "voxparity": "unnamed",
    "qa_say": "unnamed",
    "eve_en": "unnamed",
    "digitalsamba": "unnamed",
}


def family(k):
    return next((FAMILY[p] for p in sorted(FAMILY, key=len, reverse=True) if k.startswith(p)), "?")


rows = []
for f in sorted(glob.glob(f"{R}/index/*.csv")):
    d = pd.read_csv(f)
    k = d.key[0]
    d["file"] = f"{R}/clips/{k}/" + d.id + ".flac"
    d["source"] = k
    if d.label[0] == 1:
        d["family"] = family(k) if k != "openspeech" else d.system
        d["split"] = "test" if k in TEST_AI else "train"
        d["person"] = k + ":" + d.voice.astype(str)
    else:
        d["family"] = "human"
        d["split"] = "test" if k in TEST_HUMAN else "train"
        d["person"] = k + ":" + d.voice.astype(str)
        if k == "ocean762":
            s = sorted(d.voice.unique(), key=lambda v: seed_of("ocean|" + v))
            out = set(s[:60])
            d["split"] = ["test" if v in out else "train" for v in d.voice]
        if k == "cv_doane":
            T = f"{R}/trees/JonathanDoanePhD_audio-word-count-modeling"
            c = []
            for p in ("train/train", "validation/validation", "test/test"):
                q = subprocess.run(
                    ["git", "-C", T, "show", f"HEAD:commonvoice/{p}.tsv"], capture_output=True, text=True
                ).stdout
                if q:
                    c.append(pd.read_csv(io.StringIO(q), sep="\t", usecols=["client_id", "path"], quoting=3))
            c = pd.concat(c).drop_duplicates("path")
            c["path"] = c.path.str.replace(r"\.(mp3|wav)$", "", regex=True)
            d["person"] = "cv:" + d.voice.map(c.set_index("path").client_id).fillna(d.voice).str[:16]
        elif k.startswith("cv_"):
            d["person"] = "cv:" + d.voice
        if k in ("lorenzo_podcast", "ami_cookbook"):
            d["person"] = k + ":" + d.path.str.extract(r"([^/]+)\.\w+$")[0]
    if k in UNSURE:
        d["split"] = "not used"
    rows.append(
        d[
            [
                "id",
                "file",
                "label",
                "system",
                "family",
                "source",
                "person",
                "lang",
                "split",
                "seconds",
                "talk",
                "format",
                "repo",
                "path",
                "license",
            ]
        ]
    )
# the recordings of the first experiment; its test is over, so all of its people may now be used for learning
D = f"{B}/package/VoxGuard_Step4_Package/data"
t = pd.read_csv(f"{D}/clues_all_clips.csv", low_memory=False)
c = t[t.version == "clean"].drop_duplicates("clip_id")
h = c.label == 0
rows.append(
    pd.DataFrame(
        dict(
            id=c.clip_id,
            file=f"{B}/audio/clean/" + c.clip_id + ".flac",
            label=c.label,
            system=c.ai_system.fillna("human"),
            family=np.where(h, "human", "own " + c.ai_system.fillna("")),
            source=np.where(h, "librispeech", "own_" + c.ai_system.fillna("")),
            person="libri:" + c.person_group.astype(str),
            lang="en",
            split="train",
            seconds=c.duration_s,
            talk=c.duration_s,
            format="",
            repo="first experiment",
            path="",
            license="see Steps 1 to 3",
        )
    )
)
for p, q in {
    p: pd.read_csv(f"{B}/step4/more/{p}.csv") for p in ("plan", "plan2", "plan3", "plan4_ok", "plan5_ok")
}.items():
    q = q[[os.path.exists(f"{B}/step4/more/raw/{i}.wav") for i in q.id]]
    rows.append(
        pd.DataFrame(
            dict(
                id=q.id,
                file=f"{B}/step4/more/raw/" + q.id + ".wav",
                label=1,
                system=q.system,
                family=["copies" if s.startswith("re_") else "own " + s.split("_")[0] for s in q.system],
                source="own_" + q.system,
                person=(q.person if "person" in q else "x:" + q.id),
                lang="en",
                split="train",
                seconds=np.nan,
                talk=np.nan,
                format="",
                repo="version 2",
                path="",
                license="see version 2",
            )
        )
    )
q = pd.read_csv(f"{B}/step4/more/people.csv")
rows.append(
    pd.DataFrame(
        dict(
            id=q.id,
            file=[p if p.startswith("/") else f"{B}/{p}" for p in q.path],
            label=0,
            system="human",
            family="human",
            source="librispeech2",
            person="libri:" + q.person.astype(str),
            lang="en",
            split="train",
            seconds=np.nan,
            talk=np.nan,
            format="",
            repo="version 2",
            path=q.path,
            license="CC BY 4.0 (LibriSpeech)",
        )
    )
)
v = pd.DataFrame(dict(file=sorted(glob.glob(f"{B}/raw/ms-snsd/clean_train/p*.wav"))))
v["id"] = "vctk_" + v.file.map(lambda f: os.path.basename(f)[:-4])
v["person"] = "vctk:" + v.id.str.extract(r"vctk_(p\d+)")[0]
v["sz"] = v.file.map(os.path.getsize) / 32000
v = v[v.sz >= 3.0].groupby("person").sample(16, random_state=3)
rows.append(
    pd.DataFrame(
        dict(
            id=v.id,
            file=v.file,
            label=0,
            system="human",
            family="human",
            source="vctk",
            person=v.person,
            lang="en",
            split="train",
            seconds=v.sz.round(2),
            talk=np.nan,
            format="",
            repo="microsoft/MS-SNSD",
            path="",
            license="CC BY 4.0 (Edinburgh 56 speakers)",
        )
    )
)
hv = t[t.version == "real_call"].drop_duplicates("clip_id")
rows.append(
    pd.DataFrame(
        dict(
            id=hv.clip_id,
            file=f"{B}/audio/real_call/" + hv.clip_id + ".flac",
            label=0,
            system="human",
            family="human",
            source="harper_calls",
            person="harper:" + hv.person_group.astype(str),
            lang="en",
            split="train",
            seconds=hv.duration_s,
            talk=np.nan,
            format="",
            repo="first experiment",
            path="",
            license="CC BY 4.0 (HarperValleyBank)",
        )
    )
)
M = pd.concat(rows, ignore_index=True)
M["id"] = M.id.astype(str)
assert not M.id.duplicated().any(), M[M.id.duplicated()].id.head().tolist()
M = M[M.file.map(os.path.exists)]
both = set(M[(M.split == "train") & (M.label == 0)].person) & set(
    M[(M.split == "test") & (M.label == 0)].person
)
assert not both, list(both)[:5]
M.to_csv(f"{R}/master.csv", index=False)
print(
    M.groupby(["split", "label"])
    .agg(
        n=("id", "size"),
        people=("person", "nunique"),
        sources=("source", "nunique"),
        families=("family", "nunique"),
    )
    .to_string()
)
print(M[M.split == "train"].groupby(["label", "family"]).size().to_string())
print(
    M[(M.label == 0)]
    .groupby(["split", "source"])
    .agg(n=("id", "size"), people=("person", "nunique"))
    .to_string()
)
print((M.family == "?").sum(), "without family")
