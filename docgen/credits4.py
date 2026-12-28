"""Writes the list of all recordings of version 4 (results/experiment3/sources_of_every_recording.csv in the repository) and the table of collections for CREDITS.md, the report and the reference list.
usage: python credits4.py       reads raw/v3/index/*.csv and master4.csv; writes docgen/sources4.json and docgen/sources4_every_recording.csv
"""

import csv, glob, json, collections, sys

sys.path.insert(0, "/voxguard/lab")
import sources4 as S

B = "/voxguard"
R = f"{B}/raw/v3"
csv.field_size_limit(10**8)
M = {r["id"]: r for r in csv.DictReader(open(f"{R}/master4.csv"))}
every, table = [], []
OLD = {
    "elevenlabs": "ElevenLabs",
    "elevenlabs_azure": "ElevenLabs and Azure",
    "elevenlabs_playht": "ElevenLabs and PlayHT",
    "openai_tts": "OpenAI",
    "openai_realtime": "OpenAI Realtime",
    "microsoft_neural": "Microsoft neural voices",
    "gemini_tts": "Google Gemini",
    "google_chirp3_hd": "Google Chirp 3 HD",
    "amazon_polly": "Amazon Polly",
    "qwen3_tts": "Qwen3-TTS",
    "kokoro": "Kokoro",
    "xtts_v2": "XTTS v2",
    "live_agents": "live phone agents (Gemini, GPT, Grok)",
    "human": "real people",
}
NEW = {
    "eleven_v4": "ElevenLabs v4",
    "eleven_v3": "ElevenLabs v3",
    "eleven_v2": "ElevenLabs v2",
    "eleven_flash": "ElevenLabs Flash",
    "eleven_other": "ElevenLabs",
    "eleven_v4 copy": "ElevenLabs v4, copy of a person",
    "eleven copy": "ElevenLabs, copy of a person",
    "cartesia_clone": "Cartesia, copy of a person",
    "cartesia": "Cartesia",
    "minimax": "MiniMax",
    "fish": "Fish Audio",
    "inworld": "Inworld",
    "gemini": "Google Gemini",
    "openai": "OpenAI",
    "microsoft": "Microsoft (Azure, Edge, MAI)",
    "deepgram": "Deepgram",
    "parler": "Parler",
    "mithi": "Mithi",
    "kokoro": "Kokoro",
    "copies_open": "copies by open programs",
    "gnani": "Gnani",
    "heygen": "HeyGen",
    "voxtral": "Mistral Voxtral",
    "grok": "xAI Grok",
    "xai": "xAI Grok",
    "qwen3": "Qwen3-TTS",
    "amazon": "Amazon Polly",
    "orpheus-tts": "Orpheus",
    "bytedance": "ByteDance Seed",
    "murf": "Murf",
    "bench services": "paid voice websites of the benchmark, ready-made voices",
    "bench service copies": "paid voice websites of the benchmark, copies of a person",
    "bench open": "open programs of the benchmark, ready-made voices",
    "bench open copies": "open programs of the benchmark, copies of a person",
}
new = {q[0] for q in S.AI + S.HUMAN}
word = {"train": "practice", "test": "final test of experiment 3"}
for f in sorted(glob.glob(f"{R}/index/*.csv")):
    L = list(csv.DictReader(open(f)))
    if "job" in L[0]:  # our own copies of everyday recordings
        for r in L:
            every.append(
                dict(
                    id=r["id"],
                    group="practice",
                    kind="AI",
                    system=r["maker"],
                    voice="copy of " + r["person"],
                    repository="made by us from recording "
                    + r["reference"]
                    + " of collection "
                    + r["source"],
                    version="",
                    file="",
                    license="our own copy of an open recording; not published",
                    seconds=r["seconds"],
                )
            )
        continue
    k = L[0]["key"]
    for r in L:
        every.append(
            dict(
                id=r["id"],
                group=word.get(M[r["id"]]["split"], "not used") if r["id"] in M else "not used",
                kind="AI" if r["label"] == "1" else "real",
                system=r["system"],
                voice=r.get("voice", ""),
                repository=(
                    "https://github.com/" + r["repo"].replace("tts-bench_pages", "tts-bench")
                    if "/" in r["repo"]
                    else r["repo"]
                ),
                version=r["commit"],
                file=r["path"],
                license=r["license"],
                seconds=r["seconds"],
            )
        )
    if k == "copies3":
        continue
    s = collections.Counter(r["system"] for r in L)
    names = NEW if k in new else OLD
    ai = L[0]["label"] == "1"
    table.append(
        dict(
            key=k,
            round="new in version 4" if k in new else "since version 3",
            kind="AI" if ai else "real",
            system=(
                (names.get(L[0]["system"], L[0]["system"]) if len(s) == 1 else f"{len(s)} systems")
                if ai
                else "real people"
            ),
            repo=L[0]["repo"].replace("tts-bench_pages", "tts-bench"),
            commit=L[0]["commit"],
            license=L[0]["license"],
            n=len(L),
            voices=len({r.get("voice", "") for r in L}),
            minutes=round(sum(float(r["seconds"]) for r in L) / 60),
            group=" and ".join(sorted({word.get(M[r["id"]]["split"], "not used") for r in L if r["id"] in M}))
            or "not used",
        )
    )
V = [
    t for t in table if t["key"].startswith("vibe_")
]  # one repository with the voices of many services: one row
if V:
    table = [t for t in table if t not in V] + [
        dict(
            V[0],
            key="next-vibe",
            system="one sentence by voices of " + ", ".join(sorted({t["system"] for t in V})),
            n=sum(t["n"] for t in V),
            voices=sum(t["voices"] for t in V),
            minutes=sum(t["minutes"] for t in V),
        )
    ]
json.dump(table, open(f"{B}/docgen/sources4.json", "w"), indent=0)
w = csv.DictWriter(
    open(f"{B}/docgen/sources4_every_recording.csv", "w", newline=""), fieldnames=list(every[0])
)
w.writeheader()
w.writerows(every)
print(len(table), "collections,", len(every), "recordings")
print(collections.Counter((t["round"], t["kind"], t["group"]) for t in table))
print(sorted({t["system"] for t in table if t["round"] == "new in version 4"}))
print("licenses:", collections.Counter(t["license"] for t in table if t["round"] == "new in version 4"))
