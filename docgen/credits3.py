"""Writes the list of all recordings of version 3 (results/sources_of_every_recording.csv in the repository) and the table of collections for CREDITS.md and the report.
usage: python credits3.py       reads raw/v3/index/*.csv and master.csv; writes docgen/sources3.json and docgen/sources3_every_recording.csv
"""

import csv, glob, json, collections

B = "/voxguard"
R = f"{B}/raw/v3"
M = {r["id"]: r for r in csv.DictReader(open(f"{R}/master.csv"))}
every, table = [], []
NAME = {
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
for f in sorted(glob.glob(f"{R}/index/*.csv")):
    L = list(csv.DictReader(open(f)))
    k = L[0]["key"]
    for r in L:
        every.append(
            dict(
                id=r["id"],
                group=M[r["id"]]["split"] if r["id"] in M else "not used",
                kind="AI" if r["label"] == "1" else "real",
                system=r["system"],
                repository="https://github.com/" + r["repo"] if "/" in r["repo"] else r["repo"],
                version=r["commit"],
                file=r["path"],
                license=r["license"],
                seconds=r["seconds"],
            )
        )
    if k == "copies3":
        continue
    s = collections.Counter(r["system"] for r in L)
    table.append(
        dict(
            key=k,
            kind="AI" if L[0]["label"] == "1" else "real",
            system=NAME.get(L[0]["system"], L[0]["system"]) if len(s) == 1 else f"{len(s)} systems",
            repo=L[0]["repo"],
            commit=L[0]["commit"],
            license=L[0]["license"],
            n=len(L),
            minutes=round(sum(float(r["seconds"]) for r in L) / 60),
            group="/".join(sorted({M[r["id"]]["split"] for r in L if r["id"] in M})),
        )
    )
json.dump(table, open(f"{B}/docgen/sources3.json", "w"), indent=0)
w = csv.DictWriter(
    open(f"{B}/docgen/sources3_every_recording.csv", "w", newline=""), fieldnames=list(every[0])
)
w.writeheader()
w.writerows(every)
print(len(table), "collections,", len(every), "recordings")
print(collections.Counter((t["kind"], t["group"]) for t in table))
print(sorted({t["system"] for t in table}))
