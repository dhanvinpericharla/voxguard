"""An extra table, made AFTER the test. The plan calls the whole collection "openspeech" unknown, because VoxGuard had never met it. But some of its 48 models also occur in our practice material, through other collections (Kokoro, Piper, XTTS and others).
This program counts only the models whose names appear nowhere in the practice material. It changes no result of the plan.
usage: python new_models.py        writes results3/only_new_models.csv and only_new_models.json"""

import sys, json, numpy as np, pandas as pd

sys.path.insert(0, "/voxguard/lab")
sys.argv = [sys.argv[0], "test"]
import final3 as f3, vg_stats as vs

# known through other collections, or built on a known model (OpenVoice uses MeloTTS), or a mix that we cannot check (the two benchmarks)
MET = [
    "bark",
    "chatterbox",
    "chatterbox-nano",
    "chatterbox-turbo",
    "cosyvoice2",
    "dia",
    "kitten-tts-2",
    "kittentts",
    "kokoro-82m",
    "kokoro-hosted-v1",
    "melotts",
    "moss-tts-nano",
    "openvoice-v2",
    "piper",
    "pocket-tts",
    "qwen3-tts",
    "xtts-v2",
    "local-benchmark-v1",
    "open-benchmark-v1",
]
D = pd.read_csv(f"{f3.OUT}/every_recording.csv", low_memory=False)
u = D[D.source == f3.NEW]
new = sorted(set(u.system) - set(MET))
assert len(new) + len(MET) == u.system.nunique(), (len(new), len(MET), u.system.nunique())
rows = []
for k in ("clean", "file", "mic", "replay", "phone_good", "phone_bad"):
    d = D[(D.kind == k) & ((D.label == 0) | D.system.isin(new) & (D.source == f3.NEW))].reset_index(drop=True)
    w = f3.W(d)
    a = d[d.label == 1]
    g = w[0][d.label.values == 1]
    e = {j: vs.curves(d.label.values, d[j].values, w) for j in ("both", "all clues", "frequency")}
    rows.append(
        dict(
            sound=k,
            models=a.system.nunique(),
            recordings=len(a),
            **{x: round(100 * float(g[(a.word == x).values].sum()), 1) for x in ("real", "unsure", "fake")},
            **{f"error_{j}".replace(" ", "_"): f3.show(v) for j, v in e.items()},
        )
    )
T = pd.DataFrame(rows)
T.to_csv(f"{f3.OUT}/only_new_models.csv", index=False)
json.dump(dict(new=new, met=MET), open(f"{f3.OUT}/only_new_models.json", "w"), indent=1)
print(len(new), "new models:", ", ".join(new))
print(T.to_string(index=False))
