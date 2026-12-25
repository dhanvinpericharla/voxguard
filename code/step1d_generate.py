"""Step 1d. Synthesise the planned AI clips (text-to-speech systems). Any number of workers can share the list."""

import sys, os, time, numpy as np, pandas as pd, soundfile as sf

sys.path.insert(0, "/voxguard/code")
import vg_tts

OUT = "/voxguard/audio/ai_raw"
os.makedirs(OUT, exist_ok=True)
LOCK = OUT + "/.locks"
os.makedirs(LOCK, exist_ok=True)
J = pd.read_csv("/voxguard/tables/ai_plan.csv", dtype={"clone_of": str, "voice": str})
J = J[J.generator != "knnvc"]
J["chunk"] = (J.order * 10).astype(int)
J = J.sort_values(["chunk", "generator", "order"])
models, spent, made, t00 = {}, {}, {}, time.time()


def read_ref(p):
    xs = [sf.read(q, dtype="float32") for q in p.split("|")]
    sr = xs[0][1]
    return np.concatenate([x for x, _ in xs]), sr


for r in J.itertuples():
    o = f"{OUT}/{r.clip_id}.wav"
    try:
        os.close(os.open(f"{LOCK}/{r.clip_id}", os.O_CREAT | os.O_EXCL))
    except FileExistsError:
        continue
    if os.path.exists(o):
        continue
    g = r.generator
    if g not in models:
        models[g] = vg_tts.load(g, threads=1)
    t0 = time.time()
    kw = {}
    if g in ("zipvoice", "pocket"):
        x, sr = read_ref(r.ref)
        kw = dict(ref=x, ref_sr=sr, ref_text=r.ref_text, seed=int(r.seed))
    try:
        y, sr = vg_tts.synth(models[g], g, r.text, sid=0 if pd.isna(r.sid) else int(r.sid), **kw)
    except Exception as e:
        print("ERR", r.clip_id, repr(e)[:120], flush=True)
        continue
    if len(y) < sr * 0.5:
        print("SHORT", r.clip_id, len(y) / sr, flush=True)
        continue
    sf.write(o, y / max(1.0, float(np.abs(y).max()) / 0.97), sr, subtype="PCM_16")
    spent[g] = spent.get(g, 0) + time.time() - t0
    made[g] = made.get(g, 0) + len(y) / sr
    n = sum(1 for _ in os.scandir(OUT)) - 1
    if n % 25 == 0:
        print(
            n,
            "clips",
            round(time.time() - t00),
            "s | speed",
            {k: round(spent[k] / made[k], 2) for k in made},
            flush=True,
        )
print("DONE", round(time.time() - t00), {k: round(v / 3600, 2) for k, v in made.items()}, flush=True)
