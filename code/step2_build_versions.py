"""Step 2. Give every clip the same clean-up, then make its two phone-quality copies.
usage: python step2_build_versions.py worker n_workers [only_real|only_ai]      (safe to re-run; finished clips are skipped)

Same clean-up for real and AI: one channel, 16 kHz, 0.10 s kept before the first and after the last word, equal speech level
(-26 dB), and the same very faint hiss 50 dB under the speech. The hiss matters: AI clips contain perfect digital silence that no
microphone records, and a model would happily learn that instead of a voice clue."""

import sys, os, re, glob, json, hashlib, numpy as np, pandas as pd, soundfile as sf, soxr

sys.path.insert(0, "/voxguard/code")
import vg_phone as vp, vg_features as vf

B = "/voxguard"
T = f"{B}/tables"
R = f"{B}/raw"
k, n = int(sys.argv[1]), int(sys.argv[2])
only = sys.argv[3] if len(sys.argv) > 3 else ""
OUT = {v: f"{B}/audio/{v}" for v in ("clean", "phone_ideal", "phone_real")}
[os.makedirs(p, exist_ok=True) for p in OUT.values()]
KIND = r"/(AirConditioner|AirportAnnouncements|Babble|CopyMachine|Munching|NeighborSpeaking|Neighbor|ShuttingDoor|SqueakyChair|Typing|VacuumCleaner|WasherDryer)_\d+\.wav$"  # Freesound CC0 recordings only
NZ = {
    s: sorted(f for f in glob.glob(f"{R}/ms-snsd/{d}/*.wav") if re.search(KIND, f))
    for s, d in (("train", "noise_train"), ("test", "noise_test"))
}
cache = {}


def noise8(f):
    if f not in cache:
        z, s = sf.read(f)
        z = z if z.ndim == 1 else z[:, 0]
        cache[f] = soxr.resample(z, s, 8000)
    return cache[f]


def clean_up(p, a=None, b=None):
    x, sr = sf.read(p)
    x = x if x.ndim == 1 else x.mean(1)
    if sr != 16000:
        x = soxr.resample(x, sr, 16000, quality="VHQ")
    x = x - x.mean()
    q, h = vf.vad_prob(x / (np.abs(x).max() + 1e-9) * 0.7, 16000)
    S = vf.segments(q, h)
    if not S:
        return None
    i, j = max(0, int((S[0][0] - 0.10) * 16000)), min(len(x), int((S[-1][1] + 0.10) * 16000))
    x = x[i:j]
    x = x / vp.active_rms(x, 16000) * 10 ** (-26 / 20)
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(p.encode()).digest()[:8], "little"))
    x = x + rng.normal(0, 10 ** (-76 / 20), len(x))
    return np.clip(x, -0.999, 0.999)


real = pd.read_csv(f"{T}/real_selection.csv", dtype={"spk": str})
ai = pd.read_csv(f"{T}/ai_plan.csv")
L = (
    [dict(clip_id=r.clip_id, src=r.path, group=r.clip_id, split=r.split) for r in real.itertuples()]
    if only != "only_ai"
    else []
)
if only != "only_real":
    L += [
        dict(clip_id=r.clip_id, src=f"{B}/audio/ai_raw/{r.clip_id}.wav", group=r.text_from, split=r.split)
        for r in ai.itertuples()
    ]
L = L[k::n]
log = open(f"{T}/_versions_{only or 'all'}_{k}.jsonl", "a")
done = 0
for q in L:
    f = {v: f"{OUT[v]}/{q['clip_id']}.{'flac' if v == 'clean' else 'wav'}" for v in OUT}
    if os.path.exists(f["phone_real"]) or not os.path.exists(q["src"]):
        continue
    x = clean_up(q["src"])
    if x is None or len(x) < 16000:
        print("no speech", q["clip_id"], flush=True)
        continue
    s = vp.draw_settings(q["group"], NZ["test" if q["split"] == "test" else "train"])
    y, info = vp.phone_real(x, s, noise8(s["noise"]))
    sf.write(f["clean"], x, 16000, subtype="PCM_16")
    sf.write(f["phone_ideal"], vp.phone_ideal(x), 8000, subtype="ULAW")
    sf.write(f["phone_real"], y, 8000, subtype="ULAW")
    s["noise"] = os.path.basename(s["noise"])[:-4]
    log.write(json.dumps(dict(clip_id=q["clip_id"], dur_clean=len(x) / 16000, **s, **info)) + "\n")
    log.flush()
    done += 1
    if done % 200 == 0:
        print(done, len(L), flush=True)
print("DONE", done, flush=True)
