"""Step 3b. Two side experiments on a balanced subset of the long passages.
  damage : give each kind of phone damage ALONE, to see which damage breaks which clue
  length : cut 4 s and 10 s windows, to see how much audio each clue needs
usage: python step3b_damage_and_length.py worker n_workers"""

import sys, os, csv, glob, re, numpy as np, pandas as pd, soundfile as sf, soxr

sys.path.insert(0, "/voxguard/code")
import vg_phone as vp, vg_features as vf

B = "/voxguard"
T = f"{B}/tables"
k, n = int(sys.argv[1]), int(sys.argv[2])
COL = ["clip_id", "experiment", "condition"] + sum(vf.CLUES.values(), [])
A = pd.read_csv(f"{T}/ai_plan.csv")
A = A[(A.part == "L") & A.clip_id.map(lambda c: os.path.exists(f"{B}/audio/phone_real/{c}.wav"))]
A = A.sort_values("order").groupby("generator").head(36)
H = sorted(set(A.text_from))
H = [h for h in H if os.path.exists(f"{B}/audio/phone_real/{h}.wav")]
rs = np.random.default_rng(4)
H = list(rs.permutation(H)[:240])
ids = [(c, t) for c, t in zip(A.clip_id, A.text_from)] + [(h, h) for h in H]
ids.sort()
NZ = f"{B}/raw/ms-snsd/noise_train/Babble_1.wav"
z, s = sf.read(NZ)
z = soxr.resample(z if z.ndim == 1 else z[:, 0], s, 8000)
base = dict(
    noise="Babble_1",
    noise_pos=0.2,
    snr_db=99.0,
    level_db=0.0,
    tilt_db_oct=0.0,
    codec="none",
    loss=0.0,
    burst=2.0,
    buffer_per_min=0.0,
)
COND = {
    "8 kHz only": None,
    "300-3,400 Hz band": None,
    "band + G.711": {},
    "+ noise 20 dB": dict(snr_db=20.0),
    "+ noise 10 dB": dict(snr_db=10.0),
    "+ noise 5 dB": dict(snr_db=5.0),
    "+ packet loss 3%": dict(loss=0.03),
    "+ packet loss 10%": dict(loss=0.10),
    "+ buffering 8/min": dict(buffer_per_min=8.0),
    "+ GSM mobile codec": dict(codec="gsm"),
    "+ Opus 12 kbit/s": dict(codec="opus"),
}
f = open(f"{T}/_side_{k}.csv", "w", newline="")
w = csv.DictWriter(f, COL, extrasaction="ignore")
w.writeheader()


def put(c, e, q, r):
    w.writerow(
        {
            "clip_id": c,
            "experiment": e,
            "condition": q,
            **{a: (round(float(b), 6) if np.isfinite(b) else "") for a, b in r.items()},
        }
    )


for i, (c, g) in enumerate(ids[k::n]):
    x, sr = sf.read(f"{B}/audio/clean/{c}.flac")
    seed = vp.draw_settings(g, ["x"])["seed"]
    for q, p in COND.items():
        if q == "8 kHz only":
            y = vp.to_8k(x)
        elif q == "300-3,400 Hz band":
            y = vp.bandpass(vp.to_8k(x))
        elif q == "band + G.711":
            y = vp.phone_ideal(x)
        else:
            st = {**base, **p, "seed": seed}
            y, _ = vp.phone_real(x, st, z if st["snr_db"] < 90 else None)
        put(c, "damage", q, vf.measure(y, 8000))
    if len(x) / sr >= 11.0:
        y, _ = sf.read(f"{B}/audio/phone_real/{c}.wav")
        o = np.random.default_rng(seed).random()
        for L in (4, 10):
            for v, u, r in (("clean", x, 16000), ("phone_real", y, 8000)):
                a = int(o * max(0, len(u) - L * r))
                put(c, "length", f"{v} {L} s", vf.measure(u[a : a + L * r], r))
    if i % 20 == 0:
        f.flush()
        print(i, len(ids[k::n]), flush=True)
f.close()
print("DONE", flush=True)
