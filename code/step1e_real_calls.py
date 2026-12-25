"""Step 1e. Cut real telephone turns out of the Harper Valley calls (CC BY 4.0). They are kept at the 8 kHz of the phone line and are never cloned."""

import sys, os, hashlib, numpy as np, pandas as pd, soundfile as sf

sys.path.insert(0, "/voxguard/code")
import vg_phone as vp, vg_features as vf

B = "/voxguard"
H = f"{B}/raw/harper-valley/data/audio"
os.makedirs(f"{B}/audio/real_call", exist_ok=True)
rng = np.random.default_rng(21)
h = pd.read_csv(f"{B}/tables/_harper_turns.csv")
h = h[h.dur.between(4, 22) & ~h.text.str.contains("unintelligible|kids|baby|dogs|laughter|cough")].copy()
h["long"] = (h.dur >= 6).astype(int)
h["u"] = rng.random(len(h))
h = (
    h.sort_values(["spk", "long", "u"], ascending=[True, False, True])
    .groupby("spk")
    .head(9)
    .reset_index(drop=True)
)
out = []
for i, r in h.iterrows():
    x, sr = sf.read(
        f"{H}/{r.role}/{r.sid}.wav",
        start=int(max(0, r.start / 1000 - 0.25) * 8000),
        stop=int((r.end / 1000 + 0.25) * 8000),
    )
    x = x - x.mean()
    if len(x) < 3 * sr or np.abs(x).max() < 1e-3:
        continue
    p, q = vf.vad_prob(x / (np.abs(x).max() + 1e-9) * 0.7, 8000)
    S = vf.segments(p, q)
    if not S:
        continue
    a, b = max(0, int((S[0][0] - 0.1) * sr)), min(len(x), int((S[-1][1] + 0.1) * sr))
    x = x[a:b]
    if len(x) < 3 * sr:
        continue
    x = x / vp.active_rms(x) * 10 ** (-26 / 20) + np.random.default_rng(i).normal(0, 10 ** (-76 / 20), len(x))
    c = f"R_H_{r.spk:02d}_{i:04d}"
    sf.write(f"{B}/audio/real_call/{c}.flac", np.clip(x, -0.999, 0.999), 8000, subtype="PCM_16")
    out.append(
        dict(
            clip_id=c,
            spk=f"HV{r.spk:02d}",
            call=r.sid,
            role=r.role,
            start_ms=r.start,
            end_ms=r.end,
            dur=len(x) / sr,
            mos=r.mos,
            text=r.text,
        )
    )
o = pd.DataFrame(out)
o.to_csv(f"{B}/tables/real_calls.csv", index=False)
print(
    len(o),
    "turns",
    o.spk.nunique(),
    "speakers",
    round(o.dur.sum() / 3600, 2),
    "h",
    o.dur.describe().round(1).to_dict(),
)
