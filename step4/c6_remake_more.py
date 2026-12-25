"""Step 4, improvement round 5. More re-made speech: real TRAINING and VALIDATION recordings sent through four fast sound generators.
  re_hifigan2, re_hifigan3   the two small versions of HiFi-GAN (MIT license), the kind of generator inside many voice systems
  re_vocos22, re_vocos24     Vocos (MIT license), more recordings than in round 1
Test people and the three hold-out AI systems are not used.   usage: python c6_remake_more.py      writes more/plan2.csv and more/raw/N_*.wav (safe to start again)
"""

import os, sys, time, numpy as np, pandas as pd, soundfile as sf, soxr

sys.path.insert(0, "/voxguard/step4")
import c1_more_voices as c
from c1_more_voices import B, S, T, MM, RAW

COUNT = {
    "re_hifigan2": (120, 40, 14, 6),
    "re_hifigan3": (120, 40, 14, 6),
    "re_vocos22": (90, 30, 0, 0),
    "re_vocos24": (90, 30, 0, 0),
}
PLAN = f"{S}/more/plan2.csv"


def plan():
    m = pd.read_csv(f"{B}/package/VoxGuard_Step4_Package/data/clip_manifest.csv", low_memory=False).set_index(
        "clip_id"
    )
    r = pd.read_csv(f"{T}/real_selection.csv", dtype={"spk": str})
    r = r[r.clip_id.map(m.keep).astype(str).eq("True")]
    r["split"] = r.clip_id.map(m.split)
    r = r[r.split.isin(["train", "val"])]
    g = np.random.default_rng(402)
    rows = []
    for sy, n in COUNT.items():
        for (sp, part), k in zip((("train", "L"), ("train", "V"), ("val", "L"), ("val", "V")), n):
            for q in (
                r[(r.split == sp) & (r.part == part)]
                .sample(k, random_state=int(g.integers(1 << 30)))
                .itertuples()
            ):
                rows.append(
                    dict(
                        id=f"N_{sy}_{len(rows):05d}",
                        system=sy,
                        part=part,
                        split=sp,
                        text_from=q.clip_id,
                        person=q.spk,
                        sex=q.sex,
                        text=q.text,
                        source=q.path,
                        seed=int(g.integers(1 << 30)),
                    )
                )
    pd.DataFrame(rows).to_csv(PLAN, index=False)


def remake(kind, x, sr):
    if kind in ("re_vocos22", "re_vocos24"):
        return c.remake(kind, x, sr)
    y = soxr.resample(x, sr, 22050)
    Z = c.stft(y, 1024, 256, 384)
    L = np.log(
        np.maximum(c.mel_filters(22050, 1024, 80, 0, 8000, True) @ np.sqrt(np.abs(Z) ** 2 + 1e-9), 1e-5)
    ).astype(np.float32)
    s = c.onnx(f"{MM}/hifigan_v{kind[-1]}.onnx")
    return s.run(None, {s.get_inputs()[0].name: L[None]})[0].ravel(), 22050


if __name__ == "__main__":
    if not os.path.exists(PLAN):
        plan()
    p = pd.read_csv(PLAN)
    assert set(p.split) <= {"train", "val"}
    t0, done = time.time(), 0
    for q in p.itertuples():
        o = f"{RAW}/{q.id}.wav"
        if os.path.exists(o):
            continue
        x, sr = sf.read(q.source)
        x = x if x.ndim == 1 else x.mean(1)
        n = int(7 * sr)
        a = np.random.default_rng(int(q.seed)).integers(max(1, len(x) - n))
        y, sr = remake(q.system, x[a : a + n], sr)
        sf.write(o, y / max(1.0, float(np.abs(y).max()) / 0.97), sr, subtype="PCM_16")
        done += 1
        if done % 50 == 0:
            print(done, len(p), q.system, round((time.time() - t0) / done, 2), "s each", flush=True)
    print("DONE", done, round((time.time() - t0) / 60, 1), "min", flush=True)
