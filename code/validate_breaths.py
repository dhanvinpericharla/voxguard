"""Score the breath detector against spectrogram labels made blind to its output (validation_breath_labels.csv: B breath, N none, U unsure)."""

import sys, re, glob, numpy as np, pandas as pd, soundfile as sf, soxr

sys.path.insert(0, "/voxguard/code")
import vg_phone as vp, vg_features as vf

T = "/voxguard/tables"
K = pd.read_csv(f"{T}/validation_breath_labels.csv")
src = open("/voxguard/code/validate_pauses.py").read()
exec(src[src.index("NZ = sorted") : src.index("rows = []")].replace("{R}", "/voxguard/raw"))
o = []
rng = np.random.default_rng(3)
for r in K.itertuples():
    x, sr = sf.read(r.path)
    x = x / vp.active_rms(x, sr) * 10 ** (-26 / 20) + rng.normal(0, 10 ** (-76 / 20), len(x))
    s = vp.draw_settings(r.clip_id, NZ)
    s["buffer_per_min"] = 0.0
    for v, (y, q) in dict(
        clean=(x, 16000),
        phone_ideal=(vp.phone_ideal(x), 8000),
        phone_real=(vp.phone_real(x, s, noise8(s["noise"]))[0], 8000),
    ).items():
        d = vf.find_pauses(y, q)
        B = vf.find_breaths(d) if d else []
        o.append(
            dict(
                id=r.id,
                half="tuning" if r.id % 2 else "test",
                label=r.label,
                version=v,
                found=any(b[0] < r.b and b[1] > r.a for b in B),
            )
        )
o = pd.DataFrame(o)
g = o[o.label != "U"]
out = []
for (v, h), e in g.groupby(["version", "half"]):
    tp, fn, fp, tn = [
        int(((e.label == a) & (e.found == b)).sum())
        for a, b in (("B", True), ("B", False), ("N", True), ("N", False))
    ]
    out.append(
        dict(
            version=v,
            half=h,
            breaths=tp + fn,
            no_breath=fp + tn,
            tp=tp,
            fn=fn,
            fp=fp,
            tn=tn,
            sensitivity=tp / (tp + fn),
            specificity=tn / (tn + fp),
            precision=tp / max(1, tp + fp),
        )
    )
out = pd.DataFrame(out)
out.to_csv(f"{T}/validation_breaths.csv", index=False)
print(out.round(2).to_string(index=False))
