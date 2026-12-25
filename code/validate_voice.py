"""Known-answer tests: feed the ruler artificial voices whose pitch, jitter, shimmer, resonances and noise we set ourselves."""

import sys, glob, numpy as np, pandas as pd, soundfile as sf, soxr
from scipy.signal import lfilter

sys.path.insert(0, "/voxguard/code")
import vg_phone as vp, vg_features as vf

T = "/voxguard/tables"
rng = np.random.default_rng(1)
HI = 96000


def voice(f0, dur=3.0, jit=0.0, shim=0.0, F=(500, 1500, 2500, 3500), snr=None):
    """Glottal pulses with exact period/loudness wobble, passed through vocal-tract resonances. Returns 16 kHz audio and the true values."""
    n = int(dur * f0 * 1.3) + 5
    T0 = 1 / f0
    per = T0 * (1 + rng.normal(0, jit * np.sqrt(np.pi) / 2, n))
    t = np.cumsum(per)
    k = t < dur - 0.02
    t, per = t[k], per[k]
    a = 1 + rng.normal(0, shim * np.sqrt(np.pi) / 2, len(t))
    x = np.zeros(int(dur * HI))
    L = int(0.6 * T0 * HI)
    u = np.arange(L) / L
    p = np.diff(np.r_[0, 3 * u**2 - 2 * u**3 * 1.0 - 0 * u]) * (u < 1)
    p = np.diff(
        np.r_[0, np.where(u < 0.67, 0.5 * (1 - np.cos(np.pi * u / 0.67)), np.cos(np.pi * (u - 0.67) / 0.66))]
    )
    for ti, ai in zip(t, a):
        i = int(round(ti * HI))
        m = min(L, len(x) - i)
        x[i : i + m] += ai * p[:m]
    for f, b in zip(F, (70, 90, 120, 150)):
        r = np.exp(-np.pi * b / HI)
        x = lfilter([1 - r], [1, -2 * r * np.cos(2 * np.pi * f / HI), r * r], x)
    y = soxr.resample(x, HI, 16000, quality="VHQ")
    y = y / np.sqrt(np.mean(y**2)) * 0.05
    nz = rng.normal(0, 1, len(y))
    y = y + nz * 0.05 * 10 ** (-(60 if snr is None else snr) / 20)
    d = lambda z: float(np.mean(np.abs(np.diff(z))) / np.mean(z)) * 100
    return y, dict(
        f0=1 / per.mean(), jitter=d(per), shimmer=d(a), F1=F[0], F2=F[1], snr=np.nan if snr is None else snr
    )


def meas(y, sr):
    q = vf.pitch_block(y, sr)
    if q is None:
        return {}
    o = q[0]
    o.update(vf.formant_block(y, sr, q[1], q[2]))
    return o


rows = []


def go(test, **k):
    for rep in range(3):
        y, tr = voice(**k)
        for v, (z, sr) in dict(clean=(y, 16000), phone_ideal=(vp.phone_ideal(y), 8000)).items():
            m = meas(z, sr)
            rows.append(
                dict(
                    test=test,
                    version=v,
                    **{"true_" + a: b for a, b in tr.items()},
                    **{
                        a: m.get(a, np.nan)
                        for a in (
                            "f0_mean",
                            "jitter_local",
                            "shimmer_local",
                            "f1_mean",
                            "f2_mean",
                            "hnr_mean",
                        )
                    },
                )
            )


for f in (85, 110, 140, 180, 220, 270, 320):
    go("pitch", f0=f, jit=0.005, shim=0.02)
for j in (0, 0.005, 0.01, 0.02, 0.03, 0.04):
    go("jitter", f0=140, jit=j)
    go("jitter", f0=210, jit=j)
for s in (0, 0.02, 0.04, 0.08, 0.12):
    go("shimmer", f0=140, shim=s)
    go("shimmer", f0=210, shim=s)
for F in (
    (300, 2300, 3000, 3700),
    (400, 1900, 2600, 3500),
    (500, 1500, 2500, 3500),
    (600, 1000, 2400, 3500),
    (700, 1200, 2500, 3500),
    (800, 1400, 2600, 3500),
):
    go("formant", f0=120, F=F, jit=0.005)
    go("formant", f0=200, F=F, jit=0.005)
for q in (5, 10, 15, 20, 30):
    go("noise", f0=150, snr=q)
D = pd.DataFrame(rows)
D.to_csv(f"{T}/validation_voice_raw.csv", index=False)
S = []
for v, g in D.groupby("version"):
    e = lambda t, a, b: (g[g.test == t][a] - g[g.test == t][b])
    r = lambda t, a, b: np.corrcoef(g[g.test == t][a], g[g.test == t][b])[0, 1]
    S += [
        dict(
            version=v,
            quantity="Average pitch (Hz)",
            n=int((g.test == "pitch").sum()),
            mean_abs_error=e("pitch", "f0_mean", "true_f0").abs().mean(),
            worst=e("pitch", "f0_mean", "true_f0").abs().max(),
            r=r("pitch", "f0_mean", "true_f0"),
        ),
        dict(
            version=v,
            quantity="Jitter (%)",
            n=int((g.test == "jitter").sum()),
            mean_abs_error=e("jitter", "jitter_local", "true_jitter").abs().mean(),
            worst=e("jitter", "jitter_local", "true_jitter").abs().max(),
            r=r("jitter", "jitter_local", "true_jitter"),
        ),
        dict(
            version=v,
            quantity="Shimmer (%)",
            n=int((g.test == "shimmer").sum()),
            mean_abs_error=e("shimmer", "shimmer_local", "true_shimmer").abs().mean(),
            worst=e("shimmer", "shimmer_local", "true_shimmer").abs().max(),
            r=r("shimmer", "shimmer_local", "true_shimmer"),
        ),
        dict(
            version=v,
            quantity="First formant F1 (Hz)",
            n=int((g.test == "formant").sum()),
            mean_abs_error=e("formant", "f1_mean", "true_F1").abs().mean(),
            worst=e("formant", "f1_mean", "true_F1").abs().max(),
            r=r("formant", "f1_mean", "true_F1"),
        ),
        dict(
            version=v,
            quantity="Second formant F2 (Hz)",
            n=int((g.test == "formant").sum()),
            mean_abs_error=e("formant", "f2_mean", "true_F2").abs().mean(),
            worst=e("formant", "f2_mean", "true_F2").abs().max(),
            r=r("formant", "f2_mean", "true_F2"),
        ),
        dict(
            version=v,
            quantity="Harmonics-to-noise (dB) vs set noise",
            n=int((g.test == "noise").sum()),
            mean_abs_error=e("noise", "hnr_mean", "true_snr").abs().mean(),
            worst=e("noise", "hnr_mean", "true_snr").abs().max(),
            r=r("noise", "hnr_mean", "true_snr"),
        ),
    ]
S = pd.DataFrame(S)
S.to_csv(f"{T}/validation_voice.csv", index=False)
print(S.round(3).to_string(index=False))
print(
    D[(D.test == "jitter")]
    .groupby(["version", "true_f0" if False else D.true_jitter.round(1)])
    .jitter_local.mean()
    .round(2)
    .unstack(0)
    .to_string()
)
# The second pitch program (WORLD) and the clean-against-phone check on real clips are in check_pitch_recipe.py
