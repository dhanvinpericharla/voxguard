"""What the website does with a recording, in Python (twin of site/engine/pipeline.js), plus a pretend laptop recording for training.
chain(x, rate)  ->  one level and silent ends cut (clean_up), pieces of about 10 seconds, each piece sent down the phone line (8 kHz, 300-3,400 Hz, G.711)
laptop(x, s)    ->  the same sound as a laptop microphone in a room would hear it, either straight from the talker or from a call on a small loudspeaker
"""

import sys, hashlib, numpy as np, soxr
from scipy.signal import fftconvolve, butter, sosfilt

sys.path.insert(0, "/voxguard/code")
sys.path.insert(0, "/voxguard/step4")
import vg_phone as vp, vg_features as vf
from a1_cut_pieces import pieces

seed_of = lambda s: int.from_bytes(hashlib.sha256(s.encode()).digest()[:8], "little")


def clean_up(x, sr, tag):
    """Same as Step 2: 16 kHz, 0.10 s kept before the first and after the last word, speech at -26 dB, one very faint hiss. None if nobody talks."""
    x = np.asarray(x, float)
    x = x if x.ndim == 1 else x.mean(1)
    x = x if sr == 16000 else soxr.resample(x, sr, 16000, quality="VHQ")
    x = x - x.mean()
    q, h = vf.vad_prob(x / (np.abs(x).max() + 1e-9) * 0.7, 16000)
    S = vf.segments(q, h)
    if not S:
        return None
    i, j = max(0, int((S[0][0] - 0.10) * 16000)), min(len(x), int((S[-1][1] + 0.10) * 16000))
    x = x[i:j]
    x = x / vp.active_rms(x, 16000) * 10 ** (-26 / 20)
    return np.clip(
        x + np.random.default_rng(seed_of("hiss|" + tag)).normal(0, 10 ** (-76 / 20), len(x)), -0.999, 0.999
    )


def chain(x, sr, tag):
    """List of 8 kHz pieces, exactly what the models see."""
    x = clean_up(x, sr, tag)
    if x is None or len(x) < 16000:
        return []
    return [
        vp.phone_ideal(x[int(a * 16000) : int(round(b * 16000)) if b < len(x) / 16000 else len(x)])
        for a, b in pieces(len(x) / 16000)
    ]


def laptop_settings(group, noise_names):
    """Random room, from the sentence group and never from the real/AI label."""
    g = np.random.default_rng(seed_of("laptop|" + group))
    return dict(
        speaker=bool(g.random() < 0.6),
        rt60=float(g.uniform(0.12, 0.6)),
        direct_db=float(g.uniform(0, 14)),
        low=float(g.uniform(180, 600)),
        drive=float(g.uniform(0, 2.5)),
        eq=[float(v) for v in g.normal(0, 3, 6)],
        noise=str(g.choice(noise_names)),
        noise_pos=float(g.random()),
        snr_db=float(g.uniform(12, 32)),
        hiss_db=float(g.uniform(30, 50)),
        seed=int(g.integers(1 << 31)),
    )


def colour(
    x, sr, gains
):  # uneven response of small loudspeakers and microphones: smooth curve through six random heights
    X = np.fft.rfft(x)
    f = np.maximum(np.fft.rfftfreq(len(x), 1 / sr), 50)
    return np.fft.irfft(
        X * 10 ** (np.interp(np.log2(f), np.log2([100, 300, 800, 1800, 3500, 7500]), gains) / 20), len(x)
    )


def laptop(x16, s, noise16):
    g = np.random.default_rng(s["seed"])
    x = np.asarray(x16, float)
    sr = 16000
    if s[
        "speaker"
    ]:  # a call on speakerphone: phone line, small loudspeaker with weak lows and a little distortion
        x = soxr.resample(vp.phone_ideal(x), 8000, sr)
        x = np.r_[x, np.zeros(max(0, len(x16) - len(x)))][: len(x16)]
        x = sosfilt(butter(2, s["low"], "high", fs=sr, output="sos"), x)
        k = 10 ** (s["drive"] / 10)
        m = np.abs(x).max() + 1e-9
        x = np.tanh(k * x / m) * m / np.tanh(k)
    n = int(sr * min(0.7, s["rt60"] * 1.2))
    t = np.arange(n) / sr
    r = g.normal(0, 1, n) * 10 ** (-3 * t / s["rt60"]) * np.minimum(1, t / 0.02) ** 0.5
    r[: int(0.002 * sr)] = 0
    r = r * 10 ** (-s["direct_db"] / 20) / np.sqrt((r**2).sum() + 1e-12)
    r[0] = 1.0  # room: straight sound first, then echoes that fade away
    y = colour(fftconvolve(x, r)[: len(x)], sr, s["eq"])
    lv = vp.active_rms(y, sr)
    a = int(s["noise_pos"] * len(noise16))
    v = np.tile(noise16, (a + len(y)) // len(noise16) + 1)[a : a + len(y)]
    y = (
        y
        + v * lv / (np.sqrt(np.mean(v**2)) + 1e-9) * 10 ** (-s["snr_db"] / 20)
        + g.normal(0, 1, len(y)) * lv * 10 ** (-s["hiss_db"] / 20)
    )
    return y * min(1.0, 0.95 / np.abs(y).max())
