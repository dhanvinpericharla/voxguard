"""VoxGuard Step 2: turn a clean 16 kHz clip into phone-quality copies.

phone_ideal : 8 kHz, 300-3,400 Hz, G.711 mu-law. The team's definition of phone quality.
phone_real  : phone_ideal plus background noise, soft/loud talker, microphone colour, a mobile or internet
              speech codec on half the clips, bursty packet loss with concealment, and buffering.

Every random choice comes from a seed made from the SENTENCE group, never from the real/AI label,
so call damage cannot give the answer away. All settings are returned and saved in the manifest.
"""

import hashlib, subprocess, numpy as np, soxr
from scipy.signal import firwin, fftconvolve

FS = 8000
FRAME = 160  # one 20 ms packet at 8 kHz
_BP = firwin(
    801, [300, 3400], pass_zero=False, fs=FS, window=("kaiser", 7.0)
)  # half-amplitude (-6 dB) points at 300 and 3,400 Hz


# ------------------------------------------------------------------ basic blocks
def bandpass(x):
    return fftconvolve(x, _BP, mode="full")[400 : 400 + len(x)]  # delay removed, so timing is unchanged


def _ulaw_table():
    """The same 14-bit look-up table FFmpeg uses for G.711 mu-law (nearest decoded level)."""
    dec = np.round(mulaw_decode(np.arange(256, dtype=np.uint8)) * 32768).astype(int)
    T = np.zeros(16384, np.uint8)
    T[8192] = 0xFF
    j = 1
    for i in range(127):
        v = (dec[i ^ 0xFF] + dec[(i + 1) ^ 0xFF] + 4) >> 3
        while j < v:
            T[8192 - j] = i ^ 0x7F
            T[8192 + j] = i ^ 0xFF
            j += 1
    while j < 8192:
        T[8192 - j] = 127 ^ 0x7F
        T[8192 + j] = 127 ^ 0xFF
        j += 1
    T[0] = T[1]
    return T


_ULAW = None


def mulaw_encode(x):
    """ITU-T G.711 mu-law. x: float in [-1, 1). Returns uint8 code words, identical to FFmpeg for every 16-bit value."""
    global _ULAW
    if _ULAW is None:
        _ULAW = _ulaw_table()
    s = np.clip(np.round(np.asarray(x, float) * 32768), -32768, 32767).astype(np.int32)
    return _ULAW[(s + 32768) >> 2]


def mulaw_decode(c):
    c = ~np.asarray(c, np.uint8) & 0xFF
    c = c.astype(np.int32)
    e, man = (c >> 4) & 7, c & 0x0F
    m = ((man << 3) + 132) << e
    v = m - 132
    return np.where(c & 0x80, -v, v) / 32768.0


def g711(x):
    return mulaw_decode(mulaw_encode(x))


def active_rms(x, sr=FS, thr_db=-35.0):
    """Speech level: RMS over 20 ms frames that are within 35 dB of the loudest frames (pauses ignored)."""
    n = int(sr * 0.02)
    m = len(x) // n
    if m == 0:
        return float(np.sqrt(np.mean(x**2) + 1e-12))
    e = np.mean(x[: m * n].reshape(m, n) ** 2, 1)
    ref = np.percentile(e, 95)
    k = e > ref * 10 ** (thr_db / 10)
    return float(np.sqrt(e[k].mean() + 1e-12))


def codec(x, kind):
    """Encode and decode through a real speech codec (ffmpeg)."""
    if kind == "none":
        return x
    pcm = (np.clip(x, -1, 0.99997) * 32768).astype("<i2").tobytes()
    raw = ["-f", "s16le", "-ar", "8000", "-ac", "1"]
    if kind == "gsm":
        enc, fmt = ["-c:a", "libgsm"], "gsm"  # GSM 06.10 full rate, 13 kbit/s
    elif kind == "opus":
        enc, fmt = ["-c:a", "libopus", "-b:a", "12k", "-application", "voip", "-frame_duration", "20"], "ogg"
    a = subprocess.run(
        ["ffmpeg", "-v", "error", *raw, "-i", "-", *enc, "-f", fmt, "-"],
        input=pcm,
        capture_output=True,
        check=True,
    ).stdout
    b = subprocess.run(
        ["ffmpeg", "-v", "error", "-f", fmt, "-i", "-", *raw, "-"], input=a, capture_output=True, check=True
    ).stdout
    y = np.frombuffer(b, "<i2").astype(float) / 32768
    return np.pad(y, (0, max(0, len(x) - len(y))))[: len(x)]


def gilbert_loss(n, p, burst, rng):
    """Two-state (good/bad) packet-loss pattern: average loss p, average burst length `burst` packets."""
    if p <= 0 or n == 0:
        return np.zeros(n, bool)
    r = 1.0 / burst
    q = p * r / (1 - p)
    lost = np.zeros(n, bool)
    bad = rng.random() < p
    for i in range(n):
        lost[i] = bad
        bad = (rng.random() >= r) if bad else (rng.random() < q)
    return lost


def conceal(x, lost):
    """Packet-loss concealment in the style of G.711 Appendix I: repeat the last pitch period, fade 20 % per 10 ms
    after the first 10 ms (silent after 60 ms), cross-fade back in."""
    y = x.copy()
    n = len(lost)
    i = 0
    while i < n:
        if not lost[i]:
            i += 1
            continue
        j = i
        while j < n and lost[j]:
            j += 1
        a, b = i * FRAME, min(j * FRAME, len(y))
        h = y[max(0, a - 390) : a]
        if len(h) < 280 or np.max(np.abs(h)) < 1e-4:
            y[a:b] = 0.0
        else:
            t = h[-160:]
            best, lag = -2.0, 80
            for L in range(40, 121):  # 66-200 Hz
                u = h[-160 - L : -L]
                c = float(t @ u) / (np.sqrt(float(t @ t) * float(u @ u)) + 1e-9)
                if c > best:
                    best, lag = c, L
            per = h[-lag:].copy()
            q = max(4, lag // 4)
            w = np.linspace(0, 1, q)
            per[-q:] = per[-q:] * (1 - w) + h[-lag - q : -lag] * w  # smooth the loop point
            m = b - a
            g = np.tile(per, m // lag + 2)[:m]
            k = np.arange(m) / 80.0
            g = g * np.clip(1 - 0.2 * np.maximum(0, k - 1), 0, 1)
            y[a:b] = g
            f = min(40, len(y) - b)
            if f > 0:
                w = np.linspace(0, 1, f)
                tail = np.tile(per, m // lag + 3)[m : m + f] * max(0.0, 1 - 0.2 * max(0, m / 80.0 - 1))
                y[b : b + f] = tail * (1 - w) + y[b : b + f] * w
        i = j
    return y


def buffering(x, rate_per_min, rng):
    """Jitter-buffer events. A stall repeats/fades the last sound for 40-200 ms (the listener hears a gap); most stalls
    are followed by a catch-up skip of the same length at the quietest spot in the next 0.5-3 s."""
    n_ev = rng.poisson(rate_per_min * len(x) / FS / 60.0)
    ev = []
    if n_ev == 0:
        return x, ev
    pos = np.sort(rng.integers(int(0.3 * FS), max(int(0.3 * FS) + 1, len(x) - int(0.3 * FS)), n_ev))
    out = x
    for p in pos[::-1]:  # from the end, so earlier positions stay valid
        d = int(rng.uniform(0.04, 0.20) * FS)
        skip = rng.random() < 0.7
        if skip:
            lo, hi = p + int(0.5 * FS), min(p + int(3.0 * FS), len(out) - d)
            if hi - lo > FRAME:
                e = np.convolve(out[lo : hi + d] ** 2, np.ones(d), "valid")[: hi - lo]
                c = lo + int(np.argmin(e))
                f = 40
                w = np.linspace(0, 1, f)
                left = out[:c].copy()
                right = out[c + d :].copy()
                m = min(f, len(left), len(right))
                left[-m:] = left[-m:] * (1 - w[:m]) + right[:m] * w[:m]
                out = np.concatenate([left, right[m:]])
            else:
                skip = False
        pad = np.concatenate([out[:p], np.zeros(d), out[p:]])
        k0 = p // FRAME
        lost = np.zeros(len(pad) // FRAME + 1, bool)
        lost[k0 : k0 + max(1, round(d / FRAME))] = True
        seg = pad.copy()
        seg[p : p + d] = 0.0
        pp = out[max(0, p - 120) : p]
        if len(pp) >= 120:
            g = np.tile(pp[-80:], d // 80 + 2)[:d]
            k = np.arange(d) / 80.0
            seg[p : p + d] = g * np.clip(1 - 0.34 * np.maximum(0, k - 0.5), 0, 1)
        w = np.linspace(0, 1, 40)
        m = min(40, len(seg) - (p + d))
        seg[p + d : p + d + m] *= w[:m]
        out = seg
        ev.append((round(p / FS, 3), round(d / FS, 3), bool(skip)))
    return out, ev[::-1]


def tilt(x, db_per_oct):
    if abs(db_per_oct) < 1e-6:
        return x
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / FS)
    g = np.ones_like(f)
    k = f > 50
    g[k] = 10 ** (db_per_oct * np.log2(f[k] / 1000.0) / 20)
    return np.fft.irfft(X * g, len(x))


# ------------------------------------------------------------------ the two phone versions
def to_8k(x16):
    return soxr.resample(np.asarray(x16, float), 16000, FS, quality="VHQ")


def phone_ideal(x16):
    return g711(bandpass(to_8k(x16)))


def draw_settings(group, noise_names):
    rng = np.random.default_rng(
        int.from_bytes(hashlib.sha256(("vg|" + group).encode()).digest()[:8], "little")
    )
    return dict(
        noise=str(rng.choice(noise_names)),
        noise_pos=float(rng.random()),
        snr_db=float(rng.uniform(5, 25)),
        level_db=float(rng.uniform(-8, 4)),
        tilt_db_oct=float(rng.uniform(-1.5, 1.5)),
        codec=str(rng.choice(["none", "none", "gsm", "opus"])),
        loss=float(rng.choice([0, 0.01, 0.02, 0.03, 0.05])),
        burst=2.0,
        buffer_per_min=float(rng.uniform(0, 8)),
        seed=int(rng.integers(2**31)),
    )


def phone_real(x16, s, noise8k):
    """noise8k: 8 kHz noise recording (already loaded). Returns audio and what actually happened."""
    rng = np.random.default_rng(s["seed"])
    x = bandpass(to_8k(x16))
    n = len(x)
    x = tilt(x, s["tilt_db_oct"])
    x = x * 10 ** (s["level_db"] / 20)
    if noise8k is not None:
        st = int(s["noise_pos"] * len(noise8k))
        reps = (st + n) // len(noise8k) + 1
        v = bandpass(np.tile(noise8k, reps)[st : st + n])
        x_rms, v_rms = active_rms(x), np.sqrt(np.mean(v**2) + 1e-12)
        v = v * (x_rms / v_rms) * 10 ** (-s["snr_db"] / 20)
        x = x + v
    pk = np.abs(x).max()
    x = x * min(1.0, 0.95 / (pk + 1e-9))
    x = codec(x, s["codec"])
    x = g711(x)
    lost = gilbert_loss(len(x) // FRAME, s["loss"], s["burst"], rng)
    x = conceal(x, lost)
    x, ev = buffering(x, s["buffer_per_min"], rng)
    return g711(x), dict(
        loss_measured=float(lost.mean()) if len(lost) else 0.0,
        stalls=len(ev),
        stall_s=float(sum(e[1] for e in ev)),
    )
