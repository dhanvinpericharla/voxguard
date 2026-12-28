"""The ways in which a voice can reach VoxGuard. clean_up() and pieces() do exactly what the website does.
All damage is drawn from the clip's own name, never from the real/AI label, so damage can never give the answer away.
  file      saved as MP3, AAC, Opus or Vorbis, with another sample rate, sometimes without the highest tones
  mic       somebody talks into a phone or laptop: room, microphone colour, background noise, automatic volume, sometimes a noise remover's traces
  replay    the sound comes out of a loudspeaker (video, second phone) and a microphone picks it up
  phone     a phone line: good, bad, or an internet call
  speaker   a phone call on speakerphone, heard by another device
  cleaned   a microphone and a neural noise remover, as in many phones and meeting programs   (only for practice)
  studio    what podcasts, videos and broadcasts do to a voice: tone control, compressor, noise gate, noise remover, compressed file   (only for practice)
"""

import os, sys, re, glob, hashlib, subprocess, numpy as np, soxr, soundfile as sf
from scipy.signal import fftconvolve, butter, sosfilt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vg_phone as vp, vg_features as vf

seed_of = lambda s: int.from_bytes(hashlib.sha256(s.encode()).digest()[:8], "little")
NOISE_DIR = os.environ.get("NOISE_DIR", "noise/noise_train")
_noise = {}


def pieces(dur, size=10.0, least=4.0):
    n = int(dur // size)
    if n == 0:
        return [(0.0, dur)]
    cut = [(i * size, (i + 1) * size) for i in range(n)]
    if dur - n * size >= least:
        cut.append((n * size, dur))
    else:
        cut[-1] = (cut[-1][0], dur)
    return cut


def to16(x, sr):
    x = np.asarray(x, float)
    x = x if x.ndim == 1 else x.mean(1)
    return x if sr == 16000 else soxr.resample(x, sr, 16000, quality="VHQ")


def clean_up(x, tag):
    """16 kHz in. Silent ends cut (0.10 s kept), speech at -26 dB, one very faint hiss. None if nobody talks. Also returns the seconds of talking."""
    x = np.asarray(x, float)
    x = x - x.mean()
    q, h = vf.vad_prob(x / (np.abs(x).max() + 1e-9) * 0.7, 16000)
    S = vf.segments(q, h)
    if not S:
        return None, 0.0
    i, j = max(0, int((S[0][0] - 0.10) * 16000)), min(len(x), int((S[-1][1] + 0.10) * 16000))
    x = x[i:j]
    x = x / vp.active_rms(x, 16000) * 10 ** (-26 / 20)
    return np.clip(
        x + np.random.default_rng(seed_of("hiss|" + tag)).normal(0, 10 ** (-76 / 20), len(x)), -0.999, 0.999
    ), sum(b - a for a, b in S)


def noise_names():
    if "names" not in _noise:
        _noise["names"] = sorted(f for f in glob.glob(f"{NOISE_DIR}/*.wav"))
    return _noise["names"]


def noise(name, rate, n, pos):
    if (name, rate) not in _noise:
        z, s = sf.read(name)
        z = z if z.ndim == 1 else z[:, 0]
        _noise[name, rate] = z if s == rate else soxr.resample(z, s, rate)
    z = _noise[name, rate]
    a = int(pos * len(z))
    return np.tile(z, (a + n) // len(z) + 1)[a : a + n]


def curve(x, sr, f_db):
    """Uneven response of small loudspeakers and microphones: a smooth curve through the given (hertz, dB) points."""
    X = np.fft.rfft(x)
    f = np.maximum(np.fft.rfftfreq(len(x), 1 / sr), 30)
    p = np.array(f_db, float)
    return np.fft.irfft(X * 10 ** (np.interp(np.log2(f), np.log2(p[:, 0]), p[:, 1]) / 20), len(x))


def colour(x, g, sd):
    return curve(x, 16000, list(zip([100, 300, 800, 1800, 3500, 5500, 7800], g.normal(0, sd, 7))))


def room(x, g, rt, direct_db):
    """Straight sound first, then echoes that fade away, faster for high tones."""
    n = int(16000 * min(0.8, rt * 1.2))
    t = np.arange(n) / 16000
    r = g.normal(0, 1, n) * 10 ** (-3 * t / rt) * np.minimum(1, t / 0.02) ** 0.5
    hi = sosfilt(butter(1, 2500, "high", fs=16000, output="sos"), r)
    r = r - hi + hi * 10 ** (-1.5 * t / rt)
    r[:32] = 0
    for _ in range(int(g.integers(3, 9))):
        r[int(g.uniform(16, 480))] += g.normal(0, 0.25) * np.sqrt((r**2).sum())
    r = r * 10 ** (-direct_db / 20) / np.sqrt((r**2).sum() + 1e-12)
    r[0] = 1.0
    return fftconvolve(x, r)[: len(x)]


def add_noise(x, g, lo, hi):
    lv = vp.active_rms(x, 16000)
    N = noise_names()
    y = x + g.normal(0, 1, len(x)) * lv * 10 ** (-g.uniform(32, 60) / 20)
    if N and g.random() < 0.85:
        v = noise(str(g.choice(N)), 16000, len(x), g.random())
        y = y + v * lv / (np.sqrt(np.mean(v**2)) + 1e-9) * 10 ** (-g.uniform(lo, hi) / 20)
    return y


def auto_volume(x, g):
    """What phones and meeting programs do: quiet parts louder, loud parts softer."""
    e = np.sqrt(np.convolve(x**2, np.ones(1600) / 1600, "same") + 1e-10)
    k = g.uniform(0.2, 0.7)
    ref = np.percentile(e, 80)
    gain = np.clip((e / ref) ** -k, 0.3, 6)
    return x * np.convolve(gain, np.ones(800) / 800, "same")


def spectral_gate(x, g):
    """Traces of a noise remover: the quietest parts of every tone are turned down."""
    n = 512
    h = 128
    w = np.hanning(n)
    p = np.pad(x, (n, n))
    m = (len(p) - n) // h
    F = np.fft.rfft(np.stack([p[i * h : i * h + n] * w for i in range(m)]))
    A = np.abs(F)
    fl = np.percentile(A, 15, axis=0) * g.uniform(1.2, 2.5)
    G = np.maximum(1 - (fl / (A + 1e-9)) ** 1.5, 10 ** (-g.uniform(6, 20) / 20))
    G[1:] = 0.5 * G[1:] + 0.5 * G[:-1]
    F = F * G
    y = np.zeros(len(p))
    s = np.zeros(len(p))
    f = np.fft.irfft(F, n)
    for i in range(m):
        y[i * h : i * h + n] += f[i] * w
        s[i * h : i * h + n] += w**2
    return (y / np.maximum(s, 1e-6))[n : n + len(x)]


def codec(x, g):
    """Through a common sound format and back."""
    kind = str(g.choice(["mp3", "aac", "opus", "vorbis"], p=[0.45, 0.25, 0.2, 0.1]))
    rate = int(g.choice([16000, 22050, 24000, 44100, 48000]))
    br = int(g.choice([24, 32, 48, 64, 96, 128, 192]))
    af = []
    if g.random() < 0.2:
        af = ["-af", f"lowpass=f={int(g.uniform(3600, 7800))}"]
    enc, fmt = {
        "mp3": (["-c:a", "libmp3lame", "-b:a", f"{max(32, br)}k", "-ar", str(rate)], "mp3"),
        "aac": (["-c:a", "aac", "-b:a", f"{max(32, br)}k", "-ar", str(rate)], "adts"),
        "opus": (["-c:a", "libopus", "-b:a", f"{min(br, 64)}k", "-ar", "48000"], "ogg"),
        "vorbis": (["-c:a", "libvorbis", "-b:a", f"{max(48, br)}k", "-ar", str(max(22050, rate))], "ogg"),
    }[kind]
    p = min(1, 0.95 / (np.abs(x).max() + 1e-9))
    a = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "f32le",
            "-ar",
            "16000",
            "-ac",
            "1",
            "-i",
            "-",
            *af,
            *enc,
            "-f",
            fmt,
            "-",
        ],
        input=(x * p).astype("<f4").tobytes(),
        capture_output=True,
    ).stdout
    y = (
        np.frombuffer(
            subprocess.run(
                ["ffmpeg", "-v", "error", "-i", "-", "-f", "f32le", "-ar", "16000", "-ac", "1", "-"],
                input=a,
                capture_output=True,
            ).stdout,
            "<f4",
        ).astype(float)
        if a
        else np.zeros(0)
    )
    return y if len(y) > 0.8 * len(x) else x


def up8(y):
    return soxr.resample(y, 8000, 16000, quality="VHQ")


def loudspeaker(x, g):
    lo, hi = g.uniform(90, 550), g.uniform(5000, 7900)
    x = sosfilt(butter(2, [lo, hi], "band", fs=16000, output="sos"), x)
    x = colour(x, g, 3.5)
    m = np.abs(x).max() + 1e-9
    k = 10 ** (g.uniform(-4, 2) / 10)
    return np.tanh(k * x / m) * m / np.tanh(k)


_net = {}


def denoise(x):
    """The neural noise remover GTCRN (MIT license), a small relative of what phones and meeting programs use. It rebuilds the voice, so real voices must be practiced with it too."""
    import onnxruntime as ort

    if "s" not in _net:
        o = ort.SessionOptions()
        o.intra_op_num_threads = 1
        _net["s"] = ort.InferenceSession(
            os.environ.get("GTCRN", "/voxguard/models/more/gtcrn_simple.onnx"),
            o,
            providers=["CPUExecutionProvider"],
        )
        _net["shape"] = {i.name: i.shape for i in _net["s"].get_inputs()}
    s, h, n = _net["s"], 256, 512
    w = np.sqrt(np.hanning(n + 1)[:n])
    p = np.pad(x, (h, n))
    T = (len(p) - n) // h + 1
    F = np.fft.rfft(np.stack([p[i * h : i * h + n] * w for i in range(T)])).astype(np.complex64)
    st = {k: np.zeros(v, np.float32) for k, v in _net["shape"].items() if k != "mix"}
    out = np.zeros((T, 257), np.complex64)
    for t in range(T):
        e, st["conv_cache"], st["tra_cache"], st["inter_cache"] = s.run(
            None, dict(mix=np.stack([F[t].real, F[t].imag], -1)[None, :, None, :], **st)
        )
        out[t] = e[0, :, 0, 0] + 1j * e[0, :, 0, 1]
    y = np.zeros(len(p))
    f = np.fft.irfft(out, n) * w
    for t in range(T):
        y[t * h : t * h + n] += f[t]
    return y[h : h + len(x)]


def studio(x, g):
    u = g.uniform
    af = [f"highpass=f={int(u(50, 130))}"]
    if g.random() < 0.5:
        af.append(f"afftdn=nr={u(6, 24):.1f}:nf={u(-60, -35):.1f}")
    if g.random() < 0.35:
        af.append(
            f"agate=threshold={10 ** (u(-45, -30) / 20):.5f}:ratio={u(2, 8):.1f}:attack={u(2, 15):.1f}:release={u(80, 300):.0f}"
        )
    af += [
        f"bass=g={u(-3, 7):.1f}:f={int(u(100, 220))}",
        f"equalizer=f={int(u(250, 900))}:t=q:w=1.2:g={u(-5, 2):.1f}",
        f"equalizer=f={int(u(2000, 5000))}:t=q:w=1:g={u(-2, 6):.1f}",
        f"treble=g={u(-4, 6):.1f}:f={int(u(4000, 7000))}",
        f"acompressor=threshold={10 ** (u(-30, -14) / 20):.4f}:ratio={u(2, 8):.1f}:attack={u(2, 25):.1f}:release={u(40, 300):.0f}:makeup={u(1, 4):.1f}",
    ]
    if g.random() < 0.3:
        af.append("dynaudnorm=f=250:g=15")
    af.append("alimiter=limit=0.9:level=disabled")
    p = 0.5 / (np.abs(x).max() + 1e-9)
    a = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "f32le",
            "-ar",
            "16000",
            "-ac",
            "1",
            "-i",
            "-",
            "-af",
            ",".join(af),
            "-f",
            "f32le",
            "-ar",
            "16000",
            "-ac",
            "1",
            "-",
        ],
        input=(x * p).astype("<f4").tobytes(),
        capture_output=True,
    )
    y = np.frombuffer(a.stdout, "<f4").astype(float)
    return y if len(y) > 0.8 * len(x) and np.abs(y).max() > 1e-3 else x


KINDS = ["file", "mic", "replay", "phone_good", "phone_bad", "voip", "speaker"]


def way(x, kind, tag):
    """x: cleaned-up 16 kHz sound. Returns the sound as VoxGuard would receive it (16 kHz)."""
    g = np.random.default_rng(seed_of(kind + "|" + tag))
    if kind == "clean":
        return x
    if kind == "file":
        y = codec(colour(x, g, 1.5) if g.random() < 0.5 else x, g)
        return add_noise(y, g, 25, 45) if g.random() < 0.3 else y
    if kind == "phone_good":
        return up8(vp.phone_ideal(x))
    if kind == "phone_bad":
        N = noise_names()
        s = vp.draw_settings(tag, N if N else ["none"])
        return up8(vp.phone_real(x, s, noise(s["noise"], 8000, 60 * 8000, 0.0) if N else None)[0])
    if kind in ("mic", "replay", "speaker"):
        if kind == "speaker":
            x = up8(vp.phone_ideal(x))
        if kind != "mic":
            x = loudspeaker(codec(x, g) if kind == "replay" and g.random() < 0.5 else x, g)
        y = colour(room(x, g, g.uniform(0.12, 0.65), g.uniform(-2, 16)), g, 3.0)
        y = add_noise(y, g, 12, 40)
        if g.random() < 0.5:
            y = auto_volume(y, g)
        if g.random() < 0.3:
            y = spectral_gate(y, g)
        return codec(y, g) if g.random() < 0.5 else y
    if kind == "noisy":
        return add_noise(
            way(x, "mic" if g.random() < 0.5 else "replay", tag + "|n"), g, 2, 14
        )  # a loud place: street, cafe, television, other people talking (version 4)
    if kind == "cleaned":  # a microphone, then a neural noise remover, often as an internet call
        y = denoise(way(x, "mic", tag + "|c"))
        return codec(y, g) if g.random() < 0.5 else y
    if kind == "studio":
        y = room(x, g, g.uniform(0.1, 0.35), g.uniform(6, 20)) if g.random() < 0.4 else x
        y = studio(y, g)
        return codec(y, g) if g.random() < 0.7 else y
    if kind == "voip":
        y = add_noise(colour(x, g, 2.0), g, 15, 40)
        y = spectral_gate(y, g) if g.random() < 0.5 else y
        y = auto_volume(y, g) if g.random() < 0.7 else y
        br = int(g.choice([8, 12, 16, 24, 32]))
        p = min(1, 0.95 / (np.abs(y).max() + 1e-9))
        a = subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "f32le",
                "-ar",
                "16000",
                "-ac",
                "1",
                "-i",
                "-",
                "-c:a",
                "libopus",
                "-application",
                "voip",
                "-b:a",
                f"{br}k",
                "-f",
                "ogg",
                "-",
            ],
            input=(y * p).astype("<f4").tobytes(),
            capture_output=True,
        ).stdout
        z = (
            np.frombuffer(
                subprocess.run(
                    ["ffmpeg", "-v", "error", "-i", "-", "-f", "f32le", "-ar", "16000", "-ac", "1", "-"],
                    input=a,
                    capture_output=True,
                ).stdout,
                "<f4",
            ).astype(float)
            if a
            else np.zeros(0)
        )
        return z if len(z) > 0.8 * len(y) else y
    raise ValueError(kind)


def pick(tag, n=1):
    """Which ways this clip takes, drawn from its name."""
    g = np.random.default_rng(seed_of("which|" + tag))
    return [str(k) for k in g.choice(KINDS, n, replace=False, p=[0.2, 0.2, 0.2, 0.1, 0.1, 0.1, 0.1])]
