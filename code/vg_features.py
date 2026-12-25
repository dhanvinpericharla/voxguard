"""VoxGuard Step 3: measure the frequency, pitch, timing and breath clues of one clip.

measure(x, sr) works the same way on a clean 16 kHz clip and on an 8 kHz phone clip. Every spectral number is taken
inside the 300-3,400 Hz telephone band, so a change between clean and phone comes from the line, not from the ruler.
Pitch, jitter, shimmer, harmonicity and formants use Praat (through Parselmouth) with one fixed recipe.
"""

import numpy as np, parselmouth, onnxruntime as ort, warnings
from parselmouth.praat import call
from scipy.signal import resample_poly, lfilter

warnings.filterwarnings("ignore")
VAD_ONNX = "/voxguard/models/silero/silero_vad.onnx"
BAND = (300.0, 3400.0)
_vad = None


# ------------------------------------------------------------------ speech / silence
def _sess():
    global _vad
    if _vad is None:
        o = ort.SessionOptions()
        o.intra_op_num_threads = 1
        o.inter_op_num_threads = 1
        _vad = ort.InferenceSession(VAD_ONNX, o, providers=["CPUExecutionProvider"])
    return _vad


def vad_prob(x, sr):
    """Silero VAD speech probability, one value per 32 ms (native 8 kHz or 16 kHz mode)."""
    n, c = (512, 64) if sr == 16000 else (256, 32)
    s = _sess()
    st = np.zeros((2, 1, 128), np.float32)
    ctx = np.zeros((1, c), np.float32)
    x = np.asarray(x, np.float32)
    m = int(np.ceil(len(x) / n))
    x = np.pad(x, (0, m * n - len(x)))
    p = np.empty(m, np.float32)
    for i in range(m):
        ch = x[None, i * n : (i + 1) * n]
        inp = np.concatenate([ctx, ch], 1)
        o, st = s.run(None, {"input": inp, "state": st, "sr": np.array(sr, np.int64)})
        p[i] = o[0, 0]
        ctx = ch[:, -c:]
    return p, n / sr


def segments(p, hop, on=0.5, off=0.35, min_speech=0.10, min_sil=0.10):
    """Silero's own hysteresis rule: speech starts at 0.5, ends at 0.35."""
    seg, act, a = [], False, 0
    for i, v in enumerate(p):
        if not act and v >= on:
            act, a = True, i
        elif act and v < off:
            act = False
            seg.append([a * hop, i * hop])
    if act:
        seg.append([a * hop, len(p) * hop])
    out = []
    for s in seg:
        if out and s[0] - out[-1][1] < min_sil:
            out[-1][1] = s[1]
        else:
            out.append(s)
    return [s for s in out if s[1] - s[0] >= min_speech]


def frame_db(x, sr, hop=0.010, win=0.020):
    """Level in the telephone band every 10 ms (dB)."""
    h, w = int(sr * hop), int(sr * win)
    n = 1 + max(0, (len(x) - w) // h)
    k = np.arange(n)[:, None] * h + np.arange(w)[None]
    f = np.fft.rfftfreq(512 if sr == 16000 else 256, 1 / sr)
    X = np.abs(np.fft.rfft(x[k] * np.hanning(w), 2 * (len(f) - 1))) ** 2
    b = (f >= BAND[0]) & (f <= BAND[1])
    return 10 * np.log10(X[:, b].sum(1) + 1e-12), X, f


def find_pauses(x, sr, p=None, hop=None):
    """Pauses of 0.1 s or more inside the talk.
    Clean 16 kHz audio: a 10 ms frame is a pause frame when it is well below the talker's own speech level AND the speech detector agrees.
    Phone 8 kHz audio : the published Silero detector alone, because line noise makes the level useless.
    Both rules were set on 20 LibriSpeech talkers and scored on 20 others against published word times (validate_pauses.py).
    """
    if p is None:
        p, hop = vad_prob(x, sr)
    db, X, f = frame_db(x, sr)
    t = np.arange(len(db)) * 0.010 + 0.010
    pv = np.interp(t, (np.arange(len(p)) + 0.5) * hop, p)
    sp = db[pv > 0.6]
    if len(sp) < 20:
        return None
    top = float(np.percentile(sp, 85))
    floor = float(np.percentile(db, 5))
    thr = min(max(floor + 0.65 * (top - floor), top - 24.0), top - 12.0)
    if sr == 16000:
        q = ((db < thr) & (pv < 0.65)) | (pv < 0.05)
        q = np.convolve(q.astype(int), np.ones(3), "same") >= 2  # 30 ms majority vote
        e = np.flatnonzero(np.diff(np.r_[0, q.astype(int), 0]))
        m = []
        for u in zip(e[::2], e[1::2]):  # bridge clicks shorter than 30 ms
            if m and u[0] - m[-1][1] <= 3:
                m[-1][1] = u[1]
            else:
                m.append(list(u))
        P = [(u * 0.010 + 0.005, v * 0.010 + 0.005) for u, v in m if v - u >= 10]
    else:
        S = segments(p, hop)
        P = [(u[1], v[0]) for u, v in zip(S[:-1], S[1:])]
    return dict(p=P, db=db, X=X, f=f, pv=pv, top=top, floor=floor, thr=thr, n=len(db))


# ------------------------------------------------------------------ breaths
def find_breaths(d):
    """A breath is a soft, noisy, unvoiced sound inside a pause of 0.2 s or more: 0.15-0.90 s long, at least 8 dB above the clip's own
    background, 8 to 45 dB below speech, wide-band (not one whistle or hum), and separated from the words around it.
    Set on 48 hand-labelled pauses and scored on 48 others (validate_breaths.py)."""
    db, X, f = d["db"], d["X"], d["f"]
    b = (f >= BAND[0]) & (f <= BAND[1])
    fb = f[b]
    out = []
    allp = np.concatenate([db[int(a * 100) : int(z * 100)] for a, z in d["p"]]) if d["p"] else np.array([])
    if len(allp) < 10:
        return out
    bg = np.percentile(allp, 10)
    for a, z in d["p"]:
        i, j = int(round(a * 100)), int(round(z * 100))
        if z - a < 0.20:
            continue
        e = db[i:j]
        s = np.convolve(np.pad(e, 2, mode="edge"), np.ones(5) / 5, "valid")
        hot = (s > bg + 8.0) & (s < d["top"] - 8.0)
        q = np.flatnonzero(np.diff(np.r_[0, hot.astype(int), 0]))
        for u, v in zip(q[::2], q[1::2]):
            L = (v - u) * 0.010
            if not 0.15 <= L <= 0.90:
                continue
            P = X[i + u : i + v][:, b].mean(0) + 1e-15
            flat = np.exp(np.log(P).mean()) / P.mean()
            cen = float((P * fb).sum() / P.sum())
            if flat < 0.05 or not 600 <= cen <= 2700 or s[u:v].max() < d["top"] - 45.0:
                continue
            edge = min(
                s[max(0, u - 3) : u + 1].min() if u > 0 else s[u],
                s[v - 1 : v + 3].min() if v < len(s) else s[v - 1],
            )
            if edge > s[u:v].max() - 3.0:
                continue  # still attached to a word
            out.append((a + u * 0.010, a + v * 0.010, float(s[u:v].mean() - d["top"]), cen, flat))
    return out


# ------------------------------------------------------------------ pitch and voice quality
PITCH = dict(
    method="cc", voicing=0.60, octave=0.01, jump=0.70
)  # chosen on half the talkers, scored on the other half (tune_pitch_phone.py)


def pitch_block(x, sr):
    """Pitch in two passes: 60-500 Hz first, then a range fitted to this talker. The same recipe is used on clean and on phone audio."""
    s = parselmouth.Sound(np.asarray(x, np.float64), sr)
    o = {}
    m = f"To Pitch ({PITCH['method']})"
    c = (0.03, PITCH["voicing"], PITCH["octave"], PITCH["jump"], 0.14)
    p1 = call(s, m, 0.01, 60, 15, "no", *c, 500)
    f = p1.selected_array["frequency"]
    v = f[f > 0]
    if len(v) < 30:
        return None
    q1, q3 = np.percentile(v, [25, 75])
    lo, hi = max(60.0, 0.75 * q1), min(500.0, 1.5 * q3)  # speaker-fitted range
    hi = max(hi, lo * 1.8)
    pt = call(s, m, 0.01, lo, 15, "no", *c, hi)
    f = pt.selected_array["frequency"]
    tt = pt.xs()
    k = f > 0
    v = f[k]
    if len(v) < 30:
        return None
    st = 12 * np.log2(v / np.median(v))
    run = np.split(np.arange(len(f)), np.flatnonzero(np.diff(k.astype(int))) + 1)
    sl = []
    for r in run:
        if k[r[0]] and len(r) >= 6:
            sl.append(np.abs(np.diff(12 * np.log2(f[r]))) / 0.01)
    pp = call([s, pt], "To PointProcess (cc)")
    J = lambda n: call(pp, f"Get jitter ({n})", 0, 0, 0.0001, 0.02, 1.3)
    S = lambda n: call([s, pp], f"Get shimmer ({n})", 0, 0, 0.0001, 0.02, 1.3, 1.6)
    h = call(s, "To Harmonicity (cc)", 0.01, lo, 0.1, 1.0).values[0]
    h = h[h > -100]
    o.update(
        f0_mean=v.mean(),
        f0_median=np.median(v),
        f0_sd_st=st.std(),
        f0_range_st=np.percentile(st, 95) - np.percentile(st, 5),
        f0_slope_st_s=float(np.median(np.concatenate(sl))) if sl else np.nan,
        jitter_local=100 * J("local"),
        jitter_rap=100 * J("rap"),
        shimmer_local=100 * S("local"),
        shimmer_apq5=100 * S("apq5"),
        hnr_mean=h.mean() if len(h) else np.nan,
        hnr_sd=h.std() if len(h) else np.nan,
        voiced_s=len(v) * 0.01,
        f0_floor=lo,
        f0_ceiling=hi,
    )
    return o, tt, f


def formant_block(x, sr, tt, f0):
    """First two resonances, Burg method. Same settings for every clip: 0-4 kHz, up to 4 formants, 25 ms window, voiced frames only."""
    y = x if sr == 8000 else resample_poly(x, 1, sr // 8000)
    F = call(
        parselmouth.Sound(np.asarray(y, np.float64), 8000), "To Formant (burg)", 0.01, 4, 4000, 0.025, 50
    )
    T = tt[f0 > 0]
    a = np.array([F.get_value_at_time(1, t) for t in T])
    b = np.array([F.get_value_at_time(2, t) for t in T])
    w = np.array([F.get_bandwidth_at_time(1, t) for t in T])
    k = np.isfinite(a) & np.isfinite(b) & (a > 150) & (a < 1200)
    if k.sum() < 30:
        return {}
    a2, b2, w2, T2 = a[k], b[k], w[k], T[k]
    d = np.diff(T2) < 0.0101
    return dict(
        f1_mean=a2.mean(),
        f1_sd=a2.std(),
        f1_iqr=np.subtract(*np.percentile(a2, [75, 25])),
        f1_bw=np.median(w2),
        f1_speed=np.median(np.abs(np.diff(a2))[d]) / 0.01 if d.sum() > 10 else np.nan,
        f2_mean=b2.mean(),
        f2_sd=b2.std(),
    )


# ------------------------------------------------------------------ spectrum
EDGES = [300, 800, 1500, 2500, 3400]


def spectrum_block(d, x, sr):
    db, X, f = d["db"], d["X"], d["f"]
    k = (d["pv"] > 0.5) & (db > d["top"] - 25)
    S = X[k]
    if len(S) < 30:
        return {}
    P = S.mean(0)
    b = (f >= 300) & (f <= 3400)
    tot = P[b].sum()
    o = {}
    for a, z in zip(EDGES[:-1], EDGES[1:]):
        o[f"band_{a}_{z}"] = 10 * np.log10(P[(f >= a) & (f < z)].sum() / tot + 1e-12)
    N = S[:, b] / S[:, b].sum(1, keepdims=True)
    fb = f[b]
    cen = (N * fb).sum(1)
    o["centroid_mean"], o["centroid_sd"] = cen.mean(), cen.std()
    L = 10 * np.log10(P[b] + 1e-15)
    o["tilt_db_oct"] = np.polyfit(np.log2(fb), L, 1)[0]
    fl = np.exp(np.log(S[:, b] + 1e-15).mean(1)) / S[:, b].mean(1)
    o["flatness_db"] = 10 * np.log10(fl).mean()
    c = np.cumsum(N, 1)
    o["rolloff85"] = fb[(c < 0.85).sum(1).clip(0, len(fb) - 1)].mean()
    M = np.sqrt(N)
    kk = np.flatnonzero(k)
    adj = np.diff(kk) == 1
    fx = np.sqrt(((M[1:] - M[:-1]) ** 2).sum(1))[adj]
    o["flux_mean"], o["flux_sd"] = fx.mean(), fx.std()
    if sr == 16000:  # what a phone line throws away (clean copy only)
        T = P[(f >= 50) & (f <= 7900)].sum()
        for a, z in [(50, 300), (3400, 5500), (5500, 7900)]:
            o[f"wide_{a}_{z}"] = 10 * np.log10(P[(f >= a) & (f < z)].sum() / T + 1e-12)
    return o


# ------------------------------------------------------------------ everything for one clip
def measure(x, sr, full=False):
    x = np.asarray(x, np.float64)
    x = x - x.mean()
    dur = len(x) / sr
    o = dict(duration_s=dur)
    p, hop = vad_prob(x / (np.abs(x).max() + 1e-9) * 0.7, sr)
    d = find_pauses(x, sr, p, hop)
    if d is None:
        return (o, None) if full else o
    P = [q for q in d["p"] if q[0] > 0.15 and q[1] < dur - 0.15]
    d["p"] = P  # the trimmed ends are not pauses
    L = np.array([b - a for a, b in P])
    cuts = [0.0] + [c for q in P for c in q] + [dur]
    sp = np.array(cuts[1::2]) - np.array(cuts[::2])
    sp = sp[sp > 0.03]
    mn = dur / 60.0
    mic = L[(L < 0.5)] if len(L) else L
    mac = L[L >= 0.5] if len(L) else L
    o.update(
        micro_per_min=len(mic) / mn,
        macro_per_min=len(mac) / mn,
        pause_per_min=len(L) / mn,
        speech_prop=1 - L.sum() / dur,
        speech_seg_mean=sp.mean(),
        speech_seg_sd=sp.std(),
        pause_mean_s=L.mean() if len(L) else 0.0,
        pause_sd_s=L.std() if len(L) else 0.0,
        pause_max_s=L.max() if len(L) else 0.0,
        n_pauses=len(L),
    )
    B = find_breaths(d)
    long = [q for q in P if q[1] - q[0] >= 0.20]
    hit = sum(any(a <= u and v <= b + 0.02 for u, v, *_ in B) for a, b in long)
    o.update(
        breath_per_min=len(B) / mn,
        breath_s_mean=np.mean([v - u for u, v, *_ in B]) if B else 0.0,
        breath_pause_share=hit / len(long) if long else 0.0,
        breath_level_db=np.mean([q[2] for q in B]) if B else np.nan,
        n_breaths=len(B),
    )
    pb = pitch_block(x, sr)
    if pb:
        o.update(pb[0])
        o["voiced_prop"] = pb[0]["voiced_s"] / max(0.1, dur * o["speech_prop"])
        o.update(formant_block(x, sr, pb[1], pb[2]))
    o.update(spectrum_block(d, x, sr))
    q = np.concatenate([d["db"][int(a * 100) + 2 : int(b * 100) - 2] for a, b in P]) if P else np.array([])
    o["audit_background_db"] = (
        float(np.percentile(q, 20) - d["top"]) if len(q) > 5 else np.nan
    )  # audit only, NOT a clue
    return (o, dict(d=d, breaths=B, pitch=pb)) if full else o


CLUES = dict(
    frequency=[
        "band_300_800",
        "band_800_1500",
        "band_1500_2500",
        "band_2500_3400",
        "centroid_mean",
        "centroid_sd",
        "tilt_db_oct",
        "flatness_db",
        "rolloff85",
        "flux_mean",
        "flux_sd",
        "f1_mean",
        "f1_sd",
        "f1_iqr",
        "f1_bw",
        "f1_speed",
        "f2_mean",
        "f2_sd",
    ],
    pitch=[
        "f0_mean",
        "f0_sd_st",
        "f0_range_st",
        "f0_slope_st_s",
        "jitter_local",
        "jitter_rap",
        "shimmer_local",
        "shimmer_apq5",
        "hnr_mean",
        "hnr_sd",
        "voiced_prop",
    ],
    timing=[
        "micro_per_min",
        "macro_per_min",
        "pause_per_min",
        "speech_prop",
        "speech_seg_mean",
        "speech_seg_sd",
        "pause_mean_s",
        "pause_sd_s",
        "pause_max_s",
        "breath_per_min",
        "breath_s_mean",
        "breath_pause_share",
    ],
)
