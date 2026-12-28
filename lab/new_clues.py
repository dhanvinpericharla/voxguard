"""Search for better clues (experiment 3). Two new clue groups, measured only inside the phone band (300 to 3,400 Hz), so that a phone line cannot erase them:
room     does the noise behind the voice behave like one real room? (level and colour of the noise between words and between the tones of the voice, how the echo dies away after a word, whether the noise changes when somebody talks)
texture  the fine structure of the voice (how sharp the tones are in three bands, how spiky the air pulses are, how alike neighbouring moments are, how fast the loudness of four bands swings)
usage: python new_clues.py jobs.csv out_prefix worker n_workers"""

import os, sys, csv, time, numpy as np, soxr

os.environ.setdefault("NOISE_DIR", "/voxguard/raw/ms-snsd/noise_train")
sys.path.insert(0, "/voxguard/lab")
import vg_features as vf
from scipy.signal import butter, sosfiltfilt, lfilter, stft
from scipy.stats import kurtosis

SR = 8000
BP = butter(4, [300, 3400], "band", fs=SR, output="sos")
BANDS = [(300, 800), (800, 1500), (1500, 2500), (2500, 3400)]
ENV = [butter(3, b, "band", fs=SR, output="sos") for b in BANDS]
med = lambda v: float(np.median(v)) if len(v) else np.nan
iqr = lambda v: float(np.subtract(*np.percentile(v, [75, 25]))) if len(v) > 3 else np.nan


def lpc(x, p):
    r = np.correlate(x, x, "full")[len(x) - 1 : len(x) + p]
    r[0] = r[0] * 1.0001 + 1e-12
    a = np.zeros(p + 1)
    a[0] = 1
    e = r[0]
    for i in range(1, p + 1):
        k = -(r[i] + a[1:i] @ r[i - 1 : 0 : -1]) / e
        a[1 : i + 1] += k * np.concatenate([a[i - 1 : 0 : -1], [1]])
        e *= 1 - k * k
    return a


def clues(x16):
    q, hop = vf.vad_prob(x16, 16000)
    S = vf.segments(q, hop)
    x = sosfiltfilt(BP, soxr.resample(np.asarray(x16, float), 16000, SR, quality="HQ"))
    n, h = 256, 80
    F = {}
    _, _, Z = stft(x, SR, window="hann", nperseg=n, noverlap=n - h, boundary=None, padded=False)
    P = np.abs(Z) ** 2 + 1e-12
    T = P.shape[1]
    f = np.arange(P.shape[0]) * SR / n
    inb = (f >= 300) & (f <= 3400)
    t = (np.arange(T) * h + n / 2) / SR
    e = 10 * np.log10(P[inb].sum(0))
    talk = np.zeros(T, bool)
    for a, b in S:
        talk |= (t >= a) & (t <= b)
    if talk.sum() < 60:
        return None
    lv = 10 * np.log10(P[inb][:, talk].sum(0).mean())
    gap = ~talk
    for a, b in S:
        gap &= ~((t > a - 0.06) & (t < b + 0.16))  # well away from words
    L = 10 * np.log10(P[inb])
    floor = np.percentile(e, 4)
    F["room_floor"] = floor - lv
    F["room_floor_10"] = np.percentile(e, 10) - floor
    G = e[gap]
    F["room_gap_level"] = med(G) - lv if len(G) > 4 else np.nan
    F["room_gap_spread"] = iqr(G)
    F["room_gap_drift"] = abs(med(G[: len(G) // 2]) - med(G[len(G) // 2 :])) if len(G) > 12 else np.nan
    if len(G) > 12:
        g = L[:, gap]
        a, b = g[:, : g.shape[1] // 2].mean(1), g[:, g.shape[1] // 2 :].mean(1)
        F["room_gap_same"] = float(np.corrcoef(a, b)[0, 1])
    else:
        F["room_gap_same"] = np.nan
    D, V, R = [], [], []
    for (a, b), nx in zip(
        S, S[1:] + [(len(x) / SR, 0)]
    ):  # how the sound dies away after a stretch of talking
        i, j = int(b * SR / h), min(T, int(min(nx[0], b + 0.35) * SR / h))
        if j - i < 14:
            continue
        k = i - 6 + int(np.argmax(e[max(0, i - 6) : i + 6]))
        y = e[k : k + 12]
        if len(y) == 12:
            s = np.polyfit(np.arange(12) * h / SR, y, 1)
            D.append(s[0])
            R.append(float(np.std(y - np.polyval(s, np.arange(12) * h / SR))))
            V.append(e[min(T - 1, k + 14)] - floor)
    F["room_decay"], F["room_decay_sd"], F["room_decay_bend"], F["room_tail"] = med(D), iqr(D), med(R), med(V)
    # voiced moments: sharpness of the tones and the noise between them
    H, W, K, C = [[], [], []], [[], [], []], [], []
    hi = np.where(talk & (e > lv - 12))[0]
    hi = hi[:: max(1, len(hi) // 260)]
    w = np.hanning(512)
    fr = np.arange(257) * SR / 512
    for i in hi:
        a = i * h
        s = x[a : a + 400]
        if len(s) < 400:
            continue
        r = np.correlate(s, s, "full")[399:]
        lag = np.arange(18, 115)
        c = r[lag] / (r[0] + 1e-12)
        m = int(lag[np.argmax(c)])
        cl = float(c.max())
        C.append(cl)
        ar = lpc(s * np.hanning(400), 12)
        z = lfilter(ar, 1, s)[12:]
        K.append(float(kurtosis(z)))
        if cl > 0.55:
            f0 = SR / m
            A = 10 * np.log10(np.abs(np.fft.rfft(np.r_[s * np.hanning(400), np.zeros(112)])) ** 2 + 1e-12)
            for q_, (lo, up) in enumerate([(300, 1000), (1000, 2000), (2000, 3400)]):
                hs = np.arange(np.ceil(lo / f0), np.floor(up / f0)) * f0
                if len(hs) < 2:
                    continue
                pk = np.interp(hs, fr, A)
                vl = np.interp(hs + f0 / 2, fr, A)
                H[q_].append(float(np.mean(pk - vl)))
                W[q_].append(float(np.mean(vl)))
    for q_ in range(3):
        F[f"tex_sharp_{q_}"], F[f"tex_sharp_sd_{q_}"] = med(H[q_]), iqr(H[q_])
    F["room_valley"] = (med(W[1]) - med(W[2])) if W[1] and W[2] else np.nan
    F["tex_spiky"], F["tex_spiky_sd"], F["tex_clear"], F["tex_clear_sd"] = med(K), iqr(K), med(C), iqr(C)
    if gap.sum() > 6 and W[2]:
        F["room_under_voice"] = med(W[2]) - 10 * np.log10(P[inb][:, gap].mean() + 1e-12)
    else:
        F["room_under_voice"] = np.nan
    Y = L[:, talk]
    Y = Y - Y.mean(0)
    Y /= np.sqrt((Y**2).sum(0)) + 1e-9
    for k in (1, 3, 8):
        c = (Y[:, k:] * Y[:, :-k]).sum(0)
        F[f"tex_alike_{k}"], F[f"tex_alike_sd_{k}"] = med(c), iqr(c)
    F["tex_flat"] = med(np.exp(np.mean(np.log(P[inb][:, talk]), 0)) / P[inb][:, talk].mean(0))
    F["tex_peak"] = med(L[:, talk].max(0) - L[:, talk].mean(0))
    for q_, so in enumerate(ENV):
        v = np.abs(sosfiltfilt(so, x))
        v = np.add.reduceat(v, np.arange(0, len(v) - 39, 40))
        v = v / (v.mean() + 1e-12)
        M = np.abs(np.fft.rfft((v - v.mean()) * np.hanning(len(v)))) ** 2
        fm = np.arange(len(M)) * (SR / 40) / len(v)
        tot = M[(fm > 0.7) & (fm < 90)].sum() + 1e-12
        for lo, up in ((8, 16), (16, 32), (32, 64)):
            F[f"tex_swing_{q_}_{lo}"] = float(10 * np.log10(M[(fm >= lo) & (fm < up)].sum() / tot + 1e-9))
        F[f"tex_tail_{q_}"] = float(kurtosis(np.log(v + 1e-4)))
    return F


if __name__ == "__main__":
    from listen3 import sound

    J = list(csv.DictReader(open(sys.argv[1])))
    k, n = int(sys.argv[3]), int(sys.argv[4])
    J = J[k::n]
    rows, names, t0 = [], None, time.time()
    for i, j in enumerate(J):
        try:
            y, _ = sound(j)
            o = clues(y) if y is not None and len(y) >= 24000 else None
        except Exception as e:
            print("failed", j["id"], j["kind"], repr(e)[:120], flush=True)
            continue
        if not o:
            continue
        names = names or list(o)
        rows.append([j["id"], j["kind"]] + [o[q] for q in names])
    w = csv.writer(open(f"{sys.argv[2]}_{k}.csv", "w", newline=""))
    w.writerow(["id", "kind"] + names)
    w.writerows(
        [
            [
                (
                    ""
                    if v is None or (isinstance(v, float) and not np.isfinite(v))
                    else round(v, 5) if isinstance(v, float) else v
                )
                for v in r
            ]
            for r in rows
        ]
    )
    print("DONE", len(rows), len(names), "clues", f"{(time.time() - t0) / 60:.1f} min")
