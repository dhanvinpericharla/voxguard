"""Step 4, part 3. Pictures of the sound for the spectrogram model.

One picture = 80 frequency bands of 100 Hz (0 to 8,000 Hz) times 100 columns per second, brightness in dB. Phone copies are first brought back to
16 kHz, so their upper half is empty, exactly as on a real call. bands() has a twin in the website (site/engine/picture.js).
"""

import sys, os, json, numpy as np, pandas as pd, soundfile as sf, soxr

B = "/voxguard"
S = f"{B}/step4"
D = f"{B}/package/VoxGuard_Step4_Package/data"
RATE, WIN, HOP, SIZE, N_BANDS = 16000, 400, 160, 512, 80
_f = np.arange(SIZE // 2 + 1) * RATE / SIZE
FILTERS = np.maximum(
    0, 1 - np.abs(_f[None] - (50 + 100 * np.arange(N_BANDS))[:, None]) / 100
)  # triangles 200 Hz wide, one every 100 Hz


def bands(x):
    """dB per band and frame; x is 16 kHz audio."""
    n = 1 + max(0, (len(x) - WIN) // HOP)
    x = np.pad(x, (0, max(0, WIN - len(x))))
    k = np.arange(n)[:, None] * HOP + np.arange(WIN)[None]
    P = np.abs(np.fft.rfft(x[k] * np.hanning(WIN), SIZE)) ** 2
    return (10 * np.log10(P @ FILTERS.T + 1e-10)).astype(np.float32)


def normalise(L):
    """Same scale for loud and soft recordings: 0 = level of the louder talking inside the phone band, 1 = 20 dB. Works on [..., time, band]."""
    ref = np.percentile(L[..., 3:34].mean(-1), 90, axis=-1)
    return np.clip((L - ref[..., None, None]) / 20, -3.5, 2.0)


def main():
    clips = pd.read_csv(f"{D}/clues_all_clips.csv", low_memory=False)
    os.makedirs(f"{S}/pictures", exist_ok=True)
    for v in ("clean", "phone_ideal", "phone_rough", "real_call"):
        ids = sorted(clips[clips.version == v].clip_id)
        disk = "phone_real" if v == "phone_rough" else v
        off = 0
        idx = []
        with open(f"{S}/pictures/{v}.f16", "wb") as fh:
            for c in ids:
                x, sr = sf.read(f"{B}/audio/{disk}/{c}.{'flac' if v in ('clean', 'real_call') else 'wav'}")
                x = x if sr == RATE else soxr.resample(x, sr, RATE, quality="VHQ")
                L = bands(x)
                L.astype(np.float16).tofile(fh)
                idx.append([c, off, len(L)])
                off += len(L)
        json.dump(idx, open(f"{S}/pictures/{v}.json", "w"))
        print(v, len(ids), "pictures", off, "columns", flush=True)


if __name__ == "__main__":
    main()
