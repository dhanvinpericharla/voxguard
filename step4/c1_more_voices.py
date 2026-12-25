"""Step 4, improvement round 1. More open AI voices for the TRAINING and VALIDATION people's sentences. Test people and the three hold-out systems are not used.

New text-to-speech voices (all with free licenses, read from each model's own card):
  piper_*      five single voices made from public-domain recordings: cori, kristin, ljs, john, norman   (rhasspy/piper voices)
  piper_libri  904 voices, trained from scratch on LibriTTS (CC BY 4.0)
  melo         MeloTTS English (MIT)
  matcha_vocos Matcha-TTS (MIT) with another sound generator, Vocos (MIT)
Old recordings sent through a sound generator ("re-made" speech: real words and pauses, machine-made sound). For the spectrogram model only:
  re_hifigan, re_vocos22, re_vocos24, re_world, re_griffin                                             (see c2 for a neural codec and a voice converter)
usage: python c1_more_voices.py plan | make worker n_workers [only systems that start with ...]"""

import sys, os, re, time, hashlib, numpy as np, pandas as pd, soundfile as sf, soxr

sys.path.insert(0, "/voxguard/code")
B = "/voxguard"
S = f"{B}/step4"
T = f"{B}/tables"
MM = f"{B}/models/more"
RAW = f"{S}/more/raw"
PLAN = f"{S}/more/plan.csv"
PIPER = dict(
    piper_cori="en_GB-cori-high",
    piper_kristin="en_US-kristin-medium",
    piper_ljs="en_US-ljspeech-high",
    piper_john="en_US-john-medium",
    piper_norman="en_US-norman-medium",
    piper_libri="en_US-libritts-high",
)
COUNT = {
    **{k: (90, 20, 15, 6) for k in PIPER if k != "piper_libri"},
    "piper_libri": (260, 45, 35, 12),
    "melo": (150, 25, 25, 8),
    "matcha_vocos": (80, 0, 15, 0),  # long train, short train, long val, short val
    "re_hifigan": (90, 40, 12, 6),
    "re_vocos22": (90, 40, 12, 6),
    "re_vocos24": (90, 40, 12, 6),
    "re_world": (70, 30, 10, 5),
    "re_griffin": (70, 30, 10, 5),
    "re_dac": (220, 90, 25, 12),
    "freevc": (170, 40, 25, 8),
}


def plan():
    os.makedirs(RAW, exist_ok=True)
    m = pd.read_csv(f"{B}/package/VoxGuard_Step4_Package/data/clip_manifest.csv", low_memory=False).set_index(
        "clip_id"
    )
    r = pd.read_csv(f"{T}/real_selection.csv", dtype={"spk": str})
    r = r[r.clip_id.map(m.keep).astype(str).eq("True")]
    r["split"] = r.clip_id.map(m.split)
    r = r[r.split.isin(["train", "val"])]
    g = np.random.default_rng(401)
    rows = []
    assert not set(r.spk) & set(m[(m.split == "test") & (m.kind == "real person")].voice.astype(str))
    for sy, n in COUNT.items():
        for (sp, part), k in zip((("train", "L"), ("train", "V"), ("val", "L"), ("val", "V")), n):
            for q in (
                r[(r.split == sp) & (r.part == part)]
                .sample(k, random_state=int(g.integers(1 << 30)))
                .itertuples()
            ):
                rows.append(
                    dict(
                        id=f"M_{sy}_{len(rows):05d}",
                        system=sy,
                        part=part,
                        split=sp,
                        text_from=q.clip_id,
                        person=q.spk,
                        sex=q.sex,
                        text=q.text,
                        source=q.path,
                        sid=int(g.integers(904)) if sy == "piper_libri" else 0,
                        speed=round(float(g.uniform(0.85, 1.15)), 3),
                        seed=int(g.integers(1 << 30)),
                    )
                )
    p = pd.DataFrame(rows)
    fv = p.system == "freevc"
    own = r[
        r.part == "L"
    ]  # voice converter: the words of one person in the voice of another person of the same group
    p.loc[fv, "target"] = [
        own[(own.split == q.split) & (own.sex == q.sex) & (own.spk != q.person)]
        .sample(1, random_state=q.seed % 9999)
        .path.iloc[0]
        for q in p[fv].itertuples()
    ]
    p.to_csv(PLAN, index=False)
    print(p.groupby(["system", "split", "part"]).size().unstack([1, 2]).to_string(), len(p))


# ------------------------------------------------------------------ sound generators for "re-made" speech
def mel_filters(sr, n_fft, n, lo, hi, slaney):
    f2m = (
        (
            lambda f: np.where(
                np.asarray(f) < 1000,
                np.asarray(f) / (200 / 3),
                15 + np.log(np.maximum(np.asarray(f), 1e-9) / 1000) / (np.log(6.4) / 27),
            )
        )
        if slaney
        else (lambda f: 2595 * np.log10(1 + np.asarray(f) / 700))
    )
    m2f = (
        (lambda m: np.where(m < 15, m * 200 / 3, 1000 * np.exp((np.log(6.4) / 27) * (m - 15))))
        if slaney
        else (lambda m: 700 * (10 ** (m / 2595) - 1))
    )
    p = m2f(np.linspace(f2m(lo), f2m(hi), n + 2))
    f = np.arange(n_fft // 2 + 1) * sr / n_fft
    W = np.maximum(
        0,
        np.minimum(
            (f[None] - p[:-2, None]) / (p[1:-1] - p[:-2])[:, None],
            (p[2:, None] - f[None]) / (p[2:] - p[1:-1])[:, None],
        ),
    )
    return W * (2 / (p[2:] - p[:-2]))[:, None] if slaney else W


def stft(x, n_fft, hop, pad):
    x = np.pad(x, (pad, pad), mode="reflect")
    w = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n_fft) / n_fft)
    n = 1 + (len(x) - n_fft) // hop
    return np.fft.rfft(x[np.arange(n)[:, None] * hop + np.arange(n_fft)] * w).T


def istft(Z, n_fft, hop, pad):
    w = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n_fft) / n_fft)
    F = np.fft.irfft(Z.T, n_fft) * w
    n = len(F)
    y = np.zeros(n_fft + hop * (n - 1))
    e = np.zeros_like(y)
    for i in range(n):
        y[i * hop : i * hop + n_fft] += F[i]
        e[i * hop : i * hop + n_fft] += w**2
    y = y / np.maximum(e, 1e-3)
    return y[pad : len(y) - pad]


_s = {}


def onnx(path):
    import onnxruntime as ort

    if path not in _s:
        o = ort.SessionOptions()
        o.intra_op_num_threads = 1
        _s[path] = ort.InferenceSession(path, o, providers=["CPUExecutionProvider"])
    return _s[path]


def remake(kind, x, sr):
    if kind == "re_world":
        import pyworld as pw

        x = x.astype(np.float64)
        f0, t = pw.harvest(x, sr)
        return pw.synthesize(f0, pw.cheaptrick(x, f0, t, sr), pw.d4c(x, f0, t, sr), sr), sr
    if kind == "re_vocos24":
        y = soxr.resample(x, sr, 24000)
        L = np.log(
            np.maximum(mel_filters(24000, 1024, 100, 0, 12000, False) @ np.abs(stft(y, 1024, 256, 512)), 1e-7)
        ).astype(np.float32)
        s = onnx(f"{B}/models/vocos_24khz.onnx")
        m, a, b = s.run(None, {s.get_inputs()[0].name: L[None]})
        return istft((m * (a + 1j * b))[0], 1024, 256, 512), 24000
    y = soxr.resample(x, sr, 22050)
    Z = stft(y, 1024, 256, 384)
    W = mel_filters(22050, 1024, 80, 0, 8000, True)
    L = np.log(np.maximum(W @ np.sqrt(np.abs(Z) ** 2 + 1e-9), 1e-5)).astype(np.float32)
    if kind == "re_hifigan":
        s = onnx(f"{MM}/hifigan_v1.onnx")
        return s.run(None, {s.get_inputs()[0].name: L[None]})[0].ravel(), 22050
    if kind == "re_vocos22":
        s = onnx(f"{MM}/vocos-22khz-univ.onnx")
        m, a, b = s.run(None, {s.get_inputs()[0].name: L[None]})
        return istft((m * (a + 1j * b))[0], 1024, 256, 512), 22050
    if kind == "re_griffin":
        A = np.maximum(1e-8, np.linalg.pinv(W) @ np.exp(L))
        g = np.random.default_rng(0)
        P = np.exp(2j * np.pi * g.random(A.shape))
        for _ in range(40):
            y = istft(A * P, 1024, 256, 384)
            Q = stft(np.pad(y, (0, 256)), 1024, 256, 384)[:, : A.shape[1]]
            Q = np.pad(Q, ((0, 0), (0, A.shape[1] - Q.shape[1])))
            P = np.exp(1j * np.angle(Q))
        return istft(A * P, 1024, 256, 384), 22050


def make(k, n, only=""):
    import sherpa_onnx as so, vg_tts

    p = pd.read_csv(PLAN)
    p = p[~p.system.isin(["re_dac", "freevc"])].sort_values(["system", "id"])
    p = p[p.system.str.startswith(only)].iloc[k::n]
    models, t0, done = {}, time.time(), 0

    def load(s):
        if s in PIPER:
            d = f"{MM}/vits-piper-{PIPER[s]}"
            return vg_tts._cfg(
                dict(
                    vits=so.OfflineTtsVitsModelConfig(
                        model=f"{d}/{PIPER[s]}.onnx", tokens=f"{d}/tokens.txt", data_dir=f"{d}/espeak-ng-data"
                    )
                ),
                1,
            )
        if s == "melo":
            d = f"{MM}/vits-melo-tts-en"
            return vg_tts._cfg(
                dict(
                    vits=so.OfflineTtsVitsModelConfig(
                        model=f"{d}/model.onnx", tokens=f"{d}/tokens.txt", lexicon=f"{d}/lexicon.txt"
                    )
                ),
                1,
            )
        d = f"{B}/models/matcha-icefall-en_US-ljspeech"
        return vg_tts._cfg(
            dict(
                matcha=so.OfflineTtsMatchaModelConfig(
                    acoustic_model=f"{d}/model-steps-3.onnx",
                    vocoder=f"{MM}/vocos-22khz-univ.onnx",
                    tokens=f"{d}/tokens.txt",
                )
            ),
            1,
        )

    for q in p.itertuples():
        o = f"{RAW}/{q.id}.wav"
        if os.path.exists(o):
            continue
        try:
            if q.system.startswith(
                "re_"
            ):  # a random stretch of 5.5 seconds is enough for the spectrogram model
                x, sr = sf.read(q.source)
                x = x if x.ndim == 1 else x.mean(1)
                n5 = int(5.5 * sr)
                a5 = np.random.default_rng(int(q.seed) + 1).integers(max(1, len(x) - n5))
                y, sr = remake(q.system, x[a5 : a5 + n5], sr)
            else:
                if q.system not in models:
                    models = {q.system: load(q.system)}
                    print(q.system, "voices", models[q.system].num_speakers, flush=True)
                # the third word only chooses the route: Piper voices, like Kitten, want phonemes instead of spelling
                y, sr = vg_tts.synth(
                    models[q.system],
                    "matcha_lj" if q.system == "matcha_vocos" else "melo" if q.system == "melo" else "kitten",
                    q.text,
                    sid=q.sid % max(1, models[q.system].num_speakers),
                    speed=q.speed,
                )
        except Exception as e:
            print("ERR", q.id, repr(e)[:160], flush=True)
            continue
        if len(y) < sr * 0.5:
            print("SHORT", q.id, flush=True)
            continue
        sf.write(o, y / max(1.0, float(np.abs(y).max()) / 0.97), sr, subtype="PCM_16")
        done += 1
        if done % 50 == 0:
            print(done, len(p), q.system, round((time.time() - t0) / done, 2), "s each", flush=True)
    print("DONE", done, round((time.time() - t0) / 60, 1), "min", flush=True)


if __name__ == "__main__":
    plan() if sys.argv[1] == "plan" else make(int(sys.argv[2]), int(sys.argv[3]), *sys.argv[4:5])
