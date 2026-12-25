"""Step 4, improvement round 3: smaller open speech networks for comparison with HuBERT (f1_listen.py).
  whisper_tiny, whisper_base   listening half of OpenAI's Whisper (MIT license): average and spread over time of every inner layer
  campplus                     voice-print network CAM++ of 3D-Speaker (Apache 2.0)
usage: python f2_small_listeners.py NAME OUT worker n_workers rows.json      (rows with a fourth number give the sample rate; without it 8,000)
"""

import sys, json, time, numpy as np, soxr, onnxruntime as ort

M = "/voxguard/models/more"
name, out, k, n, J = (
    sys.argv[1],
    sys.argv[2],
    int(sys.argv[3]),
    int(sys.argv[4]),
    json.load(open(sys.argv[5])),
)
X = {f: np.memmap(f, "<i2", "r") for f in {r[0] for r in J}}
RATE = J[0][3] if len(J[0]) > 3 else 8000
J = [r[:3] for r in J[k::n]]
o = ort.SessionOptions()
o.intra_op_num_threads = 1


def mel_filters():  # the usual 80 mel bands of Whisper (Slaney's scale)
    f2m = lambda f: np.where(
        f < 1000, f / (200 / 3), 15 + np.log(np.maximum(f, 1e-9) / 1000) / (np.log(6.4) / 27)
    )
    m2f = lambda m: np.where(m < 15, m * 200 / 3, 1000 * np.exp((np.log(6.4) / 27) * (m - 15)))
    p = m2f(np.linspace(f2m(np.array(0.0)), f2m(np.array(8000.0)), 82))
    f = np.arange(201) * 40.0
    return (
        np.maximum(
            0,
            np.minimum(
                (f[None] - p[:-2, None]) / (p[1:-1] - p[:-2])[:, None],
                (p[2:, None] - f[None]) / (p[2:] - p[1:-1])[:, None],
            ),
        )
        * (2 / (p[2:] - p[:-2]))[:, None]
    )


if name.startswith("whisper"):
    s = ort.InferenceSession(f"{M}/{name}_layers.onnx", o, providers=["CPUExecutionProvider"])
    W = mel_filters()
    win = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(400) / 400)

    def read(x):
        x = np.pad(
            x if RATE == 16000 else soxr.resample(x, 8000, 16000, quality="VHQ"), (200, 200), mode="reflect"
        )
        m = 1 + (len(x) - 400) // 160
        P = np.abs(np.fft.rfft(x[np.arange(m)[:, None] * 160 + np.arange(400)] * win)) ** 2
        L = np.log10(np.maximum(W @ P.T, 1e-10))
        L = (np.maximum(L, L.max() - 8) + 4) / 4
        L = L[:, : L.shape[1] // 2 * 2]
        return np.stack(
            [np.stack([q[0].mean(0), q[0].std(0)]) for q in s.run(None, {"mel": L[None].astype(np.float32)})]
        )

else:
    import sherpa_onnx as so

    e = so.SpeakerEmbeddingExtractor(
        so.SpeakerEmbeddingExtractorConfig(model=f"{M}/campplus_en.onnx", num_threads=1)
    )

    def read(x):
        t = e.create_stream()
        t.accept_waveform(16000, soxr.resample(x, 8000, 16000, quality="VHQ").astype(np.float32))
        t.input_finished()
        return np.array(e.compute(t))[None, None]


R, t = [], time.time()
for i, (f, a, ln) in enumerate(J):
    R.append(read(np.asarray(X[f][a : a + ln], np.float64) / 32768).astype(np.float16))
    if (i + 1) % 500 == 0:
        print(name, i + 1, len(J), round((time.time() - t) / (i + 1), 3), "s each", flush=True)
np.save(f"{out}_{k}.npy", np.stack(R))
print("DONE", name, np.stack(R).shape, round((time.time() - t) / 60, 1), "min", flush=True)
