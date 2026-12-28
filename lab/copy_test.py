"""Experiment: does it matter WHICH recording a voice copy is made from?
The same copying program (ZipVoice, Apache 2.0) copies (a) audiobook voices and (b) everyday recordings (laptop, phone, room) of people that version 3 never heard. Every copy says a new sentence.
A first run also used Pocket TTS. Its makers ask that a voice is copied only if the person agreed, so those copies were deleted (log, December 28, 02:15).
usage: python copy_test.py worker n_workers      writes street/copies/*.flac and street/copies_<worker>.csv"""

import os, sys, csv, time, numpy as np, pandas as pd, soundfile as sf, soxr

sys.path.insert(0, "/voxguard/lab")
sys.path.insert(0, "/voxguard/code")
import vg_tts as T

B = "/voxguard"
k, n = int(sys.argv[1]), int(sys.argv[2])
m = pd.read_csv(f"{B}/raw/v3/master.csv", low_memory=False)
SAY = [
    "I was going to call you earlier, but the meeting took much longer than anyone expected.",
    "Could you send me the address again? I think I wrote it down wrong the first time.",
    "We are leaving around seven, so please be ready, and don't forget to bring your jacket.",
    "Honestly, I have no idea where I put the keys. I have looked everywhere in the house.",
    "The doctor said it should get better in about a week, as long as I get some rest.",
    "My phone is almost out of battery, so if I hang up, that is the reason why.",
    "Grandma asked if you could come by on Sunday and help her with the garden.",
    "There was so much traffic on the bridge today that it took me almost two hours to get home.",
]
h = m[(m.label == 0) & (m.split == "test") & (m.lang == "en") & (m.seconds >= 4)]


def draw(src, many):
    q = h[h.source.isin(src)].sample(frac=1, random_state=4).drop_duplicates("person")
    return q.head(many)


q = pd.concat(
    [
        draw(["libri_dev"], 30).assign(kind="audiobook"),
        draw(["cv_edemolt", "cv_accents", "cv_dreamer", "cv_mds09"], 30).assign(kind="everyday"),
        draw(["ocean762", "lrac26_real"], 30).assign(kind="everyday"),
    ]
).reset_index(drop=True)
asr = None


def text_of(x):
    global asr
    if asr is None:
        import sherpa_onnx as so

        d = f"{B}/models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8"
        asr = so.OfflineRecognizer.from_transducer(
            encoder=f"{d}/encoder.int8.onnx",
            decoder=f"{d}/decoder.int8.onnx",
            joiner=f"{d}/joiner.int8.onnx",
            tokens=f"{d}/tokens.txt",
            num_threads=1,
            model_type="nemo_transducer",
        )
    s = asr.create_stream()
    s.accept_waveform(16000, x.astype(np.float32))
    asr.decode_stream(s)
    return s.result.text.strip()


Z = T.load("zipvoice", 1)
out = csv.writer(open(f"{B}/street/copies_{k}.csv", "w", newline=""))
out.writerow(["id", "maker", "kind", "source", "person", "seconds", "reference"])
t0 = time.time()
for i in range(k, len(q), n):
    r = q.iloc[i]
    x, sr = sf.read(r.file)
    x = x[: int(12 * sr)]
    say = SAY[i % len(SAY)]
    for maker, eng in (("zipvoice", Z),):
        try:
            y, s = T.synth(
                eng, maker, say, ref=x, ref_sr=sr, ref_text=text_of(x) if maker == "zipvoice" else "", seed=i
            )
            if len(y) < 2 * s:
                print("short", i, maker, len(y) / s, flush=True)
                continue
            y = soxr.resample(y.astype(float), s, 16000, quality="VHQ")
            name = f"copy_{maker}_{i:03d}"
            sf.write(f"{B}/street/copies/{name}.flac", y * min(1, 0.98 / np.abs(y).max()), 16000)
            out.writerow([name, maker, r.kind, r.source, r.person, round(len(y) / 16000, 2), r.id])
        except Exception as e:
            print(i, maker, repr(e)[:150], flush=True)
print("DONE", (time.time() - t0) / 60)
