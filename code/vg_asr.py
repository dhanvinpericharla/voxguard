"""Speech recognition used only as a checker (NVIDIA Parakeet TDT 110M, CC BY 4.0, run locally).
1) gives punctuation for the all-capitals LibriSpeech transcripts, 2) proves every AI clip says the right words.
"""

import sys, re, os, numpy as np, pandas as pd, soundfile as sf, sherpa_onnx as so, time

D = "/voxguard/models/sherpa-onnx-nemo-parakeet_tdt_transducer_110m-en-36000-int8"


def recognizer(threads=1):
    return so.OfflineRecognizer.from_transducer(
        encoder=f"{D}/encoder.int8.onnx",
        decoder=f"{D}/decoder.int8.onnx",
        joiner=f"{D}/joiner.int8.onnx",
        tokens=f"{D}/tokens.txt",
        num_threads=threads,
        model_type="nemo_transducer",
    )


def norm(t):
    t = t.lower().replace("’", "'")
    t = re.sub(r"[-–—]", " ", t)
    t = re.sub(r"[^a-z0-9' ]", "", t)
    return t.split()


def wer(ref, hyp):
    r, h = norm(ref), norm(hyp)
    d = np.arange(len(h) + 1)
    for i in range(1, len(r) + 1):
        p = d.copy()
        d[0] = i
        for j in range(1, len(h) + 1):
            d[j] = min(p[j] + 1, d[j - 1] + 1, p[j - 1] + (r[i - 1] != h[j - 1]))
    return d[len(h)] / max(1, len(r))


if __name__ == "__main__":
    inp, out, k, n = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    df = pd.read_csv(inp).iloc[k::n]
    rec = recognizer(1)
    res = []
    t0 = time.time()
    done = set(pd.read_csv(out).clip_id) if os.path.exists(out) else set()
    f = open(out, "a")
    if not done:
        f.write("clip_id,asr\n")
    for i, (cid, p) in enumerate(zip(df.clip_id, df.path)):
        if cid in done:
            continue
        x, sr = sf.read(p, dtype="float32")
        s = rec.create_stream()
        s.accept_waveform(sr, x)
        rec.decode_stream(s)
        f.write(cid + ',"' + s.result.text.strip().replace('"', "'") + '"\n')
        f.flush()
        if i % 100 == 0:
            print(k, i, len(df), round(time.time() - t0, 1), flush=True)
    print("DONE", k, round(time.time() - t0, 1), flush=True)
