"""The trained ear listens to many sounds, with the same file and the same windows as the website.
usage: python listen3.py jobs.csv out_prefix worker n_workers ear.onnx      writes out_prefix_<worker>.csv: id,kind,seconds,talk,windows,value (average),values
"""

import os, sys, csv, math, time, numpy as np, soundfile as sf, onnxruntime as ort

os.environ.setdefault("NOISE_DIR", "/voxguard/raw/ms-snsd/noise_train")
sys.path.insert(0, "/voxguard/lab")
import ways

LONG, STEP = 4, 3


def windows(n):
    """Twin of windows() in site3/engine/ear.js."""
    w = LONG * 16000
    if n <= w + 8000:
        return [(0, n)]
    k = math.ceil((n - w) / (STEP * 16000)) + 1
    return [(a, a + w) for a in (int(math.floor(i * (n - w) / (k - 1) + 0.5)) for i in range(k))]


def session(f):
    o = ort.SessionOptions()
    o.intra_op_num_threads = 1
    return ort.InferenceSession(f, o, providers=["CPUExecutionProvider"])


def sound(j):
    """The sound of one job, as the website sees it after its clean-up. None if nobody talks."""
    x, sr = sf.read(j["file"])
    x, t = ways.clean_up(ways.to16(x, sr), j["id"])
    if x is None:
        return None, 0
    L, a = float(j["length"]), float(j["start"])
    w = int(L * 16000)
    if L > 0 and len(x) > w:
        s = int(a * (len(x) - w))
        x = x[s : s + w]
        cut = True
    else:
        cut = False
    y = ways.way(x, j["kind"], j["id"])
    if cut or j["kind"] != "clean":
        y, t = ways.clean_up(y, j["id"] + j["kind"])
    return y, t


if __name__ == "__main__":
    J = list(csv.DictReader(open(sys.argv[1])))
    k, n = int(sys.argv[3]), int(sys.argv[4])
    J = J[k::n]
    S = session(sys.argv[5])
    t0 = time.time()
    out = csv.writer(open(f"{sys.argv[2]}_{k}.csv", "w", newline=""))
    out.writerow(["id", "kind", "seconds", "talk", "windows", "value", "values"])
    done = 0
    for i, j in enumerate(J):
        try:
            y, t = sound(j)
        except Exception as e:
            print("skipped", j["id"], j["kind"], repr(e)[:100], flush=True)
            continue
        if y is None or len(y) < 16000:
            continue
        v = [
            float(S.run(["value"], {"sound": y[a:b].astype(np.float32)[None]})[0][0, 0])
            for a, b in windows(len(y))
        ]
        out.writerow(
            [
                j["id"],
                j["kind"],
                round(len(y) / 16000, 2),
                round(t, 2),
                len(v),
                round(float(np.mean(v)), 4),
                " ".join(f"{q:.3f}" for q in v),
            ]
        )
        done += 1
        if (i + 1) % 250 == 0:
            print(f"{i + 1} of {len(J)} in {(time.time() - t0) / 60:.1f} min", flush=True)
    print("DONE", done, f"{(time.time() - t0) / 60:.1f} min")
