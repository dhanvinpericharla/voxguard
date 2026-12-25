"""Step 4, improvement round 8: keep what the ear hears at every moment, not only the average and the spread of a piece.
For every piece the 512 numbers of Whisper's second block are saved 25 times a second, as whole numbers from -127 to 127 (one scale per number). Training and validation people only.
usage: python c10_frames.py worker n_workers [versions=clean,web,...] [low=1]     low=1 saves the picture layer and the first block instead, 12.5 times a second, in ear/frames01_<worker>.i8
writes ear/frames_<worker>.i8, .json (rows: source, sound, piece, offset, moments) and ear/frames_scale.npy"""

import sys, os, glob, json, time, numpy as np, onnxruntime as ort

sys.path.insert(0, "/voxguard/step4")
from a1_cut_pieces import pieces
from c5_ear import scale

B = "/voxguard"
S = f"{B}/step4"
k, n = int(sys.argv[1]), int(sys.argv[2])
kw = dict(a.split("=", 1) for a in sys.argv[3:])
want = kw["versions"].split(",") if "versions" in kw else None
low = kw.get("low") == "1"
NAME = "frames01" if low else "frames"
USE = [
    q
    for q in (
        "base_0",
        "base_1",
        "more_0",
        "more_1",
        "more4_0",
        "more5_0",
        "people_0",
        "cleaned_0",
        "calls_0",
    )
    if os.path.exists(f"{S}/ear/{q}.json")
]
o = ort.SessionOptions()
o.intra_op_num_threads = 1
net = ort.InferenceSession(f"{B}/models/more/whisper_base_front2.onnx", o, providers=["CPUExecutionProvider"])
last = net.get_outputs()[-1].name
if not os.path.exists(
    f"{S}/ear/frames_scale.npy"
):  # one scale per number, from a few hundred training pieces
    F = np.load(f"{S}/ear/base_0.npy", mmap_mode="r")[::20, 2].astype(np.float32)
    mu, sd = F[:, 0].mean(0), np.sqrt((F[:, 1] ** 2).mean(0) + F[:, 0].var(0))
    np.save(f"{S}/ear/frames_scale.npy", np.stack([mu, sd / 32]).astype(np.float32))
if low and not os.path.exists(f"{S}/ear/frames01_scale.npy"):
    F = np.load(f"{S}/ear/base_0.npy", mmap_mode="r")[::20, :2].astype(np.float32)
    mu, sd = F[:, :, 0].mean(0), np.sqrt((F[:, :, 1] ** 2).mean(0) + F[:, :, 0].var(0))
    np.save(f"{S}/ear/frames01_scale.npy", np.stack([mu.ravel(), sd.ravel() / 32]).astype(np.float32))
mu, step = np.load(f"{S}/ear/{NAME}_scale.npy")
jobs = []
for src in USE:
    R = json.load(open(f"{S}/ear/{src}.json"))
    for i, r in enumerate(R):
        if r[5].startswith("re_") or (want and r[1] not in want and r[1] != "call"):
            continue
        jobs += [
            (src, i, j, r[2] + int(a * 100), r[2] + (int(round(b * 100)) if b < r[9] else r[3]))
            for j, (a, b) in enumerate(pieces(r[9]))
        ]
jobs = jobs[k::n]
M = {q: np.memmap(f"{S}/ear/{q}.mel", np.float16, "r").reshape(-1, 80) for q in USE}
rows, off, t0 = [], 0, time.time()
fh = open(f"{S}/ear/{NAME}_{k}.i8", "wb")
outs = [q.name for q in net.get_outputs()]
for c, (src, i, j, a, b) in enumerate(jobs):
    z = scale(M[src][a:b].astype(np.float32))
    z = z[: len(z) // 2 * 2]
    y = (
        np.concatenate([q.reshape(-1, 512)[::4] for q in net.run(outs[:2], {"mel": z.T[None]})], 1)
        if low
        else net.run([last], {"mel": z.T[None]})[0].reshape(-1, 512)[::2]
    )
    np.clip(np.round((y - mu) / step), -127, 127).astype(np.int8).tofile(fh)
    rows.append([src, i, j, off, len(y)])
    off += len(y)
    if (c + 1) % 2000 == 0:
        print(c + 1, len(jobs), round((time.time() - t0) / (c + 1), 3), "s each", flush=True)
fh.close()
json.dump(rows, open(f"{S}/ear/{NAME}_{k}.json", "w"))
print("DONE", len(jobs), "pieces", round((time.time() - t0) / 60, 1), "min", flush=True)
