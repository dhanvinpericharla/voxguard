"""Does anybody in the locked-away group of version 4 also speak in the practice material? Common Voice recordings from different collections have no speaker code, so a voice comparison (CAM++, 3D-Speaker, Apache 2.0) looks for the same person.
Practice recordings that sound like a locked-away person are thrown out of the practice. Writes raw/v3/same_voice4.csv.
"""

import sys, glob, os, numpy as np, pandas as pd, soundfile as sf, sherpa_onnx as so, time

B = "/voxguard"
R = f"{B}/raw/v3"
m = pd.read_csv(f"{R}/master4.csv", low_memory=False)
h = m[m.label == 0]
old = [(pd.read_csv(f).id, np.load(f[:-4] + ".npy")) for f in sorted(glob.glob(f"{R}/voices_[0-8].csv"))]
f9 = f"{R}/voices_9"
have = set(pd.concat([i for i, _ in old]))
q = h[~h.id.isin(have) & ((h.split == "test") | (h["round"] == "v4"))]
if os.path.exists(f9 + ".csv"):
    i9 = pd.read_csv(f9 + ".csv").id
    q = q[~q.id.isin(set(i9))]
if len(q):
    e = so.SpeakerEmbeddingExtractor(
        so.SpeakerEmbeddingExtractorConfig(model=f"{B}/models/more/campplus_en.onnx", num_threads=1)
    )
    E = []
    t0 = time.time()
    for f in q.file:
        x, sr = sf.read(f, dtype="float32")
        x = x[: 10 * sr]
        s = e.create_stream()
        s.accept_waveform(sr, x)
        s.input_finished()
        v = np.array(e.compute(s))
        E.append(v / np.linalg.norm(v))
    E = np.stack(E)
    ids = q.id
    if os.path.exists(f9 + ".csv"):
        E = np.concatenate([np.load(f9 + ".npy"), E])
        ids = pd.concat([i9, ids])
    np.save(f9 + ".npy", E)
    ids.to_csv(f9 + ".csv", index=False)
    print(len(q), "new voice prints", f"{(time.time() - t0) / 60:.1f} min")
I = pd.concat([i for i, _ in old] + [pd.read_csv(f9 + ".csv").id])
E = np.concatenate([v for _, v in old] + [np.load(f9 + ".npy")])
g = h.set_index("id").reindex(I.values)
ok = g.file.notna().values
g, E = g[ok], E[ok]
te = (g.split == "test").values
T = float(sys.argv[1]) if len(sys.argv) > 1 else 0.62
S = E[~te] @ E[te].T
best = S.max(1)
out = g[~te][best >= T]
print(
    "practice recordings that sound like a locked-away person (likeness >=",
    T,
    "):",
    len(out),
    out.source.value_counts().to_dict(),
)
print("highest likeness:", np.sort(best)[-8:].round(2))
pd.DataFrame(dict(id=out.index, person=out.person.values)).to_csv(f"{R}/same_voice4.csv", index=False)
