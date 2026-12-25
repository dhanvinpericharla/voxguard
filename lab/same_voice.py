"""Common Voice recordings come from several collections, and some have no speaker code. A voice comparison (CAM++, 3D-Speaker, Apache 2.0) looks for training people who may also be in the test.
Training recordings that sound like a test person are thrown out of the training. Writes raw/v3/same_voice.csv (training ids to leave out).
"""

import sys, glob, numpy as np, pandas as pd, soundfile as sf, sherpa_onnx as so, time

sys.path.insert(0, "/voxguard/lab")
B = "/voxguard"
k, n = int(sys.argv[1]), int(
    sys.argv[2]
)  # n = 1: listen to recordings without a voice print yet and save them as file k; n = 0: compare all files 0 to k-1
m = pd.read_csv(f"{B}/raw/v3/master.csv", low_memory=False)
m = m[
    (m.label == 0)
    & ~m.source.isin(["librispeech", "librispeech2", "vctk", "harper_calls", "thai_parliament"])
]
m = m[(m.source != "libri_dev") | (m.groupby("person").cumcount() < 4)].reset_index(drop=True)
have = (
    set(pd.concat([pd.read_csv(f).id for f in sorted(glob.glob(f"{B}/raw/v3/voices_[0-9].csv"))]))
    if n > 0 and glob.glob(f"{B}/raw/v3/voices_[0-9].csv")
    else set()
)
m = m[~m.id.isin(have)].reset_index(drop=True)
if n > 0:
    e = so.SpeakerEmbeddingExtractor(
        so.SpeakerEmbeddingExtractorConfig(model=f"{B}/models/more/campplus_en.onnx", num_threads=1)
    )
    q = m
    E = []
    t0 = time.time()
    for i, f in enumerate(q.file):
        x, sr = sf.read(f, dtype="float32")
        x = x[: 10 * sr]
        s = e.create_stream()
        s.accept_waveform(sr, x)
        s.input_finished()
        v = np.array(e.compute(s))
        E.append(v / np.linalg.norm(v))
        if (i + 1) % 500 == 0:
            print(i + 1, len(q), f"{(time.time() - t0) / 60:.1f} min", flush=True)
    np.save(f"{B}/raw/v3/voices_{k}.npy", np.stack(E))
    q.id.to_csv(f"{B}/raw/v3/voices_{k}.csv", index=False)
    print("DONE")
else:
    I = [pd.read_csv(f"{B}/raw/v3/voices_{i}.csv").id for i in range(k)]
    E = np.concatenate([np.load(f"{B}/raw/v3/voices_{i}.npy") for i in range(k)])
    ids = pd.concat(I)
    m = m.set_index("id").loc[ids].reset_index()
    S = E @ E.T
    np.fill_diagonal(S, -1)
    p = m.person.to_numpy(dtype=object)
    same = p[:, None] == p[None]
    d = m.source.eq("cv_doane").to_numpy(bool)
    a = S[np.ix_(d, d)]
    b = same[np.ix_(d, d)]
    u = np.triu(np.ones_like(b), 1).astype(bool)
    print(
        "same person (known by code): median likeness %.2f, 5%% below %.2f | different people: 99.9%% below %.2f, 99.99%% below %.2f"
        % (
            np.median(a[b & u]),
            np.quantile(a[b & u], 0.05),
            np.quantile(a[~b & u], 0.999),
            np.quantile(a[~b & u], 0.9999),
        )
    )
    te = (m.split == "test").to_numpy(bool)
    X = S[np.ix_(~te, te)]
    best = X.max(1)
    T = float(sys.argv[3])
    out = m[~te][best >= T]
    print(
        "training recordings that sound like a test person (likeness >=",
        T,
        "):",
        len(out),
        out.source.value_counts().to_dict(),
    )
    out[["id", "person"]].to_csv(f"{B}/raw/v3/same_voice.csv", index=False)
