"""Practice material for the new listening part: short windows (up to 4 seconds) of training recordings, each heard in a random way (file, microphone, loudspeaker, phone line ...).
The first layers of WavLM stay as they are, so their answer is computed once and stored (8-bit numbers, one scale per channel).
usage: python windows.py worker n_workers count out_prefix [split]        reads raw/v3/master.csv; split = train, val or dev
"""

import os, sys, json, time, numpy as np, pandas as pd, torch, soundfile as sf

os.environ.setdefault("NOISE_DIR", "/voxguard/raw/ms-snsd/noise_train")
sys.path.insert(0, "/voxguard/lab")
import ear3, ways

B = "/voxguard"
CUT = 3
FR = 199
MODERN = 2.0  # today's systems count double against the older ones of version 2
HUMAN = dict(
    cv_doane=0.27,
    cv_sakura=0.08,
    cv_sakura_xx=0.08,
    ocean762=0.09,
    librispeech=0.13,
    librispeech2=0.07,
    vctk=0.12,
    harper_calls=0.07,
    lorenzo_podcast=0.05,
    thai_parliament=0.04,
)
WAYS = (
    ["clean", "file", "mic", "replay", "phone_good", "phone_bad", "voip", "speaker"],
    [0.24, 0.22, 0.16, 0.14, 0.07, 0.07, 0.05, 0.05],
)
DEV = {
    "chirp_voxloop",
    "maya2_vaeil",
    "loudr1",
    "mimo",
    "zonos3",
    "s2s_vaeil",
    "ovcs",
    "cv_sakura",
    "thai_parliament",
    "lorenzo_podcast",
}  # whole sources that the first round of learning never hears; they show how well it copes with something new


def way_of(i, n, split):
    return str(np.random.default_rng(ways.seed_of(f"way|{i}|{n}|{split}")).choice(WAYS[0], p=WAYS[1]))


def plan(count, split, seed=7):
    m = pd.read_csv(f"{B}/raw/v3/master.csv", low_memory=False)
    m = m[m.split == "train"]
    same = set(pd.read_csv(f"{B}/raw/v3/same_voice.csv").person)
    m = m[~((m.label == 0) & m.person.isin(same))]
    g = np.random.default_rng(seed)
    key = m.person.map(lambda p: ways.seed_of("val|" + str(p)) % 100)
    m["dev"] = m.source.isin(DEV)
    C = ["id", "file", "label", "family", "source", "person", "lang"]
    if split == "dev":
        P = m[m.dev & ((m.label == 0) | (key >= 0))][C]
        P = pd.concat([P.assign(n=0, kind="clean"), P.assign(n=1)])
        P["kind"] = [
            k if n == 0 else next(w for w in (way_of(i, j, split) for j in range(1, 99)) if w != "clean")
            for i, n, k in zip(P.id, P.n, P.kind)
        ]
        return P.sample(frac=1, random_state=5).reset_index(drop=True)
    m = (
        m[key < 7] if split == "val" else m[key >= 7]
    )  # 7 of 100 people (and of AI voices) are kept for checking while the program learns
    a = m[m.label == 1]
    f = a.groupby("family").id.size()
    w = np.sqrt(f) * np.where(f.index.str.startswith("own ") | (f.index == "copies"), 1.0, MODERN)
    w["copies"] *= 1.5
    w["elevenlabs"] *= 1.5
    w = w / w.sum()
    w = np.minimum(w, 0.15)
    w = w / w.sum()
    L = []
    for fam, p in w.items():
        q = a[a.family == fam]
        s = q.groupby("source").id.transform("size")
        L.append(
            q.sample(
                max(1, min(4 * len(q), round(p * count / 2))),
                replace=True,
                weights=1 / np.sqrt(s),
                random_state=int(g.integers(1 << 30)),
            )
        )
    h = m[m.label == 0]
    H = {k: v for k, v in HUMAN.items() if (h.source == k).any()}
    t = sum(H.values())
    for src, p in H.items():
        q = h[h.source == src]
        s = q.groupby("person").id.transform("size")
        L.append(
            q.sample(
                max(1, round(p / t * count / 2)),
                replace=True,
                weights=1 / np.sqrt(s),
                random_state=int(g.integers(1 << 30)),
            )
        )
    P = pd.concat(L)[C].sample(frac=1, random_state=5).reset_index(drop=True)
    P["n"] = P.groupby("id").cumcount()
    P["kind"] = [way_of(i, n, split) for i, n in zip(P.id, P.n)]
    return P


MORE = dict(
    lrac25_real=4,
    lrac25_noisy=3,
    lrac25_room=3,
    lrac25_clean=2,
    lrac25_books=1.2,
    lrac25_spanish=2,
    lrac25_mandarin=2,
    luganda=1.2,
    armenian=1.5,
    sarawak=2,
    rh_kathleen=1,
    rh_cathy=1,
    rh_nathalie=1,
    rh_kerstin=1,
    rh_flemish=1,
    openscience=2,
    eliot_books=1.6,
)  # windows per recording


def extra():
    """The second collection of real recordings (collect_real2.py), and as many AI windows, in new ways."""
    m = pd.read_csv(f"{B}/raw/v3/master.csv", low_memory=False)
    m = m[m.split == "train"]
    same = set(pd.read_csv(f"{B}/raw/v3/same_voice.csv").person)
    m = m[~((m.label == 0) & m.person.isin(same))]
    C = ["id", "file", "label", "family", "source", "person", "lang"]
    L = []
    for i, (src, r) in enumerate(MORE.items()):
        q = m[m.source == src]
        for j in range(int(np.ceil(r))):
            L.append(q.sample(frac=min(1, r - j), random_state=100 * i + j))
    h = pd.concat(L)[C]
    a = plan(2 * len(h), "train", seed=8)
    a = a[a.label == 1]
    a = pd.concat([a[a.source != "copies4"], m[m.source == "copies4"]])
    P = pd.concat([h, a[C]]).sample(frac=1, random_state=6).reset_index(drop=True)
    P["n"] = P.groupby("id").cumcount() + 100
    P["kind"] = [way_of(i, n, "extra") for i, n in zip(P.id, P.n)]
    P["kind"] = [
        "cleaned" if ways.seed_of(f"cleaned|{i}|{n}") % 5 == 0 else k for i, n, k in zip(P.id, P.n, P.kind)
    ]
    return P  # one in five goes through a neural noise remover


STUDIO = dict(
    cv_doane=0.14,
    cv_sakura=0.10,
    cv_sakura_xx=0.08,
    ocean762=0.07,
    librispeech=0.09,
    librispeech2=0.06,
    vctk=0.06,
    harper_calls=0.02,
    lorenzo_podcast=0.04,
    thai_parliament=0.04,
    lrac25_real=0.05,
    lrac25_noisy=0.03,
    lrac25_room=0.03,
    lrac25_clean=0.04,
    lrac25_books=0.03,
    eliot_books=0.05,
    luganda=0.03,
    armenian=0.02,
    sarawak=0.01,
    openscience=0.01,
)


def studio(count):
    """Practice for the last round: real people and AI voices the way podcasts and videos sound."""
    m = pd.read_csv(f"{B}/raw/v3/master.csv", low_memory=False)
    m = m[m.split == "train"]
    same = set(pd.read_csv(f"{B}/raw/v3/same_voice.csv").person)
    h = m[(m.label == 0) & ~m.person.isin(same)]
    h = h[h.person.map(lambda p: ways.seed_of("val|" + str(p)) % 100) >= 7]
    C = ["id", "file", "label", "family", "source", "person", "lang"]
    S = {k: v for k, v in STUDIO.items() if (h.source == k).any()}
    t = sum(S.values())
    L = []
    for i, (src, p) in enumerate(S.items()):
        q = h[h.source == src]
        s = q.groupby("person").id.transform("size")
        L.append(
            q.sample(round(p / t * count / 2), replace=True, weights=1 / np.sqrt(s), random_state=500 + i)
        )
    a = plan(count, "train", seed=9)
    P = pd.concat([pd.concat(L)[C], a[a.label == 1][C]]).sample(frac=1, random_state=8).reset_index(drop=True)
    P["n"] = P.groupby("id").cumcount() + 200
    P["kind"] = "studio"
    return P


def main():
    k, n, count, out = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    split = sys.argv[5] if len(sys.argv) > 5 else "train"
    P = extra() if split == "extra" else studio(count) if split == "studio" else plan(count, split)
    P = P.iloc[k::n].reset_index(drop=True)
    if k == 0:
        print(P.groupby("label").size().to_dict(), P.kind.value_counts().to_dict(), flush=True)
    torch.set_num_threads(1)
    e = ear3.load(CUT)
    Q = np.lib.format.open_memmap(f"{out}_{k}.npy", "w+", np.int8, (len(P), FR, 1024))
    S = np.zeros((len(P), 1024), np.float16)
    meta = []
    t0 = time.time()
    X, I = [], []

    @torch.inference_mode()
    def flush():
        nonlocal X, I
        by = {}
        for x, i in zip(X, I):
            by.setdefault(len(x), []).append((x, i))
        for L, G in by.items():
            for a in range(0, len(G), 8):
                q = G[a : a + 8]
                with torch.autocast("cpu", torch.bfloat16):
                    h = e(torch.from_numpy(np.stack([z for z, _ in q])).float())[-1].float().numpy()
                s = np.abs(h).max(1) / 127 + 1e-9
                z = np.round(h / s[:, None]).astype(np.int8)
                for r, (_, i) in enumerate(q):
                    Q[i, : z.shape[1]] = z[r]
                    S[i] = s[r]
                    meta[i][-1] = z.shape[1]
        X, I = [], []

    for r in P.itertuples():
        i = len(meta)
        meta.append([r.id, r.label, r.family, r.source, r.person, r.lang, r.kind, 0])
        g = np.random.default_rng(ways.seed_of(f"cut|{r.id}|{r.n}|{split}"))
        try:
            x, sr = sf.read(r.file)
            x = ways.to16(x, sr)
            w = int(g.choice([64000, 64000, 64000, 64000, 48000, 40000, 32000]))
            if len(x) > w + 32000:
                a = int(g.random() * (len(x) - w - 32000))
                x = x[
                    a : a + w + 32000
                ]  # a little more than the window, so that the clean-up has something to cut
            x, _ = ways.clean_up(x, r.id + str(r.n))
            if x is None or len(x) < 32000:
                continue
            y = ways.way(x, r.kind, f"{r.id}|{r.n}")
            if r.kind != "clean":
                y, _ = ways.clean_up(y, r.id + r.kind)
            if y is None or len(y) < 32000:
                continue
        except Exception as ex:
            print("skipped", r.id, r.kind, repr(ex)[:100], flush=True)
            continue
        w = min(w, len(y) // 8000 * 8000)
        a = int(g.random() * (len(y) - w))
        X.append(y[a : a + w].astype(np.float32))
        I.append(i)
        if len(X) >= 64:
            flush()
        if len(meta) % 500 == 0:
            print(f"{len(meta)} of {len(P)} in {(time.time() - t0) / 60:.1f} min", flush=True)
    flush()
    Q.flush()
    np.save(f"{out}_{k}.scale.npy", S)
    json.dump(meta, open(f"{out}_{k}.json", "w"))
    print(
        "DONE",
        len(meta),
        "usable",
        sum(m[-1] > 0 for m in meta),
        f"{(time.time() - t0) / 60:.1f} min",
        flush=True,
    )


if __name__ == "__main__":
    main()
