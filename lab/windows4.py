"""Practice pieces for version 4: short windows (up to 4 seconds) of the new recordings, each heard in several everyday ways. The first three layers of WavLM stay as they are, so their answer is stored (8-bit numbers).
New: every AI copy of an everyday recording has a partner, the real recording that was copied, heard in the same way. So the room, the microphone and the noise are the same on both sides, and only the machine is different.
usage: python windows4.py worker n_workers out_prefix split        split = new4 (practice), val4 (7 of 100 voices, kept for checking), change4 (the voice-changer copies and their partners, which were made later)
       or hard4 (for round 3: other moments of the practice recordings, only in the ways that were still difficult: loudspeaker, loud place, phone lines, microphones), hard5 (the rest of hard4)
       or late4 (for round 3: the finds of December 28, 07:00: copies that people made of their own voice, voices of the ElevenLabs "Voice Library", one sentence by 389 voices of eleven services)
"""

import os, sys, json, time, numpy as np, pandas as pd, torch, soundfile as sf

os.environ.setdefault("NOISE_DIR", "/voxguard/raw/ms-snsd/noise_train")
sys.path.insert(0, "/voxguard/lab")
import ear3, ways

B = "/voxguard"
R = f"{B}/raw/v3"
CUT, FR = 3, 199
WAYS = (
    ["clean", "file", "mic", "replay", "noisy", "phone_good", "phone_bad", "voip", "speaker", "cleaned"],
    [0.14, 0.18, 0.14, 0.20, 0.10, 0.08, 0.07, 0.04, 0.03, 0.02],
)
AI = {
    "clone_cartesia_natsec": 10,
    "cartesia_rsmine": 7,
    "cartesia_livetik": 7,
    "e4_wardly": 5,
    "openai_wallacast": 5,
    "openai_interview": 5,
    "azure_sudar": 4,
    "fish_docs": 5,
    "fish_crackio": 5,
    "minimax_wolfcha": 4,
    "fish_kachi": 4,
    "gemini_mindpal": 3,
    "mithi_byteminus": 3,
    "e4_dreamcut": 5,
    "e4_whitefire": 4,
    "e4_lexicommons": 4,
    "ex_nautilo": 4,
    "e4_wordatlas": 2,
    "gemini_kindvoice": 2,
    "edge_juanlara": 2,
    "kokoro_meetlkg": 1.5,
    "bench_open": 1.6,
    "bench_open_copy": 2.5,
    "bench_paid": 4,
    "bench_paid_copy": 6,
    "copy_hoto": 9,
    "copy_anton": 6,
    "gnani_sentinel": 2,
}  # windows per recording; 3 for all other new AI collections
REAL = dict(
    cv_doane=0.75,
    cv_sakura=1,
    cv_sakura_xx=0.6,
    ocean762=1.2,
    harper_calls=1.6,
    lorenzo_podcast=4,
    openscience=8,
    lrac25_real=2,
    lrac25_noisy=1.5,
    lrac25_room=1.5,
    lrac25_clean=1.2,
    lrac25_books=0.5,
    lrac25_mandarin=1,
    lrac25_spanish=1,
    eliot_books=0.5,
    luganda=0.8,
    armenian=0.8,
    sarawak=1,
    thai_parliament=0.7,
    vctk=0.35,
    librispeech=0.18,
    librispeech2=0.3,
    rh_kerstin=0.7,
    rh_cathy=0.7,
    rh_kathleen=0.7,
    rh_nathalie=0.7,
    rh_flemish=0.7,
    libri_dev=0.35,
    cv_edemolt=1.6,
    cv_mds09=2,
    cv_dreamer=2,
    cv_accents=2.5,
    ami_cookbook=2.5,
    lrac26_real=3,
    lrac26_clean=2,
    cv_shield=3,
    real_natsec=14,
    fs_allison=2,
    fs_karina=1.5,
    fs_mario=1.5,
    fs_elena=1.5,
    fs_kirill=1.5,
)
HARD = (
    ["replay", "noisy", "phone_bad", "phone_good", "mic", "speaker", "voip"],
    [0.28, 0.27, 0.17, 0.08, 0.08, 0.07, 0.05],
)


def draw(tag, n, W=WAYS, name="ways4|"):
    g = np.random.default_rng(ways.seed_of(name + tag))
    L = []
    while len(L) < n:
        L += [str(k) for k in g.choice(W[0], min(n - len(L), len(W[0])), replace=False, p=W[1])]
    return L


def hard():
    """Round 3. How many pieces a recording gives depends on its group; today's services and copies of real people get most. Every copy again has its partner."""
    import same_text4, tune4

    m = pd.read_csv(f"{R}/master4.csv", low_memory=False)
    m = m[
        (m.split == "train")
        & ~m.id.isin(set(pd.read_csv(f"{R}/same_voice4.csv").id) | same_text4.not_for_practice())
        & ~m.source.isin(["mimo", "zonos3", "own4_pocket"])
    ].set_index("id", drop=False)
    m = m[m.person.map(lambda p: ways.seed_of("val|" + str(p)) % 100) >= 7]
    L = []

    def add(r, rate, n0, tag=None):
        g = np.random.default_rng(ways.seed_of("hard4|" + r.id))
        n = int(rate) + (g.random() < rate - int(rate))
        for j, k in enumerate(draw(tag or r.id, max(n, 1), HARD, "hard4|")[:n]):
            L.append((r.id, r.file, r.label, r.family, r.source, r.person, r.lang, n0 + j, k))

    COPY = {
        "own4_zipvoice": 4,
        "own4_knnvc": 4,
        "bench_open_copy": 3,
        "bench_paid_copy": 6,
        "copy_hoto": 9,
        "copy_anton": 9,
        "clone_cartesia_natsec": 9,
    }
    NEW = dict(
        today={"v4": 1.3, "v3 test": 1.2, "v3": 0.28},
        open={"v4": 1.2, "v3 test": 0.8, "v3": 0.2},
        old={"v3": 0.1},
        copies={"v4": 3},
    )
    PEOPLE = dict(
        cv_doane=0.42,
        librispeech=0.16,
        vctk=0.3,
        librispeech2=0.3,
        libri_dev=0.4,
        cv_sakura=0.8,
        ocean762=0.8,
        harper_calls=1.2,
        cv_sakura_xx=0.6,
        eliot_books=0.4,
        lrac25_books=0.5,
        rh_kerstin=1,
        rh_cathy=1,
        rh_kathleen=1,
        rh_nathalie=1,
        rh_flemish=1,
        lorenzo_podcast=3,
        openscience=6,
        real_natsec=14,
    )
    for r in m.itertuples():
        if r.label == 1:
            add(r, COPY.get(r.source) or NEW[tune4.group(r.family)][r.round], 500)
        else:
            add(r, 32 if str(r.person).startswith("benchref:") else PEOPLE.get(r.source, 1.2), 500)
        if r.source in ("own4_zipvoice", "own4_knnvc") and r.path in m.index:
            add(
                m.loc[r.path], 4, 600 + 10 * (r.source == "own4_knnvc"), r.id
            )  # the partner: the copied recording in the same ways
    P = pd.DataFrame(
        L, columns=["id", "file", "label", "family", "source", "person", "lang", "n", "kind"]
    ).drop_duplicates(["id", "n"])
    return P.sample(frac=1, random_state=12).reset_index(drop=True)


def finds():
    import sources4 as S

    m = pd.read_csv(f"{R}/master4.csv", low_memory=False)
    m = m[(m.split == "train") & m.source.isin([q[0] for q in S.LATE])]
    m = m[m.person.map(lambda p: ways.seed_of("val|" + str(p)) % 100) >= 7]
    L = []
    for r in m.itertuples():
        rate = (
            8
            if r.source.startswith("copy_")
            else dict(library_kraken=4, azure_kraken=1.3, cartesia_rowan=3, e4_adeonir=3, e4_places=2.5).get(
                r.source, 1.4
            )
        )
        g = np.random.default_rng(ways.seed_of("late4|" + r.id))
        n = int(rate) + (g.random() < rate - int(rate))
        for j, k in enumerate(draw(r.id, max(n, 1))[:n]):
            L.append((r.id, r.file, r.label, r.family, r.source, r.person, r.lang, 700 + j, k))
    return (
        pd.DataFrame(L, columns=["id", "file", "label", "family", "source", "person", "lang", "n", "kind"])
        .sample(frac=1, random_state=13)
        .reset_index(drop=True)
    )


def rest():
    """hard5: what is left of hard4. The list of recordings grew (the finds of 07:00) while the first two parts of hard4 were cut, so the rest was planned again without the pieces that already exist."""
    import glob

    P = hard()
    have = {(r[0], r[6]) for f in glob.glob(f"{R}/win/hard4_[01].json") for r in json.load(open(f))}
    return P[[(i, k) not in have for i, k in zip(P.id, P.kind)]].reset_index(drop=True)


def plan(split):
    if split == "hard4":
        return hard()
    if split == "hard5":
        return rest()
    if split == "late4":
        return finds()
    late = split == "change4"
    m = pd.read_csv(f"{R}/master4.csv", low_memory=False)
    m = m[m.split == "train"]
    same = set(pd.read_csv(f"{R}/same_voice4.csv").id) if os.path.exists(f"{R}/same_voice4.csv") else set()
    m = m[~m.id.isin(same)].set_index("id", drop=False)
    key = m.person.map(lambda p: ways.seed_of("val|" + str(p)) % 100)
    m = m[key < 7] if split == "val4" else m[key >= 7]
    L = []
    changer = m.source == "own4_knnvc"
    m = m[changer | (m.label == 0)] if late else m[~changer]

    def add(q, rate, tag=lambda i: i):
        for r in q.itertuples():
            g = np.random.default_rng(ways.seed_of("many4|" + r.id))
            n = int(rate) + (g.random() < rate - int(rate))
            for j, k in enumerate(draw(tag(r.id), max(n, 1))[:n]):
                L.append((r.id, r.file, r.label, r.family, r.source, r.person, r.lang, 300 + j, k))

    a = m[(m.label == 1) & (m["round"] != "v3")]
    own = a[a.source.str.startswith("own4_")]
    for s, q in a[~a.source.str.startswith("own4_")].groupby("source"):
        add(q, AI.get(s, 2 if q["round"].iloc[0] == "v3 test" else 3))
    add(own, 2)
    for r in own.itertuples():  # the partners: same person, same ways
        if r.path not in m.index:
            continue
        q = m.loc[r.path]
        for j, k in enumerate(draw(r.id, 2)):
            L.append(
                (
                    q.id,
                    q.file,
                    0,
                    "human",
                    q.source,
                    q.person,
                    q.lang,
                    400 + 10 * (r.source == "own4_knnvc") + j,
                    k,
                )
            )
    h = m[(m.label == 0) & (not late)]
    for s, v in REAL.items():
        add(h[h.source == s], v)
    add(h[h.person == "benchref:hosted"], 30)
    add(
        h[h.person == "benchref:linux-cloning"], 120
    )  # the real recordings of the two people of the benchmark who were copied by many programs
    P = pd.DataFrame(
        L, columns=["id", "file", "label", "family", "source", "person", "lang", "n", "kind"]
    ).drop_duplicates(["id", "n"])
    return P.sample(frac=1, random_state=11).reset_index(drop=True)


def main():
    k, n, out, split = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4]
    P = plan(split)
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
            w = (
                64000
                if split in ("hard4", "hard5")
                else int(g.choice([64000, 64000, 64000, 64000, 48000, 40000, 32000]))
            )
            if len(x) > w + 32000:
                a = int(g.random() * (len(x) - w - 32000))
                x = x[a : a + w + 32000]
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
