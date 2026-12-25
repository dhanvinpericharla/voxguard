"""Which layers tell real from AI? Whole families of AI systems and whole recording sources of real people are left out in turn."""

import sys, json, glob, numpy as np, pandas as pd, torch

sys.path.insert(0, "/voxguard/lab")
B = "/voxguard"
torch.set_num_threads(2)
pre = sys.argv[1] if len(sys.argv) > 1 else f"{B}/raw/v3/pilot"
F, W = [], []
for f in sorted(glob.glob(f"{pre}_[0-9]*.npy")):
    F.append(np.load(f))
    W += json.load(open(f[:-4] + ".json"))
F = np.concatenate(F).astype(np.float32)
w = pd.DataFrame(W, columns=["id", "kind", "sec"])
c = pd.read_csv(f"{B}/raw/v3/pilot_clips.csv").drop_duplicates("id").set_index("id")
w = w.join(c[["label", "system", "source", "voice", "lang"]], on="id")


def fam(s, src):
    if src.startswith("eleven") or s in (
        "elevenlabs",
        "elevenlabs_playht",
        "elevenlabs_azure",
        "elevenlabs_edge",
        "elevenlabs_openai",
        "podcastfy_mix",
        "microsoft_neural",
        "openai_tts",
        "openai_realtime",
        "live_agents",
        "digitalsamba_tts",
        "aegis_tts",
        "ovcs_tts",
        "voxparity_tts",
        "qa_tts",
    ):
        return "A commercial"
    if s in ("google_chirp3_hd", "gemini_tts", "amazon_polly", "minimax", "silero_v3", "maya2_clone"):
        return "B google polly minimax"
    if s in ("moss_tts_8b", "qwen3_tts", "cosyvoice2", "mimo_tts", "zonos3_voices", "gpa", "mirli_mix"):
        return "C moss qwen cosy"
    if s in ("chatterbox", "devnen_voices", "loudr_1", "xtts_v2", "bark", "seed_vc", "tortoise"):
        return "D chatterbox xtts bark tortoise"
    if s in (
        "kokoro",
        "kitten",
        "pocket",
        "zipvoice",
        "matcha_lj",
        "vits_vctk",
        "melo",
        "jetson_mix",
        "voxie_mix",
        "piper",
        "supertonic",
    ) or s.startswith("piper"):
        return "E small open"
    return "F copies and changers"


w["fam"] = [fam(s, src) if l else src for s, src, l in zip(w.system, w.source, w.label)]
AIF = sorted(w[w.label == 1].fam.unique())
HS = ["cv_doane", "librispeech", "vctk", "ocean762"]


def weights(d):
    n = d.groupby(["label", "source"]).id.transform("size")
    k = d.groupby("label").source.transform("nunique")
    return (1 / n / k).values * len(d) / 2


def fit(X, y, sw, l2=1e-2, it=60):
    X, y, sw = map(lambda a: torch.tensor(a, dtype=torch.float32), (X, y, sw))
    b = torch.zeros(X.shape[1] + 1, requires_grad=True)
    o = torch.optim.LBFGS([b], max_iter=it, history_size=10, line_search_fn="strong_wolfe")

    def f():
        o.zero_grad()
        z = X @ b[:-1] + b[-1]
        L = (torch.nn.functional.binary_cross_entropy_with_logits(z, y, weight=sw)) + l2 * (
            b[:-1] ** 2
        ).sum() / 2
        L.backward()
        return L

    o.step(f)
    return b.detach().numpy()


def eer(s, y, sw):
    o = np.argsort(-s)
    s, y, sw = s[o], y[o], sw[o]
    fa = np.cumsum(sw * (y == 0)) / sw[y == 0].sum()
    miss = 1 - np.cumsum(sw * (y == 1)) / sw[y == 1].sum()
    i = np.argmin(np.abs(fa - miss))
    return 100 * (fa[i] + miss[i]) / 2


def run(layers, l2):
    X = F[:, layers].reshape(len(F), -1)
    out = np.full(len(w), np.nan)
    R = []
    for i, a in enumerate(
        AIF
    ):  # leave one family of AI systems and one source of real people out (persons too)
        h = HS[i % len(HS)]
        te = ((w.fam == a) | (w.source == h)).values
        if h == "cv_doane":
            te = te | w.source.str.startswith("cv_").values
        tr = ~te
        m, sd = X[tr].mean(0), X[tr].std(0) + 1e-5
        Z = (X - m) / sd / np.sqrt(X.shape[1] / 2048)
        b = fit(Z[tr], w.label.values[tr], weights(w[tr]), l2)
        s = Z[te] @ b[:-1] + b[-1]
        d = w[te].assign(s=s)
        for k, q in [("all", d), ("clean", d[d.kind == "clean"]), ("other ways", d[d.kind != "clean"])]:
            R.append(
                (
                    a,
                    h,
                    k,
                    eer(q.s.values, q.label.values, weights(q)),
                    ((q.s < 0) & (q.label == 1)).sum() / max(1, (q.label == 1).sum()) * 100,
                    ((q.s > 0) & (q.label == 0)).sum() / max(1, (q.label == 0).sum()) * 100,
                )
            )
    return pd.DataFrame(R, columns=["left out AI", "left out people", "sound", "eer", "missed", "false"])


if __name__ == "__main__":
    print(
        len(w),
        "sounds",
        w.groupby("label").id.nunique().to_dict(),
        "families",
        {a: int((w.fam == a).sum()) for a in AIF},
        flush=True,
    )
    for L in (
        [0],
        [1],
        [2],
        [3],
        [4],
        [5],
        [6],
        [8],
        [10],
        [12],
        [1, 3, 5],
        [2, 4, 6, 8],
        [1, 2, 3, 4, 5, 6, 7, 8],
    ):
        r = run(L, 1e-2)
        a = r[r.sound == "all"].eer.mean()
        print(
            "layers",
            L,
            "| mean EER all %.1f clean %.1f other %.1f"
            % (a, r[r.sound == "clean"].eer.mean(), r[r.sound == "other ways"].eer.mean()),
            "|",
            " ".join(f"{q._1[0]} {q.eer:.1f}" for q in r[r.sound == "all"].itertuples()),
            flush=True,
        )
