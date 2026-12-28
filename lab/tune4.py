"""Version 4 of the training (experiment 3). Teaches the upper layers of the listening part to tell real people from AI voices; the first layers stay as they are (their answers were stored by windows.py and windows4.py).
What is new against tune.py: the program picks its practice pieces by a fixed recipe (SHARE), so that today's services and AI copies of everyday recordings are practiced most, and it can leave out whole collections to see how it copes with something new.
usage: python tune4.py out.pt steps lr init.pt practice,sets [collections,left,out]"""

import os, sys, json, glob, time, math, copy, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F

sys.path.insert(0, "/voxguard/lab")
import ear3, same_text4

B = "/voxguard"
W = f"{B}/raw/v3/win"
CUT = 3
torch.set_num_threads(2)
torch.set_flush_denormal(True)


class Judge(nn.Module):
    """Upper layers of WavLM and a small judge: 32 "attention heads" pick the telling moments, two small layers make one number out of them."""

    def __init__(s, ear, top, c=128, heads=32, hid=128, drop=0.25):
        super().__init__()
        s.L = nn.ModuleList([ear.L[i] for i in range(CUT, top)])
        s.ear = [ear]
        n = top - CUT + 1
        s.wk = nn.Parameter(torch.zeros(n))
        s.wv = nn.Parameter(torch.zeros(n))
        s.K = nn.Linear(1024, c)
        s.V = nn.Linear(1024, c)
        s.A = nn.Linear(c, heads)
        s.f = nn.Linear(heads * c, hid)
        s.g = nn.Linear(hid, 1)
        s.d = nn.Dropout(drop)
        s._b = {}

    def forward(s, h, both=False):
        T = h.shape[1]
        if T not in s._b:
            with torch.no_grad():
                s._b[T] = s.ear[0].bias(T).detach().clone()
        H = [h]
        for l in s.L:
            h = l(h, s._b[T])
            H.append(h)
        N = torch.stack([F.layer_norm(x.float(), (1024,)) for x in H], -1)
        k = N @ torch.softmax(s.wk, 0)
        v = N @ torch.softmax(s.wv, 0)
        a = torch.softmax(s.A(s.K(k)).float(), 1)
        p = torch.einsum("bth,btc->bhc", a, s.V(v).float()).flatten(1)
        e = F.gelu(s.f(s.d(p)))
        y = s.g(s.d(e))[:, 0].float()
        return (y, e) if both else y


class Data:
    def __init__(s, name):
        s.Q, s.S, M = [], [], []
        for i, f in enumerate([j[:-5] + ".npy" for j in sorted(glob.glob(f"{W}/{name}_[0-9].json"))]):
            s.Q.append(np.load(f, mmap_mode="r"))
            s.S.append(np.load(f[:-4] + ".scale.npy").astype(np.float32))
            d = pd.DataFrame(
                json.load(open(f[:-4] + ".json")),
                columns=["id", "label", "family", "source", "person", "lang", "kind", "T"],
            )
            d["f"] = i
            d["r"] = np.arange(len(d))
            M.append(d)
        s.m = pd.concat(M, ignore_index=True)
        s.m = s.m[(s.m["T"] > 0) & ~s.m.source.isin(["mimo", "zonos3"])].reset_index(
            drop=True
        )  # two collections that may hold real people (see the log, December 25, 04:30)

    def get(s, rows):
        T = int(s.m["T"].values[rows[0]])
        f, r = s.m.f.values[rows], s.m.r.values[rows]
        X = np.empty((len(rows), T, 1024), np.float32)
        for i in range(len(rows)):
            X[i] = s.Q[f[i]][r[i], :T]
            X[i] *= s.S[f[i]][r[i]]
        return torch.from_numpy(X)

    def batches(s, rows, size, g=None):
        out = []
        t = s.m["T"].values[rows]
        for T in np.unique(t):
            q = rows[t == T]
            q = g.permutation(q) if g is not None else q
            out += [q[i : i + size] for i in range(0, len(q), size)]
        return [out[i] for i in g.permutation(len(out))] if g is not None else out


def eer(s, y, w=None):
    w = np.ones(len(s)) if w is None else w
    o = np.argsort(-s, kind="stable")
    s, y, w = s[o], y[o], w[o]
    fa = np.cumsum(w * (y == 0)) / w[y == 0].sum()
    miss = 1 - np.cumsum(w * (y == 1)) / w[y == 1].sum()
    i = np.argmin(np.abs(fa - miss))
    return 100 * (fa[i] + miss[i]) / 2


@torch.inference_mode()
def scores(net, D, rows=None, size=32):
    rows = np.arange(len(D.m)) if rows is None else rows
    out = np.full(len(D.m), np.nan, np.float32)
    net.eval()
    for b in D.batches(rows, size):
        with torch.autocast("cpu", torch.bfloat16):
            out[b] = net(D.get(b)).numpy()
    return out


def report(m, s, title):
    m = m.assign(s=s).dropna(subset=["s"])
    g = np.where(m.label == 1, m.family, m.source)
    n = pd.Series(g, index=m.index).map(pd.Series(g).value_counts())
    w = (1 / n).values
    y = m.label.values
    p = f"{title}: EER {eer(m.s.values, y, w):.1f} (each system and source counts the same), {eer(m.s.values, y):.1f} (each window) |"
    for k in m.kind.unique():
        i = (m.kind == k).values
        p += f" {k} {eer(m.s.values[i], y[i]):.0f}"
    t = np.quantile(m.s[m.label == 0], 0.95)
    print(p, flush=True)
    print(
        "   caught at 5% false alarms:",
        " ".join(f"{a} {100 * (q.s > t).mean():.0f}" for a, q in m[m.label == 1].groupby("family")),
        "| false alarms at 0:",
        " ".join(f"{a} {100 * (q.s > 0).mean():.0f}" for a, q in m[m.label == 0].groupby("source")),
        flush=True,
    )


TODAY = [
    "elevenlabs new",
    "cartesia",
    "minimax",
    "fish",
    "inworld",
    "gemini",
    "openai new",
    "microsoft new",
    "deepgram",
    "mithi",
    "elevenlabs",
    "openai",
    "google",
    "microsoft",
    "amazon",
    "bench services",
    "gnani",
    "elevenlabs library",
    "xai",
]
SHARE = dict(today=0.44, copies=0.32, open=0.18, old=0.06)  # of the AI half


def group(f):
    return (
        "today"
        if f in TODAY
        else (
            "copies"
            if f.startswith("everyday copies")
            or f in ("bench service copies", "bench open copies", "elevenlabs copy", "copies by others")
            else "old" if f.startswith("own ") or f == "copies" else "open"
        )
    )


def weights(m):
    """How often a piece is picked: half real, half AI. Inside a group every family counts with the square root of its size, inside a family every collection, inside a collection every voice."""
    w = np.zeros(len(m))
    L = m.label.values
    G = np.array([group(f) if l else "human" for f, l in zip(m.family, L)])
    fam = np.where(L == 1, m.family, m.source)
    src = m.source.values.astype(str)
    for q, share in [("human", 1.0)] + list(SHARE.items()):
        i = np.where(G == q)[0]
        if not len(i):
            continue
        f = pd.Series(fam[i])
        n = f.map(f.value_counts()).values
        s = pd.Series(src[i]) + "|" + f
        k = s.map(s.value_counts()).values
        ns = f.map(s.groupby(f).nunique()).values
        p = pd.Series(m.person.values[i].astype(str)) + "|" + s
        np_ = p.map(p.value_counts()).values
        a = 1 / ns / k * (k / np_) ** 0.5 if q != "human" else (1 / np_) ** 0.25
        a = a / pd.Series(a).groupby(f.values).transform("sum").values * np.sqrt(n)
        w[i] = a / a.sum() * share
    for who, share in {
        "benchref:hosted": 0.02,
        "benchref:linux-cloning": 0.02,
        "natsec": 0.01,
    }.items():  # people whose voice was copied often: their real recordings are heard as often as the copies, so that the voice itself gives nothing away
        i = (m.person.values.astype(str) == who) & (L == 0)
        o = (L == 0) & ~i
        if i.any():
            w[o] *= (w[L == 0].sum() - share) / w[o].sum()
            w[i] = share / i.sum()
    assert np.isfinite(w).all() and w.min() > 0
    return w / w.sum()


def partners(m, rows):
    """For every AI copy: the real recordings of the copied person, heard in the same way. In a practice group the copy and its partner stand side by side, so that room, microphone and noise cancel out and only the machine is left as a difference."""
    ref = {}
    for f in sorted(glob.glob(f"{B}/raw/v3/index/clones4_[0-9].csv")):
        c = pd.read_csv(f)
        ref.update(zip(c.id.astype(str), c.reference.astype(str)))
    q = m.iloc[rows]
    real = q[q.label == 0]
    by_id, by_person = {}, {}
    for r, i, k, t, p in zip(real.index, real.id.astype(str), real.kind, real["T"], real.person.astype(str)):
        by_id.setdefault((i, k, t), []).append(r)
        if p.startswith("benchref:") or p == "natsec":
            by_person.setdefault((p, k, t), []).append(r)
    who = lambda s, p: (
        "benchref:hosted"
        if s == "bench_paid_copy"
        else (
            "benchref:linux-cloning"
            if s == "bench_open_copy"
            else "natsec" if s == "clone_cartesia_natsec" else None
        )
    )
    out = {}
    for r, i, k, t, s_, p in zip(
        q.index, q.id.astype(str), q.kind, q["T"], q.source.astype(str), q.person.astype(str)
    ):
        if s_.startswith("own4_"):
            v = by_id.get((ref.get(i), k, t))
        else:
            w = who(s_, p)
            v = by_person.get((w, k, t)) if w else None
        if v:
            out[r] = (
                v,
                1.0 if s_.startswith("own4_") else 0.4,
            )  # two people were copied by very many programs: their few real recordings stand in only 4 of 10 times, or they would be heard far too often
    return out


def main():
    out, steps, lr, init, sets = (
        sys.argv[1],
        int(sys.argv[2]),
        float(sys.argv[3]),
        sys.argv[4],
        sys.argv[5].split(","),
    )
    nosrc = set(sys.argv[6].split(",")) if len(sys.argv) > 6 and sys.argv[6] != "-" else set()
    top = 8
    torch.manual_seed(4)
    g = np.random.default_rng(4)
    D = Data4(sets)
    V = Data4(["val4"])
    m = D.m
    keep = ~(m.source.isin(nosrc) | m.person.astype(str).isin(nosrc)).values
    w = weights(m[keep])
    rows = np.where(keep)[0]
    print(
        len(rows),
        "pieces to learn from,",
        m[keep].groupby("label").size().to_dict(),
        "| to check:",
        len(V.m),
        "| left out:",
        int((~keep).sum()),
        flush=True,
    )
    G = pd.Series([group(f) if l else "human" for f, l in zip(m.family[keep], m.label[keep])])
    print("share of the practice:", pd.Series(w).groupby(G.values).sum().round(3).to_dict(), flush=True)
    mate = partners(m, rows)
    print("AI copies with a partner:", len(mate), flush=True)
    LA = m.label.values
    ear = ear3.load(top)
    net = Judge(ear, top)
    net.load_state_dict(torch.load(init)["net"])
    P = [
        dict(params=l.parameters(), lr=lr * 0.88 ** (top - CUT - 1 - i), weight_decay=1e-3)
        for i, l in enumerate(net.L)
    ] + [
        dict(
            params=[p for n, p in net.named_parameters() if not n.startswith("L.")],
            lr=lr * 6,
            weight_decay=1e-2,
        )
    ]
    base = [q["lr"] for q in P]
    opt = torch.optim.AdamW(P, betas=(0.9, 0.98), fused=True)
    size = 16
    ema = copy.deepcopy(net)
    ema.ear = [ear]
    step = 0
    t0 = time.time()
    run = []
    ev = max(200, steps // int(os.environ.get("LOOKS", 4)))
    small = np.random.default_rng(0)
    many = int(os.environ.get("LOOK", 1100))
    iv = np.sort(small.permutation(len(V.m))[: many * 7 // 11])
    iu = np.where(~keep)[0]
    iu = np.sort(small.permutation(iu)[:many])

    def look(tag):
        s = scores(ema, V, iv)
        report(V.m, s, f"  after {step}: new voices of known collections")
        if len(iu):
            u = scores(ema, D, iu)
            i = np.isfinite(u)
            report(D.m[i], u[i], f"  after {step}: collections it never heard")

    look("start")
    T = m["T"].values
    full = rows[T[rows] == T.max()]
    wf = w[T[rows] == T.max()]
    wf = wf / wf.sum()
    short = rows[T[rows] < T.max()]
    ws = w[T[rows] < T.max()]
    while step < steps:
        if g.random() < 0.8 or not len(short):
            b = g.choice(full, size, replace=False, p=wf)
        else:
            t = g.choice(np.unique(T[short]))
            i = T[short] == t
            b = g.choice(short[i], size, replace=False, p=ws[i] / ws[i].sum())
        b = np.array(b)
        free = [i for i in g.permutation(len(b)) if LA[b[i]] == 0]
        taken = set(b.tolist())
        for i in range(len(b)):
            if LA[b[i]] == 1 and int(b[i]) in mate and free and g.random() < mate[int(b[i])][1]:
                c = [r for r in mate[int(b[i])][0] if r not in taken]
                if c:
                    r = int(g.choice(c))
                    b[free.pop()] = r
                    taken.add(r)
        f = min(1, (step + 1) / (0.05 * steps)) * (
            0.5 * (1 + math.cos(math.pi * min(1, step / steps))) * 0.97 + 0.03
        )
        for q, z in zip(opt.param_groups, base):
            q["lr"] = z * f
        net.train()
        X = D.get(b)
        n = X.shape[1]
        y = torch.from_numpy(m.label.values[b].astype(np.float32))
        if g.random() < 0.6:
            for i in range(len(b)):
                k = int(g.integers(5, 25))
                a = int(g.integers(0, n - k))
                X[i, a : a + k] = 0
        if g.random() < 0.3:
            X[:, :, torch.from_numpy(g.random(1024) < 0.05)] = 0
        with torch.autocast("cpu", torch.bfloat16):
            z = net(X)
        L = F.binary_cross_entropy_with_logits(z, y * 0.94 + 0.03)
        opt.zero_grad(set_to_none=True)
        L.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step()
        step += 1
        run.append((float(L), float(((z > 0) == (y > 0.5)).float().mean())))
        if step % 4 == 0 or step == steps:
            with torch.no_grad():
                d = min(0.992, (1 + step) / (40 + step))
                for p, q in zip(ema.parameters(), net.parameters()):
                    p.lerp_(q, 1 - d)
        if step in (3, 8, 20, 50) or step % 100 == 0:
            r = np.mean(run[-100:], 0)
            print(
                f"step {step} of {steps}, loss {r[0]:.3f}, right {100 * r[1]:.1f}%, {(time.time() - t0) / 60:.1f} min, left {(time.time() - t0) / step * (steps - step) / 60:.0f} min",
                flush=True,
            )
        if step % ev == 0 or step == steps:
            torch.save(dict(net=ema.state_dict(), last=net.state_dict(), top=top, cut=CUT, step=step), out)
            look("")
    print("DONE", f"{(time.time() - t0) / 60:.1f} min", flush=True)


class Data4(Data):
    """Several stored sets side by side: name_0.json, name_1.json ..."""

    def __init__(s, names):
        s.Q, s.S, M = [], [], []
        for f in [j[:-5] + ".npy" for n in names for j in sorted(glob.glob(f"{W}/{n}_[0-9].json"))]:
            i = len(s.Q)
            s.Q.append(np.load(f, mmap_mode="r"))
            s.S.append(np.load(f[:-4] + ".scale.npy").astype(np.float32))
            d = pd.DataFrame(
                json.load(open(f[:-4] + ".json")),
                columns=["id", "label", "family", "source", "person", "lang", "kind", "T"],
            )
            d["f"] = i
            d["r"] = np.arange(len(d))
            M.append(d)
        s.m = pd.concat(M, ignore_index=True)
        s.m = s.m[
            (s.m["T"] > 0)
            & ~s.m.source.isin(["mimo", "zonos3", "own4_pocket"])
            & ~s.m.id.isin(same_text4.not_for_practice())
        ].reset_index(
            drop=True
        )  # own4_pocket: copies that were deleted (see clones4.py); same_text4: sentences that are kept for the test
        s.m["person"] = (
            s.m.person.astype(object).where(s.m.person.notna(), s.m.id).astype(str)
        )  # a few old pieces have no name of a speaker


if __name__ == "__main__":
    main()
