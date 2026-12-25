"""Teach the upper layers of the listening part to tell real people from AI voices. The first layers stay as they are (their answers were stored by windows.py).
usage: python tune.py out.pt epochs top_layer lr [init.pt] [families,left,out] [sources,left,out]"""

import os, sys, json, glob, time, math, copy, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F

sys.path.insert(0, "/voxguard/lab")
import ear3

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


def main():
    out, epochs, top, lr = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4])
    init = sys.argv[5] if len(sys.argv) > 5 and sys.argv[5] != "-" else None
    nofam = set(sys.argv[6].split(",")) if len(sys.argv) > 6 and sys.argv[6] != "-" else set()
    nosrc = set(sys.argv[7].split(",")) if len(sys.argv) > 7 and sys.argv[7] != "-" else set()
    torch.manual_seed(1)
    g = np.random.default_rng(1)
    D = Data(os.environ.get("TRAIN", "train"))
    V = Data("val")
    U = Data("dev")
    m = D.m
    keep = ~(m.family.isin(nofam) | m.source.isin(nosrc)).values
    gone = {k + str(p) for p in U.m.person[U.m.source.isin(nosrc)] for k in ("copies3:", "copies4:")}
    keep &= ~m.person.isin(gone).values
    rows = np.where(keep)[0]
    print(
        len(rows),
        "windows to learn from,",
        m[keep].groupby("label").size().to_dict(),
        "| to check:",
        len(V.m),
        flush=True,
    )
    ear = ear3.load(top)
    net = Judge(ear, top)
    if init:
        net.load_state_dict(torch.load(init)["net"])
    G = [
        dict(params=l.parameters(), lr=lr * 0.85 ** (top - CUT - 1 - i), weight_decay=1e-3)
        for i, l in enumerate(net.L)
    ] + [
        dict(
            params=[p for n, p in net.named_parameters() if not n.startswith("L.")],
            lr=lr * (30 if not init else 5),
            weight_decay=1e-2,
        )
    ]
    base = [q["lr"] for q in G]
    opt = torch.optim.AdamW(G, betas=(0.9, 0.98), fused=True)
    size = 16
    steps = int(epochs * len(rows) / size)
    ema = copy.deepcopy(net)
    ema.ear = [ear]
    step = 0
    t0 = time.time()
    run = []
    ev = max(100, steps // int(os.environ.get("LOOKS", 3)))
    small = np.random.default_rng(0)
    iv, iu = np.sort(small.permutation(len(V.m))[:500]), np.sort(
        small.permutation(np.where(U.m.source.isin(nosrc).values)[0])[:900]
    )
    while step < steps:
        for b in D.batches(rows, size, g):
            if step >= steps:
                break
            f = min(1, (step + 1) / (0.06 * steps)) * (
                0.5 * (1 + math.cos(math.pi * min(1, step / steps))) * 0.97 + 0.03
            )
            for q, z in zip(opt.param_groups, base):
                q["lr"] = z * f
            net.train()
            X = D.get(b)
            T = X.shape[1]
            y = torch.from_numpy(m.label.values[b].astype(np.float32))
            if (
                g.random() < 0.6
            ):  # some moments and some channels are hidden, so that the judge does not lean on one single trace
                for i in range(len(b)):
                    w = int(g.integers(5, 25))
                    a = int(g.integers(0, T - w))
                    X[i, a : a + w] = 0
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
            if step % 4 == 0 or step == steps:  # a slowly moving average of the numbers; it is what we keep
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
                torch.save(
                    dict(net=ema.state_dict(), last=net.state_dict(), top=top, cut=CUT, step=step), out
                )
                s = scores(ema, V, iv)
                nov = (V.m.family.isin(nofam) | V.m.source.isin(nosrc)).values
                report(V.m[~nov], s[~nov], f"  after {step}: systems it knows")
                if nosrc:
                    u = scores(ema, U, iu)
                    i = np.isfinite(u)
                    report(U.m[i], u[i], f"  after {step}: systems and sources it never heard")
    print("DONE", f"{(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
