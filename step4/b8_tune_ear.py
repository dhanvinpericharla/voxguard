"""Step 4, improvement round 4. Training the ear itself: the first two blocks of Whisper base.en (MIT license) go on learning, very slowly, from our own TRAINING sounds,
while the last step (one weighted sum on the averages and spreads of the 512 numbers) learns faster. This is called fine-tuning.

usage: python b8_tune_ear.py start                                  saves Whisper's numbers as whisper_front2.npz (main environment)
       python b8_tune_ear.py NAME [out=system,...] [use=base,more] [skip=...] [steps=1000] [batch=16] [lr=4e-5] [seed=0] [people=train|all] [freeze=0|1] [frames=300] [look=0]
  out     AI systems left out of training, to imitate systems that nobody has heard before;   freeze=1  only the second block and the last step learn;   look=300  a quick look at the validation errors every 300 steps
Only training and validation people exist in ear/, and none of the three hold-out AI systems. Scores are written for validation people.
"""

import sys, os, glob, json, csv, time, math, numpy as np

S = "/voxguard/step4"
sys.path.insert(0, S)
VERSIONS = ("clean", "web", "laptop", "phone_ideal", "phone_rough")
if len(sys.argv) > 1 and sys.argv[1] == "start":
    import d3_ear_export as e

    np.savez(f"{S}/whisper_front2.npz", **e.from_onnx())
    print("saved")
    sys.exit()
import torch, torch.nn as nn, torch.nn.functional as F
from a1_cut_pieces import pieces
from b2_picture_model import eer


class Block(nn.Module):
    def __init__(s, D=512):
        super().__init__()
        s.ln1, s.ln2, s.q, s.k, s.v, s.o, s.up, s.down = (
            nn.LayerNorm(D),
            nn.LayerNorm(D),
            nn.Linear(D, D),
            nn.Linear(D, D, bias=False),
            nn.Linear(D, D),
            nn.Linear(D, D),
            nn.Linear(D, 4 * D),
            nn.Linear(4 * D, D),
        )

    def forward(s, x):
        h = s.ln1(x)
        t = lambda z: z.unflatten(-1, (8, -1)).transpose(1, 2)
        x = x + s.o(
            F.scaled_dot_product_attention(t(s.q(h)), t(s.k(h)), t(s.v(h))).transpose(1, 2).flatten(2)
        )
        return x + s.down(F.gelu(s.up(s.ln2(x))))


class Ear(nn.Module):
    """Input: pictures [batch, columns, 80 mel bands]. Output: above 0 = sounds like AI."""

    def __init__(s, D=512, blocks=2, drop=0.1):
        super().__init__()
        s.conv1, s.conv2 = nn.Conv1d(80, D, 3, padding=1), nn.Conv1d(D, D, 3, 2, padding=1)
        s.blocks = nn.ModuleList([Block(D) for _ in range(blocks)])
        s.scale = nn.Parameter(torch.ones(2 * D), requires_grad=False)
        s.shift = nn.Parameter(torch.zeros(2 * D), requires_grad=False)
        s.drop, s.last = nn.Dropout(drop), nn.Linear(2 * D, 1)
        f = torch.exp(-math.log(10000) / (D // 2 - 1) * torch.arange(D // 2))
        t = torch.arange(1500)[:, None] * f[None]
        s.register_buffer("place", torch.cat([t.sin(), t.cos()], 1), persistent=False)

    def inner(s, x):
        x = F.gelu(s.conv2(F.gelu(s.conv1(x.transpose(1, 2))))).transpose(1, 2)
        x = x + s.place[: x.shape[1]]
        [x := b(x) for b in s.blocks]
        return x

    def pool(s, x):
        m = x.mean(1)
        return (torch.cat([m, torch.sqrt(((x - m[:, None]) ** 2).mean(1) + 1e-8)], 1) - s.shift) / s.scale

    def forward(s, x):
        return s.last(s.drop(s.pool(s.inner(x)))).squeeze(1)

    def fill(s, T):  # T: numbers by name, as in d3_ear_export
        g = lambda k: torch.from_numpy(np.asarray(T[k], np.float32).copy())
        for i, c in ((1, s.conv1), (2, s.conv2)):
            w = g(f"conv{i}.w")
            c.weight.data = w.view(len(w), 3, -1).transpose(1, 2).contiguous()
            c.bias.data = g(f"conv{i}.b")
        for i, b in enumerate(s.blocks):
            for a, l in (
                ("ln1", b.ln1),
                ("ln2", b.ln2),
                ("q", b.q),
                ("k", b.k),
                ("v", b.v),
                ("o", b.o),
                ("up", b.up),
                ("down", b.down),
            ):
                l.weight.data = g(f"b{i}.{a}.w")
                (setattr(l.bias, "data", g(f"b{i}.{a}.b")) if l.bias is not None else None)
        return s

    def numbers(s):
        T = {
            f"conv{i}.w": c.weight.data.transpose(1, 2).reshape(len(c.weight), -1).numpy()
            for i, c in ((1, s.conv1), (2, s.conv2))
        }
        T.update({f"conv{i}.b": c.bias.data.numpy() for i, c in ((1, s.conv1), (2, s.conv2))})
        for i, b in enumerate(s.blocks):
            for a, l in (
                ("ln1", b.ln1),
                ("ln2", b.ln2),
                ("q", b.q),
                ("k", b.k),
                ("v", b.v),
                ("o", b.o),
                ("up", b.up),
                ("down", b.down),
            ):
                T[f"b{i}.{a}.w"] = l.weight.data.numpy()
                T.update({f"b{i}.{a}.b": l.bias.data.numpy()} if l.bias is not None else {})
        w = s.last.weight.data[0] / s.scale
        T["head.mean"], T["head.spread"] = w[:512].numpy(), w[512:].numpy()
        T["head_b"] = np.float32(float(s.last.bias.data[0]) - float((w * s.shift).sum()))
        return T


SHARE = (
    ("piper_libri", 0.5),
    ("piper_", 0.2),
    ("matcha_vocos", 0.5),
    ("re_", 0.5),
)  # how often a system is drawn; everything else counts 1. Relatives share, so that one family cannot dominate.


def share(k):
    return next((v for a, v in SHARE if k.startswith(a)), 1.0)


def first_step(net, split, use, out, skip, C=0.003):
    """The last step (weighted sum) is fitted first, on the untouched blocks. Fine-tuning starts from this good solution instead of from random numbers."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    X, y, k = [], [], []
    for src in use:
        for j in sorted(glob.glob(f"{S}/ear/{src}_[0-9].json")):
            R = json.load(open(j))
            W = json.load(open(j[:-5] + ".pieces.json"))
            i = [
                q
                for q, (a, b) in enumerate(W)
                if R[a][7] in split and R[a][5] not in out and not any(R[a][5].startswith(v) for v in skip)
            ]
            X.append(np.load(j[:-5] + ".npy", mmap_mode="r")[i, 2].reshape(len(i), -1).astype(np.float32))
            y += [R[W[q][0]][4] for q in i]
            k += [R[W[q][0]][5] for q in i]
    X, y, k = np.concatenate(X), np.array(y), np.array(k)
    ai = sorted(set(k) - {"human"})
    assert not set(ai) & {"pocket", "kokoro", "kitten"}
    t = sum(share(a) for a in ai)
    w = np.zeros(len(y))
    for a in ai + ["human"]:
        w[k == a] = (0.5 if a == "human" else 0.5 * share(a) / t) / (k == a).sum()
    w *= len(y)
    sc = StandardScaler().fit(X, sample_weight=w)
    lr = LogisticRegression(C=C, max_iter=400).fit(sc.transform(X), y, sample_weight=w)
    f = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32)
    net.shift.data, net.scale.data, net.last.weight.data, net.last.bias.data = (
        f(sc.mean_),
        f(sc.scale_),
        f(lr.coef_),
        f(lr.intercept_),
    )


def scale(L):
    return (torch.maximum(L - L.amax((-1, -2), keepdim=True), torch.tensor(-8.0)) + 5) / 4


class Sounds:
    def __init__(s, split, use=("base",), out=(), skip=()):
        s.data, s.rows = {}, []
        for src in use:
            for j in sorted(glob.glob(f"{S}/ear/{src}_[0-9].json")):
                f = j[:-5]
                s.data[f] = np.memmap(f + ".mel", np.float16, "r").reshape(-1, 80)
                s.rows += [
                    (f, r[2], r[3], r[4], r[5], r[0], r[1], r[6], r[7], r[9])
                    for r in json.load(open(j))
                    if r[7] in split and r[5] not in out and not any(r[5].startswith(q) for q in skip)
                ]
        assert not {r[4] for r in s.rows} & {"pocket", "kokoro", "kitten"} and not any(
            r[8] == "test" for r in s.rows
        )
        s.kinds = {}
        for i, r in enumerate(s.rows):
            s.kinds.setdefault((r[4], r[6]), []).append(i)
        s.kinds = {k: np.array(v) for k, v in s.kinds.items()}
        s.ai = sorted({k[0] for k in s.kinds} - {"human", "real_call"})
        w = np.array([share(k) for k in s.ai])
        s.w = w / w.sum() if len(w) else w

    def draw(s, n, frames, g):
        X = np.empty((n, frames, 80), np.float32)
        y = np.zeros(n, np.float32)
        for j in range(n):
            y[j] = j % 2
            k = s.ai[g.choice(len(s.ai), p=s.w)] if j % 2 else "human"
            v = VERSIONS[(j // 2) % 5]
            r = s.rows[g.choice(s.kinds[k, v])]
            L = s.data[r[0]]
            o, m = r[1], r[2]
            if m >= frames:
                a = g.integers(m - frames + 1)
                X[j] = L[o + a : o + a + frames]
            else:
                X[j] = np.take(L[o : o + m], (np.arange(frames) + g.integers(m)) % m, 0)
        return torch.from_numpy(X), torch.from_numpy(y)


def vary(L, g):  # another microphone colour, a few hidden bands and moments; the same lottery for real and AI
    n, T, K = L.shape
    knots = torch.randn(n, 6) * 0.3
    pos = torch.linspace(0, 4.999, K)
    lo = pos.long()
    L = (
        L
        + ((knots[:, lo] * (1 - (pos - lo)) + knots[:, lo + 1] * (pos - lo)) * (torch.rand(n, 1) < 0.6))[
            :, None
        ]
    )
    X = scale(L)
    low = -0.75
    for i in range(n):
        for _ in range(2):
            w = g.integers(0, 10)
            a = g.integers(0, K - w + 1)
            X[i, :, a : a + w] = low
        w = g.integers(0, 50)
        a = g.integers(0, T - w + 1)
        X[i, a : a + w] = low
    return X


@torch.no_grad()
def score(net, s):
    """One value per piece, same cuts as the website."""
    net.eval()
    out = []
    for f, o, n, lab, y, c, v, who, sp, dur in s.rows:
        L = torch.from_numpy(s.data[f][o : o + n].astype(np.float32))
        for i, (a, b) in enumerate(pieces(dur)):
            z = scale(L[int(a * 100) : int(round(b * 100)) if b < dur else n])
            out.append((c, f"p{i}", v, lab, y, who, sp, dur, float(net(z[None, : len(z) // 2 * 2]))))
    return out


def report(P, systems, least=5.0):
    R, res = {}, {}
    for c, p, v, lab, y, who, sp, dur, x in P:
        if dur >= least:
            R.setdefault((v, c, lab, y), []).append(x)
    for v in VERSIONS:
        q = [(k[2], k[3], float(np.mean(x))) for k, x in R.items() if k[0] == v]
        for y in systems:
            if any(b == y for a, b, _ in q):
                res[v, y] = float(
                    eer([a for a, b, _ in q if a == 0 or b == y], [x for a, b, x in q if a == 0 or b == y])
                )
    return res


def quick(net, s):  # first piece of every clean and rough-phone validation recording
    q = Sounds.__new__(Sounds)
    q.data, q.rows = s.data, [r for r in s.rows if r[6] in ("clean", "phone_rough") and r[9] >= 5]
    net.eval()
    out = []
    with torch.no_grad():
        for f, o, n, lab, y, c, v, who, sp, dur in q.rows:
            z = scale(torch.from_numpy(s.data[f][o : o + min(n, 1000)].astype(np.float32)))
            out.append((c, "p0", v, lab, y, who, sp, dur, float(net(z[None, : len(z) // 2 * 2]))))
    return out


def train(
    name,
    out="",
    use="base",
    skip="",
    steps=1000,
    batch=16,
    lr=4e-5,
    frames=300,
    seed=0,
    people="train",
    freeze=0,
    drop=0.1,
    look=0,
    head=5,
):
    t = lambda q: [v for v in str(q).split(",") if v]
    torch.manual_seed(seed)
    g = np.random.default_rng(seed)
    torch.set_num_threads(int(os.environ.get("THREADS", "2")))
    torch.set_flush_denormal(True)
    tr = Sounds(("train", "val") if people == "all" else ("train",), t(use), t(out), t(skip))
    T = np.load(f"{S}/whisper_front2.npz")
    net = Ear(drop=drop).fill(T)
    print(
        name,
        "numbers in the ear",
        sum(p.numel() for p in net.parameters() if p.requires_grad),
        "| clips per system",
        {k: len(tr.kinds[k, "clean"]) for k in tr.ai + ["human"]},
        flush=True,
    )
    first_step(net, ("train", "val") if people == "all" else ("train",), t(use), t(out), t(skip))
    if freeze:
        for m in (net.conv1, net.conv2, net.blocks[0]):
            m.requires_grad_(False)
    ema = Ear(drop=drop)
    ema.load_state_dict(net.state_dict())
    body = [p for n, p in net.named_parameters() if p.requires_grad and not n.startswith("last")]
    opt = torch.optim.AdamW(
        [dict(params=body, lr=lr), dict(params=net.last.parameters(), lr=head * lr)], weight_decay=0.01
    )
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [lr, head * lr], total_steps=steps, pct_start=0.1)
    t0, run = time.time(), None
    base = ["zipvoice", "knnvc", "vits_vctk", "matcha_lj"]
    ql = Sounds(("val",)) if look else None
    say = lambda i: (
        lambda R: print(
            f"  look at step {i} (first pieces, clean and rough phone) |",
            " | ".join(
                ("UNHEARD " if q in t(out) else "")
                + q
                + " "
                + " ".join(f"{R[v, q]:.0f}" for v in ("clean", "phone_rough"))
                for q in base
            ),
            flush=True,
        )
    )(report(quick(ema, ql), base))
    if look:
        say(0)
    for i in range(steps):
        net.train()
        L, y = tr.draw(batch, frames, g)
        loss = F.binary_cross_entropy_with_logits(net(vary(L, g)), y * 0.95 + 0.025)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        run = loss.item() if run is None else 0.98 * run + 0.02 * loss.item()
        with torch.no_grad():
            d = min(0.995, (1 + i) / (10 + i))
            for p, q in zip(ema.parameters(), net.parameters()):
                if q.requires_grad:
                    p.mul_(d).add_(q, alpha=1 - d)
        if (i + 1) % 200 == 0:
            print(
                f"  step {i + 1}/{steps} loss {run:.3f} {(time.time() - t0) / (i + 1):.2f} s/step", flush=True
            )
        if look and (i + 1) % look == 0 and i + 1 < steps:
            say(i + 1)
    os.makedirs(f"{S}/ears", exist_ok=True)
    np.savez(f"{S}/ears/{name}.npz", **ema.numbers())
    json.dump(
        dict(
            out=out,
            use=use,
            skip=skip,
            steps=steps,
            batch=batch,
            lr=lr,
            seed=seed,
            people=people,
            freeze=freeze,
        ),
        open(f"{S}/ears/{name}.json", "w"),
    )
    P = score(ema, Sounds(("val", "call"), ("base", "more", "calls")))
    w = csv.writer(open(f"{S}/ears/{name}.val.csv", "w", newline=""))
    w.writerow(["clip_id", "piece", "version", "label", "ai_system", "person", "split", "seconds", "value"])
    w.writerows(P)
    P = [p for p in P if p[6] == "val"]
    sy = sorted({p[4] for p in P if p[3] == 1})
    for head, z in (
        ("UNHEARD", [q for q in sy if q in t(out)]),
        ("known, first four", [q for q in base if q not in t(out)]),
        ("known, others", [q for q in sy if q not in base and q not in t(out)]),
    ):
        R = report(P, z)
        if R:
            print(
                "  ",
                head,
                "|",
                " | ".join(f"{v} {np.mean([x for (a, b), x in R.items() if a == v]):.1f}" for v in VERSIONS),
                "|",
                " ".join(f"{q[:9]} {np.mean([x for (a, b), x in R.items() if b == q]):.0f}" for q in z),
                flush=True,
            )
    print("DONE", name, round((time.time() - t0) / 60, 1), "min", flush=True)


if __name__ == "__main__":
    kw = dict(a.split("=", 1) for a in sys.argv[2:])
    keep = ("out", "use", "skip", "people")
    train(
        sys.argv[1],
        **{k: v if k in keep else int(v) if v.lstrip("-").isdigit() else float(v) for k, v in kw.items()},
    )
