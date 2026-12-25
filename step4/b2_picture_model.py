"""Step 4, part 4. The spectrogram model: a small neural network that looks at pictures of the sound (b1_spectrograms.py).

usage: python b2_picture_model.py NAME recipe=clean|mix [out=zipvoice,...] [steps=2500] [seed=0] [aug=0|1|2] [extra=folder,...] [all=1]
  recipe  clean = learns from clean audio only; mix = clean, ideal phone and rough phone in equal parts
  out     AI systems left out of training (to imitate systems that nobody has heard before)
  aug     0 = only small gaps in the picture; 1 = also other microphones, hiss and cut-off highs; 2 = 1 plus shifted voices
  extra   more training sounds (see c1_more_voices.py); used in improvement rounds only
Test people and the three hold-out systems are removed the moment the tables are read. Scores are written for validation people only.
"""

import sys, os, csv, json, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

B = "/voxguard"
S = f"{B}/step4"
D = f"{B}/package/VoxGuard_Step4_Package/data"
VERSIONS = ("clean", "phone_ideal", "phone_rough")


class Block(nn.Module):
    def __init__(s, i, o, k=3, stride=1, same=False):
        super().__init__()
        s.conv = nn.Conv2d(i, o, k, stride, k // 2, bias=False)
        s.norm = nn.BatchNorm2d(o)
        s.same = same

    def forward(s, x):
        y = s.norm(s.conv(x))
        return F.relu(y + x if s.same else y)


class PictureNet(nn.Module):
    """Input: [batch, 1, 80 bands, time]. Five layers of small filters, then average and spread over time, then one weighted sum."""

    def __init__(s, ch=(24, 32, 48, 64, 64), drop=0.3):
        super().__init__()
        a, b, c, d, e = ch
        s.body = nn.Sequential(
            Block(1, a, 5, 2),
            Block(a, b, 3, 2),
            Block(b, c, 3, 1),
            Block(c, d, 3, 2),
            Block(d, e, 3, 1, same=d == e),
        )
        s.drop = nn.Dropout(drop)
        s.last = nn.Linear(e * 10 * 2, 1)

    def forward(s, x):
        y = s.body(x)
        m = y.mean(3)
        v = torch.sqrt(((y - m[..., None]) ** 2).mean(3) + 1e-5)
        return s.last(s.drop(torch.cat([m, v], 1).flatten(1))).squeeze(1)


def normalise(L):  # twin of b1_spectrograms.normalise; L is [batch, time, band]
    ref = torch.quantile(L[..., 3:34].mean(-1), 0.9, dim=-1)
    return ((L - ref[:, None, None]) / 20).clamp(-3.5, 2.0)


class Sounds:
    """All pictures of one group of people, with a fair lottery: half real, half AI, every AI system equally often."""

    def __init__(s, split, versions, out=(), extra=()):
        t = [
            r
            for r in csv.DictReader(open(f"{D}/clues_all_clips.csv"))
            if r["split"] == split and r["system_role"] != "hold_out" and r["ai_system"] not in out
        ]
        assert split in ("train", "val") and not {r["ai_system"] for r in t} & {
            "pocket",
            "kokoro",
            "kitten",
        }  # the hold-out systems and test people can never slip in
        s.data, s.rows = {}, []
        for v in versions:
            s.data[v] = np.memmap(f"{S}/pictures/{v}.f16", np.float16, "r").reshape(-1, 80)
            ix = {c: (o, n) for c, o, n in json.load(open(f"{S}/pictures/{v}.json"))}
            s.rows += [
                (
                    v,
                    *ix[r["clip_id"]],
                    int(r["label"]),
                    r["ai_system"] if r["label"] == "1" else "human",
                    r["clip_id"],
                    r["person_group"],
                )
                for r in t
                if r["version"] == v
            ]
        for f in extra:  # more training sounds, already limited to training people
            for v in versions:
                p = f"{S}/more/{f}/{v}"
                if not os.path.exists(p + ".f16"):
                    continue
                s.data[f"{f}/{v}"] = np.memmap(p + ".f16", np.float16, "r").reshape(-1, 80)
                s.rows += [
                    (f"{f}/{v}", o, n, lab, sy, c, pg)
                    for c, o, n, lab, sy, pg, sp in json.load(open(p + ".json"))
                    if sp == split and sy not in out
                ]
        s.kinds = {}
        for i, r in enumerate(s.rows):
            s.kinds.setdefault(r[4], []).append(i)
        s.kinds = {k: np.array(v) for k, v in s.kinds.items()}
        s.ai = [k for k in s.kinds if not k.startswith("human")]
        s.human = [k for k in s.kinds if k.startswith("human")]

    def draw(s, n, frames, g):
        X = np.empty((n, frames, 80), np.float32)
        y = np.zeros(n, np.float32)
        for j in range(n):
            y[j] = j % 2
            pool = s.ai if j % 2 else s.human
            r = s.rows[g.choice(s.kinds[pool[g.integers(len(pool))]])]
            L = s.data[r[0]]
            o, m = r[1], r[2]
            if m >= frames:
                a = g.integers(m - frames + 1)
                X[j] = L[o + a : o + a + frames]
            else:
                X[j] = np.take(L[o : o + m], (np.arange(frames) + g.integers(m)) % m, 0)
        return torch.from_numpy(X), torch.from_numpy(y)


def change(L, level, rng, phone_ok):
    """Random changes in dB pictures, the same lottery for real and AI. L: [batch, time, band] before normalising."""
    n, T, K = L.shape
    f = torch.arange(K) * 100.0 + 50
    if level >= 2:  # a longer or shorter vocal tract: the frequency axis is stretched by up to 12 %
        a = 1 + 0.12 * (2 * torch.rand(n) - 1) * (torch.rand(n) < 0.5)
        q = (torch.arange(K)[None] / a[:, None]).clamp(0, K - 1.001)
        lo = q.long()
        w = (q - lo)[:, None]
        g = lambda i: torch.gather(L, 2, i[:, None].expand(n, T, K))
        L = g(lo) * (1 - w) + g(lo + 1) * w
    if level >= 1:
        k = 6
        knots = torch.randn(n, k) * 4
        pos = torch.linspace(0, k - 1.001, K)
        lo = pos.long()
        L = (
            L
            + ((knots[:, lo] * (1 - (pos - lo)) + knots[:, lo + 1] * (pos - lo)) * (torch.rand(n, 1) < 0.7))[
                :, None
            ]
        )  # another microphone or room colour
        ref = torch.quantile(L[..., 3:34].mean(-1), 0.9, dim=-1)
        snr = 12 + 33 * torch.rand(n)
        slope = (torch.rand(n, 1) * 9 - 6) * torch.log2(f / 1000)[None].clamp(-3, 3)
        N = (ref - snr)[:, None] + slope + (-6 + 3 * torch.randn(n, 1))
        on = torch.rand(n) < 0.5
        N = torch.where(on[:, None], N, torch.full_like(N, -200.0))
        L = 10 * torch.log10(
            10 ** (L / 10) + 10 ** (N[:, None] / 10) * torch.empty(n, T, 1).exponential_(1).clamp(0.2, 3)
        )  # steady background hiss
        if phone_ok:
            cut = 3400 + 4600 * torch.rand(n)
            L = torch.where(
                ((torch.rand(n) < 0.35)[:, None] & (f[None] > cut[:, None]))[:, None].expand_as(L),
                torch.full_like(L, -100.0),
                L,
            )  # missing highs, as after MP3 or a messenger
    return L


def gaps(X, rng):  # hide a few bands and a short stretch of time, so that no single spot decides
    n, T, K = X.shape
    for i in range(n):
        for _ in range(2):
            w = rng.integers(0, 9)
            a = rng.integers(0, K - w + 1)
            X[i, :, a : a + w] = -1.5
        w = rng.integers(0, 60)
        a = rng.integers(0, T - w + 1)
        X[i, a : a + w] = -1.5
    return X


@torch.no_grad()
def score(net, sounds, seconds=None):
    """One value per validation piece (same cuts as the clue table): above 0 = sounds like AI."""
    import sys

    sys.path.insert(0, S)
    from a1_cut_pieces import pieces

    net.eval()
    out = []
    for v, o, n, lab, sy, c, pg in sounds.rows:
        L = torch.from_numpy(sounds.data[v][o : o + n].astype(np.float32))
        dur = n / 100 + 0.015
        for i, (a, b) in enumerate(pieces(dur)):
            q = L[int(a * 100) : int(b * 100) if b < dur else n]
            out.append((c, f"p{i}", v, lab, sy, pg, float(net(normalise(q[None]).transpose(1, 2)[:, None]))))
        if dur >= 5:
            a = int((dur - 4) / 2 * 100)
            q = L[a : a + 398]
            out.append((c, "s4", v, lab, sy, pg, float(net(normalise(q[None]).transpose(1, 2)[:, None]))))
    return out  # clip_id, piece, version, label, ai_system, person_group, value


def eer(y, s):
    o = np.argsort(-np.asarray(s), kind="stable")
    y = np.asarray(y)[o]
    fa = np.r_[0, np.cumsum(y == 0) / max(1, (y == 0).sum())]
    mi = 1 - np.r_[0, np.cumsum(y == 1) / max(1, (y == 1).sum())]
    i = np.argmin(np.abs(fa - mi))
    return 100 * (fa[i] + mi[i]) / 2


def train(
    name,
    recipe="mix",
    out="",
    steps=2500,
    seed=0,
    aug=0,
    extra="",
    batch=64,
    lr=3e-3,
    frames=298,
    drop=0.3,
    ch="24,32,48,64,64",
):
    torch.manual_seed(seed)
    g = np.random.default_rng(seed)
    torch.set_num_threads(int(os.environ.get("THREADS", "2")))
    out = [q for q in out.split(",") if q]
    extra = [q for q in extra.split(",") if q]
    vs = ("clean",) if recipe == "clean" else VERSIONS
    tr = Sounds("train", vs, out, extra)
    net = PictureNet(tuple(int(c) for c in ch.split(",")), drop).to(memory_format=torch.channels_last)
    ema = PictureNet(tuple(int(c) for c in ch.split(",")), drop)
    ema.load_state_dict(net.state_dict())
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=0.02)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.15)
    print(
        name,
        "settings",
        sum(p.numel() for p in net.parameters()),
        "| training pictures",
        {k: len(v) for k, v in tr.kinds.items()},
        flush=True,
    )
    t = time.time()
    run = 0
    for i in range(steps):
        net.train()
        L, y = tr.draw(batch, frames, g)
        L = change(L, aug, g, recipe == "mix")
        X = gaps(normalise(L), g).transpose(1, 2)[:, None].contiguous(memory_format=torch.channels_last)
        loss = F.binary_cross_entropy_with_logits(net(X), y * 0.95 + 0.025)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step()
        sched.step()
        run = 0.98 * run + 0.02 * loss.item() if i else loss.item()
        with torch.no_grad():
            d = min(0.997, (1 + i) / (10 + i))
            for p, q in zip(ema.state_dict().values(), net.state_dict().values()):
                p.copy_(p * d + q * (1 - d) if p.dtype.is_floating_point else q)
        if (i + 1) % 500 == 0:
            print(
                f"  step {i + 1}/{steps} loss {run:.3f} {(time.time() - t) / (i + 1):.2f} s/step", flush=True
            )
    os.makedirs(f"{S}/nets", exist_ok=True)
    torch.save(
        dict(
            state=ema.state_dict(),
            ch=ch,
            args=dict(recipe=recipe, out=out, steps=steps, seed=seed, aug=aug, extra=extra),
        ),
        f"{S}/nets/{name}.pt",
    )
    va = Sounds("val", VERSIONS, ())
    P = score(ema, va)
    w = csv.writer(open(f"{S}/nets/{name}.val.csv", "w", newline=""))
    w.writerow(["clip_id", "piece", "version", "label", "ai_system", "person_group", "logit"])
    w.writerows(P)
    long, R = {p[0] for p in P if p[1] == "s4"}, {}
    for c, p, v, lab, sy, pg, x in P:
        if p[0] == "p" and c in long:
            R.setdefault((v, c, lab, sy), []).append(
                x
            )  # one value per recording: the average over its pieces
    for v in VERSIONS:
        q = [(k[2], k[3], np.mean(x)) for k, x in R.items() if k[0] == v]
        print(
            "  ",
            v,
            "error %",
            {
                s: round(
                    eer([a for a, b, _ in q if a == 0 or b == s], [x for a, b, x in q if a == 0 or b == s]), 1
                )
                for s in sorted({b for a, b, _ in q if a == 1})
            },
            flush=True,
        )
    print("DONE", name, round((time.time() - t) / 60, 1), "min", flush=True)
    return ema


if __name__ == "__main__":
    kw = dict(a.split("=", 1) for a in sys.argv[2:])
    kw = {
        k: (int(v) if v.lstrip("-").isdigit() else float(v) if v.replace(".", "").isdigit() else v)
        for k, v in kw.items()
    }
    train(sys.argv[1], **{k: (str(v) if k in ("out", "extra", "ch") else v) for k, v in kw.items()})
