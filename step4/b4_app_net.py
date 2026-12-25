"""Step 4, improvement rounds for the software. The same kind of small network as the planned spectrogram model, but it sees sounds exactly as the website does
(app/*.i16 from c3_app_dataset.py: telephone band only; good recordings, rough calls and laptop recordings).

usage: python b4_app_net.py pictures GRID                                             makes the pictures (GRID = wide or fine, see GRIDS)
       python b4_app_net.py train NAME grid=fine [out=system,...] [use=base,more] [skip=system,...] [half=system,...] [steps=2000] [seed=0] [aug=1] [ch=...] [people=train|all]
  out   AI systems left out of training, to imitate systems that nobody has heard before;  skip = extra systems not used at all;  half = systems drawn half as often
Only training and validation people exist in app/, and none of the three hold-out AI systems. Scores are written for validation people.
"""

import sys, os, glob, json, csv, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

S = "/voxguard/step4"
sys.path.insert(0, S)
from b2_picture_model import Block, change, gaps, eer

GRIDS = {
    "wide": dict(bands=40, low=50, step=100, win=200, size=256),
    "fine": dict(bands=64, low=275, step=50, win=256, size=512),
}  # wide: 100 Hz per band, 0-4,000 Hz;  fine: 50 Hz per band, telephone band only
VERSIONS = ("ideal", "rough", "laptop")


def filters(g):
    f = np.arange(g["size"] // 2 + 1) * 8000 / g["size"]
    return np.maximum(
        0, 1 - np.abs(f[None] - (g["low"] + g["step"] * np.arange(g["bands"]))[:, None]) / g["step"]
    ).astype(np.float32)


def picture(x, g):
    """dB per band every 10 ms; x is 8 kHz phone audio. Twin of phonePicture() in site/engine/picture.js."""
    w, n = g["win"], 1 + max(0, (len(x) - g["win"]) // 80)
    x = np.pad(x, (0, max(0, w - len(x))))
    k = np.arange(n)[:, None] * 80 + np.arange(w)[None]
    return (
        10 * np.log10((np.abs(np.fft.rfft(x[k] * np.hanning(w), g["size"])) ** 2) @ filters(g).T + 1e-10)
    ).astype(np.float32)


def talk_bands(g):
    c = g["low"] + g["step"] * np.arange(g["bands"])
    return np.where((c >= 300) & (c <= 3400))[0]


def normalise(L, g):  # 0 = level of the louder talking, 1 = 20 dB
    t = talk_bands(g)
    ref = torch.quantile(L[..., t[0] : t[-1] + 1].mean(-1), 0.9, dim=-1)
    return ((L - ref[..., None, None]) / 20).clamp(-3.5, 2.0)


def make_pictures(grid):
    g = GRIDS[grid]
    for j in sorted(glob.glob(f"{S}/app/*_[0-9].json")):
        o = j[:-5] + f".{grid}.f16"
        if os.path.exists(o) and os.path.getmtime(o) > os.path.getmtime(j):
            continue
        X = np.memmap(j[:-5] + ".i16", "<i2", "r")
        rows, at = [], 0
        with open(o + ".part", "wb") as fh:
            for r in json.load(open(j)):
                L = picture(X[r[3] : r[3] + r[4]].astype(np.float64) / 32768, g)
                L.astype(np.float16).tofile(fh)
                rows.append([at, len(L)])
                at += len(L)
        json.dump(rows, open(o + ".json", "w"))
        os.replace(o + ".part", o)
        print(o, len(rows), flush=True)


class Net(nn.Module):
    """Input [batch, 1, bands, time]. Small filters, then average and spread over time, then one weighted sum."""

    def __init__(s, bands, ch=(24, 32, 48, 64, 64), strides=(2, 2, 1, 2, 1), drop=0.3):
        super().__init__()
        L, h, i = [], bands, 1
        for n, (c, st) in enumerate(zip(ch, strides)):
            k = 5 if n == 0 else 3
            L.append(Block(i, c, k, st, same=(c == i and st == 1)))
            h = (h + 2 * (k // 2) - k) // st + 1
            i = c
        s.body = nn.Sequential(*L)
        s.drop = nn.Dropout(drop)
        s.last = nn.Linear(i * h * 2, 1)
        s.ch, s.strides, s.same = ch, strides, [b.same for b in L]

    def forward(s, x):
        y = s.body(x)
        m = y.mean(3)
        v = torch.sqrt(((y - m[..., None]) ** 2).mean(3) + 1e-5)
        return s.last(s.drop(torch.cat([m, v], 1).flatten(1))).squeeze(1)


class Sounds:
    def __init__(s, split, grid, use, out=(), skip=(), half=()):
        s.data, s.rows, s.g = {}, [], GRIDS[grid]
        for src in use:
            for j in sorted(glob.glob(f"{S}/app/{src}_[0-9].json")):
                f = j[:-5]
                s.data[f] = np.memmap(f + f".{grid}.f16", np.float16, "r").reshape(-1, s.g["bands"])
                for r, (o, n) in zip(json.load(open(j)), json.load(open(f + f".{grid}.f16.json"))):
                    if (r[8] in split) and r[6] not in out and r[6] not in skip:
                        s.rows.append((f, o, n, r[5], r[6], r[0], r[1], r[2], r[7], r[8]))
        assert not {r[4] for r in s.rows} & {"pocket", "kokoro", "kitten"} and not any(
            r[9] == "test" for r in s.rows
        )
        s.kinds = {}
        for i, r in enumerate(s.rows):
            s.kinds.setdefault(r[4], []).append(i)
        s.kinds = {k: np.array(v) for k, v in s.kinds.items()}
        s.ai = [k for k in s.kinds if k not in ("human", "real_call")]
        w = np.array([0.5 if any(k.startswith(h) for h in half) else 1.0 for k in s.ai])
        s.w = w / w.sum() if len(w) else w

    def draw(s, n, frames, g):
        X = np.empty((n, frames, s.g["bands"]), np.float32)
        y = np.zeros(n, np.float32)
        for j in range(n):
            y[j] = j % 2
            k = s.ai[g.choice(len(s.ai), p=s.w)] if j % 2 else "human"
            r = s.rows[g.choice(s.kinds[k])]
            L = s.data[r[0]]
            o, m = r[1], r[2]
            if m >= frames:
                a = g.integers(m - frames + 1)
                X[j] = L[o + a : o + a + frames]
            else:
                X[j] = np.take(L[o : o + m], (np.arange(frames) + g.integers(m)) % m, 0)
        return torch.from_numpy(X), torch.from_numpy(y)


def vary(L, level, g):
    """Random changes, the same lottery for real and AI: another microphone colour, steady hiss, slightly longer or shorter vocal tract."""
    n, T, K = L.shape
    f = torch.tensor(g["low"] + g["step"] * np.arange(K), dtype=torch.float32)
    if level >= 2:
        a = 1 + 0.10 * (2 * torch.rand(n) - 1) * (torch.rand(n) < 0.5)
        q = ((f[None] / a[:, None] - g["low"]) / g["step"]).clamp(0, K - 1.001)
        lo = q.long()
        w = (q - lo)[:, None]
        pick = lambda i: torch.gather(L, 2, i[:, None].expand(n, T, K))
        L = pick(lo) * (1 - w) + pick(lo + 1) * w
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
        )
        t = talk_bands(g)
        ref = torch.quantile(L[..., t[0] : t[-1] + 1].mean(-1), 0.9, dim=-1)
        snr = 12 + 33 * torch.rand(n)
        N = (ref - snr)[:, None] + (torch.rand(n, 1) * 9 - 6) * torch.log2(f / 1000)[None].clamp(-3, 3)
        N = torch.where((torch.rand(n) < 0.4)[:, None], N, torch.full_like(N, -200.0))
        L = 10 * torch.log10(
            10 ** (L / 10) + 10 ** (N[:, None] / 10) * torch.empty(n, T, 1).exponential_(1).clamp(0.2, 3)
        )
    return L


@torch.no_grad()
def score(net, s, minutes=None):
    net.eval()
    out = []
    for f, o, n, lab, sy, c, p, v, who, sp in s.rows:
        L = torch.from_numpy(s.data[f][o : o + n].astype(np.float32))
        out.append((c, p, v, lab, sy, who, sp, float(net(normalise(L[None], s.g).transpose(1, 2)[:, None]))))
    return out


def report(P, long):
    """Error per recording (average over its pieces), each AI system against all real people, for long recordings."""
    R = {}
    for c, p, v, lab, sy, who, sp, x in P:
        if c in long:
            R.setdefault((v, c, lab, sy), []).append(x)
    res = {}
    for v in VERSIONS:
        q = [(k[2], k[3], float(np.mean(x))) for k, x in R.items() if k[0] == v]
        for s in sorted({b for a, b, _ in q if a == 1}):
            res[v, s] = eer(
                [a for a, b, _ in q if a == 0 or b == s], [x for a, b, x in q if a == 0 or b == s]
            )
    return res


def train(
    name,
    grid="fine",
    out="",
    use="base",
    skip="",
    half="",
    steps=2000,
    seed=0,
    aug=1,
    batch=64,
    lr=3e-3,
    frames=298,
    drop=0.3,
    ch="24,32,48,64,64",
    strides="2,2,1,2,1",
    people="train",
    test="out",
):
    t = lambda q: [v for v in str(q).split(",") if v]
    torch.manual_seed(seed)
    g = np.random.default_rng(seed)
    torch.set_num_threads(int(os.environ.get("THREADS", "1")))
    G = GRIDS[grid]
    tr = Sounds(("train", "val") if people == "all" else ("train",), grid, t(use), t(out), t(skip), t(half))
    arch = (G["bands"], tuple(int(c) for c in t(ch)), tuple(int(c) for c in t(strides)), drop)
    net, ema = Net(*arch).to(memory_format=torch.channels_last), Net(*arch)
    ema.load_state_dict(net.state_dict())
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=0.02)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.15)
    print(
        name,
        "numbers in the network",
        sum(p.numel() for p in net.parameters()),
        "| training pieces",
        {k: len(v) for k, v in tr.kinds.items()},
        flush=True,
    )
    t0, run = time.time(), None
    for i in range(steps):
        net.train()
        L, y = tr.draw(batch, frames, g)
        X = (
            gaps(normalise(vary(L, aug, G), G), g)
            .transpose(1, 2)[:, None]
            .contiguous(memory_format=torch.channels_last)
        )
        loss = F.binary_cross_entropy_with_logits(net(X), y * 0.95 + 0.025)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step()
        sched.step()
        run = loss.item() if run is None else 0.98 * run + 0.02 * loss.item()
        with torch.no_grad():
            d = min(0.997, (1 + i) / (10 + i))
            for p, q in zip(ema.state_dict().values(), net.state_dict().values()):
                p.copy_(p * d + q * (1 - d) if p.dtype.is_floating_point else q)
        if (i + 1) % 500 == 0:
            print(
                f"  step {i + 1}/{steps} loss {run:.3f} {(time.time() - t0) / (i + 1):.2f} s/step", flush=True
            )
    os.makedirs(f"{S}/nets", exist_ok=True)
    torch.save(
        dict(
            state=ema.state_dict(),
            arch=arch,
            grid=G,
            same=ema.same,
            args=dict(out=out, use=use, skip=skip, half=half, steps=steps, seed=seed, aug=aug, people=people),
        ),
        f"{S}/nets/{name}.pt",
    )
    va = Sounds(("val",), grid, ("base", "more"))
    P = score(ema, va)
    w = csv.writer(open(f"{S}/nets/{name}.val.csv", "w", newline=""))
    w.writerow(["clip_id", "piece", "version", "label", "ai_system", "person", "split", "value"])
    w.writerows(P)
    long = {c for c, p, v, *_ in P if "_L_" in c or c.startswith("M_")}
    R = report(P, {c for c in long if c[0] in "RA"} | {c for c in long if c[0] == "M"})
    print("  known  ", {f"{v} {s}": round(e, 1) for (v, s), e in R.items() if s not in t(out)}, flush=True)
    print("  UNHEARD", {f"{v} {s}": round(e, 1) for (v, s), e in R.items() if s in t(out)}, flush=True)
    print("DONE", name, round((time.time() - t0) / 60, 1), "min", flush=True)
    return ema


if __name__ == "__main__":
    if sys.argv[1] == "pictures":
        make_pictures(sys.argv[2])
    else:
        kw = dict(a.split("=", 1) for a in sys.argv[3:])
        keep = ("out", "use", "skip", "half", "ch", "strides", "grid", "people", "test")
        train(
            sys.argv[2],
            **{k: v if k in keep else int(v) if v.lstrip("-").isdigit() else float(v) for k, v in kw.items()},
        )
