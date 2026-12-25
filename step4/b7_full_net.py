"""Step 4, improvement rounds for the website's network: same input and same kind of network as the planned spectrogram model (b2_picture_model.py), but with
more AI voices, five ways a sound can reach the website (clean, ideal phone, rough phone, laptop microphone, web file) and longer training.

usage: python b7_full_net.py NAME [out=system,...] [use=base,more] [skip=re_,...] [half=re_,...] [steps=2000] [seed=0] [aug=1] [ch=24,32,48,64,64] [strides=2,2,1,2,1] [people=train|all] [two=0|1]
  out   AI systems left out of training (to imitate unheard systems);   two=1 adds a second picture in which every band is compared with its neighbours, so that a different microphone changes less
Only training and validation people, none of the three hold-out systems. Scores are written for validation people.
"""

import sys, os, glob, json, csv, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

S = "/voxguard/step4"
sys.path.insert(0, S)
from b2_picture_model import Block, change, gaps, eer, normalise
from a1_cut_pieces import pieces

D = "/voxguard/package/VoxGuard_Step4_Package/data"
VERSIONS = ("clean", "phone_ideal", "phone_rough", "laptop", "web")


class Net(nn.Module):
    """Input [batch, 1, 80 bands, time]. Small filters, then average and spread over time, then one weighted sum."""

    def __init__(s, ch=(24, 32, 48, 64, 64), strides=(2, 2, 1, 2, 1), drop=0.3, two=False):
        super().__init__()
        L, h, i = [], 80, 2 if two else 1
        for n, (c, st) in enumerate(zip(ch, strides)):
            k = 5 if n == 0 else 3
            L.append(Block(i, c, k, st, same=(c == i and st == 1)))
            h = (h + 2 * (k // 2) - k) // st + 1
            i = c
        s.body = nn.Sequential(*L)
        s.drop = nn.Dropout(drop)
        s.last = nn.Linear(i * h * 2, 1)
        s.same, s.two = [b.same for b in L], two

    def forward(s, x):
        if s.two:
            x = torch.cat([x, x - F.avg_pool2d(F.pad(x, (0, 0, 4, 4), mode="replicate"), (9, 1), 1)], 1)
        y = s.body(x)
        m = y.mean(3)
        v = torch.sqrt(((y - m[..., None]) ** 2).mean(3) + 1e-5)
        return s.last(s.drop(torch.cat([m, v], 1).flatten(1))).squeeze(1)


class Sounds:
    def __init__(s, split, use=("base",), out=(), skip=(), half=()):
        s.data, s.rows = {}, []
        bad = lambda y: y in out or any(y.startswith(q) for q in skip)
        if "base" in use:
            t = {
                r["clip_id"]: r
                for r in csv.DictReader(open(f"{D}/clues_all_clips.csv"))
                if r["split"] in split and r["system_role"] != "hold_out" and r["version"] == "clean"
            }
            for v in VERSIONS[:3]:
                s.data[v] = np.memmap(f"{S}/pictures/{v}.f16", np.float16, "r").reshape(-1, 80)
                for c, o, n in json.load(open(f"{S}/pictures/{v}.json")):
                    if c in t:
                        r = t[c]
                        y = r["ai_system"] if r["label"] == "1" else "human"
                        s.rows += (
                            []
                            if bad(y)
                            else [(v, o, n, int(r["label"]), y, c, v, r["person_group"], r["split"])]
                        )
        for src in use:
            for j in sorted(glob.glob(f"{S}/full/{src}_[0-9].json")):
                f = j[:-5]
                s.data[f] = np.memmap(f + ".f16", np.float16, "r").reshape(-1, 80)
                s.rows += [
                    (f, o, n, lab, y, c, v, who, sp)
                    for c, v, o, n, lab, y, who, sp, sx in json.load(open(j))
                    if sp in split and not bad(y)
                ]
        assert not {r[4] for r in s.rows} & {"pocket", "kokoro", "kitten"} and not any(
            r[8] == "test" for r in s.rows
        )
        s.kinds = {}
        for i, r in enumerate(s.rows):
            s.kinds.setdefault((r[4], r[6]), []).append(i)
        s.kinds = {k: np.array(v) for k, v in s.kinds.items()}
        s.ai = sorted({k[0] for k in s.kinds} - {"human"})
        w = np.array([0.5 if any(k.startswith(h) for h in half) else 1.0 for k in s.ai])
        s.w = w / w.sum() if len(w) else w

    def draw(s, n, frames, g):  # half real, half AI; every AI system and every way of arriving equally often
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


@torch.no_grad()
def score(net, s):
    """One value per validation piece, same cuts as the website."""
    net.eval()
    out = []
    for f, o, n, lab, y, c, v, who, sp in s.rows:
        L = torch.from_numpy(s.data[f][o : o + n].astype(np.float32))
        dur = n / 100 + 0.015
        for i, (a, b) in enumerate(pieces(dur)):
            out.append(
                (
                    c,
                    f"p{i}",
                    v,
                    lab,
                    y,
                    who,
                    float(
                        net(
                            normalise(L[int(a * 100) : int(b * 100) if b < dur else n][None]).transpose(1, 2)[
                                :, None
                            ]
                        )
                    ),
                    round(dur, 2),
                )
            )
    return out


def report(P, least=5.0):
    R, res = {}, {}
    for c, p, v, lab, y, who, x, dur in P:
        if dur >= least:
            R.setdefault((v, c, lab, y), []).append(x)
    for v in VERSIONS:
        q = [(k[2], k[3], float(np.mean(x))) for k, x in R.items() if k[0] == v]
        for y in sorted({b for a, b, _ in q if a == 1}):
            res[v, y] = float(
                eer([a for a, b, _ in q if a == 0 or b == y], [x for a, b, x in q if a == 0 or b == y])
            )
    return res


def train(
    name,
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
    two=0,
):
    t = lambda q: [v for v in str(q).split(",") if v]
    torch.manual_seed(seed)
    g = np.random.default_rng(seed)
    torch.set_num_threads(int(os.environ.get("THREADS", "1")))
    tr = Sounds(("train", "val") if people == "all" else ("train",), t(use), t(out), t(skip), t(half))
    arch = (tuple(int(c) for c in t(ch)), tuple(int(c) for c in t(strides)), drop, bool(two))
    net, ema = Net(*arch).to(memory_format=torch.channels_last), Net(*arch)
    ema.load_state_dict(net.state_dict())
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=0.02)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.15)
    print(
        name,
        "numbers in the network",
        sum(p.numel() for p in net.parameters()),
        "| clips per system",
        {k: len(tr.kinds[k, "clean"]) for k in tr.ai + ["human"]},
        flush=True,
    )
    t0, run = time.time(), None
    for i in range(steps):
        net.train()
        L, y = tr.draw(batch, frames, g)
        X = (
            gaps(normalise(change(L, aug, g, True)), g)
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
    torch.save(
        dict(
            state=ema.state_dict(),
            arch=arch,
            same=ema.same,
            args=dict(
                out=out,
                use=use,
                skip=skip,
                half=half,
                steps=steps,
                seed=seed,
                aug=aug,
                people=people,
                two=two,
            ),
        ),
        f"{S}/nets/{name}.pt",
    )
    P = score(ema, Sounds(("val",), ("base", "more")))
    w = csv.writer(open(f"{S}/nets/{name}.val.csv", "w", newline=""))
    w.writerow(["clip_id", "piece", "version", "label", "ai_system", "person", "value", "seconds"])
    w.writerows(P)
    R = report(P)
    for head, f in (("known  ", lambda y: y not in t(out)), ("UNHEARD", lambda y: y in t(out))):
        q = {k: v for k, v in R.items() if f(k[1])}
        for v in VERSIONS:
            e = {y: round(x, 1) for (a, y), x in q.items() if a == v}
            print("  ", head, v, "average %.1f" % np.mean(list(e.values())) if e else "-", e, flush=True)
    print("DONE", name, round((time.time() - t0) / 60, 1), "min", flush=True)
    return ema


if __name__ == "__main__":
    kw = dict(a.split("=", 1) for a in sys.argv[2:])
    keep = ("out", "use", "skip", "half", "ch", "strides", "people")
    train(
        sys.argv[1],
        **{k: v if k in keep else int(v) if v.lstrip("-").isdigit() else float(v) for k, v in kw.items()},
    )
