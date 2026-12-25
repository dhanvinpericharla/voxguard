"""Step 4, improvement round 8 (PyTorch). A small extra layer between Whisper's inner numbers and the weighted sum: it looks at every moment on its own,
so it can react to something that happens only now and then, which an average would wash out.
  moments (25 a second, 512 numbers) -> K detectors (weighted sums with a bend) -> average and spread over time -> weighted sum
Round 9 (low=1): the detectors read all three layers of the network (3 x 512 numbers, 12.5 moments a second).
usage: python b9_moments.py NAME [K=64] [steps=3000] [lr=1e-3] [drop=0.3] [wd=0.02] [seed=0] [rounds=zipvoice,knnvc,vits_vctk,matcha_lj,none] [batch=96] [plain=1] [low=0] [files=0]      files=0 uses only the first half of the pieces (quick tests)
  plain=1 adds the plain weighted sum on averages and spreads beside the detectors.   rounds: the AI families that are left out, one after the other; none = all systems are known
Writes moments/<NAME>_no_<system>.npz and .val.csv"""

import sys, os, glob, json, csv, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

S = "/voxguard/step4"
sys.path.insert(0, S)
from b2_picture_model import eer

VERSIONS = ("clean", "web", "laptop", "phone_ideal", "phone_rough")
BASE = ("zipvoice", "knnvc", "vits_vctk", "matcha_lj")
FAMILY = {
    "zipvoice": ["zipvoice", "re_vocos24"],
    "knnvc": ["knnvc", "freevc"],
    "vits_vctk": [
        "vits_vctk",
        "melo",
        "freevc",
        "piper_cori",
        "piper_kristin",
        "piper_ljs",
        "piper_john",
        "piper_norman",
        "piper_libri",
    ],
    "matcha_lj": ["matcha_lj", "matcha_vocos", "re_hifigan"],
    "none": [],
}
SHARE = [
    ("piper_libri", 0.5),
    ("piper_", 0.2),
    ("matcha_vocos", 0.5),
    ("cq_", 0.5),
    ("sim_", 0.3),
    ("re_", 0.0),
]
share = lambda k: next((v for a, v in SHARE if k.startswith(a)), 1.0)


class Moments(nn.Module):
    def __init__(s, K=64, drop=0.3, plain=1, D=512):
        super().__init__()
        s.inp, s.look, s.last, s.plain = (
            nn.Dropout(0.1),
            nn.Linear(D, K),
            nn.Linear(2 * K, 1),
            nn.Linear(2 * D, 1) if plain else None,
        )
        s.drop = nn.Dropout(drop)
        s.norm = nn.BatchNorm1d(2 * K)
        if plain:
            nn.init.zeros_(s.plain.weight)
            nn.init.zeros_(s.plain.bias)

    def pool(s, x, w):
        n = w.sum(1, keepdim=True)
        m = (x * w[..., None]).sum(1) / n
        v = ((x - m[:, None]) ** 2 * w[..., None]).sum(1) / n
        return torch.cat([m, torch.sqrt(v + 1e-5)], 1)

    def forward(s, x, w):
        out = s.last(s.drop(s.norm(s.pool(F.gelu(s.look(s.inp(x)), approximate="tanh"), w)))).squeeze(1)
        return out + s.plain(s.drop(s.pool(x, w))).squeeze(1) if s.plain is not None else out


LOW, FILES = False, "[0-9]"


def moments(D, q, o, n):
    """n moments of one piece from moment o on. With LOW: picture layer, first block and second block side by side, 12.5 a second."""
    if not LOW:
        return D[q[0]][q[1] + o : q[1] + o + n]
    a = q[11] + o
    return np.concatenate([D[q[0] + "low"][a : a + n], D[q[0]][q[1] + 2 * o : q[1] + 2 * (o + n) : 2]], 1)


def load():
    R = {
        f: json.load(open(f"{S}/ear/{f}.json"))
        for f in {r[0] for j in glob.glob(f"{S}/ear/frames_{FILES}.json") for r in json.load(open(j))}
    }
    P = []
    D = {}
    for j in sorted(glob.glob(f"{S}/ear/frames_{FILES}.json")):
        D[j] = np.memmap(j[:-5] + ".i8", np.int8, "r").reshape(-1, 512)
        rows = json.load(open(j))
        low = json.load(open(j.replace("frames_", "frames01_"))) if LOW else rows
        if LOW:
            D[j + "low"] = np.memmap(j.replace("frames_", "frames01_")[:-5] + ".i8", np.int8, "r").reshape(
                -1, 1024
            )
            assert [q[:3] for q in low] == [q[:3] for q in rows]
        for (src, i, p, off, n), l in zip(rows, low):
            r = R[src][i]
            P.append(
                (j, off, l[4], r[4], r[5], r[0], r[1], str(r[6]), r[7], r[9], p, l[3])
            )  # file, start, moments, label, system, clip, version, person, split, seconds, piece, start in the file of the lower layers
    assert not {q[4] for q in P} & {"pocket", "kokoro", "kitten"} and not any(q[8] == "test" for q in P)
    return D, P


def train(D, P, out, K, steps, lr, drop, wd, seed, batch, plain):
    frames, wide = ((38, 125), 1536) if LOW else ((75, 250), 512)
    torch.manual_seed(seed)
    g = np.random.default_rng(seed)
    T = [q for q in P if q[8] == "train" and q[4] not in out]
    kinds = {}
    for q in T:
        kinds.setdefault((q[4], q[6]), []).append(q)
    ai = sorted({k[0] for k in kinds} - {"human"})
    ai = [a for a in ai if share(a) > 0]
    pa = np.array([share(a) for a in ai])
    pa /= pa.sum()
    vs = {a: sorted(k[1] for k in kinds if k[0] == a) for a in ai + ["human"]}
    net = Moments(K, drop, plain, wide)
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=wd)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
    run = None
    t0 = time.time()
    for it in range(steps):
        n = int(g.integers(*frames))
        X = np.zeros((batch, n, wide), np.int8)
        W = np.zeros((batch, n), np.float32)
        y = np.zeros(batch, np.float32)
        for b in range(batch):
            y[b] = b % 2
            a = ai[g.choice(len(ai), p=pa)] if b % 2 else "human"
            L = kinds[a, vs[a][g.integers(len(vs[a]))]]
            q = L[g.integers(len(L))]
            m = min(n, q[2])
            X[b, :m] = moments(D, q, int(g.integers(q[2] - m + 1)), m)
            W[b, :m] = 1
        net.train()
        x = torch.from_numpy(X).float() / 32
        loss = F.binary_cross_entropy_with_logits(
            net(x, torch.from_numpy(W)), torch.from_numpy(y) * 0.95 + 0.025
        )
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sch.step()
        run = loss.item() if run is None else 0.99 * run + 0.01 * loss.item()
        if (it + 1) % 1000 == 0:
            print(f"   step {it + 1} loss {run:.3f} {(time.time() - t0) / (it + 1):.3f} s/step", flush=True)
    return net.eval()


@torch.no_grad()
def score(net, D, P):
    return [
        (
            q[5],
            f"p{q[10]}",
            q[6],
            q[3],
            q[4],
            q[7],
            q[8],
            q[9],
            float(
                net(
                    torch.from_numpy(moments(D, q, 0, q[2]).astype(np.float32) / 32)[None],
                    torch.ones(1, q[2]),
                )
            ),
        )
        for q in P
        if q[8] in ("val", "call")
    ]


def errors(Z, systems, least=5.0):
    R, out = {}, {}
    for c, p, v, lab, sy, who, sp, dur, x in Z:
        if sp == "val" and dur >= least:
            R.setdefault((v, c, lab, sy), []).append(x)
    for v in VERSIONS:
        q = [(k[2], k[3], float(np.mean(x))) for k, x in R.items() if k[0] == v]
        for s in systems:
            z = [(a, x) for a, b, x in q if a == 0 or b == s]
            out[v, s] = float(eer([a for a, _ in z], [x for _, x in z]))
    return out


def line(name, e):
    return (
        name
        + " | "
        + " | ".join(f"{v} {np.mean([x for (a, s), x in e.items() if a == v]):.1f}" for v in VERSIONS)
        + " | "
        + " ".join(
            f"{s[:4]} {np.mean([x for (a, b), x in e.items() if b == s]):.1f}"
            for s in sorted({b for a, b in e})
        )
    )


if __name__ == "__main__":
    name = sys.argv[1]
    kw = dict(a.split("=", 1) for a in sys.argv[2:])
    g = lambda k, d: type(d)(kw.get(k, d))
    torch.set_num_threads(int(os.environ.get("THREADS", "1")))
    LOW = g("low", 0) == 1
    FILES = g("files", "[0-9]")
    D, P = load()
    os.makedirs(f"{S}/moments", exist_ok=True)
    U = {}
    print(name, len(P), "pieces", flush=True)
    for s in g("rounds", "zipvoice,knnvc,vits_vctk,matcha_lj,none").split(","):
        net = train(
            D,
            P,
            FAMILY[s],
            g("K", 64),
            g("steps", 3000),
            g("lr", 1e-3),
            g("drop", 0.3),
            g("wd", 0.02),
            g("seed", 0),
            g("batch", 96),
            g("plain", 1),
        )
        Z = score(net, D, P)
        out = f"{S}/moments/{name}_no_{s}"
        torch.save(net.state_dict(), out + ".pt")
        np.savez(out + ".npz", **{k: v.numpy() for k, v in net.state_dict().items()})
        w = csv.writer(open(out + ".val.csv", "w", newline=""))
        w.writerow(
            ["clip_id", "piece", "version", "label", "ai_system", "person", "split", "seconds", "value"]
        )
        w.writerows(Z)
        if s == "none":
            e = errors(Z, BASE)
            print(f"  known {np.mean(list(e.values())):.1f}", line("", e), flush=True)
        else:
            e = errors(Z, [s])
            U.update(e)
            print(f"  unheard {s} {np.mean(list(e.values())):.1f}", line("", e), flush=True)
    if U:
        print(f"{name}: UNHEARD {np.mean(list(U.values())):.1f}", line("", U), flush=True)
