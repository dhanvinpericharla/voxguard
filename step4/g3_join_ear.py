"""Step 4: puts the ear of the software together from two parts that read the same inner numbers of Whisper's first layers:
  the plain part   one weighted sum on averages and spreads (g0_ear_model.py)
  the detectors    small detectors that look at every moment on their own (b9_moments.py), one or more training runs that differ only in the lottery
Both give one number per piece. The ear's number is their weighted sum, after both were brought to the same size on validation people.
Because the plain part and the detector nets are weighted sums themselves, everything melts into one set of weights that the website reads.

usage: python g3_join_ear.py NAME plain=<ears name> nets=<moments name>,<moments name> [w=0.5]      w = weight of the detectors
Writes ears/<NAME>.npz, ears/<NAME>.val.csv and ears/<NAME>_no_<system>.val.csv, in the same form as g0_ear_model.py.
"""

import sys, json, numpy as np, pandas as pd

sys.path.insert(0, "/voxguard/step4")
import f6_ear_rounds as f

S = f.S
KEY = ["clip_id", "piece", "version"]
BASE = list(f.FAMILY)


def values(folder, name):
    d = pd.read_csv(f"{S}/{folder}/{name}.val.csv", dtype={"person": str})
    return d[d.version != "cleaned"]


def size(d):
    q = d[(d.split == "val") & (d.seconds >= 4)]
    w = f.fair(q.rename(columns={"ai_system": "system"}))
    m = np.average(q.value, weights=w)
    return float(m), float(np.sqrt(np.average((q.value - m) ** 2, weights=w)))


def errors(d, systems):
    t = d[d.split == "val"].rename(columns={"clip_id": "clip", "ai_system": "system"})
    return f.errors(t, t.value.to_numpy(), systems)


def main(name, plain, nets, w=0.5):
    w = float(w)
    nets = nets.split(",")
    parts = [("ears", plain, 1 - w)] + [("moments", n, w / len(nets)) for n in nets]
    U = {}

    def join(tail):
        out, info = None, []
        for folder, n, share in parts:
            d = values(folder, n + ("_no_none" if folder == "moments" and not tail else tail))
            m, s = size(d)
            d["value"] = (d.value - m) / s * share
            info.append((m, s, share))
            out = (
                d
                if out is None
                else out.merge(d[KEY + ["value"]].rename(columns={"value": "v2"}), on=KEY)
                .assign(value=lambda q: q.value + q.v2)
                .drop(columns="v2")
            )
        out.to_csv(f"{S}/ears/{name}{tail}.val.csv", index=False)
        return out, info

    known, info = join("")
    K = errors(known, BASE)
    for s in BASE:
        U.update(errors(join(f"_no_{s}")[0], [s]))
    print(
        f"{name}: errors of 100, unheard {np.mean(list(U.values())):.1f}, known {np.mean(list(K.values())):.1f}\n ",
        f.line("UNHEARD", U),
        "\n ",
        f.line("known  ", K),
        flush=True,
    )
    P = dict(np.load(f"{S}/ears/{plain}.npz"))
    depth = P["depth"]
    print("from here on: the numbers for the website")
    m, s, share = info[0]
    mean, spread, b = (
        P["head.mean"] * share / s,
        P["head.spread"] * share / s,
        float(P["head_b"]) * share / s - m * share / s,
    )
    look = {k: [] for k in ("w", "b", "mean", "spread")}
    mu, step = np.load(f"{S}/ear/frames_scale.npy")
    sd = step * 32
    at = 512 * list(depth).index(
        2
    )  # the detectors read the second block only, so their plain part belongs to that layer
    for n, (m, s, share) in zip(nets, info[1:]):
        N = {k: v.astype(np.float64) for k, v in np.load(f"{S}/moments/{n}_no_none.npz").items()}
        c = share / s
        K_ = len(N["look.bias"])
        look["w"].append(N["look.weight"] / sd)
        look["b"].append(
            N["look.bias"] - (N["look.weight"] / sd * mu).sum(1)
        )  # the detectors read the network's own numbers, without the training scale
        g = 1 / np.sqrt(N["norm.running_var"] + 1e-5)
        a = N["last.weight"][0] * g
        look["mean"].append(a[:K_] * c)
        look["spread"].append(a[K_:] * c)
        b += c * (N["last.bias"][0] - (a * N["norm.running_mean"]).sum() - m)
        if "plain.weight" in N:
            v = N["plain.weight"][0]
            mean, spread = mean.astype(np.float64), spread.astype(np.float64)
            mean[at : at + 512] += v[:512] / sd * c
            spread[at : at + 512] += v[512:] / sd * c
            b += c * (N["plain.bias"][0] - (v[:512] / sd * mu).sum())
    np.savez(
        f"{S}/ears/{name}.npz",
        **{k: v for k, v in P.items() if not k.startswith("head")},
        **{f"look.{k}": np.concatenate(v).astype(np.float32) for k, v in look.items()},
        **{
            "head.mean": mean.astype(np.float32),
            "head.spread": spread.astype(np.float32),
            "head_b": np.float32(b),
        },
    )
    json.dump(
        dict(
            plain=plain,
            nets=nets,
            w=w,
            unheard={f"{a}|{b_}": v for (a, b_), v in U.items()},
            known={f"{a}|{b_}": v for (a, b_), v in K.items()},
        ),
        open(f"{S}/ears/{name}.json", "w"),
        indent=1,
    )
    print("saved", name, "detectors:", sum(len(q) for q in look["b"]))


if __name__ == "__main__":
    main(sys.argv[1], **dict(a.split("=", 1) for a in sys.argv[2:]))
