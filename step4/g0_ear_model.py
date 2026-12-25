"""Step 4: trains the ear of the software. Whisper's first two blocks stay as OpenAI published them. What we train is the last step: one weighted sum on the averages and
spreads of their 512 inner numbers. Training people only; the three hold-out AI systems and all test people do not exist in the folder ear/.

usage: python g0_ear_model.py [use=base,more,more4,people,cleaned] [C=0.003] [name=v1] [re=0] [depth=2]
  depth  which layers of the network the weighted sum may read: 2 = the second block only; 0,1,2 = the picture layer and both blocks
Writes ears/<name>.npz (all numbers of the ear), and answers for validation people and for the 29 real callers that may be looked at: ears/<name>.val.csv.
Then the same four more times, each time without one AI system and its relatives: ears/<name>_no_<system>.val.csv. Those answers show what happens with a voice system that is new to VoxGuard.
"""

import sys, os, glob, json, time, numpy as np, pandas as pd

sys.path.insert(0, "/voxguard/step4")
import f6_ear_rounds as f, f7_heads as h, d3_ear_export as x
from f6_ear_rounds import FAMILY, S, VERSIONS


def load(use):
    return f.load(use)


def main(use="base,more,more4,people,cleaned", C="0.003", name="v1", re="0", depth="2"):
    L = tuple(int(q) for q in depth.split(","))
    h.SHARE[:] = [(a, float(re) if a == "re_" else v) for a, v in h.SHARE]
    t, X = load(use.split(","))
    c, Xc = load(["calls"])
    F = h.blocks(X, L)
    Fc = h.blocks(Xc, L)
    tr = (t.split == "train").to_numpy()
    va = (t.split == "val").to_numpy()
    T = x.from_onnx()
    t0 = time.time()
    print(
        t[tr].groupby("system").clip.nunique().to_dict(),
        "\npeople in training:",
        t[tr & (t.system == "human").to_numpy()].person.nunique(),
        "| pieces",
        int(tr.sum()),
        flush=True,
    )
    U = {}

    def fit(k, out):
        m = h.LR(float(C)).fit(F[k], t[k])
        w = m.lr.coef_[0] / m.sc.scale_
        b = float(m.lr.intercept_[0] - (w * m.sc.mean_).sum())
        W = w.reshape(len(L), 2, 512).astype(np.float32)
        np.savez(
            f"{S}/ears/{out}.npz",
            **(T if "_no_" not in out else {}),
            **{
                "head.mean": W[:, 0].ravel(),
                "head.spread": W[:, 1].ravel(),
                "head_b": np.float32(b),
                "depth": np.array(L),
            },
        )
        q = pd.concat([t[va].assign(value=F[va] @ w + b), c.assign(value=Fc @ w + b)])
        q = q.rename(columns={"clip": "clip_id", "system": "ai_system"})
        q["piece"] = "p" + q.piece.astype(str)
        q[
            ["clip_id", "piece", "version", "label", "ai_system", "person", "split", "seconds", "value"]
        ].to_csv(f"{S}/ears/{out}.val.csv", index=False)
        return F[va] @ w + b

    os.makedirs(f"{S}/ears", exist_ok=True)
    p = fit(tr, name)
    e = f.errors(t[va], p, list(FAMILY))
    q = t[va].assign(p=p)
    q = (
        q[(q.version == "cleaned") & (q.seconds >= 5)]
        .groupby(["clip", "system"], as_index=False)
        .agg(label=("label", "first"), p=("p", "mean"))
    )
    print(
        "after a noise remover, known systems:",
        " ".join(
            f"{s[:4]} {f.eer(z.label, z.p):.0f}"
            for s in FAMILY
            for z in [q[q.system.isin(["human", s])]]
            if z.label.nunique() == 2
        ),
        flush=True,
    )
    for s, fam in FAMILY.items():
        U.update(f.errors(t[va], fit(tr & ~t.system.isin(fam).to_numpy(), f"{name}_no_{s}"), [s]))
    print(
        f"{name}: errors of 100, unheard {np.mean(list(U.values())):.1f}, known {np.mean(list(e.values())):.1f}",
        round(time.time() - t0),
        "s\n ",
        f.line("UNHEARD", U),
        "\n ",
        f.line("known  ", e),
        flush=True,
    )
    json.dump(
        dict(
            use=use,
            C=C,
            re=re,
            unheard={f"{a}|{b}": v for (a, b), v in U.items()},
            known={f"{a}|{b}": v for (a, b), v in e.items()},
        ),
        open(f"{S}/ears/{name}.json", "w"),
        indent=1,
    )


if __name__ == "__main__":
    main(**dict(a.split("=", 1) for a in sys.argv[1:]))
