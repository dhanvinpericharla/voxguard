"""Step 4, improvement round 5: which way of adding up the network's inner numbers works best for AI systems that were left out?
All candidates use the same untouched numbers (averages and spreads of Whisper's inner blocks). Scores: validation people, AI system and its relatives unheard.
usage: python f7_heads.py [use=base,more] [only=name,name] [skip=re_,...] [C=0.003] [re=0.5]     re = how much a re-made voice counts compared with a real AI system
"""

import sys, glob, json, time, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "/voxguard/step4")
import f6_ear_rounds as f
from f6_ear_rounds import FAMILY, VERSIONS, load, errors, line, S

SHARE = [
    ("piper_libri", 0.5),
    ("piper_", 0.2),
    ("matcha_vocos", 0.5),
    ("cq_", 0.5),
    ("sim_", 0.3),
    ("re_", 0.5),
]
share = lambda k: next((v for a, v in SHARE if k.startswith(a)), 1.0)


def fair(t):
    s = t.system.to_numpy()
    v = t.version.to_numpy()
    ai = [q for q in np.unique(s) if q != "human"]
    tot = sum(share(q) for q in ai)
    w = np.zeros(len(t))
    for q in np.unique(s):
        for u in np.unique(v):
            k = (s == q) & (v == u)
            w[k] = (0.5 if q == "human" else 0.5 * share(q) / tot) / max(1, k.sum())
    return w / w.sum() * len(t)


def blocks(X, layers):
    return np.concatenate([np.asarray(x[:, list(layers)]).reshape(len(x), -1) for x in X]).astype(np.float32)


class LR:
    def __init__(s, C):
        s.C = C

    def fit(s, F, t):
        w = fair(t)
        s.sc = StandardScaler().fit(F, sample_weight=w)
        s.lr = LogisticRegression(C=s.C, max_iter=300).fit(s.sc.transform(F), t.label, sample_weight=w)
        return s

    def value(s, F):
        return s.lr.decision_function(s.sc.transform(F))


class LDA:
    """Directions that differ a lot between recordings of the same kind count less."""

    def __init__(s, keep):
        s.keep = keep

    def fit(s, F, t):
        w = fair(t)
        s.sc = StandardScaler().fit(F, sample_weight=w)
        Z = s.sc.transform(F).astype(np.float64)
        sy = t.system.to_numpy()
        D = Z.shape[1]
        Sw = np.zeros((D, D))
        M = {}
        for q in np.unique(sy):
            k = sy == q
            M[q] = np.average(Z[k], axis=0, weights=w[k])
            d = (Z[k] - M[q]) * np.sqrt(w[k])[:, None]
            Sw += d.T @ d
        Sw /= w.sum()
        Sw = (1 - s.keep) * Sw + s.keep * np.eye(D) * np.trace(Sw) / D
        ai = [q for q in M if q != "human"]
        tot = sum(share(q) for q in ai)
        s.w = np.linalg.solve(Sw, sum(share(q) * M[q] for q in ai) / tot - M["human"])
        return s

    def value(s, F):
        return s.sc.transform(F) @ s.w


class Pairs:
    """Learns from twins: the same sentence once from a person and once from AI, in the same version. Only the difference between the twins counts."""

    def __init__(s, C, mix=0.0):
        s.C, s.mix = C, mix

    def fit(s, F, t):
        w = fair(t)
        s.sc = StandardScaler().fit(F, sample_weight=w)
        Z = s.sc.transform(F).astype(np.float32)
        ix = {}
        h = (t.label == 0).to_numpy()
        clip, ver, tw = t["clip"].to_numpy(), t.version.to_numpy(), t.twin.to_numpy()
        for i in np.where(h)[0]:
            ix.setdefault((clip[i], ver[i]), []).append(i)
        a = [i for i in np.where(~h)[0] if (tw[i], ver[i]) in ix]
        R = np.stack([Z[ix[tw[i], ver[i]]].mean(0) for i in a])
        d = Z[a] - R
        wa = w[a]
        X = np.concatenate([d, -d])
        y = np.r_[np.ones(len(a)), np.zeros(len(a))]
        ww = np.r_[wa, wa] / wa.mean()
        if s.mix:
            X = np.concatenate([X, Z])
            y = np.r_[y, t.label.to_numpy()]
            ww = np.r_[ww * (1 - s.mix), w * s.mix * 2 * len(a) / len(Z)]
        s.lr = LogisticRegression(C=s.C, max_iter=300, fit_intercept=bool(s.mix)).fit(X, y, sample_weight=ww)
        return s

    def value(s, F):
        return s.lr.decision_function(s.sc.transform(F))


if __name__ == "__main__":
    kw = dict(a.split("=", 1) for a in sys.argv[1:])
    SHARE[:] = [(a, float(kw["re"]) if a == "re_" and "re" in kw else v) for a, v in SHARE]
    t, X = load(kw.get("use", "base,more").split(","))
    D = "/voxguard/package/VoxGuard_Step4_Package/data"
    m = (
        pd.read_csv(f"{D}/clues_all_clips.csv", low_memory=False)
        .drop_duplicates("clip_id")
        .set_index("clip_id")
        .text_from
    )
    import os

    for p in ("plan", "plan2", "plan3", "plan4"):
        if os.path.exists(f"{S}/more/{p}.csv"):
            m = pd.concat([m, pd.read_csv(f"{S}/more/{p}.csv").set_index("id").text_from])
    sk = tuple(q for q in kw.get("skip", "").split(",") if q)
    kp = ~np.array([bool(sk) and v.startswith(sk) for v in t.system])
    X = [np.concatenate([np.asarray(x) for x in X])[kp]]
    t = t[kp].reset_index(drop=True)
    t["twin"] = t["clip"].map(m[~m.index.duplicated()])
    va = (t.split == "val").to_numpy()
    base = list(FAMILY)
    t0 = time.time()
    print(len(t), "pieces", flush=True)
    c0 = float(kw.get("C", "0.003"))
    C = {
        "LR block 2": ((2,), lambda: LR(c0)),
        "LR all blocks": ((0, 1, 2), lambda: LR(0.001)),
        "LR blocks 1+2": ((1, 2), lambda: LR(0.001)),
        "LDA block 2, 0.1": ((2,), lambda: LDA(0.1)),
        "LDA block 2, 0.3": ((2,), lambda: LDA(0.3)),
        "LDA all, 0.2": ((0, 1, 2), lambda: LDA(0.2)),
        "pairs block 2": ((2,), lambda: Pairs(0.003)),
        "pairs+LR block 2": ((2,), lambda: Pairs(0.003, 0.5)),
        "pairs+LR all": ((0, 1, 2), lambda: Pairs(0.001, 0.5)),
    }
    for name, (layers, make) in C.items():
        if "only" in kw and name not in kw["only"].split(","):
            continue
        F = blocks(X, layers)
        u = {}
        for s, fam in FAMILY.items():
            k = ~va & ~t.system.isin(fam).to_numpy()
            u.update(errors(t[va], make().fit(F[k], t[k]).value(F[va]), [s]))
        e = errors(t[va], make().fit(F[~va], t[~va]).value(F[va]), base)
        print(
            name,
            f"{np.mean(list(u.values())):.1f} / {np.mean(list(e.values())):.1f}",
            round(time.time() - t0),
            "s\n ",
            line("UNHEARD", u),
            "\n ",
            line("known  ", e),
            flush=True,
        )
