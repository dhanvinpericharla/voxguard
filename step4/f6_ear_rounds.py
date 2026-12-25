"""Step 4, improvement round 3: how good is a simple weighted sum on top of the open network's second block?
Scores for people of the validation group; "unheard" = the AI system and its relatives were left out of training.
usage: python f6_ear_rounds.py [use=base,more] [layer=2] [C=0.003] [half=re_]"""

import sys, glob, json, time, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "/voxguard/step4")
from b3_forests import eer

S = "/voxguard/step4"
VERSIONS = ("clean", "web", "laptop", "phone_ideal", "phone_rough")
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
}


def load(use=("base",)):
    T, X = [], []
    for src in use:
        for j in sorted(glob.glob(f"{S}/ear/{src}_[0-9].json")):
            r = json.load(open(j))
            T += [(r[a][0], b, r[a][1], *r[a][4:10]) for a, b in json.load(open(j[:-5] + ".pieces.json"))]
            X.append(np.load(j[:-5] + ".npy", mmap_mode="r"))
    t = pd.DataFrame(
        T, columns=["clip", "piece", "version", "label", "system", "person", "split", "sex", "seconds"]
    )
    assert not set(t.system) & {"pocket", "kokoro", "kitten"} and "test" not in set(t.split)
    return t, X


def features(X, layer):
    return np.concatenate([np.asarray(x[:, layer]).reshape(len(x), -1) for x in X]).astype(np.float32)


def fair(t, half=()):  # real = AI, every AI system the same (relatives in `half` count half)
    s = t.system.to_numpy()
    w = np.zeros(len(t))
    ai = [v for v in np.unique(s) if v != "human"]
    share = np.array([0.5 if any(v.startswith(h) for h in half) else 1.0 for v in ai])
    share = 0.5 * share / share.sum()
    for v in np.unique(s):
        w[s == v] = (0.5 if v == "human" else share[ai.index(v)]) / (s == v).sum()
    return w * len(t)


class Head:
    def __init__(s, C=0.003, half=()):
        s.C, s.half = C, half

    def fit(s, F, t):
        w = fair(t, s.half)
        s.sc = StandardScaler().fit(F, sample_weight=w)
        s.lr = LogisticRegression(C=s.C, max_iter=300).fit(s.sc.transform(F), t.label, sample_weight=w)
        return s

    def value(s, F):
        return s.lr.decision_function(s.sc.transform(F))


def errors(t, p, systems, least=5.0):
    q = t.assign(p=p)
    q = q[q.seconds >= least]
    c = q.groupby(["version", "clip", "system"], as_index=False).agg(
        label=("label", "first"), p=("p", "mean")
    )
    return {
        (v, s): float(eer(z.label, z.p))
        for v in VERSIONS
        for s in systems
        for z in [c[(c.version == v) & c.system.isin(["human", s])]]
        if z.label.nunique() == 2
    }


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
    kw = dict(a.split("=", 1) for a in sys.argv[1:])
    use = kw.get("use", "base").split(",")
    half = tuple(q for q in kw.get("half", "").split(",") if q)
    t, X = load(use)
    va = (t.split == "val").to_numpy()
    base = list(FAMILY)
    print(t[~va].groupby("system").clip.nunique().to_dict(), "training clips |", len(t), "pieces", flush=True)
    t0 = time.time()
    for layer in [int(q) for q in kw.get("layer", "1,2").split(",")]:
        F = features(X, layer)
        for C in [float(q) for q in kw.get("C", "0.003").split(",")]:
            u = {}
            for s, fam in FAMILY.items():
                k = ~va & ~t.system.isin(fam).to_numpy()
                h = Head(C, half).fit(F[k], t[k])
                u.update(errors(t[va], h.value(F[va]), [s]))
            h = Head(C, half).fit(F[~va], t[~va])
            e = errors(t[va], h.value(F[va]), base)
            print(
                f"block {layer} C {C}",
                round(time.time() - t0),
                "s\n ",
                line("UNHEARD", u),
                "\n ",
                line("known  ", e),
                flush=True,
            )
