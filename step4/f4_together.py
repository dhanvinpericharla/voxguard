"""Quick look: do different listeners make different mistakes? Averages their (standardised) answers."""

import sys, numpy as np, pandas as pd

sys.path.insert(0, "/voxguard/step4")
import f3_compare as f
from f3_compare import *


def scores(F, out, C):
    tr = (t.split == "train").to_numpy() & (t.system != out).to_numpy()
    m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=400))
    m.fit(
        F[tr],
        t.label[tr],
        logisticregression__sample_weight=w(t.label[tr].to_numpy(), t.system[tr].to_numpy()),
    )
    p = m.decision_function(F)
    return (p - p[tr].mean()) / p[tr].std()


V = {
    n: load(k)[:, L].reshape(len(t), -1)
    for n, k, L in (
        ("whisper-base 1", "quick_whisper_base", 1),
        ("whisper-tiny 0", "quick_whisper_tiny", 0),
        ("hubert 1", "quick", 1),
        ("hubert 6", "quick", 6),
        ("hubert 8", "quick", 8),
    )
}
te = ~(t.split == "train").to_numpy()
P = {(n, o, C): scores(F, o, C) for n, F in V.items() for o in SY + [None] for C in (0.0003, 0.003)}


def result(names, C):
    r = {}
    for o in SY + [None]:
        p = sum(P[n, o, C] for n in names)
        for v in ("ideal", "rough"):
            for z in ([o] if o else SY):
                q = te & (t.version == v).to_numpy() & t.system.isin(["human", z]).to_numpy()
                r["unheard" if o else "known", v, z] = eer(t.label[q], p[q])
    r = pd.Series(r)
    return r["unheard"].mean(), r["known"].mean()


for C in (0.0003, 0.003):
    for names in [[n] for n in V] + [
        ["whisper-base 1", "whisper-tiny 0"],
        ["whisper-base 1", "hubert 1"],
        ["whisper-base 1", "hubert 8"],
        ["whisper-base 1", "hubert 1", "hubert 8"],
        list(V),
    ]:
        u, k = result(names, C)
        print(C, " + ".join(names), "| unheard %.1f known %.1f" % (u, k), flush=True)
