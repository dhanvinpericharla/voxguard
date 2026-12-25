"""Step 4, improvement round 3: which inner layer of which open network helps most with an AI system that nobody has heard before?
A simple weighted sum (logistic regression) is trained on the layer's averages and spreads, with one AI system left out at a time. Training people train, validation people judge.
"""

import sys, json, glob, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

sys.path.insert(0, "/voxguard/step4")
from b3_forests import eer

S = "/voxguard/step4"
rows = json.load(open(f"{S}/listen_quick_rows.json"))
t = pd.DataFrame(
    rows, columns=["clip", "piece", "version", "off", "len", "label", "system", "person", "split", "sex"]
)
SY = ["zipvoice", "knnvc", "vits_vctk", "matcha_lj"]


def load(name):
    p = sorted(glob.glob(f"{S}/listen/{name}_[0-9].npy"))
    A = [np.load(q).astype(np.float32) for q in p]
    n = len(A)
    R = np.zeros((sum(map(len, A)),) + A[0].shape[1:], np.float32)
    for k, a in enumerate(A):
        R[k::n] = a
    return R


def w(y, s):
    q = np.zeros(len(y))
    ai = [v for v in np.unique(s) if v != "human"]
    for v in np.unique(s):
        q[s == v] = (0.5 if v == "human" else 0.5 / len(ai)) / (s == v).sum()
    return q * len(y)


def test(F, C=0.003):
    tr = (t.split == "train").to_numpy()
    r = {}
    for s in SY + [None]:
        k = tr & (t.system != s).to_numpy()
        m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=400))
        m.fit(
            F[k],
            t.label[k],
            logisticregression__sample_weight=w(t.label[k].to_numpy(), t.system[k].to_numpy()),
        )
        p = m.decision_function(F)
        for v in ("ideal", "rough"):
            for z in ([s] if s else SY):
                q = (~tr) & (t.version == v).to_numpy() & t.system.isin(["human", z]).to_numpy()
                r["unheard" if s else "known", v, z] = eer(t.label[q], p[q])
    return pd.Series(r)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        R = load(name)
        assert len(R) == len(t), (len(R), len(t))
        print(name, R.shape)
        for L in range(R.shape[1]):
            r = test(R[:, L].reshape(len(R), -1))
            u, k = r["unheard"], r["known"]
            print(
                f"  layer {L:2d} | unheard {u.mean():5.1f} (ideal {u['ideal'].mean():.1f}, rough {u['rough'].mean():.1f}) | known {k.mean():5.1f} |",
                {f"{a[:2]} {b[:4]}": round(v, 1) for (a, b), v in u.items()},
                flush=True,
            )
