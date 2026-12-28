"""The clue judge exactly as the website uses it: reads models/voxguard.json and models/voxguard.bin of a website folder and lets every tree answer, like engine/models.js does."""

import json, numpy as np


class SiteForest:
    def __init__(s, folder):
        s.about = json.load(open(f"{folder}/voxguard.json"))
        m = s.about["forest"]
        b = open(f"{folder}/voxguard.bin", "rb").read()
        at = lambda t, q: np.frombuffer(b, t, q[1], q[0])
        N = m["nodes"]
        s.clues, s.fill, s.roots = m["clues"], np.array(m["fill"], float), at("<u4", m["roots"])
        s.feature, s.threshold, s.left, s.right, s.value = (
            at("i1", N["feature"]),
            at("<f4", N["threshold"]),
            at("<u4", N["left"]),
            at("<u4", N["right"]),
            at("<f4", N["value"]),
        )

    def __call__(s, table):
        """The share of "AI" from 0 to 1 for every row of a table with the clues."""
        X = table[s.clues].values.astype(float)
        X = np.where(np.isfinite(X), X, s.fill).astype(np.float32)
        r = np.arange(len(X))
        p = np.zeros(len(X))
        for root in s.roots:
            n = np.full(len(X), root, np.int64)
            while True:
                f = s.feature[n].astype(int)
                go = f >= 0
                if not go.any():
                    break
                n = np.where(go, np.where(X[r, np.maximum(f, 0)] <= s.threshold[n], s.left[n], s.right[n]), n)
            p += s.value[n]
        return p / len(s.roots)
