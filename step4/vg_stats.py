"""Step 4: scoring rules, written before the test group is opened.
Equal error rate (EER): the limit is set where the share of real recordings called AI equals the share of AI recordings called real.
Every AI system weighs the same, whatever its number of clips. Intervals: people are drawn again 2,000 times (with all clips that belong to them).
"""

import numpy as np


def curves(y, s, W):
    """W: [resamples, clips] weights. Returns EER in % for every resample. y: 1 = AI, s: high = sounds like AI."""
    o = np.argsort(-s, kind="stable")
    y, W, s = y[o], W[:, o], s[o]
    last = np.r_[s[1:] != s[:-1], True]  # equal scores move together
    fa = np.cumsum(W * (y == 0), 1)
    mi = np.cumsum(W * (y == 1), 1)
    fa = fa / fa[:, -1:]
    mi = 1 - mi / mi[:, -1:]
    z = np.zeros((len(W), 1))
    fa, mi = np.c_[z, fa[:, last]], np.c_[z + 1, mi[:, last]]
    d = fa - mi
    i = np.argmax(d >= 0, 1)
    r = np.arange(len(W))
    a, b = -d[r, i - 1], d[r, i]
    t = a / np.maximum(a + b, 1e-12)
    return 100 * (fa[r, i - 1] + t * (fa[r, i] - fa[r, i - 1]))


def weights(system, person, n=2000, seed=1224):
    """First row: the data as they are. Other rows: people drawn again. Real = 'human'. Real weighs 1, every AI system 1 / number of systems."""
    people, idx = np.unique(person, return_inverse=True)
    g = np.random.default_rng(seed)
    M = np.vstack(
        [
            np.ones(len(people)),
            (
                np.stack(
                    [
                        np.bincount(g.integers(0, len(people), len(people)), minlength=len(people))
                        for _ in range(n)
                    ]
                )
                if n
                else np.zeros((0, len(people)))
            ),
        ]
    )[:, idx].astype(float)
    ai = [q for q in np.unique(system) if q != "human"]
    for q in np.unique(system):
        k = system == q
        t = M[:, k].sum(1, keepdims=True)
        M[:, k] = M[:, k] / np.maximum(t, 1e-12) / (1 if q == "human" else len(ai))
    return M


def eer(y, s, system, person, n=2000):
    return curves(
        np.asarray(y).astype(int), np.asarray(s, float), weights(np.asarray(system), np.asarray(person), n)
    )


def show(e):
    return (
        f"{e[0]:.1f} ({np.percentile(e[1:], 2.5):.1f} to {np.percentile(e[1:], 97.5):.1f})"
        if len(e) > 1
        else f"{e[0]:.1f}"
    )
