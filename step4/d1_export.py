"""Step 5. Writes the clue judge into the website's files: models/voxguard.json (names, layout, limits) and models/voxguard.bin (all numbers of the trees).
The website must give the same answers as Python (checked by d2_parity.py)."""

import json, os, numpy as np

SITE = "/voxguard/site/models"


def floor32(x):  # largest 32-bit number that is not above x: keeps every yes/no question exactly the same
    y = np.asarray(x, np.float64).astype(np.float32)
    bad = y.astype(np.float64) > x
    y[bad] = np.nextafter(y[bad], np.float32(-np.inf))
    return y


class Writer:
    def __init__(s):
        s.buf = bytearray()

    def put(s, a):
        a = np.asarray(a)
        s.buf += b"\0" * (-len(s.buf) % 4)
        at = len(s.buf)
        s.buf += a.tobytes()
        return [at, int(a.size)]


def forest(w, rf, clues, fill):
    F, T, L, R, V, roots, off = [], [], [], [], [], [], 0
    for e in rf.estimators_:
        t = e.tree_
        roots.append(off)
        v = t.value[:, 0, :]
        F.append(np.where(t.children_left < 0, -1, t.feature).astype(np.int8))
        T.append(floor32(t.threshold))
        L.append(np.where(t.children_left < 0, 0, t.children_left + off).astype(np.uint32))
        R.append(np.where(t.children_left < 0, 0, t.children_right + off).astype(np.uint32))
        V.append((v[:, 1] / v.sum(1)).astype(np.float32))
        off += t.node_count
    c = np.concatenate
    return dict(
        clues=list(clues),
        fill=[float(f) for f in fill],
        roots=w.put(np.array(roots, np.uint32)),
        nodes=dict(
            feature=w.put(c(F)), threshold=w.put(c(T)), left=w.put(c(L)), right=w.put(c(R)), value=w.put(c(V))
        ),
    )


def save(rf, clues, fill, meta, folder=SITE):
    w = Writer()
    m = dict(meta)
    m["forest"] = forest(w, rf, clues, fill)
    w.buf += b"\0" * (-len(w.buf) % 4)
    os.makedirs(folder, exist_ok=True)
    open(f"{folder}/voxguard.bin", "wb").write(bytes(w.buf))
    json.dump(m, open(f"{folder}/voxguard.json", "w"))
    print("voxguard.bin", round(len(w.buf) / 1e6, 2), "MB,", m["forest"]["roots"][1], "trees", flush=True)
