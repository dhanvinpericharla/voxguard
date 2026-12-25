"""Adds up the answers of several detectors and prints equal errors (validation people, recordings of 5 seconds or longer).
usage: python look_pair.py system file=weight file=weight ...      files are <name> in moments/ or ears/ without _no_<system>.val.csv
"""

import sys, os, numpy as np, pandas as pd

sys.path.insert(0, "/voxguard/step4")
from f6_ear_rounds import eer, VERSIONS

S = "/voxguard/step4"


def rec(name, s):
    f = next(
        p
        for p in (f"{S}/moments/{name}_no_{s}.val.csv", f"{S}/ears/{name}_no_{s}.val.csv")
        if os.path.exists(p)
    )
    d = pd.read_csv(f, dtype={"person": str})
    d = d[(d.split == "val") & (d.seconds >= 5) & d.version.isin(VERSIONS)]
    return d.groupby(["version", "clip_id", "ai_system", "label"]).value.mean()


def table(s, parts):
    q = pd.concat([rec(n, s).rename(n) for n, _ in parts], axis=1).dropna().reset_index()
    q["mix"] = sum(w * (q[n] - q[n].mean()) / q[n].std() for n, w in parts)
    out = {}
    for v in VERSIONS:
        z = q[(q.version == v) & q.ai_system.isin(["human", s])]
        out[v] = eer(z.label, z.mix)
    return out


if __name__ == "__main__":
    s = sys.argv[1]
    parts = [(a.split("=")[0], float(a.split("=")[1])) for a in sys.argv[2:]]
    o = table(s, parts)
    print(
        s,
        " + ".join(f"{w:g} {n}" for n, w in parts),
        "| mean %.1f |" % np.mean(list(o.values())),
        " ".join(f"{v} {x:.1f}" for v, x in o.items()),
    )
