"""Makes the clue judges of version 4. They learn from the 13,169 pieces of version 3 and from 3,199 new pieces: today's services, copies of real people and everyday recordings.
usage: python make_judge4.py judges                                      writes models/ear4/clue_forest.joblib, clue_groups.joblib and clue_forest_limits.joblib
       python make_judge4.py website ear.onnx fusion.json [date]         cuts the ear into parts and writes site4/models
"""

import sys, os, json, shutil, hashlib, joblib, numpy as np, pandas as pd

sys.path.insert(0, "/voxguard/lab")
import clue_judges as cj, make_judge3 as m3, dev4, same_text4, ways
from clue_judges import B, R, G, ALL

E = f"{B}/models/ear4"
os.makedirs(E, exist_ok=True)


def pieces():
    """Without the recordings that sound like somebody who is locked away, and without the sentences that are kept for the test."""
    d = pd.concat([cj.read("clue_train"), cj.read("clue_more"), cj.read("clue4")], ignore_index=True)
    return d[
        ~d.id.isin(set(pd.read_csv(f"{R}/same_voice4.csv").id) | same_text4.not_for_practice())
    ].reset_index(drop=True)


def kept(d):
    return ~(
        d.source.isin(dev4.LEFT_AI + dev4.LEFT_REAL + m3.LEFT_OUT)
        | d.person.isin(dev4.LEFT_PERSON)
        | (d.person.map(lambda p: ways.seed_of("val|" + str(p)) % 100) < 7)
    )


def judges():
    """clue_forest = the clue judge of the software; clue_groups = every group alone, for hypothesis 1; clue_forest_limits = the clue judge without the left-out collections, voices and people: only for joining the judges and setting the limits"""
    d = pieces()
    for name, q, out in (("without the left-out collections", d[kept(d)], "_limits"), ("everything", d, "")):
        f = q[ALL].median()
        X = q[ALL].fillna(f[ALL])
        y = q.label.values
        w = cj.balance(q)
        joblib.dump(
            dict(model=m3.forest(len(ALL)).fit(X.values, y, sample_weight=w), fill=f),
            f"{E}/clue_forest{out}.joblib",
        )
        print(
            name,
            len(q),
            "pieces,",
            q[q.label == 0].person.nunique(),
            "people,",
            q[q.label == 1].family.nunique(),
            "AI families",
            flush=True,
        )
        if not out:
            joblib.dump(
                {
                    **{g: m3.forest(len(C)).fit(X[C].values, y, sample_weight=w) for g, C in G.items()},
                    "fill": f,
                },
                f"{E}/clue_groups.joblib",
            )


def website(ear, fusion, date):
    import d1_export, onnxruntime as ort

    S = f"{B}/site4/models"
    J = joblib.load(f"{E}/clue_forest.joblib")
    d = pieces()
    h = d[d.label == 0]
    w = 1 / h.source.map(h.source.value_counts()).values
    human = {}
    for c in ALL:
        v = h[c].values
        ok = np.isfinite(v)
        o = np.argsort(v[ok])
        q = np.cumsum(w[ok][o])
        q = (q - 0.5 * w[ok][o]) / q[-1]
        human[c] = [float(f"{x:.6g}") for x in np.interp([0.05, 0.1, 0.5, 0.9, 0.95], q, v[ok][o])]
    shutil.rmtree(f"{S}/ear", ignore_errors=True)
    os.makedirs(f"{S}/ear")
    b = open(ear, "rb").read()
    size = 9_500_000
    files = []
    for i in range(0, len(b), size):
        n = f"models/ear/part{i // size}.bin"
        open(f"{B}/site4/{n}", "wb").write(b[i : i + size])
        files.append(dict(name=n, bytes=len(b[i : i + size])))
    t = np.arange(64000) / 16000
    f = 140 + 30 * np.sin(5 * t)
    x = 0.05 * sum(np.sin(2 * np.pi * k * f * t) / k for k in range(1, 13)) * (0.6 + 0.4 * np.sin(20 * t))
    test = float(
        ort.InferenceSession(ear, providers=["CPUExecutionProvider"]).run(
            ["value"], {"sound": x.astype(np.float32)[None]}
        )[0][0, 0]
    )
    u = json.load(open(fusion))
    meta = dict(
        version=4,
        made=date,
        human=human,
        mix=u["mix"],
        calibrate=u["calibrate"],
        limits=u["limits"],
        ear=dict(files=files, bytes=len(b), sha256=hashlib.sha256(b).hexdigest(), test=round(test, 4)),
    )
    d1_export.save(J["model"], ALL, J["fill"][ALL].values, meta, S)
    print("ear", round(len(b) / 1e6, 1), "MB in", len(files), "parts, test sound", round(test, 3))


if __name__ == "__main__":
    (
        judges()
        if sys.argv[1] == "judges"
        else website(sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else "")
    )
