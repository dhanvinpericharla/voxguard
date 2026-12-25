"""Makes the clue judges of version 3 and writes the website's model files.
usage: python make_judge3.py judges                     learns: all clues, every group alone (models/ear3/clue_forest.joblib, clue_groups.joblib) and the same on clean sound (clue_groups_clean.joblib)
       python make_judge3.py website ear.onnx fusion.json fake real [date]     cuts the ear into parts and writes site3/models
"""

import sys, os, json, glob, shutil, hashlib, joblib, numpy as np, pandas as pd

sys.path.insert(0, "/voxguard/lab")
sys.path.insert(0, "/voxguard/step4")
import clue_judges as cj
from clue_judges import B, R, G, ALL
from sklearn.ensemble import RandomForestClassifier

E = f"{B}/models/ear3"
LEAF, SHARE = 10, 0.15
LEFT_OUT = [
    "chirp_voxloop",
    "maya2_vaeil",
    "loudr1",
    "s2s_vaeil",
    "ovcs",
    "cv_sakura",
    "thai_parliament",
    "lorenzo_podcast",
]


def forest(k, seed=0, trees=300):
    return RandomForestClassifier(
        trees, min_samples_leaf=LEAF, max_features=max(1, round(SHARE * k)), n_jobs=2, random_state=seed
    )


def judges():
    """clue_forest.joblib = the clue judge of the software, clue_groups.joblib = every group alone (300 trees), clue_groups_clean.joblib = the same on sound that never went through the phone line,
    clue_forest_limits.joblib = the clue judge without the eight left-out sources: only for setting the limits
    """
    d = pd.concat([cj.read("clue_train"), cj.read("clue_more")], ignore_index=True)
    for name, q, out in (
        ("without the left-out sources", d[~d.source.isin(LEFT_OUT)], "limits"),
        ("everything", d, ""),
    ):
        f = q[ALL].median()
        X = q[ALL].fillna(f[ALL])
        y = q.label.values
        w = cj.balance(q)
        joblib.dump(
            dict(model=forest(len(ALL)).fit(X.values, y, sample_weight=w), fill=f),
            f"{E}/clue_forest{'_' + out if out else ''}.joblib",
        )
        print(
            name,
            len(q),
            "pieces,",
            q[q.label == 0].person.nunique(),
            "people,",
            q[q.label == 1].system.nunique(),
            "AI systems",
        )
        if not out:
            joblib.dump(
                {**{g: forest(len(C)).fit(X[C].values, y, sample_weight=w) for g, C in G.items()}, "fill": f},
                f"{E}/clue_groups.joblib",
            )
    d = cj.read("clue_clean")
    f = d[ALL].median()
    X = d[ALL].fillna(f[ALL])
    w = cj.balance(d)
    joblib.dump(
        {
            **{g: forest(len(C)).fit(X[C].values, d.label.values, sample_weight=w) for g, C in G.items()},
            "all": forest(len(ALL)).fit(X.values, d.label.values, sample_weight=w),
            "fill": f,
        },
        f"{E}/clue_groups_clean.joblib",
    )
    print("clean sound", len(d), "pieces")


def website(ear, fusion, fake, real, date):
    import d1_export

    S = f"{B}/site3/models"
    J = joblib.load(f"{E}/clue_forest.joblib")
    d = pd.concat([cj.read("clue_train"), cj.read("clue_more")], ignore_index=True)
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
        open(f"{B}/site3/{n}", "wb").write(b[i : i + size])
        files.append(dict(name=n, bytes=len(b[i : i + size])))
    import onnxruntime as ort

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
        version=3,
        made=date,
        human=human,
        mix=u["mix"],
        calibrate=u["calibrate"],
        limits=dict(fake=fake, real=real),
        ear=dict(files=files, bytes=len(b), sha256=hashlib.sha256(b).hexdigest(), test=round(test, 4)),
    )
    for f in ("ear.bin", "ear.json"):
        if os.path.exists(f"{S}/{f}"):
            os.remove(f"{S}/{f}")
    d1_export.save(J["model"], ALL, J["fill"][ALL].values, meta, S)
    print("ear", round(len(b) / 1e6, 1), "MB in", len(files), "parts, test sound", round(test, 3))


if __name__ == "__main__":
    (
        judges()
        if sys.argv[1] == "judges"
        else website(
            sys.argv[2],
            sys.argv[3],
            float(sys.argv[4]),
            float(sys.argv[5]),
            sys.argv[6] if len(sys.argv) > 6 else "",
        )
    )
