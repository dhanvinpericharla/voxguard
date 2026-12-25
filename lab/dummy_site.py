"""Only for trying the page before the real judges are ready: a clue forest that learned from random numbers. Never published."""

import sys, os, json, shutil, numpy as np, pandas as pd

sys.path.insert(0, "/voxguard/lab")
sys.path.insert(0, "/voxguard/step4")
import d1_export
from sklearn.ensemble import RandomForestClassifier

B = "/voxguard"
S = f"{B}/site3/models"
G = json.load(open(f"{B}/lab/clue_groups.json"))
ALL = sum(G.values(), [])
g = np.random.default_rng(0)
d = pd.read_csv("/tmp/cj_out_0.csv")
X = d[ALL].fillna(d[ALL].median()).fillna(0).values
X = np.repeat(X, 30, 0) * (1 + 0.05 * g.normal(size=(len(X) * 30, len(ALL))))
y = g.integers(0, 2, len(X))
rf = RandomForestClassifier(300, min_samples_leaf=30, max_features=17, random_state=0, n_jobs=1).fit(X, y)
ear = sys.argv[1]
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
print("test sound", test)
human = {c: [float(v) for v in np.nan_to_num(np.nanpercentile(d[c], [5, 10, 50, 90, 95]))] for c in ALL}
d1_export.save(
    rf,
    ALL,
    np.nanmedian(X, 0),
    dict(
        version="3-try",
        made="",
        human=human,
        mix=dict(forest=[1, 0], ear=[1, 0], share=0.05),
        calibrate=dict(a=1, b=0),
        limits=dict(fake=0.6, real=0.3),
        ear=dict(files=files, bytes=len(b), test=round(test, 4)),
    ),
    S,
)
for q in ("ear.bin", "ear.json"):
    if os.path.exists(f"{S}/{q}"):
        os.remove(f"{S}/{q}")
