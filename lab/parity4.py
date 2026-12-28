"""Does the website give the same answers as the test program?  A sample of the test recordings runs through the website's own engine.
usage: python parity4.py test4|fusion4 [how many]      needs every_recording.csv of final4.py; writes parity.csv and parity.json beside it
"""

import os, sys, csv, json, shutil, subprocess, numpy as np, pandas as pd

os.environ.setdefault(
    "NOISE_DIR", "/voxguard/raw/ms-snsd/" + ("noise_test" if sys.argv[1] == "test4" else "noise_train")
)
sys.path.insert(0, "/voxguard/lab")
from listen3 import sound

B = "/voxguard"
P = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 150
O = f"{B}/results4" + ("" if P == "test4" else "_rehearsal")
D = pd.read_csv(f"{O}/every_recording.csv", low_memory=False).rename(columns={"word4": "word", "p4": "p"})
J = pd.read_csv(f"{B}/raw/v3/{P}_jobs.csv", dtype={"start": str, "length": str}).drop_duplicates(
    ["id", "kind"]
)
q = (
    D.merge(J[["id", "kind", "file", "start", "length"]], on=["id", "kind"])
    .groupby(["label", "kind"])
    .sample(N // 10, random_state=11)
    .reset_index(drop=True)
)
d = "/tmp/parity4"
shutil.rmtree(d, ignore_errors=True)
os.makedirs(d)
for i, r in q.iterrows():
    y, _ = sound(dict(id=r.id, kind=r.kind, file=r.file, start=r.start, length=r.length))
    np.asarray(y, "<f4").tofile(f"{d}/{i:04d}.f32")
subprocess.run(
    ["node", f"{B}/lab/parity3.mjs", d, f"{d}/out.csv"], check=True, env=dict(os.environ, SITE="../site4/")
)
w = pd.read_csv(f"{d}/out.csv")
w.index = w.name.astype(int)
t = q.join(w[["word", "p", "ms"]].rename(columns={"word": "website", "p": "website_p"}))
t = t.rename(columns={"word": "test_program", "p": "test_program_p"})[
    ["id", "kind", "label", "talk", "test_program", "test_program_p", "website", "website_p", "ms"]
]
t.to_csv(f"{O}/parity.csv", index=False)
ok = t.website.isin(["real", "unsure", "fake"])
g = np.abs(t.website_p - t.test_program_p)[ok]
turned = ((t.website == "real") & (t.test_program == "fake")) | (
    (t.website == "fake") & (t.test_program == "real")
)
s = dict(
    sounds=int(ok.sum()),
    refused=int((~ok).sum()),
    same_word=int((t.website == t.test_program)[ok].sum()),
    opposite=int(turned.sum()),
    middle_difference=round(100 * float(g.median()), 1),
    largest_difference=round(100 * float(g.max()), 1),
    seconds_per_sound=round(float(t.ms[ok].median()) / 1000, 1),
    seconds_of_talking=round(float(t.talk[ok].median()), 1),
)
json.dump(s, open(f"{O}/parity.json", "w"), indent=1)
print(s)
print(t[(t.website != t.test_program)].to_string())
