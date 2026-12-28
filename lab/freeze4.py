"""Locks experiment 3 before the test is opened: fills the plan with the final numbers, writes it with a time stamp and saves the fingerprints of every file that decides about the result.
usage: python freeze4.py        needs site4/models, models/ear4/*, raw/v3/test4_jobs.csv and docgen/plan_exp3.md; what we expect stands in docgen/expect4.txt
"""

import os, json, glob, hashlib, datetime, zoneinfo, joblib, pandas as pd, sys

sys.path.insert(0, "/voxguard/lab")
import jobs4

B = "/voxguard"
D = f"{B}/docs"
R = f"{B}/raw/v3"
P = f"{D}/09_Research_Plan_Experiment_3_frozen_before_the_test.md"
assert not os.path.exists(P), "already frozen"
assert not glob.glob(f"{R}/ear_test4_*.csv") and not glob.glob(
    f"{R}/clues_test4_*.csv"
), "the test was already measured"
M = json.load(open(f"{B}/site4/models/voxguard.json"))
now = datetime.datetime.now(zoneinfo.ZoneInfo("America/New_York"))
G = json.load(open(f"{B}/lab/clue_groups.json"))
m = pd.read_csv(f"{R}/master4.csv", low_memory=False)
same = set(pd.read_csv(f"{R}/same_voice4.csv").id)
t = m[(m.split == "train") & ~m.id.isin(same)]
J = pd.read_csv(f"{R}/test4_jobs.csv").drop_duplicates("id")
a, h = J[J.label == 1], J[J.label == 0]
own = t[t.source.str.startswith("own4_")]
big = lambda n: f"{n:,}"
trees = len(joblib.load(f"{B}/models/ear4/clue_forest.joblib")["model"].estimators_)
F = dict(
    WHEN=now.strftime("%B %-d, %Y, %-I:%M %p"),
    GROUPS=", ".join(
        f"{g} ({len(c)} clues)" if g == "frequency" else f"{g} ({len(c)})" for g, c in G.items()
    ),
    EXPECT=open(f"{B}/docgen/expect4.txt").read().strip(),
    TRAIN_AI=big(int((t.label == 1).sum())),
    TRAIN_REAL=big(int((t.label == 0).sum())),
    TRAIN_PEOPLE=big(t[t.label == 0].person.nunique()),
    OWN=big(len(own)),
    OWN_PEOPLE=big(own.person.nunique()),
    TEST_AI=big(len(a)),
    TEST_AI_SOURCES=a.source.nunique(),
    COPIES=int((a.part == "copies").sum()),
    TEST_REAL=big(len(h)),
    TEST_PEOPLE=big(h.person.nunique()),
    TEST_REAL_SOURCES=h.source.nunique(),
    EAR_MB=f"{M['ear']['bytes'] / 1e6:.0f}",
    TREES=trees,
    CLUES=sum(map(len, G.values())),
    SHARE_EAR=f"{100 - 100 * M['mix']['share']:.0f}",
    SHARE_CLUES=f"{100 * M['mix']['share']:.0f}",
    FAKE=f"{100 * M['limits']['fake']:.0f}",
    REAL=f"{100 * M['limits']['real']:.0f}",
)
s = open(f"{B}/docgen/plan_exp3.md").read()
for k, v in F.items():
    s = s.replace("{{" + k + "}}", str(v))
assert "{{" not in s, s[s.index("{{") :][:60]
open(P, "w").write(s)
os.chmod(P, 0o444)
sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()
utc = datetime.datetime.now(datetime.timezone.utc)
open(f"{D}/09_Research_Plan_Experiment_3_timestamp.txt", "w").write(
    f"{sha(P)}  {os.path.basename(P)}\nfrozen at {utc:%Y-%m-%dT%H:%M:%SZ} (UTC)\nfrozen at {now:%Y-%m-%d %H:%M:%S} EST (local)\n"
)
files = (
    sorted(glob.glob(f"{B}/site4/engine/*.js"))
    + sorted(glob.glob(f"{B}/site4/engine/ort/*.wasm"))
    + sorted(f for f in glob.glob(f"{B}/site4/models/**/*", recursive=True) if os.path.isfile(f))
    + sorted(glob.glob(f"{B}/models/ear4/*.joblib"))
    + [
        f"{B}/models/ear4/fusion.json",
        f"{B}/models/ear3/fusion.json",
        f"{B}/models/ear3/clue_forest.joblib",
        f"{B}/models/ear3/a3/ear_4_64.onnx",
    ]
    + [
        f"{B}/lab/{f}"
        for f in (
            "ways.py",
            "vg_phone.py",
            "vg_features.py",
            "jobs4.py",
            "listen3.py",
            "clue_pipe.mjs",
            "measure_all.py",
            "clue_judges.py",
            "final4.py",
            "site_forest.py",
            "run_test4.sh",
        )
    ]
    + [f"{B}/site3/models/{f}" for f in ("voxguard.json", "voxguard.bin")]
    + [f"{B}/step4/vg_stats.py", f"{R}/master4.csv", f"{R}/test4_jobs.csv"]
)
open(f"{D}/10_Fingerprints_experiment_3_before_the_test.txt", "w").write(
    "\n".join(f"{sha(f)}  {os.path.relpath(f, B)}" for f in files)
    + f"\nwritten at {now:%Y-%m-%d %H:%M:%S} EST, before the test was opened\n"
)
print(len(files), "files locked at", now.strftime("%H:%M:%S"))
print(s)
