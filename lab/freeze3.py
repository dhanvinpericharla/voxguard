"""Locks experiment 2 before the test is opened: fills the plan with the final numbers, writes it with a time stamp and saves the fingerprints of every file that decides about the result.
usage: python freeze3.py        needs site3/models, models/ear3/*.joblib, the job lists and docgen/plan_exp2.md
"""

import os, sys, json, glob, hashlib, datetime, zoneinfo, pandas as pd

B = "/voxguard"
D = f"{B}/docs"
R = f"{B}/raw/v3"
P = f"{D}/07_Research_Plan_Experiment_2_frozen_before_the_test.md"
assert not os.path.exists(P), "already frozen"
assert not glob.glob(f"{R}/ear_test_*.csv") and not glob.glob(
    f"{R}/clues_test_*.csv"
), "the test was already measured"
M = json.load(open(f"{B}/site3/models/voxguard.json"))
now = datetime.datetime.now(zoneinfo.ZoneInfo("America/New_York"))
F = json.load(open(f"{B}/docgen/facts3.json"))
L = pd.read_csv(f"{R}/long.csv")
c = json.load(open(f"{B}/lab/clue_groups.json"))
clue_pieces = sum(
    len(pd.read_csv(f, usecols=["id"]))
    for n in ("clue_train", "clue_more")
    for f in glob.glob(f"{R}/clues_{n}_[0-9].csv")
)
train = f"{F['dataRows'][0][1]}, {F['dataRows'][1][1]} real recordings that were rebuilt by a machine and count as AI, and {F['dataRows'][2][1].replace(' people', ' real people')}. The ear practiced with about {F['windows']} pieces of 2 to 4 seconds in {F['steps']} steps. The clue judges learned from {clue_pieces:,} pieces of up to 10 seconds. The people of experiment 1 may be used for training now, because that experiment is over."
froz = f"""- The groups (raw/v3/master.csv) and the two lists of test sounds.
- The trained ear: {M['ear']['bytes'] / 1e6:.0f} MB, website file with 4-bit and 8-bit numbers.
- The clue judge and the group judges: random forests with 300 trees, at least 10 recordings in every leaf, {sum(map(len, c.values()))} clues.
- How both judges are joined: the ear counts {100 - 100 * M['mix']['share']:.0f}%, the clues {100 * M['mix']['share']:.0f}%.
- The limits: "likely fake" from {100 * M['limits']['fake']:.0f}% on, "likely real" up to {100 * M['limits']['real']:.0f}%, "not sure" between them. They were set with recordings that the judges had not learned from.
- The website's engine and the programs that make the phone lines and count the results."""
s = open(f"{B}/docgen/plan_exp2.md").read()
s = (
    s.replace("{{WHEN}}", now.strftime("%B %-d, %Y, %-I:%M %p"))
    .replace("{{TRAIN}}", train)
    .replace("{{LONG}}", str(len(L)))
    .replace("{{FROZEN}}", froz)
)
assert "{{" not in s, s[s.index("{{") :][:60]
open(P, "w").write(s)
os.chmod(P, 0o444)
h = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()
utc = datetime.datetime.now(datetime.timezone.utc)
open(f"{D}/07_Research_Plan_Experiment_2_timestamp.txt", "w").write(
    f"{h(P)}  {os.path.basename(P)}\nfrozen at {utc:%Y-%m-%dT%H:%M:%SZ} (UTC)\nfrozen at {now:%Y-%m-%d %H:%M:%S} EST (local)\n"
)
files = (
    sorted(glob.glob(f"{B}/site3/engine/*.js"))
    + sorted(glob.glob(f"{B}/site3/engine/ort/*.wasm"))
    + sorted(f for f in glob.glob(f"{B}/site3/models/**/*", recursive=True) if os.path.isfile(f))
    + sorted(glob.glob(f"{B}/models/ear3/*.joblib"))
    + [
        f"{B}/lab/{f}"
        for f in (
            "ways.py",
            "vg_phone.py",
            "vg_features.py",
            "jobs3.py",
            "listen3.py",
            "clue_pipe.mjs",
            "old_pipe.mjs",
            "measure_all.py",
            "measure_long.py",
            "clue_judges.py",
            "final3.py",
            "survive.py",
            "lengths3.py",
            "parity3.py",
            "parity3.mjs",
        )
    ]
    + [f"{B}/step4/vg_stats.py"]
    + [f"{R}/{f}" for f in ("master.csv", "test_jobs.csv", "test_clean_jobs.csv", "long.csv")]
)
open(f"{D}/08_Fingerprints_experiment_2_before_the_test.txt", "w").write(
    "\n".join(f"{h(f)}  {os.path.relpath(f, B)}" for f in files)
    + f"\nwritten at {now:%Y-%m-%d %H:%M:%S} EST, before the test was opened\n"
)
print(len(files), "files locked at", now.strftime("%H:%M:%S"))
print(s[:2500])
