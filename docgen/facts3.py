"""Collects the numbers of the report on version 3 that are not in the result tables of the test: how much practice material, training rounds, size of the ear, checks of the website.
usage: python facts3.py [folder with results]      writes docgen/facts3.json"""

import sys, os, json, glob, re, pandas as pd

B = "/voxguard"
V = f"{B}/raw/v3"
R = f"{B}/{sys.argv[1] if len(sys.argv) > 1 else 'results3'}"
M = pd.read_csv(f"{V}/master.csv", low_memory=False)
same = set(pd.read_csv(f"{V}/same_voice.csv").person)
t = M[M.split == "train"]
a = t[t.label == 1]
copy = a.source.str.startswith("copies") | a.system.astype(str).str.startswith("re_")
h = t[(t.label == 0) & ~t.person.isin(same)]
J = pd.read_csv(f"{V}/test_jobs.csv").drop_duplicates("id")
big = lambda n: f"{n:,}"
W = pd.concat(
    [
        pd.DataFrame(
            json.load(open(f)), columns=["id", "label", "family", "source", "person", "lang", "kind", "T"]
        )
        for f in sorted(glob.glob(f"{V}/win/train_*.json"))
    ]
)
W = W[(W["T"] > 0) & ~W.source.isin(["mimo", "zonos3"])]
P = json.load(open(f"{B}/docgen/rounds3.json"))
H1 = json.load(open(f"{B}/step4/results_test/hypotheses.json"))["all systems | mix"]
S = (
    json.load(open(f"{B}/docgen/site3.json"))
    if os.path.exists(f"{B}/docgen/site3.json")
    else dict(checks=[], shotText="")
)
E = json.load(open(f"{B}/docgen/ear3.json"))
f1 = lambda x: f"{x:.1f}"
F = dict(
    trainSystems=int(a[~copy].system.nunique()),
    trainPeople=big(int(h.person.nunique())),
    windows=big(round(len(W), -2)),
    steps=big(sum(r["steps"] for r in P)),
    dataRows=[
        [
            "AI voices",
            f"{big(int((~copy).sum()))} recordings of {a[~copy].system.nunique()} AI systems and services",
            f"{big(int((J.label == 1).sum()))} recordings: {int(((J.label == 1) & (J.source != 'openspeech')).sum())} of known services and {int((J.source == 'openspeech').sum())} from a new collection of {J[J.source == 'openspeech'].system.nunique()} open AI models",
        ],
        ["Real recordings, rebuilt by a machine", big(int(copy.sum())), "none"],
        [
            "Real people",
            f"{big(len(h))} recordings of {big(int(h.person.nunique()))} people",
            f"{big(int((J.label == 0).sum()))} recordings of {big(int(J[J.label == 0].person.nunique()))} people",
        ],
        [
            "Hours of sound",
            f"about {(a[~copy].seconds.sum() + h.seconds.sum()) / 3600:.0f}",
            f"about {J.merge(M[['id', 'seconds']], on='id').seconds.sum() / 3600:.0f}",
        ],
    ],
    roundRows=[[r["name"], r["what"], r["known"], r["new"]] for r in P],
    exp1=dict(
        all=f1(H1["phone_error"]["all"]["value"]), best=f1(H1["phone_error"][H1["best_single"]]["value"])
    ),
    checks=S["checks"],
    shotText=S["shotText"],
    **E,
)
A = (
    pd.read_csv(f"{R}/every_recording.csv", usecols=["id", "kind"])
    if os.path.exists(f"{R}/every_recording.csv")
    else []
)
n = len(pd.read_csv(f"{V}/test_jobs.csv").drop_duplicates(["id", "kind"]))
F["counts"] = dict(sounds=n, answers=len(A), refused=n - len(A))
json.dump(F, open(f"{B}/docgen/facts3.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(F, indent=1, ensure_ascii=False)[:3500])
