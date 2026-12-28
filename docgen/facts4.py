"""Collects the numbers of the report on version 4 that are not in the result tables of the test: how much practice material, training rounds, clue table, checks of the website.
usage: python facts4.py [folder with results]      writes docgen/facts4.json"""

import sys, os, json, glob, pandas as pd

sys.path.insert(0, "/voxguard/lab")
import sources4 as S

B = "/voxguard"
V = f"{B}/raw/v3"
R = f"{B}/{sys.argv[1] if len(sys.argv) > 1 else 'results4'}"
big = lambda n: f"{n:,}"
M = pd.read_csv(f"{V}/master4.csv", low_memory=False)
same = set(pd.read_csv(f"{V}/same_voice4.csv").id)
t = M[(M.split == "train") & ~M.id.isin(same)]
a, h = t[t.label == 1], t[t.label == 0]
own = a[a.source.str.startswith("own4_")]
rebuilt = a[
    a.source.str.startswith("copies3")
    | a.source.str.startswith("copies4")
    | a.system.astype(str).str.startswith("re_")
]
cop = a[
    a.family.isin(["bench service copies", "bench open copies", "elevenlabs copy", "copies by others"])
    | (a.source == "clone_cartesia_natsec")
]
J = pd.read_csv(f"{V}/test4_jobs.csv").drop_duplicates("id")
T = J[J.label == 1]
P = J[J.label == 0]
n = T.part.value_counts()


def pieces(names):
    W = pd.concat(
        [
            pd.DataFrame(
                json.load(open(f)), columns=["id", "label", "family", "source", "person", "lang", "kind", "T"]
            )
            for q in names
            for f in sorted(glob.glob(f"{V}/win/{q}_[0-9].json"))
        ]
    )
    return int(((W["T"] > 0) & ~W.source.isin(["mimo", "zonos3", "own4_pocket"])).sum())


rounds = json.load(open(f"{B}/docgen/rounds4.json"))
site = (
    json.load(open(f"{B}/docgen/site4.json"))
    if os.path.exists(f"{B}/docgen/site4.json")
    else dict(checks=[], shotText="")
)
E = json.load(open(f"{B}/docgen/ear4.json"))
C = pd.read_csv(f"{B}/street/clue_groups_copies.csv").set_index("group")
new = pd.read_csv(f"{V}/clue4_new_0.csv", nrows=1).columns
names = {
    "frequency": "Frequency (51 clues)",
    "pitch": "Pitch (26)",
    "timing": "Timing (24)",
    "breath": "Breath (7)",
    "background": "Background (5)",
    "room (new)": f"*Room, new ({sum(c.startswith('room_') for c in new)})*",
    "texture (new)": f"*Texture, new ({sum(c.startswith('tex_') for c in new)})*",
    "all 113 old clues": "**All 113 old clues**",
    "all 113 + 46 new": "**All 159 clues**",
}
F = dict(
    own=big(len(own)),
    ownPeople=big(own.person.nunique()),
    newAI=len({q[1] for q in S.AI if q[0] not in S.TEST_AI and (M.source == q[0]).any()}),
    windowsNew=big(round(pieces(["new4", "change4", "hard4", "hard5", "late4"]), -2)),
    windowsOld=big(round(pieces(["train"]), -2)),
    steps=big(sum(r["steps"] for r in rounds)),
    roundRows=[[r["name"], r["what"], r["known"], r["new"]] for r in rounds],
    clueSounds=big(3065),
    clueRows=[
        [names[g], *[f"{C.loc[g, c]:.0f}" for c in ("ready file", "ready phone", "copy file", "copy phone")]]
        for g in names
    ],
    dataRows=[
        [
            "AI voices, ready-made",
            f"{big(len(a) - len(own) - len(cop) - len(rebuilt))} recordings of services and programs",
            f"{big(int(n.sum() - n.get('copies', 0)))} recordings: {n.get('known services', 0)} of known services, {n.get('unknown services', 0)} of services and {n.get('unknown open programs', 0)} of open programs that it never practiced with",
        ],
        [
            "AI copies of real people",
            f"{big(len(cop))} published by others, {big(len(own))} made by us from open recordings",
            f"{n.get('copies', 0)} made by paid websites, open programs and other people",
        ],
        ["Real recordings, rebuilt by a machine", big(len(rebuilt)), "none"],
        [
            "Real people",
            f"{big(len(h))} recordings of {big(h.person.nunique())} people",
            f"{big(len(P))} recordings of {big(P.person.nunique())} people",
        ],
    ],
    checks=site["checks"],
    shotText=site["shotText"],
    **E,
)
A = (
    pd.read_csv(f"{R}/every_recording.csv", usecols=["id", "kind", "label", "p4"])
    if os.path.exists(f"{R}/every_recording.csv")
    else []
)
k = len(pd.read_csv(f"{V}/test4_jobs.csv").drop_duplicates(["id", "kind"]))
F["lowest"] = f"{100 * A.p4.min():.0f}" if len(A) else ""
h = A[(A.p4 < 0.1)] if len(A) else []
F["clearHuman"] = dict(sounds=len(h), ai=int(h.label.sum())) if len(A) else {}
F["counts"] = dict(sounds=k, answers=len(A), refused=k - len(A))
json.dump(F, open(f"{B}/docgen/facts4.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(F, indent=1, ensure_ascii=False)[:4000])
