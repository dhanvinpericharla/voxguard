"""Writes the numbers of the section "How often it is right" (site4/score.json) from the results of experiment 3, and the two sentences about copies and false alarms on the page. No number is typed by hand.
usage: python score_page4.py [folder with the results]      default: results4"""

import sys, json, re, pandas as pd

B = "/voxguard"
R = f"{B}/{sys.argv[1] if len(sys.argv) > 1 else 'results4'}"
A = pd.read_csv(f"{R}/answers.csv")
E = pd.read_csv(f"{R}/errors.csv")
D = pd.read_csv(f"{R}/every_recording.csv", low_memory=False)
NAMES = {
    "clean": "Original file",
    "phone_good": "Good phone line",
    "phone_bad": "Bad phone line",
    "replay": "Played by a loudspeaker",
    "noisy": "In a loud place",
}
WHO = {
    "real people": (
        "Real people",
        "real",
        "Every “likely fake” here is a false alarm: a real person taken for AI.",
    ),
    "known services": (
        "AI voices, known services",
        "fake",
        "Ready-made voices of services it knows, such as ElevenLabs, Cartesia, Fish Audio, Gemini, OpenAI and MiniMax. New recordings from other people.",
    ),
    "new services and programs": (
        "AI voices, new to it",
        "fake",
        "Ready-made voices of paid websites and open programs that it had never practiced with.",
    ),
    "copies": (
        "Copies of real people",
        "fake",
        "A website or program copied a real person’s voice. Most of these websites and programs were new to it.",
    ),
}


def hundred(v):
    """Whole numbers that add up to 100, rounded the same way as on the page."""
    f = [int(x) for x in v]
    for i in sorted(range(len(v)), key=lambda i: f[i] - v[i])[: 100 - sum(f)]:
        f[i] += 1
    return f


def row(k, w, v=4):
    r = A[(A.sound == k) & (A.who == w) & (A.version == f"version {v}")]
    return r.iloc[0] if len(r) else None


kinds = {}
for k, n in NAMES.items():
    g = [
        dict(
            title=t,
            truth=truth,
            say=f"{say} {int(row(k, w).recordings)} recordings.",
            real=float(row(k, w).real),
            unsure=float(row(k, w).unsure),
            fake=float(row(k, w).fake),
        )
        for w, (t, truth, say) in WHO.items()
        if row(k, w) is not None
    ]
    if g:
        kinds[k] = dict(name=n, groups=g)


def cell(k, who, judge="version 4"):
    r = E[(E.sound == k) & (E.ai == who) & (E.judge == judge)]
    return (
        ""
        if not len(r) or not pd.notna(r.iloc[0].value)
        else f"{r.iloc[0].value:.1f} ({r.iloc[0].low:.1f} to {r.iloc[0].high:.1f})"
    )


one = D.drop_duplicates("id")
real, ai = one[one.label == 0], one[one.label == 1]
n = ai.part.value_counts()
new = int(n.get("unknown services", 0) + n.get("unknown open programs", 0))
fake = lambda k, w, v=4: hundred([row(k, w, v)[c] for c in ("real", "unsure", "fake")])
L = pd.read_csv(f"{B}/raw/v3/test4_jobs.csv")
people = L[(L.label == 0) & L.id.isin(set(real.id))].person.nunique()  # people with at least one answer
json.dump(
    dict(
        lead=f"We tested this version once, at the very end, on {len(real):,} recordings of {people:,} real people and {len(ai):,} recordings of AI voices: {int(n.get('known services', 0))} from services that it knows, {new} from websites and programs that were new to it, and {int(n.get('copies', 0))} copies of real people. None of these recordings had been part of its training. Every square stands for one recording out of 100.",
        kinds=kinds,
        calls=f"The older version 3 checked exactly the same recordings. In original files it caught {fake('clean', 'copies', 3)[2]} of 100 copies of real people and called {fake('clean', 'copies', 3)[0]} of them human. This version caught {fake('clean', 'copies')[2]} and called {fake('clean', 'copies')[0]} human.",
        table=dict(
            head=[
                "Kind of recording",
                "Known services",
                "Copies of real people",
                "All AI voices",
                "All, older version 3",
            ],
            rows=[
                [m, cell(k, "known services"), cell(k, "copies"), cell(k, "all"), cell(k, "all", "version 3")]
                for k, m in NAMES.items()
            ],
        ),
        note="Equal error rate in percent: the point where real and AI recordings are wrong equally often. 50 would be guessing, 0 perfect. Every AI collection, website and program and every real person counts the same. In brackets: 95% interval, from drawing the people and the AI voices again 2,000 times. The phone lines, the loudspeaker and the loud places are made by a computer.",
    ),
    open(f"{B}/site4/score.json", "w"),
    indent=1,
    ensure_ascii=False,
)
s = open(f"{B}/site4/index.html").read()
lead = json.load(open(f"{B}/site4/score.json"))["lead"]
s = re.sub(
    r'(<p id="score-lead">).*?(</p>)',
    lambda m: m.group(1) + "\n            " + lead + "\n          " + m.group(2),
    s,
    flags=re.S,
)
TA = round(float(pd.read_csv(f"{R}/by_service.csv").set_index("unit").v4_caught["telephone announcers"]))
c, l, r, b = (
    fake("clean", "copies"),
    fake("replay", "copies"),
    fake("phone_good", "real people"),
    fake("phone_bad", "real people"),
)
s = re.sub(
    r"(<span id=\"copy-limit\">).*?(</span>)|\{\{COPY_LIMIT\}\}",
    f'<span id="copy-limit">In our test VoxGuard caught {c[2]} of 100 copies as original files and called {c[0]} human. Through a loudspeaker it caught {l[2]} and called {l[0]} human.</span>',
    s,
    flags=re.S,
)
s = re.sub(
    r"(<span id=\"false-limit\">).*?(</span>)|\{\{FALSE_LIMIT\}\}",
    f'<span id="false-limit">In the test of this version {r[2]} of 100 real people were called fake on a good phone line and {b[2]} of 100 on a bad one. Professional telephone announcers got a false alarm in {TA} of 100 cases.</span>',
    s,
    flags=re.S,
)
assert "{{" not in s, s[s.index("{{") :][:60]
open(f"{B}/site4/index.html", "w").write(s)
print(open(f"{B}/site4/score.json").read()[:2500])
