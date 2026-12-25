"""Writes the numbers of the section "How often it is right" (site/score.json) from the summary of the final test.
The test program made a first version of this file with rounded numbers. This one shows one decimal and says how many callers were really checked. No number is typed by hand.
usage: python score_page.py"""

import glob, json

B = "/voxguard"
R = json.load(open(f"{B}/step4/results_app/summary_test.json"))
people = {
    l.split(",")[0].rsplit("_", 1)[0]
    for f in glob.glob(f"{B}/step4/results_app/calls_[0-9].csv")
    for l in open(f).read().strip().split("\n")[1:]
    if l.split(",")[2]
}
NAMES = {"clean": "Good recording", "phone_ideal": "Good phone line", "phone_rough": "Bad phone line"}
WORDS = ("real", "unsure", "fake")
TITLE = {"real": "Real people", "known": "AI voices, known kinds", "new": "AI voices, new kinds"}
SAY = {
    "real": "Every “likely fake” here is a false alarm: a real person taken for AI.",
    "known": "The kinds of AI voices it learned from: ZipVoice, kNN-VC, VITS and Matcha-TTS.",
    "new": "AI voices it had never heard: Pocket TTS, Kokoro and KittenTTS.",
}
kinds = {
    v: dict(
        name=n,
        groups=[
            dict(
                title=TITLE[g],
                truth="real" if g == "real" else "fake",
                say=SAY[g],
                **{w: R["words"][v][g][w][0] for w in WORDS},
            )
            for g in TITLE
        ],
    )
    for v, n in NAMES.items()
}
span = lambda k: "{:.1f} ({:.1f} to {:.1f})".format(*R["eer"][k])
c = R["calls"]
none = "none of them" if c["fake"] == 0 else f"{c['fake']:.0f} of 100"
json.dump(
    dict(
        lead=f"We tested VoxGuard once, at the very end, on {R['recordings'] - R['refused']:,} recordings. The {R['people']} people in them had never been part of its training. Every square stands for one recording out of 100.",
        kinds=kinds,
        calls=f"We also gave it {c['n']} turns from real phone calls of {len(people)} other people. It called {none} fake. {c['real']:.0f} of 100 were “likely real” and {c['unsure']:.0f} “not sure”.",
        table=dict(
            head=["Kind of recording", "Known AI systems", "New AI systems", "All seven"],
            rows=[[n, span(f"{v}|known"), span(f"{v}|new"), span(f"{v}|all")] for v, n in NAMES.items()],
        ),
        note="Equal error rate in percent: the point where real and AI recordings are wrong equally often. 50 would be guessing, 0 perfect. Recordings of 8 seconds or longer. In brackets: 95% interval, from drawing the test people again 2,000 times.",
    ),
    open(f"{B}/site/score.json", "w"),
    indent=1,
    ensure_ascii=False,
)
print(len(people), "callers")
print(open(f"{B}/site/score.json").read()[-1100:])
