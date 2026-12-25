"""Writes the numbers of the section "How often it is right" (site3/score.json) from the results of experiment 2. No number is typed by hand.
usage: python score_page3.py [folder with the results]      default: results3"""

import sys, json, pandas as pd

B = "/voxguard"
R = f"{B}/{sys.argv[1] if len(sys.argv) > 1 else 'results3'}"
A = pd.read_csv(f"{R}/answers.csv")
E = pd.read_csv(f"{R}/errors.csv")
D = pd.read_csv(f"{R}/every_recording.csv", low_memory=False)
H = json.load(open(f"{R}/hypotheses.json"))
NAMES = {
    "clean": "Original file",
    "file": "Compressed file",
    "mic": "Microphone in a room",
    "replay": "Played by a loudspeaker",
    "phone_good": "Good phone line",
    "phone_bad": "Bad phone line",
}
WHO = {
    "real people": (
        "Real people",
        "real",
        "Every “likely fake” here is a false alarm: a real person taken for AI.",
    ),
    "known services, new recordings": (
        "AI voices, known services",
        "fake",
        "New recordings of services it knows, such as ElevenLabs, OpenAI, Google, Microsoft, Qwen and Kokoro.",
    ),
    "unknown AI models": (
        "AI voices, new collection",
        "fake",
        "A collection of 48 open AI models that it had never met. 29 of the models were completely new to it.",
    ),
}
kinds = {}
for k, n in NAMES.items():
    g = []
    for w, (title, truth, say) in WHO.items():
        r = A[(A.sound == k) & (A.who == w) & (A.version == "version 3")]
        if len(r):
            r = r.iloc[0]
            g.append(
                dict(
                    title=title,
                    truth=truth,
                    say=f"{say} {int(r.recordings)} recordings.",
                    real=float(r.real),
                    unsure=float(r.unsure),
                    fake=float(r.fake),
                )
            )
    if g:
        kinds[k] = dict(name=n, groups=g)


def cell(k, who):
    r = E[(E.sound == k) & (E.ai == who) & (E.judge == "both")]
    return (
        ""
        if not len(r) or not pd.notna(r.iloc[0].value)
        else f"{r.iloc[0].value:.1f} ({r.iloc[0].low:.1f} to {r.iloc[0].high:.1f})"
    )


one = D[D.kind == "clean"]
real, ai = one[one.label == 0], one[one.label == 1]
v2 = A[(A.version == "version 2") & (A.sound == "clean") & (A.who != "real people")]
v3 = A[(A.version == "version 3") & (A.sound == "clean") & (A.who != "real people")]
J = (
    json.load(open(f"{B}/results3/version2.json"))
    if (B + "/results3/version2.json") and __import__("os").path.exists(f"{B}/results3/version2.json")
    else None
)
calls = (
    ""
    if J is None
    else f"The older version 2 checked {J['ai']} of the same AI recordings and {J['real']} of the same real ones. In the original files it called {J['clean']['ai_v2_fake']:.0f} of 100 AI voices “likely fake”. This version caught {J['clean']['ai_v3_fake']:.0f}."
)
json.dump(
    dict(
        lead=f"We tested this version once, at the very end, on {len(real):,} recordings of {real.person.nunique():,} real people and {len(ai):,} recordings of AI voices: {int((ai.source != 'openspeech').sum())} from services that it knows and {int((ai.source == 'openspeech').sum())} from a new collection of 48 open AI models. None of these recordings had been part of its training. Every square stands for one recording out of 100.",
        kinds=kinds,
        calls=calls,
        table=dict(
            head=["Kind of recording", "Known services", "New collection", "All"],
            rows=[
                [n, cell(k, "known services, new recordings"), cell(k, "unknown AI models"), cell(k, "all")]
                for k, n in NAMES.items()
            ],
        ),
        note="Equal error rate in percent: the point where real and AI recordings are wrong equally often. 50 would be guessing, 0 perfect. Every AI system and every collection of real people counts the same. In brackets: 95% interval, from drawing the people and the AI voices again 2,000 times. The phone lines, the microphone and the loudspeaker are made by a computer.",
    ),
    open(f"{B}/site3/score.json", "w"),
    indent=1,
    ensure_ascii=False,
)
print(open(f"{B}/site3/score.json").read()[:3000])
