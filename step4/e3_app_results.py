"""Step 4 and 5: what the software itself said in the test (e2_app_test.mjs ran the website's own engine).
usage: python e3_app_results.py val|test        val is the rehearsal; test also writes the squares and the table of the website (site/score.json)
Every AI system weighs the same. Intervals come from drawing people again 2,000 times, as in the plan."""

import sys, glob, json, numpy as np, pandas as pd

sys.path.insert(0, "/voxguard/step4")
import vg_stats as vs

B = "/voxguard"
S = f"{B}/step4"
part = sys.argv[1]
NAMES = {"clean": "Good recording", "phone_ideal": "Good phone line", "phone_rough": "Bad phone line"}
KNOWN = ("zipvoice", "knnvc", "vits_vctk", "matcha_lj")
NEW = ("pocket", "kokoro", "kitten")
r = pd.concat(
    [pd.read_csv(f) for f in sorted(glob.glob(f"{S}/results_app/{part}_[0-9].csv"))]
).drop_duplicates(["clip_id", "version"])
m = pd.read_csv(f"{B}/package/VoxGuard_Step4_Package/data/clues_all_clips.csv", low_memory=False)
m = m[m.version == "clean"].set_index("clip_id")[
    ["label", "ai_system", "system_role", "person_group", "sex", "duration_s", "clip_type"]
]
r = r.join(m, on="clip_id")
r["ai_system"] = r.ai_system.where(r.label == 1, "human")
refused = r[r.problem.notna()]
q = r[r.problem.isna()].copy()
print(
    len(r),
    "recordings checked,",
    len(refused),
    "refused:",
    refused.problem.value_counts().to_dict(),
    "|",
    q.person_group.nunique(),
    "people | time per recording: median %.1f s for %.1f s of sound"
    % (q.ms.median() / 1000, q.seconds.median()),
)
GROUPS = {"real": ("human",), "known": KNOWN, "new": NEW}


def words(z, systems, n=2000):
    """Share of each word in %, every system equal, with intervals from drawing people again."""
    z = z[z.ai_system.isin(systems)]
    if not len(z):
        return None
    people, ix = np.unique(z.person_group.astype(str), return_inverse=True)
    g = np.random.default_rng(1224)
    W = np.vstack(
        [
            np.ones(len(people)),
            np.stack(
                [
                    np.bincount(g.integers(0, len(people), len(people)), minlength=len(people))
                    for _ in range(n)
                ]
            ),
        ]
    )[:, ix].astype(float)
    out = {}
    for s in z.ai_system.unique():
        k = (z.ai_system == s).to_numpy()
        W[:, k] /= np.maximum(W[:, k].sum(1, keepdims=True), 1e-9)
    W /= W.sum(1, keepdims=True)
    for w in ("real", "unsure", "fake"):
        v = 100 * W @ (z.word == w).to_numpy()
        out[w] = [
            round(float(v[0]), 1),
            round(float(np.percentile(v[1:], 2.5)), 1),
            round(float(np.percentile(v[1:], 97.5)), 1),
        ]
    return dict(out, n=int(len(z)), people=int(len(people)))


R = dict(
    words={},
    eer={},
    by_system={},
    by_sex={},
    length={},
    refused=int(len(refused)),
    recordings=int(len(r)),
    people=int(q.person_group.nunique()),
    ms_median=float(q.ms.median()),
    seconds_median=float(q.seconds.median()),
)
for v in NAMES:
    z = q[q.version == v]
    R["words"][v] = {g: words(z, s) for g, s in GROUPS.items()}
    long = z[z.duration_s >= 8]
    for g, s in (("all", KNOWN + NEW), ("known", KNOWN), ("new", NEW)):
        y = long[long.ai_system.isin(("human",) + s)]
        if y.label.nunique() == 2:
            e = vs.eer(y.label, y.value, y.ai_system, y.person_group)
            R["eer"][f"{v}|{g}"] = [
                round(float(e[0]), 1),
                round(float(np.percentile(e[1:], 2.5)), 1),
                round(float(np.percentile(e[1:], 97.5)), 1),
            ]
        for judge in ("forest", "ear"):
            if y.label.nunique() == 2:
                R["eer"][f"{v}|{g}|{judge}"] = round(
                    float(vs.eer(y.label, y[judge], y.ai_system, y.person_group, 0)[0]), 1
                )
    for s in KNOWN + NEW:
        y = long[long.ai_system.isin(("human", s))]
        if y.label.nunique() == 2:
            R["by_system"][f"{v}|{s}"] = dict(
                eer=round(float(vs.eer(y.label, y.value, y.ai_system, y.person_group, 0)[0]), 1),
                words=words(z, (s,), 200),
            )
    for sx in ("F", "M"):
        R["by_sex"][f"{v}|{sx}"] = {g: words(z[z.sex == sx], s, 200) for g, s in GROUPS.items()}
    for name, y in (("4 to 8 s", z[z.duration_s < 8]), ("8 s and more", long)):
        R["length"][f"{v}|{name}"] = {g: words(y, s, 200) for g, s in GROUPS.items()}
c = glob.glob(f"{S}/results_app/calls_[0-9].csv")
if c:
    k = pd.concat([pd.read_csv(f) for f in c]).drop_duplicates("clip_id")
    a = k[k.problem.isna()]
    R["calls"] = {w: round(100 * float((a.word == w).mean()), 1) for w in ("real", "unsure", "fake")} | dict(
        n=int(len(a)), refused=int(k.problem.notna().sum())
    )


def calibration(
    systems,
):  # does "80%" mean right 80 times out of 100? Real = AI, every AI system and every kind of recording the same
    z = q[q.ai_system.isin(("human",) + systems)]
    w = np.zeros(len(z))
    n_ai = z.loc[z.label == 1, "ai_system"].nunique()
    out = []
    if not n_ai:
        return out
    for v in NAMES:
        for s in z.ai_system.unique():
            k = ((z.version == v) & (z.ai_system == s)).to_numpy()
            w[k] = (1 if s == "human" else 1 / n_ai) / max(1, k.sum())
    edges = [0, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 1.0001]
    b = np.digitize(z.p, edges) - 1
    for i in range(len(edges) - 1):
        k = b == i
        if k.sum() >= 15:
            out.append(
                dict(
                    said=round(100 * float(np.average(z.p[k], weights=w[k])), 1),
                    true=round(100 * float(np.average(z.label[k], weights=w[k])), 1),
                    n=int(k.sum()),
                )
            )
    return out


json.dump(
    {k: v for k, v in (("known", calibration(KNOWN)), ("new", calibration(NEW))) if v},
    open(f"{S}/results_app/calibration_{part}.json", "w"),
    indent=1,
)
json.dump(R, open(f"{S}/results_app/summary_{part}.json", "w"), indent=1)
print(json.dumps(R["words"], indent=0)[:3000])
print(json.dumps(R["eer"], indent=0))
print("calls", R.get("calls"))
print({k: v["eer"] for k, v in R["by_system"].items()})
if part == "test":
    t = lambda x: f"{x:.0f}"
    say = {
        "real": "Every “likely fake” here is a false alarm: a real person taken for AI.",
        "known": "The kinds of AI voices it learned from: ZipVoice, kNN-VC, VITS and Matcha-TTS.",
        "new": "AI voices it had never heard: Pocket TTS, Kokoro and KittenTTS.",
    }
    title = {
        "real": "100 real people",
        "known": "100 AI voices, known kinds",
        "new": "100 AI voices, new kinds",
    }
    kinds = {
        v: dict(
            name=NAMES[v],
            groups=[
                dict(
                    title=title[g],
                    truth="real" if g == "real" else "fake",
                    say=say[g],
                    **{w: R["words"][v][g][w][0] for w in ("real", "unsure", "fake")},
                )
                for g in GROUPS
            ],
        )
        for v in NAMES
    }
    f = lambda k: "{} ({} to {})".format(*(t(x) for x in R["eer"][k]))
    cl = R["calls"]
    json.dump(
        dict(
            lead=f"We tested VoxGuard once, at the very end, on {R['recordings'] - R['refused']:,} recordings. The {R['people']} people in them had never been part of its training. Every square stands for one recording out of 100.",
            kinds=kinds,
            calls=f"We also gave it {cl['n']} turns from real phone calls of 29 other people. It called {cl['fake']:.0f} of 100 fake, {cl['unsure']:.0f} “not sure” and {cl['real']:.0f} real.",
            table=dict(
                head=["Kind of recording", "Known AI systems", "New AI systems", "All seven"],
                rows=[[NAMES[v], f(f"{v}|known"), f(f"{v}|new"), f(f"{v}|all")] for v in NAMES],
            ),
            note="Equal error rate in percent: the point where real and AI recordings are wrong equally often. 50 would be guessing, 0 perfect. Recordings of 8 seconds or longer. In brackets: 95% interval, from drawing the test people again 2,000 times.",
        ),
        open(f"{B}/site/score.json", "w"),
        indent=1,
        ensure_ascii=False,
    )
    print("site/score.json written")
