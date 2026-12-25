"""Step 4, the final test. All ten planned models are scored on people they never met.

usage: python e1_final_test.py val            rehearsal on the 17 validation people (known AI systems only)
       python e1_final_test.py test           the real thing. It can run only once: it stops if results are already there.
Rules fixed before the test (plan, section 6): a recording's score is the average over its pieces; main score = equal error rate on recordings of 8 seconds or longer;
every AI system weighs the same; phone error = average of ideal and rough phone; intervals from drawing people again 2,000 times.
The network's scores come from e0_net_scores.py (it needs the PyTorch environment)."""

import sys, os, json, time, joblib, numpy as np, pandas as pd

sys.path.insert(0, "/voxguard/step4")
import b3_forests as bf, vg_stats as vs
from b3_forests import Forest

S = bf.S
part = sys.argv[1]
OUT = f"{S}/results_{part}"
assert part in ("val", "test")
if part == "test" and os.path.exists(f"{OUT}/recordings.csv"):
    sys.exit("The test group was already opened. Results are in " + OUT)
os.makedirs(OUT, exist_ok=True)
t = bf.table([part], hold_out=part == "test")
t = t[t.piece.str.startswith("p")].copy()
NAMES = {
    "frequency": "Frequency",
    "pitch": "Pitch",
    "timing": "Timing",
    "all": "All clues",
    "net": "Spectrogram",
}
rows = []
for name in ("frequency", "pitch", "timing", "all"):
    for recipe in ("clean", "mix"):
        f = joblib.load(f"{S}/forests/{name}_{recipe}.joblib")
        q = t[["clip_id", "piece", "version"]].copy()
        q["model"], q["recipe"], q["value"] = name, recipe, f.score(t)
        rows.append(q)
for recipe in ("clean", "mix"):
    q = pd.read_csv(f"{S}/nets/planned_{recipe}.{part}.csv")
    q = q[q.piece.str.startswith("p")][["clip_id", "piece", "version"]].assign(
        model="net", recipe=recipe, value=q.logit
    )
    rows.append(q)
P = pd.concat(rows)
m = pd.read_csv(f"{bf.D}/clues_all_clips.csv", low_memory=False)
m = m[m.version == "clean"].set_index("clip_id")[
    ["label", "clip_type", "ai_system", "system_role", "person_group", "sex", "duration_s"]
]
m["ai_system"] = m.ai_system.where(m.label == 1, "human")
R = P.groupby(["model", "recipe", "version", "clip_id"], as_index=False).value.mean().join(m, on="clip_id")
R["long"] = R.duration_s >= 8
R.to_csv(f"{OUT}/recordings.csv", index=False)
G = {
    "all systems": lambda q: q,
    "known systems": lambda q: q[(q.label == 0) | (q.system_role == "train_on_this")],
    "unheard systems": lambda q: q[(q.label == 0) | (q.system_role == "hold_out")],
}
tab, keep = [], {}
for (mo, re, ve), q in R.groupby(["model", "recipe", "version"]):
    for size, z in (("8 s or longer", q[q.long]), ("short sentences", q[~q.long])):
        for g, f in G.items():
            w = f(z).sort_values("clip_id")
            if w.label.nunique() < 2:
                continue
            e = vs.eer(w.label, w.value, w.ai_system, w.person_group)
            keep[mo, re, ve, size, g] = e
            tab.append(
                dict(
                    model=mo,
                    recipe=re,
                    version=ve,
                    size=size,
                    systems=g,
                    eer=e[0],
                    low=np.percentile(e[1:], 2.5),
                    high=np.percentile(e[1:], 97.5),
                    real=int((w.label == 0).sum()),
                    ai=int((w.label == 1).sum()),
                    people=w.person_group.nunique(),
                )
            )
        for s in sorted(set(z.ai_system) - {"human"}):
            w = z[z.ai_system.isin(["human", s])]
            e = vs.eer(w.label, w.value, w.ai_system, w.person_group, 0)
            tab.append(
                dict(
                    model=mo,
                    recipe=re,
                    version=ve,
                    size=size,
                    systems=s,
                    eer=e[0],
                    real=int((w.label == 0).sum()),
                    ai=int((w.label == 1).sum()),
                    people=w.person_group.nunique(),
                )
            )
        for sx in ("F", "M"):
            w = z[z.sex == sx]
            e = vs.eer(w.label, w.value, w.ai_system, w.person_group, 500)
            tab.append(
                dict(
                    model=mo,
                    recipe=re,
                    version=ve,
                    size=size,
                    systems={"F": "women", "M": "men"}[sx],
                    eer=e[0],
                    low=np.percentile(e[1:], 2.5),
                    high=np.percentile(e[1:], 97.5),
                    real=int((w.label == 0).sum()),
                    ai=int((w.label == 1).sum()),
                    people=w.person_group.nunique(),
                )
            )
T = pd.DataFrame(tab)
T.to_csv(f"{OUT}/errors.csv", index=False)
L = "8 s or longer"
H = {}


def span(d):
    return dict(
        value=float(d[0]), low=float(np.percentile(d[1:], 2.5)), high=float(np.percentile(d[1:], 97.5))
    )


for g in G:  # the same resampled people everywhere, so differences are fair
    if ("all", "mix", "clean", L, g) not in keep:
        continue
    for re in ("mix", "clean"):
        ph = {mo: (keep[mo, re, "phone_ideal", L, g] + keep[mo, re, "phone_rough", L, g]) / 2 for mo in NAMES}
        best = min(("frequency", "pitch", "timing"), key=lambda k: ph[k][0])
        lead = ph[best] - ph["all"]
        rise = {mo: ph[mo] - keep[mo, re, "clean", L, g] for mo in NAMES}
        rough = {mo: keep[mo, re, "phone_rough", L, g] - keep[mo, re, "clean", L, g] for mo in NAMES}
        H[f"{g} | {re}"] = dict(
            phone_error={k: span(v) for k, v in ph.items()},
            best_single=best,
            lead_of_all_clues=span(lead),
            rise_clean_to_rough={k: span(v) for k, v in rough.items()},
            rise_clean_to_phone={k: span(v) for k, v in rise.items()},
            spectrogram_minus_all_clues_rise=span(rough["net"] - rough["all"]),
        )
json.dump(H, open(f"{OUT}/hypotheses.json", "w"), indent=1)
q = (
    T[(T["size"] == L) & T.systems.isin(list(G))]
    .pivot_table(index=["systems", "recipe", "model"], columns="version", values="eer")
    .round(1)
)
print(q.to_string())
for k, v in H.items():
    print(
        k,
        "| best single:",
        v["best_single"],
        "| lead of all clues %.1f (%.1f to %.1f)" % tuple(v["lead_of_all_clues"].values()),
        "| spectrogram loses more by %.1f (%.1f to %.1f)"
        % tuple(v["spectrogram_minus_all_clues_rise"].values()),
    )
