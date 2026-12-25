"""Suggested clue sets for Step 4, picked WITHOUT the test people, the validation people and the three hold-out AI systems.
Correction of Dec 24, 2026: the first version had used all clips, which would have let test information into Step 4.
Rule (unchanged): strength on the rough phone copy at least 0.15 and at least half of the clean strength = core; clean strength at least 0.15 = extras.
"""

import sys, json, numpy as np, pandas as pd

sys.path.insert(0, "/voxguard/code")
from step4_analyze import ranks_auc, ALL, GROUP, T


def auc(q, c):
    q = q[q[c].notna()]
    y = q.label.to_numpy()
    return (
        ranks_auc(q[c].to_numpy(float), y, np.zeros(len(y), int))
        if min(y.sum(), (1 - y).sum()) >= 15
        else np.nan
    )


def matched(e, g, c):
    """One AI system against the real recordings of the same sentences."""
    o, w = [], []
    for p in (("L",) if GROUP[c] == "timing" else ("L", "V")):
        a = e[(e.generator == g) & (e.part == p)]
        h = e[(e.label == 0) & (e.part == p) & e.clip_id.isin(a.text_from)]
        v = auc(pd.concat([a, h]), c)
        if np.isfinite(v):
            o.append(v)
            w.append(len(a))
    return np.average(o, weights=w) if o else np.nan


def pick(d, systems):
    A = {
        v: pd.DataFrame({g: {c: matched(d[d.version == v], g, c) for c in ALL} for g in systems})
        for v in ("clean", "phone_real")
    }
    s = np.sign(A["clean"] - 0.5)
    S = {v: (s * 2 * (A[v] - 0.5)).mean(axis=1) for v in A}
    skip = {"f0_mean", "f2_mean", "f2_sd"}
    use = [c for c in ALL if c not in skip]
    core = [c for c in use if S["phone_real"][c] >= 0.15 and S["phone_real"][c] / S["clean"][c] >= 0.5]
    extras = [c for c in use if S["clean"][c] >= 0.15 and c not in core]
    return dict(core=core, extras=extras, rest=[c for c in use if c not in core + extras]), S


if __name__ == "__main__":
    d = pd.read_pickle(f"{T}/_master.pkl")
    d = d[d.keep & d.part.isin(["L", "V"]) & (d.split == "train")]
    sets, S = pick(d, ["zipvoice", "knnvc", "vits_vctk", "matcha_lj"])
    json.dump(sets, open(f"{T}/clue_sets.json", "w"), indent=1)
    pd.DataFrame({"strength_clean": S["clean"], "strength_rough": S["phone_real"]}).rename_axis("clue").round(
        4
    ).to_csv(f"{T}/clue_sets_strength_training_only.csv")
    print({k: len(v) for k, v in sets.items()})
    print(sets)
    print(
        "people used",
        d[d.label == 0].text_spk.nunique(),
        "| splits",
        d.split.unique().tolist(),
        "| systems",
        sorted(set(d[d.label == 1].generator) & {"zipvoice", "knnvc", "vits_vctk", "matcha_lj"}),
    )
