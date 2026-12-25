"""An extra look, made AFTER the test: Hypothesis 1 is about phone sound. Does the combination help before the phone line?  Same recordings, same frozen judges as in survive.py.
usage: python clean_lead.py        writes results3/lead_before_and_after_the_phone.csv"""

import sys, joblib, numpy as np, pandas as pd

sys.path.insert(0, "/voxguard/lab")
sys.argv = [sys.argv[0], "test"]
import survive as sv, final3 as f3, vg_stats as vs
from clue_judges import B, G, ALL

T = pd.concat([sv.read("test")[lambda d: d.kind.isin(["phone_good", "phone_bad"])], sv.read("test_clean")])
S = {k: d.reset_index(drop=True) for k, d in T.groupby("kind")}
keep = set.intersection(*[set(d.id) for d in S.values()])
S = {k: d[d.id.isin(keep)].sort_values("id").reset_index(drop=True) for k, d in S.items()}
C = joblib.load(f"{B}/models/ear3/clue_groups_clean.joblib")
P = {
    **joblib.load(f"{B}/models/ear3/clue_groups.joblib"),
    "all": joblib.load(f"{B}/models/ear3/clue_forest.joblib")["model"],
}
rows, E = [], {}
for k, d in S.items():
    M = C if k == "clean8k" else P
    w = f3.W(d, 2000)
    e = {
        g: vs.curves(d.label.values, M[g].predict_proba(d[c].fillna(M["fill"][c]).values)[:, 1], w)
        for g, c in [*G.items(), ("all", ALL)]
    }
    E[k] = e
E["phone"] = {g: (E["phone_good"][g] + E["phone_bad"][g]) / 2 for g in E["phone_good"]}
for k, e in E.items():
    best = min(G, key=lambda g: e[g][0])
    rows.append(
        dict(
            sound=k,
            recordings=len(keep),
            all_clues=f3.show(e["all"]),
            best_group=best,
            best_group_error=f3.show(e[best]),
            lead=f3.show(e[best] - e["all"]),
        )
    )
R_ = pd.DataFrame(rows)
R_.to_csv(f"{f3.OUT}/lead_before_and_after_the_phone.csv", index=False)
print(R_.to_string(index=False))
