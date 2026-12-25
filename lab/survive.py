"""Which clues still work after the phone line?  Every clue alone, and every group of clues, on the same test recordings: clean sound, good phone line, bad phone line.
The direction of every single clue (does more of it mean AI?) comes from the training recordings, never from the test.      usage: python survive.py test|fusion      writes results3/clues_and_phone.csv, groups_and_phone.csv
"""

import sys, json, glob, joblib, numpy as np, pandas as pd

sys.path.insert(0, "/voxguard/lab")
sys.argv = [sys.argv[0], *(sys.argv[1:] or ["fusion"])]
import final3 as f3, clue_judges as cj, vg_stats as vs
from clue_judges import B, R, G, ALL


def read(name):
    d = pd.concat(
        [pd.read_csv(f) for f in sorted(glob.glob(f"{R}/clues_{name}_[0-9].csv"))], ignore_index=True
    )
    j = pd.read_csv(f"{R}/{name}_jobs.csv").drop_duplicates(["id", "kind"])
    return d.merge(j.drop(columns=["file", "start", "length"]), on=["id", "kind"])


def main():
    P = sys.argv[1]
    T = pd.concat([read(P)[lambda d: d.kind.isin(["phone_good", "phone_bad"])], read(f"{P}_clean")])
    tr = pd.concat([cj.read("clue_train"), cj.read("clue_more")], ignore_index=True)
    w = cj.balance(tr)
    GROUP = {c: g for g, C in G.items() for c in C}
    N = 1000
    rows, gro = [], []
    sets = {k: d.reset_index(drop=True) for k, d in T.groupby("kind")}
    keep = set.intersection(*[set(d.id) for d in sets.values()])
    sets = {k: d[d.id.isin(keep)].sort_values("id").reset_index(drop=True) for k, d in sets.items()}
    WW = {k: f3.W(d, N) for k, d in sets.items()}
    print(len(keep), "recordings in all three versions")
    for c in ALL:
        a, b = tr[c].values, tr.label.values
        ok = np.isfinite(a)
        m = np.median(a[ok])
        up = np.average(a[ok][b[ok] == 1] > m, weights=w[ok][b[ok] == 1]) >= np.average(
            a[ok][b[ok] == 0] > m, weights=w[ok][b[ok] == 0]
        )
        r = dict(clue=c, group=GROUP[c], more_means="AI" if up else "person")
        for k, d in sets.items():
            v = d[c].fillna(m).values * (1 if up else -1)
            e = vs.curves(d.label.values, v + 1e-9 * np.random.default_rng(0).normal(size=len(v)), WW[k])
            r.update(
                {
                    f"{k}": round(e[0], 2),
                    f"{k}_low": round(np.percentile(e[1:], 2.5), 2),
                    f"{k}_high": round(np.percentile(e[1:], 97.5), 2),
                }
            )
        rows.append(r)
    D = pd.DataFrame(rows)
    D["phone"] = (D.phone_good + D.phone_bad) / 2
    D = D.sort_values("phone")
    D.to_csv(f"{f3.OUT}/clues_and_phone.csv", index=False)
    J = {
        "clean8k": joblib.load(f"{B}/models/ear3/clue_groups_clean.joblib"),
        "phone_good": {
            **joblib.load(f"{B}/models/ear3/clue_groups.joblib"),
            "all": joblib.load(f"{B}/models/ear3/clue_forest.joblib")["model"],
        },
    }
    J["phone_bad"] = J["phone_good"]
    for g, C in [*G.items(), ("all", ALL)]:
        e = {
            k: vs.curves(
                d.label.values, J[k][g].predict_proba(d[C].fillna(J[k]["fill"][C]).values)[:, 1], WW[k]
            )
            for k, d in sets.items()
        }
        ph = (e["phone_good"] + e["phone_bad"]) / 2
        gro.append(
            dict(
                group=g,
                clues=len(C),
                **{f"{k}": f3.show(v) for k, v in e.items()},
                phone=f3.show(ph),
                rise=f3.show(ph - e["clean8k"]),
            )
        )
    Q = pd.DataFrame(gro)
    Q.to_csv(f"{f3.OUT}/groups_and_phone.csv", index=False)
    print(Q.to_string(index=False))
    print(
        D[["clue", "group", "more_means", "clean8k", "phone_good", "phone_bad", "phone_bad_high"]]
        .head(25)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
