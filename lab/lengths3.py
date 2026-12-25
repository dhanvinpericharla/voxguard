"""Does a longer call give a better answer?  4, 10 and 30 seconds of the same calls, with the frozen judges.      usage: python lengths3.py      writes results3/lengths.csv, lengths_every_recording.csv"""

import sys, json, joblib, numpy as np, pandas as pd

sys.path.insert(0, "/voxguard/lab")
OUTNAME = sys.argv[1] if len(sys.argv) > 1 else "test"
sys.argv = [sys.argv[0], OUTNAME]
import final3 as f3, vg_stats as vs
from clue_judges import B, R, ALL


def main():
    R = __import__("os").environ.get("LONG_DIR", "/voxguard/raw/v3")  # another folder only for the rehearsal
    M = json.load(open(f"{B}/site3/models/voxguard.json"))
    F = joblib.load(f"{B}/models/ear3/clue_forest.joblib")
    D = pd.concat(
        [pd.read_csv(f, dtype={"piece": str}) for f in sorted(__import__("glob").glob(f"{R}/long_[0-9].csv"))]
    )
    J = pd.read_csv(f"{R}/long.csv")
    m, c = M["mix"], M["calibrate"]
    D["forest"] = f3.lo(F["model"].predict_proba(D[ALL].fillna(F["fill"][ALL]).values)[:, 1])
    D["value"] = m["share"] * (m["forest"][0] * D.forest + m["forest"][1]) + (1 - m["share"]) * (
        m["ear"][0] * D.ear + m["ear"][1]
    )
    P = D.pivot_table(index=["id", "kind"], columns="piece", values="value").reset_index()
    P["4 seconds"], P["10 seconds"], P["30 seconds"] = P["4"], P["10a"], P[["10a", "10b", "10c"]].mean(axis=1)
    P = P.dropna(subset=["4 seconds", "10 seconds", "30 seconds"]).merge(
        J.drop(columns=[k for k in ("kind", "file", "start", "length") if k in J]), on="id"
    )
    L = ["4 seconds", "10 seconds", "30 seconds"]
    T, H = [], {}
    for k in ("clean", "phone_good", "phone_bad"):
        d = P[P.kind == k].reset_index(drop=True)
        w = f3.W(d)
        y = d.label.values
        for l in L:
            H[k, l] = vs.curves(y, d[l].values, w)
            p = f3.sg(c["a"] * d[l].values + c["b"])
            g = w[0]
            T.append(
                dict(
                    sound=k,
                    length=l,
                    **f3.span(H[k, l]),
                    false_alarms=round(100 * float((g * (y == 0) * (p >= M["limits"]["fake"])).sum()), 1),
                    real_not_sure=round(
                        100
                        * float((g * (y == 0) * (p < M["limits"]["fake"]) * (p > M["limits"]["real"])).sum()),
                        1,
                    ),
                    caught=round(100 * float((g * (y == 1) * (p >= M["limits"]["fake"])).sum()), 1),
                    missed=round(100 * float((g * (y == 1) * (p <= M["limits"]["real"])).sum()), 1),
                    real=int((y == 0).sum()),
                    people=int(d.person[y == 0].nunique()),
                    ai=int((y == 1).sum()),
                    systems=int(d.system[y == 1].nunique()),
                )
            )
        for a, b in ((L[0], L[1]), (L[1], L[2]), (L[0], L[2])):
            T.append(dict(sound=k, length=f"{a} minus {b}", **f3.span(H[k, a] - H[k, b])))
    for l in L:
        ph = (H["phone_good", l] + H["phone_bad", l]) / 2
        T.append(dict(sound="phone, average", length=l, **f3.span(ph)))
    for a, b in ((L[0], L[1]), (L[1], L[2]), (L[0], L[2])):
        T.append(
            dict(
                sound="phone, average",
                length=f"{a} minus {b}",
                **f3.span(
                    (H["phone_good", a] + H["phone_bad", a]) / 2
                    - (H["phone_good", b] + H["phone_bad", b]) / 2
                ),
            )
        )
    T = pd.DataFrame(T)
    T.to_csv(f"{f3.OUT}/lengths.csv", index=False)
    P[["id", "kind", "label", "system", "source", "person", *L]].round(4).to_csv(
        f"{f3.OUT}/lengths_every_recording.csv", index=False
    )
    print(T.to_string(index=False))


if __name__ == "__main__":
    main()
