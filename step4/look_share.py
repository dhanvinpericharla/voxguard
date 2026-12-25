"""How much may the clue judge count? Errors of the two judges together for many shares (validation people only)."""

import sys, numpy as np, pandas as pd

sys.path.insert(0, "/voxguard/step4")
import g1_app_model as g
from g2_clue_judge import Judge


def main(name, forest=None):
    un = {s: f"{name}_no_{s}" for s in g.BASE}
    known, U, _ = g.gather(name, un)
    known = known[
        (known.split == "val")
        & (known.seconds >= 4)
        & known.ai_system.isin(["human", *g.BASE])
        & known.tree.notna()
    ]
    U = U[(U.seconds >= 4) & U.tree.notna()]
    rows = []
    for title, q in (("unheard", U), ("known", known)):
        for v in g.VERSIONS:
            for s in g.BASE:
                z = q[
                    (q.version == v) & q.ai_system.isin(["human", s]) & ((q.out == s) if "out" in q else True)
                ]
                r = dict(rounds=title, version=v, system=s)
                for a in (0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.5, 1):
                    r[a] = g.eer(
                        z.assign(
                            b=a * (z.tree - z.tree.mean()) / z.tree.std()
                            + (1 - a) * (z.ear - z.ear.mean()) / z.ear.std()
                        ),
                        "b",
                    )
                rows.append(r)
    T = pd.DataFrame(rows)
    print(T.groupby("rounds").mean(numeric_only=True).round(2).to_string())
    print(T[T.rounds == "unheard"].set_index(["system", "version"])[0].unstack().round(1).to_string())
    print(T[T.rounds == "known"].set_index(["system", "version"])[0].unstack().round(1).to_string())


main(sys.argv[1])
