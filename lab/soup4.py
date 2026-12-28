"""Is a mixture of the old and the new ear better with unknown voices than the new ear alone? All numbers of the network are averaged ("weight averaging", Wortsman and others 2022).
usage: python soup4.py old.pt new.pt share [share ...]        share = how much of the new ear, for example 0.5 0.75 1
Checks pieces from the collections that round 1 never practiced with, and from unheard voices of known collections.
"""

import sys, numpy as np, pandas as pd, torch

sys.path.insert(0, "/voxguard/lab")
import ear3, dev4, tune4 as t


def main():
    old, new = [torch.load(f, map_location="cpu")["net"] for f in sys.argv[1:3]]
    ear = ear3.load(8)
    net = t.Judge(ear, 8)
    D = t.Data4(["train", "new4", "change4"])
    V = t.Data4(["val4"])
    m = D.m
    out = (m.source.isin(dev4.LEFT_AI + dev4.LEFT_REAL) | m.person.isin(dev4.LEFT_PERSON)).values
    g = np.random.default_rng(0)
    iu = np.sort(g.permutation(np.where(out)[0])[:1300])
    iv = np.sort(g.permutation(len(V.m))[:900])
    rows = []
    for a in map(float, sys.argv[3:]):
        net.load_state_dict({k: old[k] * (1 - a) + new[k] * a for k in new})
        for name, X, i in (("unknown collections", D, iu), ("unknown voices", V, iv)):
            s = t.scores(net, X, i)
            q = X.m.iloc[i].assign(s=s[i])
            u = np.where(q.label == 1, np.where(q.source == "bench_paid_copy", q.person, q.source), q.source)
            q["w"] = 1 / pd.Series(u, index=q.index).map(pd.Series(u).value_counts())
            y = q.label.values
            r = q[(q.label == 0) & (q.source != "fs_allison")].sort_values("s", ascending=False)
            lim = r.s.values[np.searchsorted((r.w / r.w.sum()).cumsum().values, 0.05)]
            c = q[q.label == 1]
            copy = c.family.str.contains("cop") | (c.source == "clone_cartesia_natsec")
            av = lambda z: round(100 * float(np.average(z.s > lim, weights=z.w)), 1) if len(z) else None
            rows.append(
                dict(
                    share_of_new=a,
                    check=name,
                    error=round(t.eer(q.s.values, y, q.w.values), 2),
                    error_without_Allison=round(
                        t.eer(*[z[(q.source != "fs_allison").values] for z in (q.s.values, y, q.w.values)]), 2
                    ),
                    caught_at_5=av(c),
                    copies_at_5=av(c[copy]),
                    ready_made_at_5=av(c[~copy]),
                    limit=round(float(lim), 2),
                )
            )
            print(rows[-1], flush=True)
    print(pd.DataFrame(rows).sort_values(["check", "share_of_new"]).to_string(index=False))


if __name__ == "__main__":
    main()
