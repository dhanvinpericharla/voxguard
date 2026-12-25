"""Checks a trained ear on people and systems it never learned from (raw/v3/win/val and dev).
usage: python eval3.py checkpoint.pt [share of the training: 1 = as trained, 0.7 = 70% trained + 30% original upper layers ...]     writes raw/v3/win/scores_<name>.npz
"""

import sys, os, copy, numpy as np, torch

sys.path.insert(0, "/voxguard/lab")
import tune, ear3

f = sys.argv[1]
shares = [float(a) for a in sys.argv[2:]] or [1.0]
c = torch.load(f, map_location="cpu")
ear = ear3.load(c["top"])
first = {k: v.clone() for k, v in tune.Judge(ear, c["top"]).state_dict().items() if k.startswith("L.")}
V, U = tune.Data("val"), tune.Data("dev")
for a in shares:
    net = tune.Judge(ear, c["top"])
    net.load_state_dict({k: (a * v + (1 - a) * first[k] if k in first else v) for k, v in c["net"].items()})
    v, u = tune.scores(net, V), tune.scores(net, U)
    new = V.m.source.isin(set(U.m.source)).values
    keep = ~new
    print(f"\n==== {os.path.basename(f)}, share {a}, step {c['step']}")
    tune.report(V.m[keep], v[keep], "new people, known systems")
    tune.report(U.m, u, "new people, new systems (only true for rounds that left these sources out)")
    tune.report(V.m[new], v[new], "people of the left-out sources whom no round ever hears")
    np.savez(f"{tune.W}/scores_{os.path.basename(f)[:-3]}_{a}.npz", val=v, dev=u)
