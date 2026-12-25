"""Quick look: the same question for clean, full-sound recordings."""

import sys, json, numpy as np, pandas as pd

sys.path.insert(0, "/voxguard/step4")
import f3_compare as f
from f3_compare import *

t = pd.DataFrame(
    json.load(open(f"{S}/listen_clean_rows.json")),
    columns=["clip", "piece", "version", "off", "len", "label", "system", "person", "split", "sex"],
)
te = (t.split != "train").to_numpy()
for name in sys.argv[1:]:
    R = load(name)
    for L in range(R.shape[1]):
        F, r = R[:, L].reshape(len(R), -1), {}
        for o in SY + [None]:
            k = ~te & (t.system != o).to_numpy()
            m = make_pipeline(StandardScaler(), LogisticRegression(C=0.003, max_iter=400))
            m.fit(
                F[k],
                t.label[k],
                logisticregression__sample_weight=w(t.label[k].to_numpy(), t.system[k].to_numpy()),
            )
            p = m.decision_function(F)
            for z in ([o] if o else SY):
                q = te & t.system.isin(["human", z]).to_numpy()
                r["unheard" if o else "known", z] = round(eer(t.label[q], p[q]), 1)
        print(name, "layer", L, {f"{a} {b}": v for (a, b), v in r.items()}, flush=True)
