"""The candidates of the plan for the software, side by side: All clues, Spectrogram and the average of both. One AI system is left out of training; phone error on validation people.
Two rounds only (ZipVoice, kNN-VC), because the spectrogram networks of the other two rounds were not trained.
"""

import sys, numpy as np, pandas as pd

sys.path.insert(0, "/voxguard/step4")
import b3_forests as b

t = b.table(["train", "val"])
t = t[t.piece.str.startswith("p")]
out = []
for s in ("zipvoice", "knnvc"):
    tr = t[(t.split == "train") & (t.ai_system != s)]
    va = t[(t.split == "val") & t.ai_system.isin(["human", s])].copy()
    va["clues"] = b.Forest(b.SETS["all"], 30, 0.15).fit(tr).score(va)
    n = pd.read_csv(f"{b.S}/nets/loso_a1_{s}.val.csv")
    n = n[n.piece.str.startswith("p")]
    q = va.merge(n[["clip_id", "piece", "version", "logit"]], on=["clip_id", "piece", "version"])
    q["clues"] = np.log(q.clues / (1 - q.clues))
    r = q.groupby(["version", "clip_id", "ai_system"], as_index=False).agg(
        label=("label", "first"),
        clues=("clues", "mean"),
        net=("logit", "mean"),
        seconds=("duration_s", "sum"),
    )
    r = r[r.seconds >= 5]
    r["both"] = (r.clues - r.clues.mean()) / r.clues.std() + (r.net - r.net.mean()) / r.net.std()
    for v in b.PHONE:
        z = r[r.version == v]
        out.append(
            dict(system=s, version=v, n=len(z), **{k: b.eer(z.label, z[k]) for k in ("clues", "net", "both")})
        )
o = pd.DataFrame(out)
print(o.round(1).to_string())
print(o[["clues", "net", "both"]].mean().round(1).to_dict())
