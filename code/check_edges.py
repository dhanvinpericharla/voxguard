"""Did trimming the ends of a clip remove a word? Compares what a speech recognizer hears before and after trimming, for real and AI clips alike."""

import sys, glob, pandas as pd, numpy as np

sys.path.insert(0, "/voxguard/code")
from vg_asr import norm, wer

T = "/voxguard/tables"
rd = (
    lambda g: pd.concat([pd.read_csv(f) for f in glob.glob(g)])
    .drop_duplicates("clip_id")
    .set_index("clip_id")
    .asr.fillna("")
)


def edges(r, h):
    """How many words of the text are missing at the very start, at the very end, and anywhere, in what was heard."""
    r, h = norm(r), norm(h)
    n, m = len(r), len(h)
    D = np.zeros((n + 1, m + 1), int)
    D[:, 0] = range(n + 1)
    D[0] = range(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] + (r[i - 1] != h[j - 1]))
    i, j, ops = n, m, []
    while i or j:
        if i and j and D[i, j] == D[i - 1, j - 1] + (r[i - 1] != h[j - 1]):
            ops.append("k" if r[i - 1] == h[j - 1] else "s")
            i -= 1
            j -= 1
        elif i and D[i, j] == D[i - 1, j] + 1:
            ops.append("d")
            i -= 1
        else:
            ops.append("i")
            j -= 1

    def run(seq):
        k = 0
        for o in seq:
            if o == "d":
                k += 1
            elif o != "i":
                break
        return k

    return run(ops[::-1]), run(ops), ops.count("d")


def table():
    aft = rd(f"{T}/_asr_clean_*.csv")
    bef = pd.concat([rd(f"{T}/_asr_real_*.csv"), rd(f"{T}/_asr_ai_*.csv")])
    bef = bef[~bef.index.duplicated()]
    ref = pd.concat(
        [
            pd.read_csv(f"{T}/real_selection.csv").set_index("clip_id").text,
            pd.read_csv(f"{T}/ai_plan.csv").set_index("clip_id").text,
        ]
    )
    rows = []
    for c in [c for c in aft.index if c in bef.index and c in ref.index]:
        b, a = edges(ref[c], bef[c]), edges(ref[c], aft[c])
        rows.append(
            dict(
                clip_id=c,
                wer_before=wer(ref[c], bef[c]),
                wer_after=wer(ref[c], aft[c]),
                lost_start=max(0, a[0] - b[0]),
                lost_end=max(0, a[1] - b[1]),
                missing=a[2],
                words=len(norm(ref[c])),
                text=ref[c],
                heard_before=bef[c],
                heard_after=aft[c],
            )
        )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    q = table()
    q.to_csv(f"{T}/edge_check.csv", index=False)
    q["ai"] = q.clip_id.str.startswith("A_")
    q["part"] = q.clip_id.str.split("_").str[1]
    print(
        q.groupby(["ai", "part"])
        .agg(
            n=("clip_id", "size"),
            before=("wer_before", "mean"),
            after=("wer_after", "mean"),
            over25_before=("wer_before", lambda x: (x > 0.25).sum()),
            over25_after=("wer_after", lambda x: (x > 0.25).sum()),
            lost_start=("lost_start", lambda x: (x > 0).sum()),
            lost_end=("lost_end", lambda x: (x > 0).sum()),
        )
        .round(3)
        .to_string()
    )
    z = q[(q.lost_start > 0) | (q.lost_end > 0)]
    print(len(z), "clips lost a word at an end")
    for r in z.head(25).itertuples():
        print(
            r.clip_id,
            r.lost_start,
            r.lost_end,
            "\n   TEXT  ",
            r.text,
            "\n   BEFORE",
            r.heard_before,
            "\n   AFTER ",
            r.heard_after,
        )
