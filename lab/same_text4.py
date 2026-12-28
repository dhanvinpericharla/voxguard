"""The public benchmark lets every website and program say the same six sentences (p1 to p6). If VoxGuard practiced with a sentence, it might recognize the sentence and not the machine.
So two of the six sentences (p4 in English and p6 in another language) are kept out of the practice, and only these two are used in the checks and in the sealed test.
"""

import re, pandas as pd

R = "/voxguard/raw/v3"
HELD = ("p4", "p6")
BENCH = (
    "bench_open",
    "bench_open_copy",
    "bench_paid",
    "bench_paid_copy",
    "locked_open",
    "locked_open_copy",
    "locked_paid",
    "locked_paid_copy",
)


def sentence(path):
    m = re.search(r"(?:^|[/_])(p[1-6])(?:_t\d+)?\.", str(path))
    return m.group(1) if m else ""


def not_for_practice():
    """Benchmark recordings of the practice group that say one of the two sentences."""
    m = pd.read_csv(f"{R}/master4.csv", usecols=["id", "source", "path"], low_memory=False)
    m = m[m.source.isin(BENCH)]
    return set(m.id[m.path.map(sentence).isin(HELD)])


if __name__ == "__main__":
    m = pd.read_csv(f"{R}/master4.csv", usecols=["id", "source", "path"], low_memory=False)
    m = m[m.source.isin(BENCH)]
    m["says"] = m.path.map(sentence)
    print(m.groupby(["source", "says"]).size().unstack(fill_value=0))
    print(len(not_for_practice()), "recordings with a held-back sentence")
