"""Does the live page on a real computer give the same answers as our tests?
The recordings of parity3.py go through the public page in a normal browser, on that computer's own graphics chip.
usage: python live_check.py make            writes the recordings as small packs into mac_check/
       (then live_check.js runs in the page and prints the answers, which go into mac_check/answers.txt)
       python live_check.py compare         writes results3/live_page_on_a_mac.csv
       With "4" as the last word it does the same for version 4: folder mac_check4/, sounds of parity4.py, results4/live_page_on_a_mac.csv.
"""

import os, re, struct, sys
import numpy as np, pandas as pd

B = "/voxguard"
FOUR = sys.argv[-1] == "4"
OUT, RES = (f"{B}/mac_check4", f"{B}/results4") if FOUR else (f"{B}/mac_check", f"{B}/results3")
PACK = 3_600_000  # the browser takes 3.8 MB at a time
WORDS = dict(r="real", f="fake", u="unsure", x="too_short")
par = pd.read_csv(f"{RES}/parity.csv")


def make():
    import soundfile as sf

    os.environ.setdefault("NOISE_DIR", f"{B}/raw/ms-snsd/" + ("noise_test" if FOUR else "noise_train"))
    sys.path.insert(0, f"{B}/lab")
    from listen3 import sound

    os.makedirs(OUT, exist_ok=True)
    jobs = pd.read_csv(
        f"{B}/raw/v3/{'test4' if FOUR else 'test'}_jobs.csv", dtype={"start": str, "length": str}
    ).drop_duplicates(["id", "kind"])
    q = par.merge(jobs[["id", "kind", "file", "start", "length"]], on=["id", "kind"], how="left")
    packs, size = [[]], 0
    for nr, r in enumerate(q.itertuples()):
        y, _ = sound(dict(id=r.id, kind=r.kind, file=r.file, start=r.start, length=r.length))
        path = f"{OUT}/{nr:04d}.flac"
        sf.write(path, np.clip(np.asarray(y, "float32"), -1, 1), 16000, subtype="PCM_16")
        b = open(path, "rb").read()
        if size + len(b) > PACK:
            packs.append([])
            size = 0
        packs[-1].append((nr, b))
        size += len(b)
    for i, p in enumerate(packs):  # number of sounds, number of the first one, all sizes, all sounds
        with open(f"{OUT}/pack{i}.bin", "wb") as o:
            o.write(
                struct.pack("<II", len(p), p[0][0])
                + b"".join(struct.pack("<I", len(b)) for _, b in p)
                + b"".join(b for _, b in p)
            )
    print(len(q), "sounds in", len(packs), "packs")


def compare():
    rows = [
        re.fullmatch(r"(\d+)([rfux])([a-z_]+|[\d.]+),(\d+)", t).groups()
        for t in open(f"{OUT}/answers.txt").read().split()
    ]
    m = pd.DataFrame(
        [(int(nr), WORDS[w], np.nan if w == "x" else float(p), int(ms)) for nr, w, p, ms in rows],
        columns=["nr", "mac", "mac_p", "mac_ms"],
    ).set_index("nr")
    t = par.join(m)
    assert t.mac.notna().all() and len(m) == len(par)
    t.to_csv(f"{RES}/live_page_on_a_mac.csv", index=False)
    ok = t.mac_p.notna() & t.website_p.notna()
    gap = 100 * (t.mac_p - t.website_p).abs()[ok]
    print(
        "answers",
        ok.sum(),
        "| same word as the website on a processor",
        (t.mac == t.website)[ok].sum(),
        "| largest difference",
        round(gap.max(), 1),
    )
    print(
        "same word as the test program",
        (t.mac == t.test_program)[ok].sum(),
        "| milliseconds: middle",
        t.mac_ms[ok].median(),
        "longest",
        t.mac_ms[ok].max(),
    )


if __name__ == "__main__":
    dict(make=make, compare=compare)[sys.argv[1]]()
