"""The list of sounds for the sealed test of experiment 3. Frozen before the test. This program reads only names and lengths, never a sound.
usage: python jobs4.py          writes raw/v3/test4_jobs.csv
AI voices: at most 16 recordings of every collection and at most 4 of one voice; from the public benchmark at most 4 of every website or program, and only the two sentences that VoxGuard never practiced with; at most 24 of the two other sets of copies.
Real people: at most 160 people of Common Voice, 60 people who say digits, 20 recordings of each of the 2 Dendi speakers, 15 of each of the 4 announcers and 8 of each voice actor of the open game.
Which recordings: drawn from their names, not by us. Every one is heard in five ways, always the same 8 seconds.
"""

import sys, numpy as np, pandas as pd

sys.path.insert(0, "/voxguard/lab")
import ways, same_text4, sources4 as S

B = "/voxguard"
R = f"{B}/raw/v3"
WAYS = ["clean", "replay", "noisy", "phone_good", "phone_bad"]
COPIES = ["locked_paid_copy", "locked_open_copy", "copy_varyvoda", "copies_thales"]
NEW = ["voxtral_dreamcut", "seed_frametell", "seed_vlog", "locked_paid"]
OPEN = ["locked_open"]
BENCH = [s for s in S.TEST_AI if s.startswith("locked_")]
REAL = {
    "cv_official": "Common Voice",
    "cv_mini": "Common Voice",
    "cv_thales": "Common Voice",
    "digits_mnist": "people saying digits",
    "dendi": "speakers of Dendi",
    "fs_callie": "telephone announcers",
    "fs_june": "telephone announcers",
    "fs_vika": "telephone announcers",
    "fs_jakob": "telephone announcers",
    "game_0ad": "voice actors of a game",
}
PER_PERSON = {"cv_official": 1, "cv_mini": 1, "cv_thales": 1, "digits_mnist": 1, "dendi": 20, "game_0ad": 8}


def part(s):
    return (
        "real people"
        if s in REAL
        else (
            "copies"
            if s in COPIES
            else (
                "unknown services" if s in NEW else "unknown open programs" if s in OPEN else "known services"
            )
        )
    )


def main():
    m = pd.read_csv(f"{R}/master4.csv", low_memory=False)
    m = m[m.split == "test"].copy()
    assert set(m.source) <= set(S.TEST_AI) | set(REAL), set(m.source) - set(S.TEST_AI) - set(REAL)
    m["order"] = [ways.seed_of("test4|" + i) for i in m.id]
    m = m.sort_values("order")
    m["unit"] = np.where(
        m.source.isin(BENCH),
        m.source + "|" + m.person.astype(str).str.split(":").str[-1],
        m.source.map(lambda s: REAL.get(s, s)),
    )
    nth = lambda q, c: q.groupby(c).cumcount()
    a = m[m.label == 1]
    bench = a[a.source.isin(BENCH)]
    bench = bench[bench.path.map(same_text4.sentence).isin(same_text4.HELD)]
    bench = bench[nth(bench, "unit") < 4]
    rest = a[~a.source.isin(BENCH)]
    rest = rest[nth(rest, "person") < 4]
    rest = rest[nth(rest, "source") < rest.source.map(lambda s: 24 if s in COPIES else 16)]
    h = m[m.label == 0]
    h = h[nth(h, "person") < h.source.map(lambda s: PER_PERSON.get(s, 15))]
    cv = h.unit == "Common Voice"
    h = pd.concat([h[~cv], h[cv].head(160)])
    q = pd.concat([bench, rest, h])
    q["part"] = q.source.map(part)
    q["start"] = [round((ways.seed_of("spot4|" + i) % 1000) / 1000, 3) for i in q.id]
    q["length"] = 8
    J = pd.concat([q.assign(kind=k) for k in WAYS]).sample(frac=1, random_state=9)[
        [
            "id",
            "file",
            "kind",
            "start",
            "length",
            "label",
            "unit",
            "part",
            "system",
            "family",
            "source",
            "person",
            "lang",
        ]
    ]
    J.to_csv(f"{R}/test4_jobs.csv", index=False)
    print(len(q), "recordings,", len(J), "sounds")
    print(
        q.groupby(["label", "part"])
        .agg(recordings=("id", "size"), units=("unit", "nunique"), voices=("person", "nunique"))
        .to_string()
    )
    print(
        q.groupby(["label", "source"])
        .agg(recordings=("id", "size"), voices=("person", "nunique"))
        .T.to_string()
    )


if __name__ == "__main__":
    main()
