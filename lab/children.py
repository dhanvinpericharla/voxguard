"""An extra look, made AFTER the test: does VoxGuard treat the voices of children and teenagers fairly?
The collection of English learners (SpeechOcean762) publishes the age of every speaker. This program sorts the answers of the sealed test by age. It scores nothing again.
usage: python children.py        needs raw/v3/ocean_ages/ (the files spk2age of the collection's repository); writes results3/children.csv
"""

import numpy as np, pandas as pd

B = "/voxguard"
KINDS = ["clean", "file", "mic", "replay", "phone_good", "phone_bad"]
ages = pd.concat(
    pd.read_csv(
        f"{B}/raw/v3/ocean_ages/{s}_spk2age",
        sep=r"\s+",
        header=None,
        names=["speaker", "age"],
        dtype={"speaker": str},
    )
    for s in ("train", "test")
).drop_duplicates("speaker")
d = pd.read_csv(f"{B}/results3/every_recording.csv", low_memory=False)
d = d[d.source == "ocean762"].copy()
d["speaker"] = d.person.str.extract(r"SPEAKER(\d+)")[0].str.lstrip("0")
ages["speaker"] = ages.speaker.str.lstrip("0")
d = d.merge(ages, on="speaker", how="left")
assert d.age.notna().all(), "a speaker without an age"
young = d.age <= 17
d["age_group"] = np.where(
    young,
    f"{d.age[young].min()} to {d.age[young].max()} years",
    f"{d.age[~young].min()} to {d.age[~young].max()} years",
)
count = lambda word: lambda w: int((w == word).sum())
t = (
    d.groupby(["age_group", "kind"])
    .agg(
        recordings=("word", "size"),
        people=("person", "nunique"),
        real=("word", count("real")),
        unsure=("word", count("unsure")),
        fake=("word", count("fake")),
        average_chance_of_ai=("p", lambda v: round(100 * v.mean(), 1)),
    )
    .reset_index()
    .rename(columns={"kind": "sound"})
)
t["sound"] = pd.Categorical(t.sound, KINDS, ordered=True)
t = t.sort_values(["age_group", "sound"])
t.to_csv(f"{B}/results3/children.csv", index=False)
print(t.to_string(index=False))
print("people:", d.groupby("age_group").person.nunique().to_dict())
