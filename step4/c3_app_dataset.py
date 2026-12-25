"""Step 4, for the software's own model: every TRAINING and VALIDATION sound exactly as the website will see it (vg_app.chain).
Three ways a sound can reach the website:  ideal = a good recording,  rough = a damaged phone call (Step 2),  laptop = heard by a laptop microphone in a room.
Sources: base (the clips of Steps 1-3), more (extra AI voices, c1, c2 and c9, without re-made speech), people (106 more real people, c8), calls (the 29 real callers that may
be looked at during the work; never used for training). For more and people only the two phone-type versions are made.
Test people and the three hold-out AI systems are not touched. A real clip and its AI twins get the same damage and the same room.
usage: python c3_app_dataset.py base|more|more5|people|calls worker n_workers      writes app/<source>_<worker>.i16 and .json, rows [clip_id, piece, version, offset, length, label, system, person, split, sex]
"""

import sys, os, re, glob, json, time, numpy as np, pandas as pd, soundfile as sf, soxr

sys.path.insert(0, "/voxguard/step4")
import vg_app as va, vg_phone as vp

B = "/voxguard"
S = f"{B}/step4"
src, k, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
os.makedirs(f"{S}/app", exist_ok=True)
KIND = r"/(AirConditioner|AirportAnnouncements|Babble|CopyMachine|Munching|NeighborSpeaking|Neighbor|ShuttingDoor|SqueakyChair|Typing|VacuumCleaner|WasherDryer)_\d+\.wav$"
NZ = sorted(f for f in glob.glob(f"{B}/raw/ms-snsd/noise_train/*.wav") if re.search(KIND, f))
cache = {}


def noise(f, rate):
    if (f, rate) not in cache:
        z, s = sf.read(f)
        z = z if z.ndim == 1 else z[:, 0]
        cache[f, rate] = z if s == rate else soxr.resample(z, s, rate)
    return cache[f, rate]


m = pd.read_csv(f"{B}/package/VoxGuard_Step4_Package/data/clip_manifest.csv", low_memory=False)
t = pd.read_csv(f"{B}/package/VoxGuard_Step4_Package/data/clues_all_clips.csv", low_memory=False)
if src == "base":
    c = t[(t.version == "clean") & t.split.isin(["train", "val"]) & (t.system_role != "hold_out")]
    assert not set(c.ai_system.dropna()) & {"pocket", "kokoro", "kitten"}
    L = [
        dict(
            id=r.clip_id,
            group=r.text_from if isinstance(r.text_from, str) and r.text_from else r.clip_id,
            label=int(r.label),
            system=r.ai_system if r.label == 1 else "human",
            person=str(r.person_group),
            split=r.split,
            sex=r.sex,
        )
        for r in c.itertuples()
    ]
elif src in ("more", "more5"):
    p = pd.concat(
        [
            pd.read_csv(f"{S}/more/{f}.csv")
            for f in (("plan", "plan4_ok") if src == "more" else ("plan5_ok",))
            if os.path.exists(f"{S}/more/{f}.csv")
        ]
    )
    p = p[~p.system.str.startswith("re_")]
    who = t.drop_duplicates("clip_id").set_index("clip_id").person_group
    L = [
        dict(
            id=r.id,
            group=r.text_from,
            label=1,
            system=r.system,
            person=str(who[r.text_from]),
            split=r.split,
            sex=r.sex,
        )
        for r in p.itertuples()
        if os.path.exists(f"{S}/more/raw/{r.id}.wav")
    ]
elif src == "people":
    L = [
        dict(
            id=r.id,
            group=r.id,
            label=0,
            system="human",
            person=r.person,
            split="train",
            sex=r.sex,
            path=r.path,
        )
        for r in pd.read_csv(f"{S}/more/people.csv").itertuples()
    ]
else:
    c = t[t.version == "real_call"]
    people = sorted(c.person_group.astype(str).unique())
    g = np.random.default_rng(1224)
    g.shuffle(people)
    look = set(people[: len(people) // 2])
    json.dump(
        dict(look_now=sorted(look), only_at_the_end=sorted(set(people) - look)),
        open(f"{S}/real_call_people.json", "w"),
        indent=1,
    )
    L = [
        dict(
            id=r.clip_id,
            group=r.clip_id,
            label=0,
            system="real_call",
            person=str(r.person_group),
            split="call",
            sex=r.sex,
        )
        for r in c.itertuples()
        if str(r.person_group) in look
    ]
L = L[k::n]
rows, off, t0 = [], 0, time.time()
fh = open(f"{S}/app/{src}_{k}.i16", "wb")
for i, q in enumerate(L):
    if src == "calls":
        x, sr = sf.read(f"{B}/audio/real_call/{q['id']}.flac")
        V = {"call": (x, sr)}
    else:
        if src == "base":
            x, _ = sf.read(f"{B}/audio/clean/{q['id']}.flac")
            r, rr = sf.read(f"{B}/audio/phone_real/{q['id']}.wav")
        else:
            x, sr = sf.read(q.get("path") or f"{S}/more/raw/{q['id']}.wav")
            x = va.clean_up(x, sr, q["id"])
            if x is None or len(x) < 16000:
                print("no speech", q["id"], flush=True)
                continue
            s = vp.draw_settings(q["group"], NZ)
            r, _ = vp.phone_real(x, s, noise(s["noise"], 8000))
            rr = 8000
        V = {"ideal": (x, 16000), "rough": (r, rr)}
        if src == "base":
            s = va.laptop_settings(q["group"], NZ)
            V["laptop"] = (va.laptop(x, s, noise(s["noise"], 16000)), 16000)
    for v, (y, sr) in V.items():
        for j, z in enumerate(va.chain(y, sr, q["id"] + "|" + v)):
            np.round(z * 32768).clip(-32768, 32767).astype("<i2").tofile(fh)
            rows.append(
                [q["id"], f"p{j}", v, off, len(z), q["label"], q["system"], q["person"], q["split"], q["sex"]]
            )
            off += len(z)
    if (i + 1) % 250 == 0:
        print(src, i + 1, len(L), round((time.time() - t0) / (i + 1), 2), "s each", flush=True)
fh.close()
json.dump(rows, open(f"{S}/app/{src}_{k}.json", "w"))
print("DONE", src, len(L), "clips", len(rows), "pieces", round((time.time() - t0) / 60, 1), "min", flush=True)
