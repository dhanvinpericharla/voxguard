"""Step 4, improvement round 6. More real people for the TRAINING group: 106 volunteers from three other parts of LibriSpeech (dev-clean, dev-other, test-other; CC BY 4.0,
recordings from LibriVox, public domain). "Other" are the parts with weaker microphones and more room sound. The names of the parts have nothing to do with our own groups.
None of these people is in our dataset, so nobody changes groups. Files come from two public mirrors; every file was compared with a second, independent mirror (same fingerprint).
About half of the new recordings also get an AI twin: the same recording re-made by a sound generator (as in c6). So the new recordings cannot be told apart by their source.
usage: python c8_more_people.py        writes more/people.csv, more/plan3.csv and more/raw/Q_*.wav (safe to start again)
"""

import os, sys, re, glob, time, subprocess, numpy as np, pandas as pd, soundfile as sf

sys.path.insert(0, "/voxguard/step4")
import c6_remake_more as c6
from c1_more_voices import B, S, RAW

M = f"{B}/raw/libri-more"
WHERE = {
    "dev-clean": "RaffiSatamyan_VAD",
    "dev-other": "RaffiSatamyan_VAD",
    "test-other": "MichalPysik_KNN_project",
}
KINDS = ("re_hifigan2", "re_hifigan3", "re_vocos22", "re_vocos24")


def plan():
    sex = {
        q[0].strip(): q[1].strip()
        for q in (
            l.split("|")
            for l in open(
                (
                    f"{B}/raw/LibriSpeech/LibriSpeech/SPEAKERS.TXT"
                    if os.path.isdir(f"{B}/raw/LibriSpeech/LibriSpeech")
                    else f"{B}/raw/LibriSpeech/SPEAKERS.TXT"
                ),
                encoding="utf8",
            )
            if not l.startswith(";")
        )
    }
    known = {
        str(p).lstrip("L")
        for p in pd.read_csv(f"{B}/package/VoxGuard_Step4_Package/data/clues_all_clips.csv", low_memory=False)
        .person_group.astype(str)
        .unique()
    }
    g = np.random.default_rng(403)
    rows = []
    for part, repo in WHERE.items():
        T = {}
        for f in sorted(glob.glob(f"{M}/{repo}/**/{part}/*/*/*.trans.txt", recursive=True)):
            for l in open(f, encoding="utf8"):
                u, x = l.rstrip("\n").split(" ", 1)
                T.setdefault(u.split("-")[0], []).append((u, x, f"{os.path.dirname(f)}/{u}.flac"))
        for p, L in sorted(T.items()):
            assert p not in known, p
            L = [q for q in L if 24 <= len(q[1].split()) <= 55]
            ix = g.permutation(len(L))
            n, per = 0, {}
            for i in ix:
                u, x, f = L[i]
                ch = u.split("-")[1]
                if per.get(ch, 0) >= 4 or n >= 8:
                    continue
                per[ch] = per.get(ch, 0) + 1
                n += 1
                rows.append(
                    dict(
                        id=f"R_P_{u}",
                        person="L" + p,
                        sex=sex[p],
                        part=part,
                        split="train",
                        text=x.capitalize() + ".",
                        path=f,
                        seed=int(g.integers(1 << 30)),
                    )
                )
    p = pd.DataFrame(rows)
    p.to_csv(f"{S}/more/people.csv", index=False)
    t = p.sample(frac=0.45, random_state=403)
    q = pd.DataFrame(
        [
            dict(
                id=f"Q_{KINDS[i % 4]}_{i:05d}",
                system=KINDS[i % 4],
                split="train",
                text_from=r.id,
                person=r.person,
                sex=r.sex,
                source=r.path,
                seed=r.seed,
            )
            for i, r in enumerate(t.itertuples())
        ]
    )
    q.to_csv(f"{S}/more/plan3.csv", index=False)
    print(
        p.groupby("part").agg(people=("person", "nunique"), clips=("id", "size")).to_string(),
        "| women",
        p[p.sex == "F"].person.nunique(),
        "| AI twins",
        len(q),
        flush=True,
    )


def fetch():
    p = pd.read_csv(f"{S}/more/people.csv")
    for repo in sorted(set(WHERE.values())):
        d = f"{M}/{repo}"
        L = [os.path.relpath(f, d) for f in p.path if f.startswith(d + "/") and not os.path.exists(f)]
        for i in range(0, len(L), 100):
            subprocess.run(
                ["git", "-c", "gc.auto=0", "checkout", "-q", "HEAD", "--", *L[i : i + 100]], cwd=d, check=True
            )
    print("files here:", sum(os.path.exists(f) for f in p.path), "of", len(p), flush=True)


if __name__ == "__main__":
    if not os.path.exists(f"{S}/more/people.csv"):
        plan()
    fetch()
    t0, done, p = time.time(), 0, pd.read_csv(f"{S}/more/plan3.csv")
    for q in p.itertuples():
        o = f"{RAW}/{q.id}.wav"
        if os.path.exists(o):
            continue
        x, sr = sf.read(q.source)
        n = int(7 * sr)
        a = np.random.default_rng(int(q.seed)).integers(max(1, len(x) - n))
        y, sr = c6.remake(q.system, x[a : a + n], sr)
        sf.write(o, y / max(1.0, float(np.abs(y).max()) / 0.97), sr, subtype="PCM_16")
        done += 1
        if done % 50 == 0:
            print(done, len(p), round((time.time() - t0) / done, 2), "s each", flush=True)
    print("DONE", done, round((time.time() - t0) / 60, 1), "min", flush=True)
