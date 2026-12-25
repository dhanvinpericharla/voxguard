"""Step 4, part 1. Cut every clip into the pieces that the website will see, and store the samples for the measuring engine.

Rule for cutting (the website uses the same one): pieces of 10 seconds. A leftover of 4 seconds or more is its own piece, a shorter one joins the piece before it.
Extra cuts, never mixed up with the pieces: one random cut of 4 to 10 s from every long TRAINING clip (practice with short recordings) and the
middle 4 seconds of every long validation and test clip (to see what short recordings cost). The same cut is used for a real clip and its AI twins.
"""

import os, json, hashlib, numpy as np, soundfile as sf

B = "/voxguard"
S = f"{B}/step4"
D = f"{B}/package/VoxGuard_Step4_Package/data"


def pieces(dur, size=10.0, least=4.0):
    n = int(dur // size)
    if n == 0:
        return [(0.0, dur)]
    cut = [(i * size, (i + 1) * size) for i in range(n)]
    if dur - n * size >= least:
        cut.append((n * size, dur))
    else:
        cut[-1] = (cut[-1][0], dur)
    return cut


def main():
    import pandas as pd

    os.makedirs(f"{S}/samples", exist_ok=True)
    t = pd.read_csv(f"{D}/clues_all_clips.csv", low_memory=False)
    m = pd.read_csv(f"{D}/clip_manifest.csv", low_memory=False).set_index("clip_id")
    clips = t[t.version.isin(["clean", "real_call"])].drop_duplicates("clip_id")
    J = {v: [] for v in ("clean", "phone_ideal", "phone_rough", "real_call")}
    for v in J:
        off, disk = 0, "phone_real" if v == "phone_rough" else v
        with open(f"{S}/samples/{v}.i16", "wb") as fh:
            for c in clips.itertuples():
                if (v == "real_call") != (c.clip_type == "real_call"):
                    continue
                x, sr = sf.read(
                    f"{B}/audio/{disk}/{c.clip_id}.{'flac' if v in ('clean', 'real_call') else 'wav'}",
                    dtype="int16",
                )
                full = len(x) / sr
                cut = [(f"p{i}", a, b) for i, (a, b) in enumerate(pieces(c.duration_s))]
                g = np.random.default_rng(
                    int.from_bytes(
                        hashlib.sha256(
                            (
                                "cut|"
                                + str(
                                    c.text_from if isinstance(c.text_from, str) and c.text_from else c.clip_id
                                )
                            ).encode()
                        ).digest()[:8],
                        "little",
                    )
                )
                if c.clip_type == "passage" and c.duration_s >= 5:
                    if c.split == "train":
                        w = g.uniform(4, min(10, c.duration_s))
                        a = g.random() * (c.duration_s - w)
                        cut.append(("x0", a, a + w))
                    else:
                        a = (c.duration_s - 4) / 2
                        cut.append(("s4", a, a + 4))
                for name, a, b in cut:
                    b = full if name[0] == "p" and b == c.duration_s else min(b, full)
                    i, j = int(a * sr), min(len(x), int(round(b * sr)))
                    if j - i < sr:
                        continue
                    x[i:j].astype("<i2").tofile(fh)
                    J[v].append([c.clip_id, name, off, j - i, sr])
                    off += j - i
        print(v, len(J[v]), "pieces", round(sum(q[3] / q[4] for q in J[v]) / 3600, 2), "h", flush=True)
    json.dump(J, open(f"{S}/samples/index.json", "w"))


if __name__ == "__main__":
    main()
