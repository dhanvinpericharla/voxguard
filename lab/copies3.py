"""Machine-made copies of everyday recordings (training people only): the same words, the same person, the same room, but the sound itself is rebuilt by a neural sound generator.
So the program cannot learn "a cheap microphone means a real person". It has to find the traces of the generator.
usage: [TAG=copies4] python copies3.py onnx worker n | dac worker n      writes raw/v3/clips/copies3/*.flac and raw/v3/index/copies3_<part>.part.csv; python copies3.py join
"""

import sys, os, glob, time, numpy as np, pandas as pd, soundfile as sf

sys.path.insert(0, "/voxguard/lab")
B = "/voxguard"
R = f"{B}/raw/v3"
TAG = os.environ.get("TAG", "copies3")
O = f"{R}/clips/{TAG}"
os.makedirs(O, exist_ok=True)
KIND = (
    {
        "re_vocos24": 60,
        "re_vocos22": 50,
        "re_hifigan2": 30,
        "re_hifigan3": 30,
        "re_hifigan": 20,
        "re_world": 10,
    }
    if os.environ.get("TAG") == "copies4"
    else {
        "re_vocos24": 330,
        "re_vocos22": 270,
        "re_hifigan2": 220,
        "re_hifigan3": 220,
        "re_hifigan": 110,
        "re_world": 60,
        "re_dac": 260,
    }
)


def plan():
    P = f"{R}/{TAG}_plan.csv"
    if os.path.exists(P):
        return pd.read_csv(P)
    m = pd.read_csv(f"{R}/master.csv", low_memory=False)
    m = m[(m.split == "train") & (m.label == 0) & (m.seconds >= 3)]
    w = m.source.map(
        {
            "cv_doane": 1.0,
            "cv_sakura": 1.0,
            "cv_sakura_xx": 1.0,
            "ocean762": 0.8,
            "lorenzo_podcast": 3.0,
            "thai_parliament": 0.8,
            "vctk": 0.4,
            "harper_calls": 0.7,
        }
        if TAG == "copies3"
        else {
            "lrac25_real": 3.0,
            "lrac25_noisy": 2.5,
            "lrac25_room": 2.5,
            "lrac25_clean": 1.0,
            "lrac25_spanish": 1.0,
            "lrac25_mandarin": 1.0,
            "luganda": 0.5,
            "armenian": 0.5,
            "eliot_books": 0.6,
        }
    )
    m, w = m[w.notna()], w[w.notna()]
    g = np.random.default_rng(11)
    q = m.iloc[np.argsort(-(g.random(len(m)) ** (1 / w.values)))[: sum(KIND.values())]].reset_index(drop=True)
    q["system"] = g.permutation(sum([[k] * n for k, n in KIND.items()], []))
    q["new"] = [f"{TAG}_{i:05d}" for i in range(len(q))]
    q.to_csv(P, index=False)
    return q


if sys.argv[1] == "join":
    q = plan()
    q = q[[os.path.exists(f"{O}/{i}.flac") for i in q.new]]
    d = [sf.info(f"{O}/{i}.flac").duration for i in q.new]
    pd.DataFrame(
        dict(
            id=q.new,
            key=TAG,
            label=1,
            system=q.system,
            voice=q.person,
            lang=q.lang,
            seconds=np.round(d, 2),
            talk=np.nan,
            format="",
            repo=q.repo,
            commit="",
            path="copy of " + q.id,
            license=q.license,
        )
    ).to_csv(f"{R}/index/{TAG}.csv", index=False)
    print(len(q), "copies", q.system.value_counts().to_dict())
    sys.exit()
part, k, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
q = plan()
q = q[(q.system == "re_dac") == (part == "dac")]
q = (q.iloc[:110] if part == "dac" else q).iloc[k::n]
t0 = time.time()  # the codec is slow: 110 copies of 4.5 seconds
if part == "onnx":
    sys.path.insert(0, f"{B}/step4")
    from c6_remake_more import remake, c as first
else:
    sys.argv = ["x", "re_dac", "999999", "1000000"]
    sys.path.insert(0, f"{B}/step4")
    src = open(f"{B}/step4/c2_codec_and_converter.py").read()
    src = src[: src.index("    def run(q):")]
    exec(src)
import soxr

for i, r in enumerate(q.itertuples()):
    o = f"{O}/{r.new}.flac"
    if os.path.exists(o):
        continue
    x, sr = sf.read(r.file)
    x = x if x.ndim == 1 else x.mean(1)
    g = np.random.default_rng(i * 7919 + k)
    L = int((4.5 if part == "dac" else 6.5) * sr)
    a = int(g.integers(max(1, len(x) - L)))
    x = x[a : a + L]
    if part == "onnx":
        y, s = (remake if r.system in ("re_hifigan2", "re_hifigan3") else first.remake)(r.system, x, sr)
    else:
        with torch.inference_mode():
            s = 16000 if g.random() < 0.5 else 24000
            books = int(g.integers(2, 10))
            z = torch.from_numpy(soxr.resample(x, sr, s).astype(np.float32))[None, None]
            m = nets[s]
            z = torch.nn.functional.pad(z, (0, -z.shape[-1] % int(m.hop_length)))
            y = m.decode(m.encode(z, books)[0])[0, 0].numpy()
    y = np.asarray(y, float)
    y = y if s == 16000 else soxr.resample(y, s, 16000)
    sf.write(o, np.clip(y / max(1.0, np.abs(y).max() / 0.97), -1, 1), 16000)
    if (i + 1) % (20 if part == "dac" else 100) == 0:
        print(part, i + 1, len(q), f"{(time.time() - t0) / 60:.1f} min", flush=True)
print("DONE", part, len(q), f"{(time.time() - t0) / 60:.1f} min")
