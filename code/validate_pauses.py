"""Check the pause ruler against an answer key: the Montreal Forced Aligner word times published for LibriSpeech test-clean."""

import sys, re, glob, os, json, numpy as np, pandas as pd, soundfile as sf, soxr

sys.path.insert(0, "/voxguard/code")
import vg_phone as vp, vg_features as vf

R = "/voxguard/raw"
T = "/voxguard/tables"
SIL = ("<eps>", "", "sil", "sp", "<sil>")


def gold(tg):
    s = open(tg).read()
    s = s[s.index('name = "words"') :]
    s = s[: s.index('name = "phones"')] if 'name = "phones"' in s else s
    w = [
        (float(a), float(b), t)
        for a, b, t in re.findall(r'xmin = ([\d.]+) \s*xmax = ([\d.]+) \s*text = "(.*?)"', s)
    ]
    w = [q for q in w if q[1] > q[0]]
    a = min(q[0] for q in w if q[2] not in SIL)
    b = max(q[1] for q in w if q[2] not in SIL)
    return [(u, v) for u, v, t in w if t in SIL and u >= a - 1e-3 and v <= b + 1e-3 and v - u >= 0.0999], a, b


tg = {
    os.path.basename(f)[:-9]: f
    for f in glob.glob(f"{R}/aligned-librispeech/librispeech_aligned/*/*.TextGrid")
}
L = pd.read_csv(f"{T}/_libri_index.csv", dtype={"spk": str})
L = L[(L.subset == "test-clean") & L.dur.between(6, 25) & L.utt.isin(tg)]
rs = np.random.default_rng(5)
ev = L.sample(300, random_state=5)
spk = sorted(ev.spk.unique())
dev = set(rs.permutation(spk)[: len(spk) // 2])
NZ = sorted(
    f
    for f in glob.glob(f"{R}/ms-snsd/noise_t*/*_*.wav")
    if re.search(
        r"/(AirConditioner|AirportAnnouncements|Babble|CopyMachine|Munching|NeighborSpeaking|Neighbor|ShuttingDoor|SqueakyChair|Typing|VacuumCleaner|WasherDryer)_\d+\.wav$",
        f,
    )
)
C = {}


def noise8(f):
    if f not in C:
        z, s = sf.read(f)
        z = z if z.ndim == 1 else z[:, 0]
        C[f] = soxr.resample(z, s, 8000)
    return C[f]


rows = []
for r in ev.itertuples():
    x, sr = sf.read(r.path)
    x = x / vp.active_rms(x, sr) * 10 ** (-26 / 20)
    g, a, b = gold(tg[r.utt])
    s = vp.draw_settings(r.utt, NZ)
    s["buffer_per_min"] = 0.0
    for name, (y, q) in dict(
        clean=(x, 16000),
        phone_ideal=(vp.phone_ideal(x), 8000),
        phone_real=(vp.phone_real(x, s, noise8(s["noise"]))[0], 8000),
    ).items():
        p, h = vf.vad_prob(y / (np.abs(y).max() + 1e-9) * 0.7, q)
        S = vf.segments(p, h)
        for det, D in (
            ("VoxGuard", vf.find_pauses(y, q, p, h)["p"]),
            ("Silero alone", [(u[1], v[0]) for u, v in zip(S[:-1], S[1:])]),
        ):
            D = [z for z in D if z[0] > a and z[1] < b]
            used = set()
            tp = 0
            big = sum(v - u >= 0.5 for u, v in g)
            tb = 0
            for u, v in g:
                j = [
                    i
                    for i, z in enumerate(D)
                    if i not in used and min(v, z[1]) - max(u, z[0]) > 0.3 * min(v - u, z[1] - z[0])
                ]
                if j:
                    tp += 1
                    used.add(j[0])
                    tb += v - u >= 0.5
            rows.append(
                dict(
                    utt=r.utt,
                    spk=r.spk,
                    tuned_on=r.spk in dev,
                    version=name,
                    detector=det,
                    gold=len(g),
                    found=len(D),
                    tp=tp,
                    big=big,
                    big_found=tb,
                    gold_s=sum(v - u for u, v in g),
                    found_s=sum(v - u for u, v in D),
                    minutes=(b - a) / 60,
                    snr=s["snr_db"] if name == "phone_real" else np.nan,
                )
            )
d = pd.DataFrame(rows)
d.to_csv(f"{T}/validation_pauses_raw.csv", index=False)
o = []
for (v, k), e in d[~d.tuned_on].groupby(["version", "detector"]):
    P, Q = e.tp.sum() / e.found.sum(), e.tp.sum() / e.gold.sum()
    o.append(
        dict(
            version=v,
            detector=k,
            clips=len(e),
            talkers=e.spk.nunique(),
            true_pauses=e.gold.sum(),
            precision=P,
            recall=Q,
            F1=2 * P * Q / (P + Q),
            recall_long=e.big_found.sum() / e.big.sum(),
            true_per_min=e.gold.sum() / e.minutes.sum(),
            found_per_min=e.found.sum() / e.minutes.sum(),
            time_ratio=e.found_s.sum() / e.gold_s.sum(),
            r_rate=np.corrcoef(e.gold / e.minutes, e.found / e.minutes)[0, 1],
        )
    )
o = pd.DataFrame(o)
o.to_csv(f"{T}/validation_pauses.csv", index=False)
print(o.round(3).to_string(index=False))
