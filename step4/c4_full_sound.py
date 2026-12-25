"""Step 4, improvement round 3. The website's network may use the full sound (0-8,000 Hz) when a recording has it, not only the telephone band.
So every TRAINING and VALIDATION sound is also turned into pictures of the full sound in the ways it can reach a website:
  clean, phone_ideal, phone_rough   as in Step 2          laptop   heard by a laptop microphone in a room (vg_app.laptop)          web   saved as MP3, AAC or Opus file, sometimes with missing highs
Same picture as the planned spectrogram model (b1_spectrograms.bands). Test people and hold-out systems are not touched.
usage: python c4_full_sound.py base|more worker n_workers     writes full/<source>_<worker>.f16 and .json, rows [clip_id, version, offset, columns, label, system, person, split, sex]
"""

import sys, os, re, glob, json, time, subprocess, numpy as np, pandas as pd, soundfile as sf, soxr

sys.path.insert(0, "/voxguard/step4")
import vg_app as va, vg_phone as vp, b1_spectrograms as b1

B = "/voxguard"
S = f"{B}/step4"
src, k, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
os.makedirs(f"{S}/full", exist_ok=True)
D = f"{B}/package/VoxGuard_Step4_Package/data"
KIND = r"/(AirConditioner|AirportAnnouncements|Babble|CopyMachine|Munching|NeighborSpeaking|Neighbor|ShuttingDoor|SqueakyChair|Typing|VacuumCleaner|WasherDryer)_\d+\.wav$"
NZ = sorted(f for f in glob.glob(f"{B}/raw/ms-snsd/noise_train/*.wav") if re.search(KIND, f))
cache = {}


def noise(f, rate):
    if (f, rate) not in cache:
        z, s = sf.read(f)
        z = z if z.ndim == 1 else z[:, 0]
        cache[f, rate] = z if s == rate else soxr.resample(z, s, rate)
    return cache[f, rate]


def web(x, group):
    """A file from the internet or a messenger: other microphone colour, squeezed by a common sound format, sometimes without the highest tones. Drawn from the sentence group, never from the label."""
    g = np.random.default_rng(va.seed_of("web|" + group))
    x = va.colour(x, 16000, g.normal(0, 2.5, 6))
    x = x * min(1, 0.9 / np.abs(x).max())
    kind = g.choice(["mp3", "aac", "opus", "none"], p=[0.35, 0.25, 0.25, 0.15])
    rate = int(g.choice([16000, 16000, 22050, 44100]))
    br = int(g.choice([24, 32, 48, 64, 96]))
    af = [f"lowpass=f={int(g.uniform(3600, 7800))}"] if g.random() < 0.35 else []
    if kind != "none" or af:
        enc, fmt = {
            "mp3": (["-c:a", "libmp3lame", "-b:a", f"{max(32, br)}k", "-ar", str(rate)], "mp3"),
            "aac": (["-c:a", "aac", "-b:a", f"{max(32, br)}k", "-ar", str(rate)], "adts"),
            "opus": (["-c:a", "libopus", "-b:a", f"{min(br, 48)}k"], "ogg"),
            "none": (["-c:a", "pcm_s16le"], "wav"),
        }[kind]
        a = subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "f32le",
                "-ar",
                "16000",
                "-ac",
                "1",
                "-i",
                "-",
                *(["-af", ",".join(af)] if af else []),
                *enc,
                "-f",
                fmt,
                "-",
            ],
            input=x.astype("<f4").tobytes(),
            capture_output=True,
            check=True,
        ).stdout
        y = np.frombuffer(
            subprocess.run(
                ["ffmpeg", "-v", "error", "-i", "-", "-f", "f32le", "-ar", "16000", "-ac", "1", "-"],
                input=a,
                capture_output=True,
                check=True,
            ).stdout,
            "<f4",
        ).astype(float)
        x = y if len(y) > 8000 else x
    lv = vp.active_rms(x, 16000)
    return x + g.normal(0, 1, len(x)) * lv * 10 ** (-g.uniform(38, 60) / 20)


t = pd.read_csv(f"{D}/clues_all_clips.csv", low_memory=False)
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
else:
    p = pd.read_csv(f"{S}/more/plan.csv")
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
L = L[k::n]
rows, off, t0 = [], 0, time.time()
fh = open(f"{S}/full/{src}_{k}.f16.part", "wb")
up = lambda z: soxr.resample(z, 8000, 16000, quality="VHQ")
for i, q in enumerate(L):
    if src == "base":
        x, _ = sf.read(f"{B}/audio/clean/{q['id']}.flac")
        V = {}
    else:
        x, sr = sf.read(f"{S}/more/raw/{q['id']}.wav")
        x = va.clean_up(x, sr, q["id"])
        if x is None or len(x) < 16000:
            print("no speech", q["id"], flush=True)
            continue
        s = vp.draw_settings(q["group"], NZ)
        V = {
            "clean": x,
            "phone_ideal": up(vp.phone_ideal(x)),
            "phone_rough": up(vp.phone_real(x, s, noise(s["noise"], 8000))[0]),
        }
    s = va.laptop_settings(q["group"], NZ)
    V["laptop"] = va.laptop(x, s, noise(s["noise"], 16000))
    V["web"] = web(x, q["group"])
    for v, y in V.items():
        P = b1.bands(y)
        P.astype(np.float16).tofile(fh)
        rows.append([q["id"], v, off, len(P), q["label"], q["system"], q["person"], q["split"], q["sex"]])
        off += len(P)
    if (i + 1) % 250 == 0:
        print(src, i + 1, len(L), round((time.time() - t0) / (i + 1), 2), "s each", flush=True)
fh.close()
os.replace(f"{S}/full/{src}_{k}.f16.part", f"{S}/full/{src}_{k}.f16")
json.dump(rows, open(f"{S}/full/{src}_{k}.json", "w"))
print(
    "DONE", src, len(L), "clips", len(rows), "pictures", round((time.time() - t0) / 60, 1), "min", flush=True
)
