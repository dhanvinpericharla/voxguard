"""Step 4, improvement round 3. A better start for the picture judge: the first two blocks of the listening half of OpenAI's Whisper (base.en, MIT license).
Whisper learned from hundreds of thousands of hours of audio what speech looks like in a picture of the sound. The quick tests (f1 to f5) showed that its second block helps most with
AI systems that were left out of training, and that the full sound helps more than the telephone band. Here every TRAINING and VALIDATION sound is shown to it in five ways:
  clean, phone_ideal, phone_rough (Step 2)      laptop  heard by a laptop microphone in a room      web  saved as MP3, AAC or Opus, sometimes with missing highs
  cleaned  (own files) a laptop or a plain recording after a noise remover, as phones and meeting programs use them
usage: python c5_ear.py base|more|more2|more4|more5|people|peopleai|calls|cleaned|cleanedmore|cleanedpeople worker n_workers
writes ear/<source>_<worker>.mel (float16, [columns, 80]), .json rows [clip_id, version, offset, columns, label, system, person, split, sex, seconds] and .npy averages and spreads of the blocks for every 10-second piece ([pieces, 3, 2, 512]; .pieces.json says which)
"""

import sys, os, re, glob, json, time, subprocess, numpy as np, pandas as pd, soundfile as sf, soxr, onnxruntime as ort

sys.path.insert(0, "/voxguard/step4")
import vg_app as va, vg_phone as vp
from a1_cut_pieces import pieces

B = "/voxguard"
S = f"{B}/step4"
D = f"{B}/package/VoxGuard_Step4_Package/data"


def mel_filters():  # Whisper's 80 mel bands (Slaney's scale), 0 to 8,000 Hz
    f2m = lambda f: np.where(
        f < 1000, f / (200 / 3), 15 + np.log(np.maximum(f, 1e-9) / 1000) / (np.log(6.4) / 27)
    )
    m2f = lambda m: np.where(m < 15, m * 200 / 3, 1000 * np.exp((np.log(6.4) / 27) * (m - 15)))
    p = m2f(np.linspace(f2m(np.array(0.0)), f2m(np.array(8000.0)), 82))
    f = np.arange(201) * 40.0
    return (
        np.maximum(
            0,
            np.minimum(
                (f[None] - p[:-2, None]) / (p[1:-1] - p[:-2])[:, None],
                (p[2:, None] - f[None]) / (p[2:] - p[1:-1])[:, None],
            ),
        )
        * (2 / (p[2:] - p[:-2]))[:, None]
    )


W, WIN = mel_filters(), 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(400) / 400)


def logmel(x):
    x = np.pad(x, (200, 200), mode="reflect")
    m = (len(x) - 400) // 160
    return np.log10(
        np.maximum(
            (np.abs(np.fft.rfft(x[np.arange(m)[:, None] * 160 + np.arange(400)] * WIN)) ** 2) @ W.T, 1e-10
        )
    ).astype(
        np.float32
    )  # 16 kHz audio -> [columns, 80], 100 columns a second


def scale(L):
    return (
        np.maximum(L - L.max(), -8) + 5
    ) / 4  # Whisper's own brightness scale, but the brightest spot is always 1.25, so loud and soft recordings look the same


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


def cleaned(x, group, room, noise):
    """GTCRN (MIT license), a small network that removes noise. It works on real and AI voices in the same way, so its traces must not count as a sign of AI."""
    import sherpa_onnx as so

    if not hasattr(cleaned, "net"):
        c = so.OfflineSpeechDenoiserConfig()
        c.model.gtcrn.model = f"{B}/models/more/gtcrn_simple.onnx"
        c.model.num_threads = 1
        cleaned.net = so.OfflineSpeechDenoiser(c)
    g = np.random.default_rng(va.seed_of("cleaned|" + group))
    y = (
        va.laptop(x, dict(room, speaker=False), noise)
        if g.random() < 0.55
        else va.colour(x, 16000, g.normal(0, 2.5, 6))
        + g.normal(0, 1, len(x)) * vp.active_rms(x, 16000) * 10 ** (-g.uniform(8, 35) / 20)
    )
    y = y * min(1, 0.9 / np.abs(y).max())
    q = cleaned.net.run(y.astype(np.float32), 16000)
    z = np.asarray(q.samples, float)
    z = z if q.sample_rate == 16000 else soxr.resample(z, q.sample_rate, 16000)
    m = min(len(y), len(z))
    w = g.uniform(0.75, 1.0)
    return w * z[:m] + (1 - w) * y[:m]


def main():
    src, k, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    os.makedirs(f"{S}/ear", exist_ok=True)
    o = ort.SessionOptions()
    o.intra_op_num_threads = 1
    net = ort.InferenceSession(
        f"{B}/models/more/whisper_base_front2.onnx", o, providers=["CPUExecutionProvider"]
    )
    KIND = r"/(AirConditioner|AirportAnnouncements|Babble|CopyMachine|Munching|NeighborSpeaking|Neighbor|ShuttingDoor|SqueakyChair|Typing|VacuumCleaner|WasherDryer)_\d+\.wav$"
    NZ = sorted(f for f in glob.glob(f"{B}/raw/ms-snsd/noise_train/*.wav") if re.search(KIND, f))
    cache = {}

    def noise(f, rate):
        if (f, rate) not in cache:
            z, s = sf.read(f)
            z = z if z.ndim == 1 else z[:, 0]
            cache[f, rate] = z if s == rate else soxr.resample(z, s, rate)
        return cache[f, rate]

    t = pd.read_csv(f"{D}/clues_all_clips.csv", low_memory=False)
    up = lambda z: soxr.resample(z, 8000, 16000, quality="VHQ")
    if src in ("base", "cleaned"):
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
    elif src in ("more", "more2", "more4", "more5", "cleanedmore"):
        p = pd.concat(
            [
                pd.read_csv(f"{S}/more/{f}.csv")
                for f in {
                    "more": ["plan"],
                    "more2": ["plan2"],
                    "more4": ["plan4_ok"],
                    "more5": ["plan5_ok"],
                    "cleanedmore": ["plan", "plan2"],
                }[src]
            ],
            ignore_index=True,
        )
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
    elif src in ("people", "peopleai", "cleanedpeople"):
        L = (
            [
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
            if src != "peopleai"
            else []
        )
        L += (
            [
                dict(
                    id=r.id,
                    group=r.text_from,
                    label=1,
                    system=r.system,
                    person=r.person,
                    split="train",
                    sex=r.sex,
                )
                for r in pd.read_csv(f"{S}/more/plan3.csv").itertuples()
            ]
            if src != "people"
            else []
        )
    else:
        look = set(json.load(open(f"{S}/real_call_people.json"))["look_now"])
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
            for r in t[t.version == "real_call"].itertuples()
            if str(r.person_group) in look
        ]
    if src.startswith("cleaned"):
        L = [
            q for q in L if va.seed_of("half|" + q["group"]) % 2 == 0
        ]  # every second sentence group is enough
    L = L[k::n]
    rows, where, feats, off, t0 = [], [], [], 0, time.time()
    fh = open(f"{S}/ear/{src}_{k}.mel.part", "wb")
    for i, q in enumerate(L):
        if src == "calls":
            x, sr = sf.read(f"{B}/audio/real_call/{q['id']}.flac")
            V = {"call": x if sr == 16000 else soxr.resample(x, sr, 16000, quality="VHQ")}
        else:
            if src == "cleaned":
                x, _ = sf.read(f"{B}/audio/clean/{q['id']}.flac")
                V = {}
            elif src == "base":
                x, _ = sf.read(f"{B}/audio/clean/{q['id']}.flac")
                V = {
                    "clean": x,
                    "phone_ideal": up(sf.read(f"{B}/audio/phone_ideal/{q['id']}.wav")[0]),
                    "phone_rough": up(sf.read(f"{B}/audio/phone_real/{q['id']}.wav")[0]),
                }
            else:
                x, sr = sf.read(q.get("path") or f"{S}/more/raw/{q['id']}.wav")
                x = va.clean_up(x, sr, q["id"])
                if x is None or len(x) < 16000:
                    print("no speech", q["id"], flush=True)
                    continue
                s = vp.draw_settings(q["group"], NZ)
                V = (
                    {}
                    if src.startswith("cleaned")
                    else {
                        "clean": x,
                        "phone_ideal": up(vp.phone_ideal(x)),
                        "phone_rough": up(vp.phone_real(x, s, noise(s["noise"], 8000))[0]),
                    }
                )
            s = va.laptop_settings(q["group"], NZ)
            if src.startswith("cleaned"):
                V["cleaned"] = cleaned(x, q["group"], s, noise(s["noise"], 16000))
            else:
                V["laptop"] = va.laptop(x, s, noise(s["noise"], 16000))
                V["web"] = web(x, q["group"])
        for v, y in V.items():
            y = np.asarray(y, float)
            M = logmel(y)
            M.astype(np.float16).tofile(fh)
            dur = len(y) / 16000
            rows.append(
                [
                    q["id"],
                    v,
                    off,
                    len(M),
                    q["label"],
                    q["system"],
                    q["person"],
                    q["split"],
                    q["sex"],
                    round(dur, 3),
                ]
            )
            off += len(M)
            for j, (a, b) in enumerate(pieces(dur)):
                z = scale(M[int(a * 100) : int(round(b * 100)) if b < dur else len(M)])
                z = z[: len(z) // 2 * 2]
                feats.append(
                    np.stack(
                        [
                            np.stack([r[0].mean(0), r[0].std(0)])
                            for r in net.run(None, {"mel": z.T[None].astype(np.float32)})
                        ]
                    ).astype(np.float16)
                )
                where.append([len(rows) - 1, j])
        if (i + 1) % 250 == 0:
            print(src, i + 1, len(L), round((time.time() - t0) / (i + 1), 2), "s each", flush=True)
    fh.close()
    os.replace(f"{S}/ear/{src}_{k}.mel.part", f"{S}/ear/{src}_{k}.mel")
    np.save(f"{S}/ear/{src}_{k}.npy", np.stack(feats))
    json.dump(where, open(f"{S}/ear/{src}_{k}.pieces.json", "w"))
    json.dump(rows, open(f"{S}/ear/{src}_{k}.json", "w"))
    print(
        "DONE",
        src,
        len(L),
        "clips",
        len(rows),
        "sounds",
        len(where),
        "pieces",
        round((time.time() - t0) / 60, 1),
        "min",
        flush=True,
    )


if __name__ == "__main__":
    main()
