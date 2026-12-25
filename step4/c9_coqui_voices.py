"""Step 4, improvement round 7. Ten more open voice systems for the TRAINING group. Rounds 1 to 6 showed that new kinds of AI voices help most with systems that were never heard.
From the open Coqui TTS project (each model Apache 2.0 or MPL 2.0), all single trained voices:
  cq_glow  Glow-TTS + multi-band MelGAN      cq_speedy  SpeedySpeech + HiFi-GAN    cq_fastpitch  FastPitch + HiFi-GAN      cq_overflow  OverFlow + HiFi-GAN
  cq_hmm   Neural HMM + HiFi-GAN            cq_taco    Tacotron 2 + HiFi-GAN       cq_sam  Tacotron + HiFi-GAN, 16 kHz     cq_ek1  Tacotron 2 + UnivNet
  tortoise Tortoise TTS (Apache 2.0), a voice cloner that writes speech like a language model and paints the sound with diffusion. It gets samples of TRAINING people of LibriSpeech and VCTK.
           It is slow (one to four minutes per sentence here), so the shortest sentences come first and the run was stopped when time was up.
Old-fashioned computer voices, because visitors will try them too:  sim_flite  CMU Flite (free license, inside FFmpeg)      sim_espeak  eSpeak NG (GPL)
usage: python c9_coqui_voices.py plan                 (main environment)   writes more/plan4.csv
       python c9_coqui_voices.py make NAME[,NAME]     (Coqui environment)  writes more/raw/T_*.wav, safe to start again
       python c9_coqui_voices.py check                (main environment)   a speech recognizer listens; clips with more than 40% wrong words are left out -> more/plan4_ok.csv
The first run paired SpeedySpeech and Neural HMM with UnivNet. The speech recognizer understood nothing: that generator expects a different kind of picture. Both were made again with HiFi-GAN
(python c9_coqui_voices.py check cq_speedy,cq_hmm -> more/plan5_ok.csv)."""

import sys, os, csv, time, subprocess, warnings, numpy as np

B = "/voxguard"
S = f"{B}/step4"
RAW = f"{S}/more/raw"
PLAN = f"{S}/more/plan4.csv"
M = "/voxguard/coqui/models"
sys.path.insert(0, f"{B}/code")
L, V = "tts_models--en--ljspeech--", "vocoder_models--en--ljspeech--"
SYSTEM = {
    "cq_glow": (L + "glow-tts", V + "multiband-melgan", 45, 15),
    "cq_speedy": (L + "speedy-speech", V + "hifigan_v2", 45, 15),
    "cq_fastpitch": (L + "fast_pitch", V + "hifigan_v2", 45, 15),
    "cq_overflow": (L + "overflow", V + "hifigan_v2", 45, 15),
    "cq_hmm": (L + "neural_hmm", V + "hifigan_v2", 45, 15),
    "cq_taco": (L + "tacotron2-DDC", V + "hifigan_v2", 35, 10),
    "cq_sam": ("tts_models--en--sam--tacotron-DDC", "vocoder_models--en--sam--hifigan_v2", 30, 10),
    "cq_ek1": ("tts_models--en--ek1--tacotron2", V + "univnet_v2", 30, 10),
    "tortoise": (None, None, 30, 34),
    "sim_flite": (None, None, 35, 10),
    "sim_espeak": (None, None, 25, 5),
}


def plan():
    import pandas as pd

    m = pd.read_csv(f"{B}/package/VoxGuard_Step4_Package/data/clip_manifest.csv", low_memory=False).set_index(
        "clip_id"
    )
    r = pd.read_csv(f"{B}/tables/real_selection.csv", dtype={"spk": str})
    r = r[r.clip_id.map(m.keep).astype(str).eq("True")]
    r = r[r.clip_id.map(m.split) == "train"]
    assert not set(r.spk) & set(m[(m.split == "test") & (m.kind == "real person")].voice.astype(str))
    g = np.random.default_rng(404)
    rows = []
    words = r.text.str.split().str.len()
    for sy, (_, _, nl, nv) in SYSTEM.items():
        for part, k in (("L", nl), ("V", nv)):
            pool = r[
                (r.part == part)
                & (
                    (words.between(10, 20) if sy == "tortoise" else words.between(16, 45))
                    if part == "L"
                    else words.between(6, 20)
                )
            ]
            for q in pool.sample(min(k, len(pool)), random_state=int(g.integers(1 << 30))).itertuples():
                ref = r[(r.spk == q.spk) & (r.clip_id != q.clip_id)]
                ref = ref.sample(min(3, len(ref)), random_state=int(g.integers(1 << 30))).path.tolist()
                rows.append(
                    dict(
                        id=f"T_{sy}_{len(rows):05d}",
                        system=sy,
                        part=part,
                        split="train",
                        text_from=q.clip_id,
                        person=q.spk,
                        sex=q.sex,
                        text=q.text,
                        source="|".join(ref) if sy == "tortoise" else "",
                        seed=int(g.integers(1 << 30)),
                    )
                )
    p = pd.DataFrame(rows)
    p.to_csv(PLAN, index=False)
    print(p.groupby(["system", "part"]).size().unstack().to_string(), len(p))


def make(names):
    import soundfile as sf

    rows = [r for r in csv.DictReader(open(PLAN)) if r["system"] in names]
    rows.sort(key=lambda r: len(r["text"]) if r["system"] == "tortoise" else 0)
    t0, done, now, eng = time.time(), 0, None, None
    for r in rows:
        o = f"{RAW}/{r['id']}.wav"
        g = np.random.default_rng(int(r["seed"]))
        sy = r["system"]
        if os.path.exists(o):
            continue
        if sy == "sim_flite":
            t = r["text"].replace("'", "").replace(":", ",").replace("\\", "")
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-y",
                    "-f",
                    "lavfi",
                    "-i",
                    f"flite=text='{t}':voice={g.choice(['awb', 'kal16', 'rms', 'slt', 'kal'])}",
                    "-c:a",
                    "pcm_s16le",
                    o,
                ],
                check=True,
            )
            done += 1
            continue
        if sy == "sim_espeak":
            subprocess.run(
                [
                    "espeak-ng",
                    "-v",
                    str(g.choice(["en-us", "en-gb", "en-us+f3", "en-gb+f2", "en-us+m4"])),
                    "-s",
                    str(int(g.integers(140, 185))),
                    "-p",
                    str(int(g.integers(35, 65))),
                    "-w",
                    o,
                    r["text"],
                ],
                check=True,
            )
            done += 1
            continue
        import torch, librosa

        warnings.filterwarnings("ignore")
        torch.set_num_threads(1)
        torch.manual_seed(int(r["seed"]))
        if now != sy:
            now = sy
            if sy == "tortoise":
                sys.path.insert(0, "/voxguard/coqui")
                import tortoise_voice as tv

                eng = tv.load()
            else:
                old = getattr(torch, "_first_load", torch.load)
                torch._first_load = old
                torch.load = lambda *a, **k: old(*a, **{**k, "weights_only": False})
                from TTS.utils.synthesizer import Synthesizer

                a, b = SYSTEM[sy][:2]
                eng = Synthesizer(
                    f"{M}/{a}/model_file.pth",
                    f"{M}/{a}/config.json",
                    vocoder_checkpoint=f"{M}/{b}/model_file.pth",
                    vocoder_config=f"{M}/{b}/config.json",
                )
        try:
            if sy == "tortoise":
                w, sr = tv.speak(
                    eng,
                    r["text"],
                    [librosa.load(f, sr=22050)[0][: 22050 * 10] for f in r["source"].split("|")],
                    int(r["seed"]) % 100000,
                    12,
                )
            else:
                w = np.array(eng.tts(r["text"]), float)
                sr = eng.output_sample_rate
        except Exception as e:
            print("ERR", r["id"], repr(e)[:160], flush=True)
            continue
        if len(w) < sr * 0.8:
            print("SHORT", r["id"], flush=True)
            continue
        sf.write(o, w / max(1.0, float(np.abs(w).max()) / 0.97), sr, subtype="PCM_16")
        done += 1
        if done % 20 == 0 or sy == "tortoise":
            print(done, len(rows), sy, round((time.time() - t0) / done, 1), "s each", flush=True)
    print("DONE", ",".join(names), done, round((time.time() - t0) / 60, 1), "min", flush=True)


def check(only=(), out="plan4_ok"):
    import pandas as pd, soundfile as sf, soxr, vg_asr as a

    p = pd.read_csv(PLAN)
    p = p[p.system.isin(only)] if only else p
    R = a.recognizer()
    bad = []
    for r in p.itertuples():
        f = f"{RAW}/{r.id}.wav"
        if not os.path.exists(f):
            bad.append(np.nan)
            continue
        x, sr = sf.read(f, dtype="float32")
        s = R.create_stream()
        s.accept_waveform(16000, x if sr == 16000 else soxr.resample(x, sr, 16000).astype(np.float32))
        R.decode_stream(s)
        bad.append(a.wer(r.text, s.result.text))
    p["wrong_words"] = np.round(bad, 3)
    print(p.groupby("system").wrong_words.describe()[["count", "50%", "max"]].round(2).to_string())
    q = p[p.wrong_words <= 0.40]
    q.to_csv(f"{S}/more/{out}.csv", index=False)
    print("kept", len(q), "of", len(p), q.system.value_counts().to_dict())


if __name__ == "__main__":
    (
        plan()
        if sys.argv[1] == "plan"
        else (
            check(*([sys.argv[2].split(","), "plan5_ok"] if len(sys.argv) > 2 else []))
            if sys.argv[1] == "check"
            else make(sys.argv[2].split(","))
        )
    )
