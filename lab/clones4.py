"""AI copies of EVERYDAY recordings, for practice. The open program ZipVoice (Apache 2.0) copies the voice, the room and the microphone of recordings of practice people, and says another sentence.
So "sounds like a normal room" does not mean "real person" any more. Only open collections are copied (Common Voice CC0, SpeechOcean, Harper Valley, LRAC and others); no voices of the team. The copies are never published.
The list also names a second program, Pocket TTS. Its makers ask that a voice is copied only if the person agreed, and our plan of December 23 follows that. So its lines are skipped, and the copies that we had made by mistake were deleted before any training.
usage: python clones4.py plan           writes raw/v3/clones4_jobs.csv
       python clones4.py worker n_workers"""

import os, sys, csv, time, re, numpy as np, pandas as pd, soundfile as sf, soxr

sys.path.insert(0, "/voxguard/lab")
sys.path.insert(0, "/voxguard/code")
import ways

B = "/voxguard"
R = f"{B}/raw/v3"
OUT = f"{R}/clips"
WHO = dict(
    cv_doane=(330, 420),
    cv_sakura=(120, 150),
    ocean762=(110, 140),
    harper_calls=(58, 116),
    lrac25_real=(40, 60),
    lrac25_noisy=(25, 35),
    lrac25_room=(25, 35),
    lorenzo_podcast=(8, 24),
    luganda=(12, 0),
    cv_sakura_xx=(30, 0),
    librispeech2=(30, 60),
    openscience=(5, 8),
)  # recordings to copy with Pocket TTS and with ZipVoice


def plan():
    m = pd.read_csv(f"{R}/master.csv", low_memory=False)
    h = m[(m.label == 0) & (m.split == "train") & (m.seconds >= 3.2)]
    L = []
    for src, (a, b) in WHO.items():
        q = h[h.source == src]
        for maker, n in (("pocket", a), ("zipvoice", b)):
            if not n:
                continue
            u = q.sample(frac=1, random_state=ways.seed_of(src + maker) % 2**31)
            u = u.assign(k=u.groupby("person").cumcount()).sort_values("k", kind="stable").head(n)
            L.append(u.assign(maker=maker))
    P = pd.concat(L)
    P["order"] = [ways.seed_of(f"order|{i}|{k}") for i, k in zip(P.id, P.maker)]
    P = P.sort_values("order").reset_index(drop=True)
    P["job"] = np.arange(len(P))
    P[["job", "maker", "id", "file", "source", "person", "lang", "seconds"]].to_csv(
        f"{R}/clones4_jobs.csv", index=False
    )
    print(P.groupby(["maker", "source"]).size().unstack(0))
    print(len(P), "copies of", P.person.nunique(), "people")


SAY = """I was going to call you earlier, but the meeting took much longer than anyone expected.|Could you send me the address again? I think I wrote it down wrong the first time.|We are leaving around seven, so please be ready, and don't forget to bring your jacket.|Honestly, I have no idea where I put the keys. I have looked everywhere in the house.|The doctor said it should get better in about a week, as long as I get some rest.|My phone is almost out of battery, so if I hang up, that is the reason why.|Grandma asked if you could come by on Sunday and help her with the garden.|There was so much traffic on the bridge today that it took me almost two hours to get home.|Hey, it's me. I'm in a bit of trouble and I really need your help right now.|Did you see the game last night? I still can't believe how it ended.|I left my wallet at the restaurant. Can you call them and ask if somebody found it?|So, what happened was that the bus never came, and we had to walk all the way back.|Yes, that would be great. Tomorrow at ten works for me. See you then.|Okay, wait, let me write that down. Can you say the number one more time, please?|Listen, I don't want to worry you, but there is something we have to talk about.|The new teacher is really nice. She let us finish the project next week instead of today.|I would like to change my order, please. Two small coffees and one tea with milk.|No, no, no. That is not what I said. I said we could think about it.|It rained the whole weekend, so we stayed inside, played cards and ate way too much pizza.|Thank you for calling. Your order is ready, and you can pick it up any time before six.|Mom, can you pick me up? Practice finished early and everybody else is already gone.|To be honest, I liked the first book much better than the movie, but the music was good.|If you turn left after the gas station, you will see a small white house with a red door.|I'm not sure yet. Maybe we should ask your brother before we buy the tickets.|The package was supposed to arrive on Monday, but it still says that it is on its way.|Well, I guess you're right. We can try it your way first and see what happens.|Happy birthday! I hope you have a wonderful day, and I can't wait to see you on Saturday.|Please don't tell anyone yet. I want it to be a surprise when they walk in.|We had to wait outside in the cold for almost an hour before they finally opened the doors.|I can hear you, but there is a lot of noise in the background. Where are you?""".split(
    "|"
)


def main():
    k, n = int(sys.argv[1]), int(sys.argv[2])
    import vg_tts as T, sherpa_onnx as so

    J = pd.read_csv(f"{R}/clones4_jobs.csv").iloc[k::n]
    d = f"{B}/models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8"
    asr = so.OfflineRecognizer.from_transducer(
        encoder=f"{d}/encoder.int8.onnx",
        decoder=f"{d}/decoder.int8.onnx",
        joiner=f"{d}/joiner.int8.onnx",
        tokens=f"{d}/tokens.txt",
        num_threads=1,
        model_type="nemo_transducer",
    )
    Z = T.load("zipvoice", 1)
    f = f"{R}/index/clones4_{k}.csv"
    done = set(pd.read_csv(f).job) if os.path.exists(f) else set()
    new = not done
    o = open(f, "a", newline="")
    w = csv.writer(o)
    if new:
        w.writerow(["job", "id", "maker", "reference", "source", "person", "seconds", "says"])
    pool, t0, made = [], time.time(), 0
    os.makedirs(f"{OUT}/own4_zipvoice", exist_ok=True)
    for r in J.itertuples():
        if r.job in done or r.maker == "pocket":
            continue
        g = np.random.default_rng(ways.seed_of(f"clone4|{r.job}"))
        try:
            x, sr = sf.read(r.file)
            x = ways.to16(x, sr)
            if len(x) > 12 * 16000:
                a = int(g.random() * (len(x) - 12 * 16000))
                x = x[a : a + 12 * 16000]
            x = x / (np.abs(x).max() + 1e-9) * 0.7
            said = ""
            if True:
                s = asr.create_stream()
                s.accept_waveform(16000, x.astype(np.float32))
                asr.decode_stream(s)
                said = s.result.text.strip()
            say = str(g.choice(SAY))
            if len(pool) > 30 and g.random() < 0.7:
                say = (
                    " ".join(str(z) for z in g.choice(pool, 2, replace=False))
                    if g.random() < 0.4
                    else str(g.choice(pool))
                )  # mostly sentences that other people said
            if 6 <= len(said.split()) <= 30 and re.fullmatch(r"[A-Za-z',.?!\- ]+", said):
                pool.append(said)
            if r.maker == "zipvoice" and len(said.split()) < 3:
                continue
            y, s = T.synth(Z, r.maker, say, ref=x, ref_sr=16000, ref_text=said, seed=int(g.integers(1 << 30)))
            if len(y) < 1.6 * s or np.abs(y).max() < 1e-3:
                continue
            y = soxr.resample(y.astype(float), s, 16000, quality="VHQ")[: 20 * 16000]
            name = f"own4_{r.maker}_{r.job:05d}"
            sf.write(f"{OUT}/own4_{r.maker}/{name}.flac", y * min(1, 0.98 / np.abs(y).max()), 16000)
            w.writerow([r.job, name, r.maker, r.id, r.source, r.person, round(len(y) / 16000, 2), say])
            o.flush()
            made += 1
            if made % 50 == 0:
                print(f"{made} copies, {(time.time() - t0) / 60:.1f} min", flush=True)
        except Exception as e:
            print("skipped", r.job, r.maker, repr(e)[:120], flush=True)
    print("DONE", made, f"{(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    plan() if sys.argv[1] == "plan" else main()
