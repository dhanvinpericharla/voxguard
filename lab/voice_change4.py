"""Voice-changer copies of EVERYDAY recordings, for practice. kNN-VC (Baas et al. 2023, MIT license) takes the speech of one practice person and rebuilds it from tiny pieces of another person's recording. Voice, room and microphone come from the copied recording, words and rhythm from the speaker.
Only open recordings of practice people; no voices of the team. The copies are never published.
usage: python voice_change4.py plan               writes raw/v3/change4_jobs.csv
       python voice_change4.py worker n_workers"""

import os, sys, csv, time, numpy as np, pandas as pd, soundfile as sf

sys.path.insert(0, "/voxguard/lab")
sys.path.insert(0, "/voxguard/code")
import ways

B = "/voxguard"
R = f"{B}/raw/v3"
OUT = f"{R}/clips/own4_knnvc"
WHO = dict(
    cv_doane=115,
    cv_sakura=40,
    harper_calls=40,
    ocean762=40,
    lrac25_real=20,
    lrac25_room=12,
    lrac25_noisy=12,
    cv_sakura_xx=15,
    lorenzo_podcast=6,
)
FROM = ["vctk", "librispeech", "librispeech2", "eliot_books", "lrac25_clean", "cv_doane", "ocean762"]


def plan():
    m = pd.read_csv(f"{R}/master4.csv", low_memory=False)
    same = set(pd.read_csv(f"{R}/same_voice4.csv").id)
    h = m[(m.label == 0) & (m.split == "train") & ~m.id.isin(same)].copy()
    h["order"] = [ways.seed_of("change|" + i) for i in h.id]
    h = h.sort_values("order")
    L = []
    say = h[h.source.isin(FROM) & h.seconds.between(3.5, 9) & (h.lang == "en")]
    say = say.groupby("source").head(60).sample(frac=1, random_state=4)
    for s, n in WHO.items():
        q = h[(h.source == s) & (h.seconds >= 3.5)]
        t = q.groupby("person").seconds.sum()
        who = [p for p in q.person.drop_duplicates() if t[p] >= 5][:n]
        for p in who:
            r = q[q.person == p].head(4)
            L.append(dict(reference=r.id.iloc[0], files="|".join(r.file), source=s, person=p))
    P = pd.DataFrame(L).sample(frac=1, random_state=5).reset_index(drop=True)
    g = np.random.default_rng(6)
    pick = []
    for p in P.person:
        c = say[say.person != p]
        pick.append(int(g.integers(len(c))))
    P["says"] = [say[say.person != p].id.iloc[i] for p, i in zip(P.person, pick)]
    P["says_file"] = P.says.map(say.set_index("id").file)
    P["job"] = np.arange(len(P))
    P.to_csv(f"{R}/change4_jobs.csv", index=False)
    print(len(P), "copies of", P.person.nunique(), "people,", P.says.nunique(), "sentences")
    print(P.source.value_counts().to_dict())


def main():
    import torch, vg_knnvc as K

    k, n = int(sys.argv[1]), int(sys.argv[2])
    J = pd.read_csv(f"{R}/change4_jobs.csv").iloc[k::n]
    os.makedirs(OUT, exist_ok=True)
    m, g = K.load()
    f = f"{R}/index/clones4_{k + 2}.csv"
    done = set(pd.read_csv(f).job) if os.path.exists(f) else set()
    o = open(f, "a", newline="")
    w = csv.writer(o)
    t0, made = time.time(), 0
    if not done:
        w.writerow(["job", "id", "maker", "reference", "source", "person", "seconds", "says"])

    def read(p, top):
        x, sr = sf.read(p)
        x = ways.to16(x, sr)[: top * 16000]
        return (x / (np.abs(x).max() + 1e-9) * 0.7).astype(np.float32)

    for r in J.itertuples():
        if r.job in done:
            continue
        try:
            pool = torch.cat([K.feats(m, read(p, 12)) for p in r.files.split("|")][:4])
            y = K.convert(g, K.feats(m, read(r.says_file, 8)), pool)
            name = f"own4_knnvc_{r.job:05d}"
            sf.write(f"{OUT}/{name}.flac", y / max(1.0, np.abs(y).max() * 1.02), 16000)
            w.writerow(
                [
                    r.job,
                    name,
                    "knnvc",
                    r.reference,
                    r.source,
                    r.person,
                    round(len(y) / 16000, 2),
                    "the words of recording " + r.says,
                ]
            )
            o.flush()
            made += 1
            if made % 25 == 0:
                print(f"{made} copies, {(time.time() - t0) / 60:.1f} min", flush=True)
        except Exception as e:
            print("skipped", r.job, repr(e)[:120], flush=True)
    print("DONE", made, f"{(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    plan() if sys.argv[1] == "plan" else main()
