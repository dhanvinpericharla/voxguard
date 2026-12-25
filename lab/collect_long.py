"""Longer recordings of the TEST collections, for the question "how long must a recording be?" (4, 10 and 30 seconds). Nothing here is ever used for training.
AI: one unbroken piece of up to 34 s from every original file that is long enough. People: AMI meetings (unbroken); LibriSpeech and Ocean speakers: sentences of the same person with short pauses.
usage: python collect_long.py       writes raw/v3/clips_long/*.flac and raw/v3/long.csv"""

import os, re, sys, subprocess, numpy as np, pandas as pd, soundfile as sf

sys.argv = [sys.argv[0]]
sys.path.insert(0, "/voxguard/lab")
import collect as C, sources as S

R = C.R
O = f"{R}/clips_long"
os.makedirs(O, exist_ok=True)
rows = []
A = {q[0]: q for q in S.AI + [S.OPENSPEECH] + S.HUMAN}


def save(name, x, t, **k):
    sf.write(f"{O}/{name}.flac", np.clip(x * min(1, 0.98 / (np.abs(x).max() + 1e-9)), -1, 1), 16000)
    rows.append(
        dict(id=name, file=f"{O}/{name}.flac", seconds=round(len(x) / 16000, 2), talk=round(t, 2), **k)
    )


for k in (
    "eleven_audiologs",
    "eleven_harbor",
    "kokoro_auditions",
    "openai_cookbook",
    "gemini_podcast",
    "qwen_voxloop",
    "edge_bookstudio",
    "openspeech",
    "ami_cookbook",
):
    _, repo, pat, system, lic, o = A[k]
    d = f"{C.T}/{repo.replace('/', '_')}"
    git = ["git", "-c", "core.quotepath=off", "-C", d]
    have = pd.read_csv(f"{R}/index/{k}.csv")
    used = sorted({p for q in have.path for p in q.replace(" ...", "").split(" + ")})
    W = f"{R}/work_long_{k}"
    os.makedirs(W, exist_ok=True)
    n = 0
    for i in range(0, len(used), 300):
        subprocess.run(
            [
                *git,
                "-c",
                "gc.auto=0",
                f"--work-tree={W}",
                "checkout",
                "HEAD",
                "--",
                *[f":(literal){f}" for f in used[i : i + 300]],
            ],
            capture_output=True,
            env=dict(os.environ, GIT_LFS_SKIP_SMUDGE="1"),
        )
    for f in used:
        p = f"{W}/{f}"
        if not os.path.exists(p):
            continue
        x = C.load(p)
        if len(x) < 31 * 16000:
            continue
        m = re.search(pat, f)
        v = (m.groupdict().get("v") or "") if m else ""
        v = v or os.path.splitext(os.path.basename(f))[0]
        g = np.random.default_rng(C.seed_of("long|" + f))
        parts = 30 if k == "ami_cookbook" else 2
        q = max(1, len(x) // (34 * 16000))
        pick = sorted(g.choice(q, min(q, parts), replace=False))
        for j in pick:
            y, t = C.trim(x[j * 34 * 16000 : (j + 1) * 34 * 16000])
            if y is None or len(y) < 30.5 * 16000 or t < 18:
                continue
            save(
                f"long_{k}_{n:04d}",
                y,
                t,
                label=int(system != "human"),
                system=system if system != "by_folder" else v.split("/")[0],
                source=k,
                person=f"{k}:{v}",
                path=f,
                license=lic,
            )
            n += 1
    subprocess.run(["rm", "-rf", W])
    print(k, len(used), "files ->", n, "long pieces", flush=True)
M = pd.read_csv(f"{R}/master.csv", low_memory=False)
H = M[(M.split == "test") & (M.label == 0) & M.source.isin(["libri_dev", "ocean762"])]
for (src, p), q in H.groupby(["source", "person"]):
    g = np.random.default_rng(C.seed_of("long|" + p))
    q = q.sample(frac=1, random_state=int(C.seed_of(p) % 2**31))
    buf, used, n, most = [], [], 0, 2 if src == "libri_dev" else 1
    for r in q.itertuples():
        x, _ = sf.read(r.file)
        buf += [x / (np.sqrt(np.mean(x**2)) + 1e-9) * 0.05, np.zeros(int(g.uniform(0.25, 0.6) * 16000))]
        used.append(r.id)
        if sum(map(len, buf)) >= 32 * 16000:
            y, t = C.trim(np.concatenate(buf[:-1])[: 34 * 16000])
            if y is not None and len(y) >= 30.5 * 16000:
                save(
                    f"long_{src}_{p.split(':')[-1]}_{n}",
                    y,
                    t,
                    label=0,
                    system="human",
                    source=src,
                    person=p,
                    path=" + ".join(used),
                    license=r.license,
                )
                n += 1
            buf, used = [], []
            if n == most:
                break
d = pd.DataFrame(rows)
d.to_csv(f"{R}/long.csv", index=False)
print(
    d.groupby(["label", "source"])
    .agg(n=("id", "size"), voices=("person", "nunique"), seconds=("seconds", "median"))
    .to_string()
)
