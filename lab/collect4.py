"""Fetch the recordings named in sources.py from their public repositories, turn them into 16 kHz mono sound and write down where each one came from.
usage: python collect.py key ...   (or: all_ai | all_human | openspeech)     writes raw/v3/clips/<key>/*.flac and raw/v3/index/<key>.csv
Every file: silent ends cut, at least 1.5 s of talking. Long files give several pieces of 12 s from different places. Short phrases of one voice are put together with short pauses.
"""

import re, os, sys, csv, subprocess, hashlib, json, numpy as np, soundfile as sf

sys.path.insert(0, "/voxguard/lab")
import sources4 as S, vg_features as vf

R = "/voxguard/raw/v3"
T = f"{R}/trees"
seed_of = lambda s: int.from_bytes(hashlib.sha256(s.encode()).digest()[:8], "little")


def load(f, most=1500):
    p = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-t",
            str(most),
            "-i",
            f,
            "-map",
            "0:a:0",
            "-f",
            "f32le",
            "-ar",
            "16000",
            "-ac",
            "1",
            "-",
        ],
        capture_output=True,
    )
    return np.frombuffer(p.stdout, "<f4").astype(float)


def rate(f):
    p = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=codec_name,sample_rate,bit_rate",
            "-of",
            "csv=p=0",
            f,
        ],
        capture_output=True,
        text=True,
    ).stdout.strip()
    return p.replace("\n", " ")


def talk(x):
    m = np.abs(x).max() if len(x) else 0
    if m < 1e-4:
        return []
    q, h = vf.vad_prob(x / m * 0.7, 16000)
    return vf.segments(q, h)


def trim(x):
    s = talk(x)
    if not s:
        return None, 0.0
    i, j = max(0, int((s[0][0] - 0.10) * 16000)), min(len(x), int((s[-1][1] + 0.10) * 16000))
    return x[i:j], sum(b - a for a, b in s)


def one(k, repo, pat, system, lic, o):
    d = f"{T}/{repo.replace('/', '_')}"
    os.makedirs(f"{R}/clips/{k}", exist_ok=True)
    os.makedirs(f"{R}/index", exist_ok=True)
    git = ["git", "-c", "core.quotepath=off", "-C", d]
    F = [
        f
        for f in subprocess.run(
            [*git, "ls-tree", "-r", "--name-only", "HEAD"], capture_output=True, text=True
        ).stdout.split("\n")
        if re.search(pat, f) and (not o.get("who") or o["who"](f))
    ]
    F = sorted(F, key=lambda f: seed_of(f))[: o["cap"]]
    commit = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    W = f"{R}/work_{k}"
    os.makedirs(W, exist_ok=True)
    want = {
        q.split("\t", 1)[1]: q.split()[2]
        for q in subprocess.run([*git, "ls-tree", "-r", "HEAD"], capture_output=True, text=True).stdout.split(
            "\n"
        )
        if q
    }
    ids = (
        "\n".join(sorted({want[f] for f in F if f in want})) + "\n"
    )  # all files of one source in a single transfer
    p = subprocess.run(
        [
            "git",
            "-C",
            d,
            "-c",
            "fetch.negotiationAlgorithm=noop",
            "-c",
            "gc.auto=0",
            "-c",
            "maintenance.auto=false",
            "fetch",
            "origin",
            "--no-tags",
            "--no-write-fetch-head",
            "--recurse-submodules=no",
            "--filter=blob:none",
            "--stdin",
        ],
        input=ids,
        capture_output=True,
        text=True,
    )
    if p.returncode:
        print(k, "fetch:", p.stderr[-300:], flush=True)
    for i in range(0, len(F), 400):
        p = subprocess.run(
            [
                "git",
                "-C",
                d,
                "-c",
                "gc.auto=0",
                f"--work-tree={W}",
                "checkout",
                "HEAD",
                "--",
                *[f":(literal){f}" for f in F[i : i + 400]],
            ],
            capture_output=True,
            text=True,
            env=dict(os.environ, GIT_LFS_SKIP_SMUDGE="1"),
        )
        if p.returncode:
            print(k, "checkout:", p.stderr[-300:], flush=True)
    rows, n, buf = [], 0, {}
    L = o.get("lang", "en")

    def save(x, t, paths, voice, fmt):
        nonlocal n
        name = f"{k}_{n:05d}"
        sf.write(
            f"{R}/clips/{k}/{name}.flac", np.clip(x * min(1, 0.98 / (np.abs(x).max() + 1e-9)), -1, 1), 16000
        )
        n += 1
        lang = (
            o["who"](paths[0])[1]
            if o.get("who")
            else L if L in ("en", "other") else "en" if re.search(L, paths[0]) else "other"
        )
        s = system
        if system == "by_folder":
            s = voice.split("/")[0]
        rows.append(
            dict(
                id=name,
                key=k,
                label=int(system != "human"),
                system=s,
                voice=voice,
                lang=lang,
                seconds=round(len(x) / 16000, 2),
                talk=round(t, 2),
                format=fmt,
                repo=repo,
                commit=commit[:12],
                path=" + ".join(paths[:6]) + (" ..." if len(paths) > 6 else ""),
                license=lic,
            )
        )

    for f in sorted(F) if o.get("join") else F:
        p = f"{W}/{f}"
        m = re.search(pat, f)
        v = o["who"](f)[0] if o.get("who") else (m.groupdict().get("v") or "") if m else ""
        if not os.path.exists(p) or os.path.getsize(p) < 1500:
            continue
        x = load(p)
        fmt = rate(p)
        if len(x) < 8000:
            continue
        if o.get("join") and len(x) < 6 * 16000:  # short phrases of one voice become one longer clip
            y, t = trim(x)
            if y is None:
                continue
            b = buf.setdefault(v, dict(x=[], t=0.0, p=[], f=fmt))
            g = np.random.default_rng(seed_of(f))
            b["x"] += [y / (np.sqrt(np.mean(y**2)) + 1e-9) * 0.05, np.zeros(int(g.uniform(0.2, 0.6) * 16000))]
            b["t"] += t
            b["p"].append(f)
            if sum(map(len, b["x"])) > g.uniform(5, 11) * 16000:
                save(np.concatenate(b["x"][:-1]), b["t"], b["p"], v, b["f"])
                del buf[v]
            continue
        parts = o.get("parts", 1)
        if len(x) > 20 * 16000:  # long file: pieces of 12 s from different places
            q = len(x) // (12 * 16000)
            g = np.random.default_rng(seed_of(f))
            pick = sorted(g.choice(q, min(q, parts), replace=False))
            Z = [x[j * 12 * 16000 : (j + 1) * 12 * 16000] for j in pick]
        else:
            Z = [x]
        for z in Z:
            y, t = trim(z)
            if y is not None and t >= 1.5:
                save(y, t, [f], v or os.path.splitext(os.path.basename(f))[0], fmt)
    if rows:
        w = csv.DictWriter(open(f"{R}/index/{k}.csv", "w", newline=""), fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    subprocess.run(["rm", "-rf", W])
    print(
        f"{k:18s} {system:18s} files {len(F):5d} -> clips {len(rows):5d}, {sum(r['seconds'] for r in rows) / 60:7.1f} min, English {sum(r['lang'] == 'en' for r in rows):5d}",
        flush=True,
    )


A = {q[0]: q for q in S.AI + S.HUMAN}
K = sum(
    [
        [q[0] for q in S.AI] if a == "all_ai" else [q[0] for q in S.HUMAN] if a == "all_human" else [a]
        for a in sys.argv[1:]
    ],
    [],
)
for k in K:
    if os.path.exists(f"{R}/index/{k}.csv"):
        continue
    try:
        one(*A[k])
    except Exception as e:
        print(k, "FAILED", repr(e)[:300], flush=True)
