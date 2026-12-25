import re, subprocess, sys, os

sys.path.insert(0, "/voxguard/lab")
import sources as S

T = "/voxguard/raw/v3/trees"
for k, repo, pat, system, lic, o in S.AI + [S.OPENSPEECH] + S.HUMAN:
    d = f"{T}/{repo.replace('/', '_')}"
    if not os.path.isdir(d):
        subprocess.run(
            [
                "git",
                "clone",
                "-q",
                "--depth",
                "1",
                "--filter=blob:none",
                "--no-checkout",
                f"https://github.com/{repo}",
                d,
            ],
            env=dict(os.environ, GIT_TERMINAL_PROMPT="0"),
        )
    F = [
        f
        for f in subprocess.run(
            ["git", "-c", "core.quotepath=off", "-C", d, "ls-tree", "-r", "--name-only", "HEAD"],
            capture_output=True,
            text=True,
        ).stdout.split("\n")
        if re.search(pat, f)
    ]
    L = o.get("lang", "en")
    en = len(F) if L == "en" else 0 if L == "other" else sum(bool(re.search(L, f)) for f in F)
    print(f"{k:18s} {system:18s} {len(F):5d} files, English {en:4d} | {F[len(F) // 2] if F else ''}"[:170])
