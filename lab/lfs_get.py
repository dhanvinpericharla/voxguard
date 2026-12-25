"""Fetch chosen files of a public GitHub repository through Git LFS (the way GitHub stores big files).
usage: python lfs_get.py owner/repo pointers.tsv outdir [workers]     pointers.tsv: path <tab> sha256 <tab> size
"""

import sys, os, json, hashlib, urllib.request, concurrent.futures as cf, time

repo, tsv, out = sys.argv[1:4]
workers = int(sys.argv[4]) if len(sys.argv) > 4 else 8
os.makedirs(out, exist_ok=True)
L = [l.rstrip("\n").split("\t") for l in open(tsv)]
L = [(p, o, int(s)) for p, o, s in L]
todo = [q for q in L if not os.path.exists(os.path.join(out, os.path.basename(q[0])))]


def batch(B):
    r = urllib.request.Request(
        f"https://github.com/{repo}.git/info/lfs/objects/batch",
        data=json.dumps(
            {
                "operation": "download",
                "transfers": ["basic"],
                "objects": [{"oid": o, "size": s} for _, o, s in B],
            }
        ).encode(),
        headers={
            "Accept": "application/vnd.git-lfs+json",
            "Content-Type": "application/vnd.git-lfs+json",
            "User-Agent": "git-lfs/3.4.1",
        },
    )
    return {q["oid"]: q for q in json.load(urllib.request.urlopen(r, timeout=60))["objects"]}


def get(q, info):
    a = info["actions"]["download"]
    d = urllib.request.urlopen(
        urllib.request.Request(a["href"], headers=a.get("header", {})), timeout=120
    ).read()
    if hashlib.sha256(d).hexdigest() != q[1]:
        raise ValueError("checksum " + q[0])
    f = os.path.join(out, os.path.basename(q[0]))
    open(f + ".part", "wb").write(d)
    os.replace(f + ".part", f)
    return len(d)


t0, n, tot = time.time(), 0, 0
for i in range(0, len(todo), 100):
    B = todo[i : i + 100]
    J = batch(B)
    miss = [q for q in B if "actions" not in J.get(q[1], {})]
    if miss:
        print("not available:", len(miss), J.get(miss[0][1]), flush=True)
    with cf.ThreadPoolExecutor(workers) as ex:
        for s in ex.map(lambda q: get(q, J[q[1]]), [q for q in B if q not in miss]):
            n += 1
            tot += s
    if i % 500 == 0:
        print(n, "of", len(todo), round(tot / 1e6), "MB", round(time.time() - t0), "s", flush=True)
print("DONE", n, "files", round(tot / 1e6), "MB", round(time.time() - t0), "s")
