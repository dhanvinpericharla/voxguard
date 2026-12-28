"""Packs repo/ into one zip and cuts it into parts that a web form accepts. The code download is left out (the publishing workflow makes it itself).
Files that are online already and did not change are left out, too. Files that are online but no longer exist are named in remove.txt.
The trained ear is not sent as a whole: ear_change.xz holds only what is different from the ear online, and docgen/apply_change.py puts the new one together there.
publish/files_online_now.txt holds one line for every file online: its Git fingerprint and its name (from git ls-tree).
usage: python make_upload3.py [only these paths ...]      writes publish/upload.zip.aa, .ab ..."""

import glob, hashlib, json, lzma, os, sys, zipfile

B = "/voxguard"
R = f"{B}/repo"
P = f"{B}/publish"
[os.remove(f) for f in glob.glob(f"{P}/upload.zip.*")]
only = sys.argv[1:]
here = [
    os.path.relpath(os.path.join(d, f), R)
    for d, _, F in sorted(os.walk(R))
    for f in sorted(F)
    if f != "voxguard-code.zip"
]
online = dict(reversed(l.split(" ", 1)) for l in open(f"{P}/files_online_now.txt").read().split("\n") if l)
gone = [f for f in online if f not in set(here) and not f.startswith(".github/")]


def git(f):
    b = open(f"{R}/{f}", "rb").read()
    return hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest()


new = [f for f in here if online.get(f) != git(f)]
same = len(here) - len(new)
ear = sorted(f for f in here if f.startswith("site/models/ear/"))
before = f"{B}/site3/models/ear"
extra = {}
if any(f in new for f in ear) and not only:
    for f in ear:
        b = open(f"{before}/{os.path.basename(f)}", "rb").read()
        assert hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest() == online[f], f + " online is another one"
    o, n = (
        b"".join(open(f"{d}/{os.path.basename(f)}", "rb").read() for f in ear)
        for d in (before, f"{R}/site/models/ear")
    )
    assert len(o) == len(n)
    x = (int.from_bytes(o, "little") ^ int.from_bytes(n, "little")).to_bytes(len(n), "little")
    sha = lambda q: hashlib.sha256(q).hexdigest()
    extra = {
        "ear_change.xz": lzma.compress(x, preset=9 | lzma.PRESET_EXTREME),
        "ear_change.json": json.dumps(
            dict(old=sha(o), new=sha(n), parts=[(f, os.path.getsize(f"{R}/{f}")) for f in ear])
        ),
    }
    new = [f for f in new if f not in ear]
with zipfile.ZipFile("/tmp/upload.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
    n = 0
    for f in new:
        if not only or any(f.startswith(o) for o in only):
            z.write(f"{R}/{f}", f)
            n += 1
    for name, b in extra.items():
        z.writestr(zipfile.ZipInfo(name, (2026, 12, 28, 12, 0, 0)), b)
    if gone and not only:
        z.writestr("remove.txt", "\n".join(gone) + "\n")
b = open("/tmp/upload.zip", "rb").read()
size = 3_700_000
parts = [b[i : i + size] for i in range(0, len(b), size)]
assert len(parts) <= 26 * 26
for i, q in enumerate(parts):
    open(f"{P}/upload.zip.{chr(97 + i // 26)}{chr(97 + i % 26)}", "wb").write(q)
print(
    n,
    "new or changed files,",
    same,
    "unchanged,",
    round(len(b) / 1e6, 2),
    "MB,",
    len(parts),
    "parts |",
    len(gone),
    "old files to remove:",
    gone[:12],
)
