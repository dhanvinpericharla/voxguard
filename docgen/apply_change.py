"""Rebuilds the big file of the trained ear from the one that is already online and a small file with the changes (ear_change.xz, made by make_upload3.py).
Most of its numbers stay the same from version to version. So only the changes are uploaded: 6 MB instead of 43 MB. Runs inside the publishing workflow, in the main folder of the repository.
Both files are compared with their SHA-256 fingerprints. If anything is wrong, the program stops and nothing is published.
"""

import glob, hashlib, json, lzma, os

J = json.load(open("ear_change.json"))
F = sorted(glob.glob("site/models/ear/part*.bin"))
old = b"".join(open(f, "rb").read() for f in F)
assert (
    hashlib.sha256(old).hexdigest() == J["old"]
), "the ear online is not the one that the change was made for"
change = lzma.decompress(open("ear_change.xz", "rb").read())
assert len(change) == len(old), "different lengths"
new = (int.from_bytes(old, "little") ^ int.from_bytes(change, "little")).to_bytes(
    len(old), "little"
)  # a bit that is set in the change is turned over
assert hashlib.sha256(new).hexdigest() == J["new"], "the rebuilt ear is not right"
at = 0
for name, size in J["parts"]:
    open(name, "wb").write(new[at : at + size])
    at += size
assert at == len(new)
os.remove("ear_change.xz")
os.remove("ear_change.json")
print("the ear was rebuilt:", len(new), "bytes")
