"""Collects every program of VoxGuard in one tidy folder (repo/): neutral paths, one statement per line, and a check that the tidied files still do exactly the same.
Then it makes the website (version 4) ready for publishing: the list of files that work without internet, the drawer for the big files, and the code as a download.
usage: python make_repo4.py"""

import ast, glob, hashlib, json, os, re, shutil, subprocess, sys, zipfile

B = "/voxguard"
R = f"{B}/repo"
J = json.load(open(f"{B}/docgen/codebook_files.json"))
files = [f["name"] for p in J["parts"] for f in p["files"]]
src = lambda f: f"{B}/" + (
    "site4/" + f[5:] if f.startswith("site/") else "site/" + f[9:] if f.startswith("version2/") else f
)
missing = [f for f in files if not os.path.exists(src(f))]
assert not missing, missing
own = ("site/", "version2/")
shutil.rmtree(R, ignore_errors=True)
os.makedirs(R)
shutil.copytree(f"{B}/site4", f"{R}/site", ignore=shutil.ignore_patterns("voxguard-code.zip"))
shutil.copytree(
    f"{B}/site",
    f"{R}/version2",
    ignore=shutil.ignore_patterns("voxguard-code.zip", "sw.js", "fonts", "examples"),
)
for f in files:
    if f.startswith(own):
        continue
    os.makedirs(os.path.dirname(f"{R}/{f}"), exist_ok=True)
    s = open(src(f), encoding="utf8").read()
    s = s.replace("/voxguard", "/voxguard").replace("/voxguard/", "/voxguard/")
    s = re.sub("/" + r"root/\.claude[^\s\"']*", "/plugins", s)
    open(f"{R}/{f}", "w", encoding="utf8").write(s)
for f in ("lab/clue_groups.json",):
    shutil.copy(f"{B}/{f}", f"{R}/{f}")


def tree(p):  # the meaning of a program, without spaces at the ends of its notes
    t = ast.parse(open(p, encoding="utf8").read())
    for n in ast.walk(t):
        if isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str):
            n.value.value = " ".join(n.value.value.split())
    return ast.dump(t)


py = [f"{R}/{f}" for f in files if f.endswith(".py")]
before = {p: tree(p) for p in py}
for i in range(0, len(py), 8):
    subprocess.run(
        ["autopep8", "-i", "-a", "-a", "--max-line-length", "200", "--select=E701,E702", *py[i : i + 8]],
        check=True,
    )
subprocess.run(["black", "-q", "-l", "110", *py], check=True)
bad = [p for p in py if tree(p) != before[p]]
js = [f"{R}/{f}" for f in files if f.endswith((".mjs", ".js")) and not f.startswith(own)]
if js:
    subprocess.run(["prettier", "--write", "--log-level", "warn", "--print-width", "110", *js], check=True)
for p in js:
    subprocess.run(["node", "--check", p], check=True)
print(
    len(files),
    "files |",
    "python files whose meaning changed while tidying:",
    [p.split("repo/")[1] for p in bad],
)
left = subprocess.run(
    [
        "grep",
        "-rlE",
        "/home/" + "claude|/" + "root/",
        R,
        "--include=*.py",
        "--include=*.js",
        "--include=*.mjs",
        "--include=*.sh",
        "--include=*.md",
        "--include=*.json",
        "--include=*.csv",
        "--include=*.html",
    ],
    capture_output=True,
    text=True,
).stdout.split()
print("files with private paths:", left)

# ---------------------------------------------------------------- records, readme, license
os.makedirs(f"{R}/docs")
[shutil.copy(f"{B}/docs/{f}", f"{R}/docs/{f}") for f in sorted(os.listdir(f"{B}/docs"))]
[os.chmod(f"{R}/docs/{f}", 0o644) for f in os.listdir(f"{R}/docs")]
[shutil.copy(f"{B}/repo_extra/{f}", f"{R}/{f}") for f in os.listdir(f"{B}/repo_extra")]
for f in os.listdir(f"{R}/docs"):
    s = open(f"{R}/docs/{f}", encoding="utf8").read()
    assert "/" + "root/" not in s and "@" not in s.replace("@import", ""), f
# ---------------------------------------------------------------- the results of both experiments, so that anybody can count again
E1, E2 = f"{R}/results/experiment1", f"{R}/results/experiment2"
os.makedirs(E1)
os.makedirs(E2)
S = f"{B}/step4"
take = {
    "results_test/errors.csv": "planned_models_errors.csv",
    "results_test/hypotheses.json": "planned_models_hypotheses.json",
    "results_test/recordings.csv": "planned_models_every_recording.csv",
    "results_app/summary_test.json": "software_summary.json",
    "results_app/calibration_test.json": "software_confidence.json",
}
for a, b in take.items():
    shutil.copy(f"{S}/{a}", f"{E1}/{b}")
for kind, b in (("test", "software_every_recording.csv"), ("calls", "software_real_calls.csv")):
    L = [
        open(f, encoding="utf8").read().strip().split("\n")
        for f in sorted(glob.glob(f"{S}/results_app/{kind}_[0-9].csv"))
    ]
    open(f"{E1}/{b}", "w", encoding="utf8").write("\n".join([L[0][0]] + [l for q in L for l in q[1:]]) + "\n")
for f in sorted(glob.glob(f"{B}/results3/*")):
    shutil.copy(f, f"{E2}/{os.path.basename(f)}")
E3 = f"{R}/results/experiment3"
os.makedirs(E3)
[shutil.copy(f, f"{E3}/{os.path.basename(f)}") for f in sorted(glob.glob(f"{B}/results4/*"))]
shutil.copy(f"{B}/docgen/sources4_every_recording.csv", f"{E3}/sources_of_every_recording.csv")
shutil.copy(f"{B}/street/clue_groups_copies.csv", f"{E3}/clue_groups_ready_made_and_copies.csv")
if os.path.exists(f"{B}/docgen/sources3_every_recording.csv"):
    shutil.copy(f"{B}/docgen/sources3_every_recording.csv", f"{E2}/sources_of_every_recording.csv")
# ---------------------------------------------------------------- the website, ready to publish
S = f"{R}/site"
own = sorted(os.path.relpath(os.path.join(d, f), S) for d, _, F in os.walk(S) for f in F)
big = [f for f in own if f.startswith("models/ear/") or (f.startswith("engine/ort/") and f.endswith(".wasm"))]
keep = [f for f in own if not f.startswith("examples/") and f not in ("sw.js", "index.html") and f not in big]
h, e = hashlib.sha256(), hashlib.sha256()
for f in own:
    h.update(f.encode())
    h.update(open(f"{S}/{f}", "rb").read())
for f in big:
    e.update(f.encode())
    e.update(open(f"{S}/{f}", "rb").read())
s = open(f"{S}/sw.js", encoding="utf8").read()
assert all(q in s for q in ("__VERSION__", "__FILES__", "__EAR__", "__BIG__"))
open(f"{S}/sw.js", "w", encoding="utf8").write(
    s.replace("__VERSION__", h.hexdigest()[:12])
    .replace("__FILES__", json.dumps(["./", *keep]))
    .replace("__EAR__", e.hexdigest()[:12])
    .replace("__BIG__", json.dumps(big))
)
with zipfile.ZipFile(f"{S}/voxguard-code.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
    for d, _, F in sorted(os.walk(R)):
        for f in sorted(F):
            if f != "voxguard-code.zip" and os.path.relpath(os.path.join(d, f), S) not in big:
                z.write(os.path.join(d, f), "voxguard/" + os.path.relpath(os.path.join(d, f), R))
mb = lambda L: round(sum(os.path.getsize(f"{S}/{f}") for f in L) / 1e6, 1)
print(
    "website:",
    len(own) + 1,
    "files,",
    mb(own),
    "MB, of that big files",
    mb(big),
    "MB | code download",
    round(os.path.getsize(f"{S}/voxguard-code.zip") / 1e6, 1),
    "MB | whole folder",
    round(sum(os.path.getsize(os.path.join(d, f)) for d, _, F in os.walk(R) for f in F) / 1e6, 1),
    "MB",
)
