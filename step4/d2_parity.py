"""Step 5 test: does the website give the same answers as Python?  usage: python d2_parity.py [number of files]
Takes validation recordings in three versions, sends them through the Python chain (vg_app.py, the clue code of Step 3, scikit-learn forest, the ear in NumPy) and through the website's engine in Node.
"""

import sys, os, json, subprocess, joblib, numpy as np, pandas as pd, soundfile as sf

sys.path.insert(0, "/voxguard/step4")
sys.path.insert(0, "/voxguard/code")
import vg_app as va, vg_features as vf, vg_phone as vp
from a1_cut_pieces import pieces
from c5_ear import logmel, scale
from g2_clue_judge import Judge

S = "/voxguard/step4"
A = "/voxguard/audio"
n = int(sys.argv[1]) if len(sys.argv) > 1 else 40
J = json.load(open(f"{S}/results_app/app_model.json"))
planned = joblib.load(f"{S}/forests/app.joblib")
T = dict(np.load(f"{S}/ears/{J['final']}.npz"))
from scipy.special import erf

gelu = lambda x: 0.5 * x * (1 + erf(x / np.sqrt(2)))
ln = lambda x, w, b: (lambda c: c / np.sqrt((c**2).mean(-1, keepdims=True) + 1e-5) * w + b)(
    x - x.mean(-1, keepdims=True)
)


def conv(x, W, b, st):
    D = len(W)
    p = np.pad(x, ((1, 1), (0, 0)))
    k = np.arange(0, len(x), st)
    return np.stack([p[k], p[k + 1], p[k + 2]], 1).reshape(len(k), -1) @ W.reshape(D, -1).T + b


def ear(x):
    z = scale(logmel(x))
    z = z[: len(z) // 2 * 2]
    h = gelu(conv(gelu(conv(z, T["conv1.w"], T["conv1.b"], 1)), T["conv2.w"], T["conv2.b"], 2))
    D = h.shape[1]
    f = np.exp(-np.log(10000) / (D // 2 - 1) * np.arange(D // 2))
    a = np.arange(len(h))[:, None] * f[None]
    h = h + np.c_[np.sin(a), np.cos(a)]
    L = [h]
    for b in range(2):
        g = lambda k: T[f"b{b}.{k}"]
        y = ln(h, g("ln1.w"), g("ln1.b"))
        s = lambda v: v.reshape(len(v), 8, -1).transpose(1, 0, 2)
        q, k, v = s(y @ g("q.w").T + g("q.b")), s(y @ g("k.w").T), s(y @ g("v.w").T + g("v.b"))
        w = q @ k.transpose(0, 2, 1) / np.sqrt(q.shape[-1])
        w = np.exp(w - w.max(-1, keepdims=True))
        w /= w.sum(-1, keepdims=True)
        h = h + (w @ v).transpose(1, 0, 2).reshape(len(h), D) @ g("o.w").T + g("o.b")
        h = h + gelu(ln(h, g("ln2.w"), g("ln2.b")) @ g("up.w").T + g("up.b")) @ g("down.w").T + g("down.b")
        L.append(h)
    Y = np.concatenate([L[d] for d in (T["depth"] if "depth" in T else (2,))], 1)
    out = float(Y.mean(0) @ T["head.mean"] + Y.std(0) @ T["head.spread"] + T["head_b"])
    if "look.w" in T:
        a = L[2][::2] @ T["look.w"].T + T["look.b"]
        a = 0.5 * a * (1 + np.tanh(np.sqrt(2 / np.pi) * (a + 0.044715 * a**3)))
        out += float(a.mean(0) @ T["look.mean"] + np.sqrt(a.var(0) + 1e-5) @ T["look.spread"])
    return out


lg = lambda p: np.log(p / (1 - p))
m = J["mix"]
ids = pd.read_csv("/voxguard/package/VoxGuard_Step4_Package/data/clues_all_clips.csv", low_memory=False)
ids = ids[
    (ids.split == "val") & (ids.version == "clean") & (ids.system_role != "hold_out") & (ids.duration_s >= 5)
].clip_id.sample(n // 3 + 1, random_state=3)
files = [
    f"{A}/{v}/{c}.{'flac' if v == 'clean' else 'wav'}"
    for c in ids
    for v in ("clean", "phone_ideal", "phone_real")
][:n]
open("/tmp/parity.txt", "w").write("\n".join(files))
subprocess.run(["node", f"{S}/d2_parity.mjs", "/tmp/parity.txt", "/tmp/parity.json"], check=True)
W = json.load(open("/tmp/parity.json"))
D, C = [], []
for f, j in zip(files, W):
    x, sr = sf.read(f)
    x = va.clean_up(x, sr, f)
    if "problem" in j:
        print("website says", j["problem"], os.path.basename(f))
        continue
    cut = pieces(len(x) / 16000)
    V = []
    for (a, b), q in zip(cut, j["pieces"]):
        z = x[int(a * 16000) : int(round(b * 16000)) if b < len(x) / 16000 else len(x)]
        c = vf.measure(vp.phone_ideal(z), 8000)
        p = planned.score(pd.DataFrame([{k: c.get(k, np.nan) for k in planned.clues}]))[0]
        F = m["forest"][0] * lg(np.clip(p, 1e-4, 1 - 1e-4)) + m["forest"][1]
        E = m["ear"][0] * ear(z) + m["ear"][1]
        V.append(m["share"] * F + (1 - m["share"]) * E)
        D.append((os.path.basename(f), F, q["forest"], E, q["ear"]))
    k = J["calibrate"]
    pr = 1 / (1 + np.exp(-(k["a"] * np.mean(V) + k["b"])))
    w = "fake" if pr >= J["limits"]["fake"] else "real" if pr <= J["limits"]["real"] else "unsure"
    C.append((os.path.basename(f), len(cut) == len(j["pieces"]), pr, j["p"], w, j["word"]))
D, C = pd.DataFrame(D, columns=["file", "forest_py", "forest_js", "ear_py", "ear_js"]), pd.DataFrame(
    C, columns=["file", "same_pieces", "p_py", "p_js", "word_py", "word_js"]
)
C.to_csv(f"{S}/results_app/parity_answers.csv", index=False)
D.to_csv(f"{S}/results_app/parity_pieces.csv", index=False)
print(
    len(C),
    "recordings,",
    len(D),
    "pieces | same number of pieces:",
    int(C.same_pieces.sum()),
    "| same word:",
    int((C.word_py == C.word_js).sum()),
    "| chance-of-AI difference: median %.4f, largest %.4f"
    % ((C.p_py - C.p_js).abs().median(), (C.p_py - C.p_js).abs().max()),
)
print(
    "correlation forest %.5f ear %.5f"
    % (np.corrcoef(D.forest_py, D.forest_js)[0, 1], np.corrcoef(D.ear_py, D.ear_js)[0, 1])
)
