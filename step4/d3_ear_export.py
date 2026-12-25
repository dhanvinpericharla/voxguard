"""Step 5. Writes the trained ear into the website: models/ear.json (names, sizes) and models/ear.bin (numbers).
Tables of weights are stored as whole numbers from -127 to 127 with one scale per output, which makes the download four times smaller.
"""

import json, os, numpy as np

SITE = "/voxguard/site/models"


def from_onnx(path="/voxguard/models/more/whisper_base_front2.onnx", blocks=2):
    """Whisper's own numbers, before our training."""
    import onnx
    from onnx import numpy_helper as nh

    m = onnx.load(path)
    I = {i.name: nh.to_array(i).astype(np.float32) for i in m.graph.initializer}
    N = {n.name: n for n in m.graph.node}
    A = "/audioEncoder/"

    def mat(n):
        q = N[f"{A}{n}/MatMul"]
        return next(I[i] for i in q.input if i in I).T  # stored as [inputs, outputs]

    def bias(n):
        q = N[f"{A}{n}/Add"]
        return next(I[i] for i in q.input if i in I)

    T = {}
    for i in (1, 2):
        c = N[f"{A}conv{i}/Conv"]
        w = I[c.input[1]]
        T[f"conv{i}.w"] = w.transpose(0, 2, 1).reshape(len(w), -1)
        T[f"conv{i}.b"] = I[c.input[2]]
    for b in range(blocks):
        p = f"blocks.{b}."
        T.update(
            {
                f"b{b}.ln1.w": I[f"audioEncoder.{p}attn_ln.weight"],
                f"b{b}.ln1.b": I[f"audioEncoder.{p}attn_ln.bias"],
                f"b{b}.ln2.w": I[f"audioEncoder.{p}mlp_ln.weight"],
                f"b{b}.ln2.b": I[f"audioEncoder.{p}mlp_ln.bias"],
            }
        )
        for a, n, hb in (
            ("q", "attn/query", 1),
            ("k", "attn/key", 0),
            ("v", "attn/value", 1),
            ("o", "attn/out", 1),
            ("up", "mlp/mlp.0", 1),
            ("down", "mlp/mlp.2", 1),
        ):
            T[f"b{b}.{a}.w"] = mat(f"{p[:-1]}/{n}")
            T.update({f"b{b}.{a}.b": bias(f"{p[:-1]}/{n}")} if hb else {})
    return T


def quantise(w):
    s = np.abs(w).max(1) / 127
    s[s == 0] = 1
    return np.round(w / s[:, None]).clip(-127, 127).astype(np.int8), s.astype(np.float32)


def save(T, head_mean, head_spread, head_b, folder=SITE, whole=True, depth=(2,), look_every=2):
    """T: all other numbers of the ear (Whisper's two blocks and, when used, the detectors look.w, look.b, look.mean, look.spread). depth: the layers that the last sum reads."""
    buf, info = bytearray(), {}

    def put(a):
        nonlocal buf
        buf += b"\0" * (-len(buf) % 4)
        at = len(buf)
        buf += a.tobytes()
        return at

    for k, v in {**T, "head.mean": head_mean, "head.spread": head_spread}.items():
        v = np.asarray(v, np.float32)
        if v.ndim == 2 and whole:
            q, s = quantise(v)
            info[k] = dict(shape=list(v.shape), at=put(q), scale=put(s))
        else:
            info[k] = dict(shape=list(v.shape), at=put(v))
    buf += b"\0" * (-len(buf) % 4)
    os.makedirs(folder, exist_ok=True)
    open(f"{folder}/ear.bin", "wb").write(bytes(buf))
    json.dump(
        dict(
            width=int(T["conv1.b"].size),
            blocks=1 + max(int(k[1]) for k in T if k[0] == "b"),
            depth=[int(d) for d in depth],
            look_every=look_every,
            head_b=float(head_b),
            tensors=info,
        ),
        open(f"{folder}/ear.json", "w"),
    )
    print("ear.bin", round(len(buf) / 1e6, 2), "MB")
