"""From the trained listening part to the file for the website.
usage: python export3.py checkpoint.pt out_folder [bits of the 8 upper blocks: 4 or 8] [block]
The front (sliding windows and first layer) is stored with 8 bits, the upper layers with 4 or 8 bits. Compares the small file with the exact network on real windows.
"""

import sys, os, json, time, numpy as np, torch, onnx, onnxruntime as ort
from onnx import helper as h, numpy_helper as nh, TensorProto as T

sys.path.insert(0, "/voxguard/lab")
import ear3, to_onnx, tune


def load(ck):
    c = torch.load(ck, map_location="cpu")
    ear = ear3.load(c["top"])
    J = tune.Judge(ear, c["top"])
    J.load_state_dict(c["net"])
    J.eval()
    return ear.eval(), J, c  # the upper layers of "ear" are the trained ones (the judge shares them)


def store8(M, names):
    """Weights that cannot use small blocks (one big sliding-window layer): 8-bit numbers and one scale per output channel."""
    I = {i.name: i for i in M.graph.initializer}
    for n in names:
        w = nh.to_array(I[n])
        s = np.maximum(np.abs(w).reshape(len(w), -1).max(1), 1e-12) / 127
        q = np.clip(np.round(w / s.reshape(-1, *[1] * (w.ndim - 1))), -127, 127).astype(np.int8)
        M.graph.initializer.remove(I[n])
        M.graph.initializer.extend(
            [
                nh.from_array(q, n + "_q"),
                nh.from_array(s.astype(np.float32), n + "_s"),
                nh.from_array(np.zeros(len(w), np.int8), n + "_z"),
            ]
        )
        M.graph.node.insert(
            0, h.make_node("DequantizeLinear", [n + "_q", n + "_s", n + "_z"], [n], name="open_" + n, axis=0)
        )
    return M


def shrink(M, bits, block, front_nodes):
    from onnxruntime.quantization.matmul_nbits_quantizer import (
        MatMulNBitsQuantizer,
        DefaultWeightOnlyQuantConfig,
    )

    rest = [n.name for n in M.graph.node if n.op_type == "MatMul" and n.name not in front_nodes]
    q = MatMulNBitsQuantizer(
        M,
        algo_config=DefaultWeightOnlyQuantConfig(block_size=32, is_symmetric=True, accuracy_level=4, bits=8),
        nodes_to_exclude=rest,
    )
    q.process()
    M = q.model.model
    q = MatMulNBitsQuantizer(
        M,
        algo_config=DefaultWeightOnlyQuantConfig(
            block_size=block, is_symmetric=True, accuracy_level=4, bits=bits
        ),
    )
    q.process()
    return q.model.model


def better_scales(M):
    """Rounding to 4 bits: 16 steps for every block of 64 numbers. The usual rule fits the steps to the biggest number of the block, which wastes them when one number sticks out. Here every block tries 28 step sizes and keeps the one with the smallest squared error."""
    I = {i.name: i for i in M.graph.initializer}
    before = after = total = 0.0
    for n in M.graph.node:
        if n.op_type != "MatMulNBits":
            continue
        a = {q.name: q.i for q in n.attribute}
        if a["bits"] != 4:
            continue
        w = ORIGINAL[n.input[1]]
        K, N, bl = a["K"], a["N"], a["block_size"]
        nb = -(-K // bl)
        x = np.zeros((N, nb * bl), np.float32)
        x[:, :K] = w.T
        x = x.reshape(-1, bl)
        m = np.abs(x).max(1)
        big = x[np.arange(len(x)), np.abs(x).argmax(1)]
        best = np.full(len(x), np.inf, np.float32)
        S = np.ones(len(x), np.float32)
        old = None
        for sign in (1, -1):
            for f in np.linspace(1, 0.48, 14):
                sc = np.where(big > 0, -1, 1) * sign * np.maximum(m, 1e-12) * f / 8
                q = np.clip(np.round(x / sc[:, None]), -8, 7)
                e = ((q * sc[:, None] - x) ** 2).sum(1)
                old = e if old is None else old
                k = e < best
                best[k], S[k] = e[k], sc[k]
        q = (np.clip(np.round(x / S[:, None]), -8, 7) + 8).astype(np.uint8)
        before += float(old.sum())
        after += float(best.sum())
        total += float((x**2).sum())
        T_ = I[n.input[1]]
        new = nh.from_array((q[:, 0::2] | (q[:, 1::2] << 4)).reshape(tuple(T_.dims)), n.input[1])
        T_.CopyFrom(new)
        I[n.input[2]].CopyFrom(
            nh.from_array(S.astype(np.float32).reshape(tuple(I[n.input[2]].dims)), n.input[2])
        )
    print(
        "rounding error of the 4-bit layers: usual rule",
        round(100 * (before / total) ** 0.5, 1),
        "% of the size of the numbers, better steps",
        round(100 * (after / total) ** 0.5, 1),
        "%",
    )
    return M


ORIGINAL = {}


def make(ck, bits, block):
    ear, J, c = load(ck)
    with torch.no_grad():
        M = to_onnx.build(ear, c["top"], judge=J, cut=c["cut"])
    mm = [n for n in M.graph.node if n.op_type == "MatMul"]
    front = {n.name for n in mm[:8]}
    conv = [n for n in M.graph.node if n.op_type == "Conv"][
        0
    ]  # seven sliding-window layers and the step to 1,024 numbers
    for n in mm[:8]:
        assert n.input[1].startswith("w"), n
    if bits < 32:
        W = {
            n.input[1]: nh.to_array(next(i for i in M.graph.initializer if i.name == n.input[1]))
            for n in mm
            if n.name not in front and any(i.name == n.input[1] for i in M.graph.initializer)
        }
        M = store8(M, [conv.input[1]])
        M = shrink(M, bits, block, front)
        for (
            n
        ) in (
            M.graph.node
        ):  # the quantizer adds an ending to the names; the beginning tells which weight it was
            if n.op_type == "MatMulNBits" and any(q.name == "bits" and q.i == 4 for q in n.attribute):
                ORIGINAL[n.input[1]] = W[
                    next(k for k in sorted(W, key=len, reverse=True) if n.input[1].startswith(k + "_"))
                ]
        if bits == 4 and os.environ.get("STEPS", "better") == "better":
            M = better_scales(M)
    return ear, J, M


if __name__ == "__main__":
    ck, out = sys.argv[1], sys.argv[2]
    bits = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    block = int(sys.argv[4]) if len(sys.argv) > 4 else 64
    os.makedirs(out, exist_ok=True)
    torch.set_num_threads(2)
    ear, J, M = make(ck, bits, block)
    f = f"{out}/ear_{bits}_{block}.onnx"
    onnx.save(M, f)
    json.dump(dict(checkpoint=os.path.abspath(ck), bits=bits, block=block), open(f[:-5] + ".json", "w"))
    print(
        f,
        round(os.path.getsize(f) / 1e6, 1),
        "MB",
        {
            t: sum(n.op_type == t for n in M.graph.node)
            for t in ("MatMul", "MatMulNBits", "Conv", "DequantizeLinear")
        },
    )
    o = ort.SessionOptions()
    o.intra_op_num_threads = 1
    s = ort.InferenceSession(f, o, providers=["CPUExecutionProvider"])
    import soundfile as sf, pandas as pd, ways

    m = pd.read_csv(f"{tune.B}/raw/v3/master.csv", low_memory=False)
    m = m[(m.split == "train") & (m.seconds > 5)].groupby("label").sample(20, random_state=2)
    A, Bx, t = [], [], 0
    for r in m.itertuples():
        x, sr = sf.read(r.file)
        x, _ = ways.clean_up(ways.to16(x, sr), r.id)
        if x is None or len(x) < 64000:
            continue
        x = x[:64000].astype(np.float32)[None]
        t0 = time.time()
        Bx.append(float(s.run(["value"], {"sound": x})[0][0, 0]))
        t += time.time() - t0
        with torch.inference_mode():
            z = ear.front(torch.from_numpy(x))
            b = ear.bias(z.shape[1])
            for l in ear.L[: tune.CUT]:
                z = l(z, b)
            A.append(float(J(z)[0]))
    A, Bx = np.array(A), np.array(Bx)
    print(
        "windows",
        len(A),
        "| seconds per 4-second window",
        round(t / len(A), 2),
        "| difference of the value: middle",
        round(float(np.median(np.abs(A - Bx))), 3),
        "largest",
        round(float(np.abs(A - Bx).max()), 3),
        "| spread of the values",
        round(float(A.std()), 2),
        "| same side",
        int(((A > 0) == (Bx > 0)).sum()),
    )
