"""Writes the listening part (ear3.py) as an ONNX file, the format that browsers can run.
usage: python to_onnx.py layers out.onnx [bits]      bits: 32 (exact), 8 or 4 (weights rounded in small blocks, smaller file)
Input  "sound": [1, samples] at 16 kHz.   Output "heard": [kept layers, 2 x 1024], average and spread over time of every kept layer.
"""

import sys, math, numpy as np, onnx, torch
from onnx import helper as h, numpy_helper as nh, TensorProto as T

sys.path.insert(0, "/voxguard/lab")
import ear3


def build(e, NL, keep=None, state=None, judge=None, cut=3):
    keep = keep if keep is not None else list(range(NL + 1))
    N, I = [], []
    c = [0]

    def w(a, name=None):
        name = name or f"w{len(I)}"
        a = a.detach().numpy() if torch.is_tensor(a) else np.asarray(a)
        I.append(nh.from_array(a.astype(np.float32) if a.dtype.kind == "f" else a, name))
        return name

    def op(t, x, n=1, dom=None, **k):
        c[0] += 1
        o = [f"{t}_{c[0]}_{i}" for i in range(n)]
        N.append(h.make_node(t, x, o, name=f"{t}_{c[0]}", domain=dom, **k))
        return o[0] if n == 1 else o

    i64 = lambda *v: w(np.array(v, np.int64))
    ax = w(np.array([-1], np.int64), "last")
    eps = w(np.float32(1e-5), "eps")
    ln = lambda x, m: op("LayerNormalization", [x, w(m.weight), w(m.bias)], axis=-1, epsilon=1e-5)
    gelu = lambda x: op("Gelu", [x], dom="com.microsoft")
    lin = lambda x, m: op("Add", [op("MatMul", [x, w(m.weight.T)]), w(m.bias)])
    x = "sound"
    m = op("ReduceMean", [x, ax], keepdims=1)
    d = op("Sub", [x, m])
    v = op("ReduceMean", [op("Mul", [d, d]), ax], keepdims=1)
    x = op("Div", [d, op("Sqrt", [op("Add", [v, eps])])])
    x = op("Unsqueeze", [x, ax])
    for q, n in zip(e.conv, e.cn):
        k, st = q.kernel_size[0], q.stride[0]
        L = op("Shape", [x], start=1, end=2)
        Tn = op("Add", [op("Div", [op("Sub", [L, i64(k)]), i64(st)]), i64(1)])
        span = op("Mul", [op("Sub", [Tn, i64(1)]), i64(st)])  # number of windows and the way to the last one
        S = [op("Slice", [x, i64(j), op("Add", [span, i64(j + 1)]), i64(1), i64(st)]) for j in range(k)]
        x = gelu(
            ln(op("MatMul", [op("Concat", S, axis=-1), w(q.weight.permute(0, 2, 1).reshape(512, -1).T)]), n)
        )
    x = lin(ln(x, e.ln), e.proj)
    Tn = op("Shape", [x], start=1, end=2)
    y = op(
        "Conv",
        [op("Transpose", [x], perm=[0, 2, 1]), w(e.pos.weight), w(e.pos.bias)],
        group=16,
        kernel_shape=[128],
        pads=[64, 64],
    )
    y = op("Slice", [y, i64(0), Tn, i64(2)])
    x = op("Add", [x, op("Transpose", [gelu(y)], perm=[0, 2, 1])])
    # distance between every two moments -> one of 320 classes -> a number for each of the 16 heads
    ts = op("Squeeze", [Tn, i64(0)])
    r = op("Range", [w(np.int64(0)), ts, w(np.int64(1))])
    d = op("Sub", [op("Unsqueeze", [r, i64(0)]), op("Unsqueeze", [r, i64(1)])])
    table = np.zeros(1601, np.int64)
    for j in range(-800, 801):
        a = abs(j)
        b = a if a < 80 else min(159, 80 + int(math.log(a / 80) / math.log(10) * 80))
        table[j + 800] = b + (160 if j > 0 else 0)
    cl = op(
        "Gather",
        [w(table), op("Add", [op("Clip", [d, w(np.int64(-800)), w(np.int64(800))]), w(np.int64(800))])],
    )
    bias = op("Unsqueeze", [op("Transpose", [op("Gather", [w(e.rel.weight), cl])], perm=[2, 0, 1]), i64(0)])
    H = [x]
    sh = i64(1, -1, 16, 64)
    back = i64(1, -1, 1024)
    one, two = w(np.float32(1)), w(np.float32(2))
    for l in e.L:
        y = ln(x, l.n1)
        q0 = op("Transpose", [op("Reshape", [y, sh])], perm=[0, 2, 1, 3])
        g = op(
            "Sigmoid",
            [op("ReduceSum", [op("Reshape", [lin(q0, l.g), i64(1, 16, -1, 2, 4)]), ax], keepdims=0)],
        )
        a, b = op("Split", [g], 2, axis=-1, num_outputs=2)
        gate = op("Add", [op("Mul", [a, op("Sub", [op("Mul", [b, w(l.c)]), one])]), two])
        q = op("Transpose", [op("Reshape", [lin(y, l.q), sh])], perm=[0, 2, 1, 3])
        k = op("Transpose", [op("Reshape", [lin(y, l.key), sh])], perm=[0, 2, 3, 1])
        v = op("Transpose", [op("Reshape", [lin(y, l.v), sh])], perm=[0, 2, 1, 3])
        s = op(
            "Softmax",
            [op("Add", [op("Mul", [op("MatMul", [q, k]), w(np.float32(1 / 8))]), op("Mul", [gate, bias])])],
            axis=-1,
        )
        z = op("Reshape", [op("Transpose", [op("MatMul", [s, v])], perm=[0, 2, 1, 3]), back])
        x = op("Add", [x, lin(z, l.o)])
        x = op("Add", [x, lin(gelu(lin(ln(x, l.n2), l.a)), l.b)])
        H.append(x)
    if (
        judge is not None
    ):  # the judge of tune.py: 32 attention heads and two small layers -> one number ("value"); "e" are the 128 numbers before it
        unit, zero = w(np.ones(1024, np.float32)), w(np.zeros(1024, np.float32))
        Z = [op("LayerNormalization", [H[j], unit, zero], axis=-1, epsilon=1e-5) for j in range(cut, NL + 1)]

        def blend(v):
            q = torch.softmax(v.detach(), 0).numpy()
            y = op("Mul", [Z[0], w(np.float32(q[0]))])
            for z, a in zip(Z[1:], q[1:]):
                y = op("Add", [y, op("Mul", [z, w(np.float32(a))])])
            return y

        a = op(
            "Softmax",
            [op("Transpose", [lin(lin(blend(judge.wk), judge.K), judge.A)], perm=[0, 2, 1])],
            axis=-1,
        )
        p = op("Reshape", [op("MatMul", [a, lin(blend(judge.wv), judge.V)]), i64(1, -1)])
        f = gelu(lin(p, judge.f))
        y = lin(f, judge.g)
        N.append(h.make_node("Identity", [y], ["value"]))
        N.append(h.make_node("Identity", [f], ["e"]))
        outs = [
            h.make_tensor_value_info("value", T.FLOAT, [1, 1]),
            h.make_tensor_value_info("e", T.FLOAT, [1, 128]),
        ]
        g = h.make_graph(N, "voxguard_ear3", [h.make_tensor_value_info("sound", T.FLOAT, [1, None])], outs, I)
        return h.make_model(
            g, opset_imports=[h.make_opsetid("", 20), h.make_opsetid("com.microsoft", 1)], ir_version=10
        )
    out = []
    for j in keep:
        m = op("ReduceMean", [H[j], i64(1)], keepdims=1)
        d = op("Sub", [H[j], m])
        n1 = op("Cast", [op("Sub", [Tn, i64(1)])], to=T.FLOAT)
        s = op("Sqrt", [op("Div", [op("ReduceSum", [op("Mul", [d, d]), i64(1)], keepdims=1), n1])])
        out.append(op("Reshape", [op("Concat", [m, s], axis=-1), i64(1, 2048)]))
    N.append(h.make_node("Concat", out, ["heard"], axis=0))
    if state is not None:
        N.append(h.make_node("Identity", [H[state]], ["state"]))
    outs = [h.make_tensor_value_info("heard", T.FLOAT, [len(keep), 2048])] + (
        [h.make_tensor_value_info("state", T.FLOAT, [1, None, 1024])] if state is not None else []
    )
    g = h.make_graph(N, "voxguard_ear3", [h.make_tensor_value_info("sound", T.FLOAT, [1, None])], outs, I)
    M = h.make_model(
        g, opset_imports=[h.make_opsetid("", 20), h.make_opsetid("com.microsoft", 1)], ir_version=10
    )
    return M


def shrink(M, bits, block=32):
    from onnxruntime.quantization.matmul_nbits_quantizer import (
        MatMulNBitsQuantizer,
        DefaultWeightOnlyQuantConfig,
    )

    q = MatMulNBitsQuantizer(
        M,
        algo_config=DefaultWeightOnlyQuantConfig(
            block_size=block, is_symmetric=True, accuracy_level=4, bits=bits
        ),
    )
    q.process()
    return q.model.model


if __name__ == "__main__":
    import onnxruntime as ort, time, os

    NL = int(sys.argv[1])
    bits = int(sys.argv[3]) if len(sys.argv) > 3 else 32
    torch.set_num_threads(1)
    e = ear3.load(NL)
    with torch.no_grad():
        M = build(e, NL)
    if bits < 32:
        M = shrink(M, bits)
    onnx.save(M, sys.argv[2])
    print("file", round(os.path.getsize(sys.argv[2]) / 1e6, 1), "MB")
    o = ort.SessionOptions()
    o.intra_op_num_threads = 1
    s = ort.InferenceSession(sys.argv[2], o, providers=["CPUExecutionProvider"])
    import soundfile as sf

    x, _ = sf.read("/voxguard/raw/v3/clips/cv_doane/cv_doane_00010.flac")
    x = x[:80000].astype(np.float32)[None]
    t = time.time()
    y = s.run(None, {"sound": x})[0]
    print("time", round(time.time() - t, 2), "s for", x.shape[1] / 16000, "s")
    with torch.inference_mode():
        H = e(torch.from_numpy(x))
        z = torch.stack([torch.cat([a.mean(1), a.std(1)], -1)[0] for a in H]).numpy()
    print(
        "largest difference to PyTorch",
        np.abs(y - z).max(),
        "relative",
        [round(float(np.abs(y[i] - z[i]).mean() / np.abs(z[i]).mean()), 5) for i in range(NL + 1)],
    )
