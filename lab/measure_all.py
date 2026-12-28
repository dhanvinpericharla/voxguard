"""Everything about many sounds in one go: what the trained ear says, all 113 clues and (for some) the answer of the published version 2. Every sound is made only once.
usage: python measure_all.py name ear.onnx|a.onnx,b.onnx[,c.onnx]|- [jobs file]      Two copies run side by side, one per processor: PART=0/2 and PART=1/2.      name: fusion, test, test_clean ... -> reads raw/v3/<name>_jobs.csv, writes raw/v3/ear_<name>_<k>.csv, clues_<name>_<k>.csv, old_<name>_<k>.csv
The ear: the numbers of the website's file (rounded to 4 and 8 bits, exactly as in the file), calculated with PyTorch because that is about five times faster here. "check" compares it with the program that browsers use:
       python measure_all.py check ear.onnx"""

import os, sys, csv, json, time, math, struct, subprocess, multiprocessing as mp, numpy as np

os.environ.setdefault("NOISE_DIR", "/voxguard/raw/ms-snsd/noise_train")
sys.path.insert(0, "/voxguard/lab")
R = "/voxguard/raw/v3"


def pipe(f):
    return subprocess.Popen(["node", f"/voxguard/lab/{f}"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)


def ask(N, y, raw=False):
    N.stdin.write(struct.pack("<i", -len(y) if raw else len(y)) + y.tobytes())
    N.stdin.flush()
    return json.loads(N.stdout.readline())


def worker(name, jobs, k, ear, Q):
    """Makes the sounds, measures the clues (and version 2 where the list says so) and hands the pieces for the ear to the main program."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.nice(3)
    from listen3 import sound, windows

    N = pipe("clue_pipe.mjs")
    O = None
    c = csv.writer(
        open(
            f"{R}/clues_{name}_{k}.csv" if os.environ.get("CLUES", "1") == "1" else os.devnull,
            "w",
            newline="",
            buffering=1,
        )
    )
    names = None
    o = None
    t0 = time.time()
    for i, j in enumerate(jobs):
        raw = j["kind"] == "clean8k"
        try:
            y, t = sound(dict(j, kind="clean") if raw else j)
        except Exception as e:
            print("skipped", j["id"], j["kind"], repr(e)[:100], flush=True)
            continue
        if y is None:
            continue
        y = np.asarray(y, "<f4")
        if len(y) >= 24000 and os.environ.get("CLUES", "1") == "1":  # CLUES=0: only the ear
            a = ask(N, y, raw)
            if a and "error" not in a:
                if names is None:
                    names = list(a)
                    c.writerow(["id", "kind"] + names)
                c.writerow(
                    [j["id"], j["kind"]]
                    + [
                        "" if a[q] is None else round(a[q], 6) if isinstance(a[q], float) else a[q]
                        for q in names
                    ]
                )
            elif a:
                print("no clues", j["id"], j["kind"], a, flush=True)
        if j.get("old") in ("1", "True", "1.0"):
            if O is None:
                O = pipe("old_pipe.mjs")
                o = csv.writer(open(f"{R}/old_{name}_{k}.csv", "w", newline="", buffering=1))
                o.writerow(["id", "kind", "word", "p", "value", "talk"])
            a = ask(O, y)
            o.writerow([j["id"], j["kind"], a["word"], a["p"], a["value"], a["talk"]])
        if ear and not raw and len(y) >= 16000:
            Q.put(
                (
                    j["id"],
                    j["kind"],
                    round(len(y) / 16000, 2),
                    round(t, 2),
                    [y[a:b].copy() for a, b in windows(len(y))],
                )
            )
        if (i + 1) % 250 == 0:
            print(f"worker {k}: {i + 1} of {len(jobs)} in {(time.time() - t0) / 60:.1f} min", flush=True)
    Q.put(None)


def open_file(f):
    """Reads the website's ear file back into PyTorch, with the rounded numbers that are really in it."""
    import onnx, torch, ear3, tune
    from onnx import numpy_helper as nh

    M = onnx.load(f)
    I = {i.name: nh.to_array(i) for i in M.graph.initializer}
    no = lambda n: int(n.name.split("_")[1])
    L = []
    for n in M.graph.node:
        if n.op_type != "MatMulNBits":
            continue
        a = {q.name: q.i for q in n.attribute}
        K, N, bits, bl = a["K"], a["N"], a["bits"], a["block_size"]
        q = I[n.input[1]].reshape(N, -1)
        s = I[n.input[2]].reshape(N, -1).astype(np.float32)
        z = 1 << (bits - 1)
        if bits == 4:
            q = np.stack([q & 15, q >> 4], -1).reshape(N, -1)
        zp = z if len(n.input) < 4 or not n.input[3] else None
        assert zp is not None, "only symmetric rounding is expected"
        w = (q.astype(np.float32) - zp).reshape(N, s.shape[1], bl) * s[..., None]
        L.append((no(n), torch.from_numpy(w.reshape(N, -1)[:, :K].copy())))
    L.sort(key=lambda t: t[0])
    top = 8
    e = ear3.load(top)
    J = tune.Judge(e, top)
    W = [w for _, w in L]
    k = 0
    with torch.no_grad():

        def put(p, w, same=False):
            assert p.shape == w.shape, (p.shape, w.shape)
            c = float(torch.corrcoef(torch.stack([p.flatten(), w.flatten()]))[0, 1]) if same else 1
            assert not same or c > 0.94, c
            p.copy_(w)

        for c in e.conv:
            w = W[k]
            k += 1
            put(c.weight, w.reshape(512, c.kernel_size[0], -1).permute(0, 2, 1), True)
        put(e.proj.weight, W[k], True)
        k += 1
        q = [n for n in M.graph.node if n.op_type == "DequantizeLinear"][0]
        put(
            e.pos.weight,
            torch.from_numpy(I[q.input[0]].astype(np.float32) * I[q.input[1]].reshape(-1, 1, 1)),
            True,
        )
        for i, l in enumerate(e.L):
            for m in (l.g, l.q, l.key, l.v, l.o, l.a, l.b):
                put(m.weight, W[k], i < 3)
                k += 1
        for m in (J.K, J.A, J.V, J.f, J.g):
            put(m.weight, W[k])
            k += 1
        assert k == len(W), (k, len(W))
        # everything that was not rounded (biases, normalisations, switches, mixing numbers) comes from the training result with the same name
    return e, J


def ready(f, ck=None):
    import torch, tune

    e, J = open_file(f)
    c = torch.load(ck or json.load(open(f[:-5] + ".json"))["checkpoint"], map_location="cpu")["net"]
    rounded = {
        n: p.clone()
        for n, p in J.state_dict().items()
        if n.endswith(".weight") and p.ndim == 2 and not n.split(".")[-2] in ("n1", "n2")
    }
    J.load_state_dict({**c, **rounded})
    far = max(
        float((c[n].float() - p).abs().mean() / c[n].float().abs().mean())
        for n, p in rounded.items()
        if p.shape[0] > 1
    )
    assert far < 0.45, far
    e.eval()
    J.eval()
    torch.set_num_threads(2)
    torch.set_flush_denormal(True)
    return e, J


def listen(e, J, X):
    import torch

    with torch.inference_mode(), torch.autocast("cpu", torch.bfloat16):
        x = e.front(torch.from_numpy(X))
        b = e.bias(x.shape[1])
        for l in e.L[:3]:
            x = l(x, b)
        return J(x).float().numpy()


def main():
    name, f = sys.argv[1], sys.argv[2]
    if name == "check":
        import onnxruntime as ort, pandas as pd, listen3

        e, J = ready(f)
        S = listen3.session(f)
        j = pd.read_csv(f"{R}/fusion_jobs.csv").groupby("label").sample(40, random_state=3)
        A, Bx, ta, tb = [], [], 0, 0
        for r in j.to_dict("records"):
            y, _ = listen3.sound(r)
            if y is None or len(y) < 16000:
                continue
            y = y.astype(np.float32)
            W = [y[a:b] for a, b in listen3.windows(len(y))]
            t = time.time()
            u = [float(S.run(["value"], {"sound": w[None]})[0][0, 0]) for w in W]
            tb += time.time() - t
            t = time.time()
            v = [float(listen(e, J, w[None])[0]) for w in W]
            ta += time.time() - t
            A += v
            Bx += u
        A, Bx = np.array(A), np.array(Bx)
        d = np.abs(A - Bx)
        print(
            len(A),
            "windows | difference between the two programs: middle",
            round(float(np.median(d)), 3),
            "95 of 100 below",
            round(float(np.percentile(d, 95)), 3),
            "largest",
            round(float(d.max()), 3),
            "| spread of the values",
            round(float(A.std()), 2),
            "| average difference",
            round(float((A - Bx).mean()), 3),
            "| seconds per window",
            round(ta / len(A), 3),
            "here,",
            round(tb / len(A), 3),
            "with the browser's program (one processor)",
        )
        return
    k0, parts = map(int, os.environ.get("PART", "0/1").split("/"))
    J = list(csv.DictReader(open(sys.argv[3] if len(sys.argv) > 3 else f"{R}/{name}_jobs.csv")))[k0::parts]
    second = {(j["id"], j["kind"]) for j in J if j.get("second", "1") not in ("0", "0.0", "False")}
    ear = f != "-"
    Q = mp.Queue(24)
    P = [mp.Process(target=worker, args=(name, J, k0, ear, Q), daemon=False)]
    [p.start() for p in P]
    t0 = time.time()
    left = 1
    wait = {}
    done = 0
    if not ear:
        while left:
            left -= Q.get() is None
        print("DONE", len(J), f"{(time.time() - t0) / 60:.1f} min")
        return
    F = f.split(",")
    nets = [ready(q) for q in F]
    __import__("torch").set_num_threads(1 if parts > 1 else 2)
    outs = [
        csv.writer(open(f"{R}/{n}_{name}_{k0}.csv", "w", newline="", buffering=1))
        for n in ("ear", "earb", "earc")[: len(F)]
    ]
    [o.writerow(["id", "kind", "seconds", "talk", "windows", "value", "values"]) for o in outs]
    open_ = {}
    busy = 0  # two or three files can be compared on the same sounds

    def go(L):
        nonlocal done, busy
        t = time.time()
        X = np.stack([w for _, _, w in L])
        V = np.full((len(L), len(nets)), np.nan)
        V[:, 0] = listen(*nets[0], X)
        if len(nets) > 1:  # the other files only hear the sounds marked with second = 1
            q = [i for i, (key, _, _) in enumerate(L) if key in second]
            for e in range(1, len(nets)):
                if q:
                    V[q, e] = listen(*nets[e], X[q])
        busy += time.time() - t
        for (key, i, _), z in zip(L, V):
            r = open_[key]
            r["v"][i] = z.astype(float)
            r["left"] -= 1
            if not r["left"]:
                for o, v in zip(outs, np.array(r["v"]).T):
                    np.isfinite(v).all() and o.writerow(
                        [*r["head"], len(v), round(float(v.mean()), 4), " ".join(f"{q:.3f}" for q in v)]
                    )
                done += 1
                del open_[key]

    while left:
        q = Q.get()
        if q is None:
            left -= 1
            continue
        i, kind, sec, talk, W = q
        key = (i, kind)
        open_[key] = dict(head=[i, kind, sec, talk], v=[None] * len(W), left=len(W))
        for n, w in enumerate(W):
            wait.setdefault(len(w), []).append((key, n, w))
        for T in list(wait):
            if len(wait[T]) >= 16:
                go(wait[T][:16])
                wait[T] = wait[T][16:]
        if sum(len(v) for v in wait.values()) > 64:  # rare lengths do not wait forever
            for T in list(wait):
                if T != 64000 and wait[T]:
                    go(wait.pop(T))
        if done and done // 500 != getattr(main, "said", 0):
            main.said = done // 500
            print(
                f"ear: {done} sounds in {(time.time() - t0) / 60:.1f} min (network busy {busy / 60:.1f} min)",
                flush=True,
            )
    for T in list(wait):
        while wait[T]:
            go(wait[T][:16])
            wait[T] = wait[T][16:]
    [p.join() for p in P]
    print("DONE", done, f"{(time.time() - t0) / 60:.1f} min, network busy {busy / 60:.1f} min")


if __name__ == "__main__":
    main()
