"""Let WavLM listen to many sounds and keep, for every layer, the average and the spread over time (two short lists of 1,024 numbers per layer).
usage: python hear.py jobs.csv out_prefix worker n_workers [layers] [tag]
jobs.csv: id,file,kind,start,length      kind = clean or one of the ways in ways.py. The piece [start, start+length) is cut AFTER the way was applied (length 0 = the whole clip).
"""

import os, sys, csv, time, json, numpy as np, torch, soundfile as sf

os.environ.setdefault("NOISE_DIR", "/voxguard/raw/ms-snsd/noise_train")
sys.path.insert(0, "/voxguard/lab")
import ear3, ways


def main():
    jobs = list(csv.DictReader(open(sys.argv[1])))
    out = sys.argv[2]
    k, n = int(sys.argv[3]), int(sys.argv[4])
    NL = int(sys.argv[5]) if len(sys.argv) > 5 else 12
    torch.set_num_threads(1)
    jobs = jobs[k::n]
    e = ear3.load(NL)
    done, where, t0 = [], [], time.time()
    B, meta = [], []
    sec = 0.0

    @torch.inference_mode()
    def flush():
        nonlocal B, meta
        by = {}
        for x, m in zip(B, meta):
            by.setdefault(len(x), []).append((x, m))
        for L, G in by.items():
            for i in range(0, len(G), 8):
                q = G[i : i + 8]
                with torch.autocast("cpu", torch.bfloat16):
                    H = e(torch.from_numpy(np.stack([a for a, _ in q])).float())
                S = torch.stack(
                    [torch.cat([h.float().mean(1), h.float().std(1)], -1) for h in H], 1
                )  # [sounds, layers, 2048]
                done.append(S.half().numpy())
                where.extend(m for _, m in q)
        B, meta = [], []

    for i, j in enumerate(jobs):
        x, sr = sf.read(j["file"])
        x = ways.to16(x, sr)
        x, _ = ways.clean_up(x, j["id"])
        if x is None:
            continue
        try:
            y = ways.way(x, j["kind"], j["id"])
        except Exception as ex:
            print("way failed", j["id"], j["kind"], repr(ex)[:120], flush=True)
            continue
        if j["kind"] != "clean":
            y, _ = ways.clean_up(y, j["id"] + j["kind"])
            if y is None:
                continue
        L = float(j["length"])
        a = float(j["start"])
        if L > 0:
            w = int(L * 16000)
            if len(y) >= w:
                s = int(a * (len(y) - w))
                y = y[s : s + w]
            else:
                y = (
                    y[: len(y) // 8000 * 8000] if len(y) >= 24000 else None
                )  # shorter sounds: rounded to half seconds, so that they can be computed together
        if y is None or len(y) < 24000:
            continue
        B.append(y.astype(np.float32))
        meta.append([j["id"], j["kind"], round(len(y) / 16000, 2)])
        sec += len(y) / 16000
        if len(B) >= 64:
            flush()
        if (i + 1) % 1000 == 0 and done:
            np.save(f"{out}_{k}.tmp.npy", np.concatenate(done))
            json.dump(where, open(f"{out}_{k}.tmp.json", "w"))
            os.replace(f"{out}_{k}.tmp.npy", f"{out}_{k}.npy")
            os.replace(f"{out}_{k}.tmp.json", f"{out}_{k}.json")  # a look at the results so far
        if (i + 1) % 200 == 0:
            print(
                f"{i + 1} of {len(jobs)}, {sec / 60:.0f} min of sound in {(time.time() - t0) / 60:.1f} min",
                flush=True,
            )
    flush()
    np.save(f"{out}_{k}.npy", np.concatenate(done))
    json.dump(where, open(f"{out}_{k}.json", "w"))
    print("DONE", len(where), f"{(time.time() - t0) / 60:.1f} min", flush=True)


main()
