"""Voice conversion with kNN-VC (Baas et al., Interspeech 2023; MIT license), CPU-only port of the authors' matcher.py.
A real person says the sentence; the system swaps in another person's voice. The human's timing is kept.
usage: python vg_knnvc.py jobs.csv out_dir worker n_workers"""

import sys, os, csv, json, time, numpy as np, soundfile as sf, torch

REPO = "/voxguard/raw/knn-vc"
W = "/voxguard/models/knnvc"
sys.path.insert(0, REPO)
from wavlm.WavLM import WavLM, WavLMConfig
from hifigan.models import Generator
from hifigan.utils import AttrDict

torch.set_num_threads(1)
CACHE = "/voxguard/models/knnvc/pools"
os.makedirs(CACHE, exist_ok=True)


def load():
    ck = torch.load(f"{W}/WavLM-Large.pt", map_location="cpu", weights_only=True)
    m = WavLM(WavLMConfig(ck["cfg"]))
    m.load_state_dict(ck["model"])
    m.eval()
    h = AttrDict(json.load(open(f"{REPO}/hifigan/config_v1_wavlm.json")))
    g = Generator(h)
    g.load_state_dict(
        torch.load(f"{W}/prematch_g_02500000.pt", map_location="cpu", weights_only=True)["generator"]
    )
    g.eval()
    g.remove_weight_norm()
    return m, g


@torch.inference_mode()
def feats(m, x):
    return m.extract_features(
        torch.from_numpy(np.asarray(x, dtype=np.float32))[None], output_layer=6, ret_layer_results=False
    )[0].squeeze(0)


@torch.inference_mode()
def convert(g, q, pool, k=4):
    qn, pn = q / q.norm(dim=-1, keepdim=True), pool / pool.norm(dim=-1, keepdim=True)
    best = (qn @ pn.T).topk(k, dim=-1).indices  # largest cosine similarity = smallest cosine distance
    return g(pool[best].mean(1)[None]).squeeze().numpy()


if __name__ == "__main__":
    jobs = [r for r in csv.DictReader(open(sys.argv[1])) if r["generator"] == "knnvc"]
    out = sys.argv[2]
    jobs.sort(key=lambda r: (int(float(r["order"]) * 5), r["clone_of"]))
    jobs = jobs[int(sys.argv[3]) :: int(sys.argv[4])]
    m, g = load()
    cur, pool, t0, tot = None, None, time.time(), 0.0
    for i, r in enumerate(jobs):
        o = f"{out}/{r['clip_id']}.wav"
        if os.path.exists(o):
            continue
        if r["clone_of"] != cur:
            cur = r["clone_of"]
            c = f"{CACHE}/{cur}.npy"
            if not os.path.exists(c):  # about 35 s of the target talker, encoded once and kept
                P, n = [], 0
                for p in r["ref"].split("|"):
                    z = sf.read(p, dtype="float32")[0]
                    P.append(feats(m, z))
                    n += len(z) / 16000
                    if n >= 35:
                        break
                np.save(c, torch.cat(P).numpy().astype(np.float16))
            pool = torch.from_numpy(np.load(c).astype(np.float32))
        x, sr = sf.read(r["src"], dtype="float32")
        assert sr == 16000
        y = convert(g, feats(m, x), pool)
        y = y / max(1.0, np.abs(y).max() * 1.02)
        sf.write(o, y, 16000, subtype="PCM_16")
        tot += len(y) / 16000
        if i % 20 == 0:
            print(i, len(jobs), "rtf", round((time.time() - t0) / max(tot, 1e-9), 3), flush=True)
    print("DONE", round(time.time() - t0), "s for", round(tot), "s of audio", flush=True)
