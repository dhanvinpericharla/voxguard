"""Step 4: scores of the two planned spectrogram models for the pieces of one group of people.  usage: python e0_net_scores.py val|test     (PyTorch environment)"""

import sys, csv, json, numpy as np, torch

sys.path.insert(0, "/voxguard/step4")
import b2_picture_model as b
from a1_cut_pieces import pieces

part = sys.argv[1]
torch.set_num_threads(2)
rows = [
    r
    for r in csv.DictReader(open(f"{b.D}/clues_all_clips.csv"))
    if r["split"] == part
    and r["version"] in b.VERSIONS
    and (part == "test" or r["system_role"] != "hold_out")
]
for recipe in ("clean", "mix"):
    c = torch.load(f"{b.S}/nets/planned_{recipe}.pt", map_location="cpu", weights_only=False)
    net = b.PictureNet(tuple(int(q) for q in c["ch"].split(",")))
    net.load_state_dict(c["state"])
    net.eval()
    assert not c["args"]["out"] and not c["args"]["extra"]
    w = csv.writer(open(f"{b.S}/nets/planned_{recipe}.{part}.csv", "w", newline=""))
    w.writerow(["clip_id", "piece", "version", "logit"])
    with torch.no_grad():
        for v in b.VERSIONS:
            D = np.memmap(f"{b.S}/pictures/{v}.f16", np.float16, "r").reshape(-1, 80)
            ix = {q: (o, n) for q, o, n in json.load(open(f"{b.S}/pictures/{v}.json"))}
            for r in rows:
                if r["version"] != v:
                    continue
                o, n = ix[r["clip_id"]]
                L = torch.from_numpy(D[o : o + n].astype(np.float32))
                dur = n / 100 + 0.015
                for i, (s, e) in enumerate(pieces(dur)):
                    q = L[int(s * 100) : int(e * 100) if e < dur else n]
                    w.writerow(
                        [r["clip_id"], f"p{i}", v, float(net(b.normalise(q[None]).transpose(1, 2)[:, None]))]
                    )
    print(recipe, len(rows), flush=True)
