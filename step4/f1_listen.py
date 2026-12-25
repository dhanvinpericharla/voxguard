"""Step 4, improvement round 3. A listening network that already knows speech.

HuBERT (Hsu et al. 2021, MIT license; here the open copy by van Niekerk et al. 2022, MIT license) learned from 60,000 hours of public-domain audiobooks what speech sounds are
like. Nobody told it about real or AI voices. We do not change it. We only read what its inner layers say about a piece of phone audio (average and spread over time)
and train a small classifier on top. This is called transfer learning.
usage: python f1_listen.py speed | read OUT worker n_workers rows.json          rows.json: [[file.i16, offset, length], ...] (8 kHz)      writes OUT_<worker>.npy [rows, layers, 2, 768]
"""

import sys, os, json, time, numpy as np, soxr, torch, torch.nn as nn, torch.nn.functional as F

B = "/voxguard"
torch.set_num_threads(1)


class Layer(nn.Module):  # one transformer layer; same names as in the published file
    def __init__(s):
        super().__init__()
        s.self_attn = nn.MultiheadAttention(768, 12, batch_first=True)
        s.linear1, s.linear2, s.norm1, s.norm2 = (
            nn.Linear(768, 3072),
            nn.Linear(3072, 768),
            nn.LayerNorm(768),
            nn.LayerNorm(768),
        )

    def forward(s, x):
        q, k, v = F.linear(x, s.self_attn.in_proj_weight, s.self_attn.in_proj_bias).chunk(3, -1)
        t = lambda z: z.unflatten(-1, (12, 64)).transpose(1, 2)
        a = F.scaled_dot_product_attention(t(q), t(k), t(v)).transpose(1, 2).flatten(2)
        x = s.norm1(x + s.self_attn.out_proj(a))
        return s.norm2(x + s.linear2(F.gelu(s.linear1(x))))


class Listener(nn.Module):
    def __init__(s, layers=12):
        super().__init__()
        c = torch.load(f"{B}/models/hubert/hubert-soft-0d54a1f4.pt", map_location="cpu", weights_only=False)
        w = {k.replace("module.", ""): v for k, v in c.get("hubert", c.get("model", c)).items()}
        s.conv = nn.ModuleList(
            [
                nn.Conv1d(1 if i == 0 else 512, 512, k, st, bias=False)
                for i, (k, st) in enumerate([(10, 5)] + [(3, 2)] * 4 + [(2, 2)] * 2)
            ]
        )
        for i, q in enumerate(s.conv):
            q.weight.data = w[f"feature_extractor.conv{i}.weight"]
        s.norm0 = nn.GroupNorm(512, 512)
        s.norm0.weight.data, s.norm0.bias.data = (
            w["feature_extractor.norm0.weight"],
            w["feature_extractor.norm0.bias"],
        )
        s.ln, s.proj, s.norm = nn.LayerNorm(512), nn.Linear(512, 768), nn.LayerNorm(768)
        for a, n in (
            (s.ln, "feature_projection.norm"),
            (s.proj, "feature_projection.projection"),
            (s.norm, "norm"),
        ):
            a.weight.data, a.bias.data = w[n + ".weight"], w[n + ".bias"]
        P = "positional_embedding.conv."
        g, v = (
            (w[P + "parametrizations.weight.original0"], w[P + "parametrizations.weight.original1"])
            if P + "parametrizations.weight.original0" in w
            else (w[P + "weight_g"], w[P + "weight_v"])
        )
        s.pos = nn.Conv1d(768, 768, 128, padding=64, groups=16)
        s.pos.weight.data, s.pos.bias.data = v * g / v.norm(dim=(0, 1), keepdim=True), w[P + "bias"]
        s.layers = nn.ModuleList([Layer() for _ in range(layers)])
        for i, L in enumerate(s.layers):
            L.load_state_dict(
                {
                    k[len(f"encoder.layers.{i}.") :]: v
                    for k, v in w.items()
                    if k.startswith(f"encoder.layers.{i}.")
                }
            )
        s.eval()

    def begin(s, x):  # x: [batch, samples] at 16 kHz -> one vector of 768 numbers every 20 ms
        x = F.pad(x[:, None], (40, 40))
        for i, c in enumerate(s.conv):
            x = c(x)
            x = F.gelu(s.norm0(x) if i == 0 else x)
        x = s.proj(s.ln(x.transpose(1, 2)))
        return s.norm(x + F.gelu(s.pos(x.transpose(1, 2))[..., :-1]).transpose(1, 2))

    @torch.inference_mode()
    def read(s, x8):
        """Average and spread over time of every layer: [layers + 1, 2, 768]."""
        x = s.begin(torch.from_numpy(soxr.resample(x8, 8000, 16000, quality="VHQ").astype(np.float32))[None])
        out = [x]
        for L in s.layers:
            x = L(x)
            out.append(x)
        return np.stack([np.stack([q[0].mean(0).numpy(), q[0].std(0).numpy()]) for q in out])


if __name__ == "__main__":
    if sys.argv[1] == "speed":
        m = Listener()
        print("parameters", sum(p.numel() for p in m.parameters()))
        x = np.random.default_rng(0).normal(0, 0.05, 80000)
        m.read(x)
        t = time.time()
        [m.read(x) for _ in range(3)]
        print("all 12 layers: s per 10 s", round((time.time() - t) / 3, 2))
        m.layers = m.layers[:6]
        t = time.time()
        [m.read(x) for _ in range(3)]
        print("6 layers:", round((time.time() - t) / 3, 2))
    else:
        out, k, n, J = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), json.load(open(sys.argv[5]))
        layers = int(sys.argv[6]) if len(sys.argv) > 6 else 12
        m = Listener(layers)
        X = {f: np.memmap(f, "<i2", "r") for f in {r[0] for r in J}}
        J = J[k::n]
        R = np.zeros((len(J), layers + 1, 2, 768), np.float16)
        t = time.time()
        for i, (f, o, ln) in enumerate(J):
            R[i] = m.read(np.asarray(X[f][o : o + ln], np.float64) / 32768)
            if (i + 1) % 200 == 0:
                print(i + 1, len(J), round((time.time() - t) / (i + 1), 2), "s each", flush=True)
                np.save(f"{out}_{k}.npy", R[: i + 1])
        np.save(f"{out}_{k}.npy", R)
        print("DONE", len(J), round((time.time() - t) / 60, 1), "min", flush=True)
