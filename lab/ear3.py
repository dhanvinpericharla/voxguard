"""The listening part of version 3: the first layers of WavLM-Large (Microsoft; weights from the kNN-VC release, MIT license), written out in a short form that can be turned into a file for the browser.
Input: sound at 16 kHz. Output: what every layer "hears", 50 times a second, 1,024 numbers each."""

import math, torch, torch.nn as nn, torch.nn.functional as F

CK = "/voxguard/models/knnvc/WavLM-Large.pt"


class Layer(nn.Module):
    def __init__(s, d=1024, h=16, ff=4096):
        super().__init__()
        s.h = h
        s.k = d // h
        s.n1 = nn.LayerNorm(d)
        s.n2 = nn.LayerNorm(d)
        s.q = nn.Linear(d, d)
        s.key = nn.Linear(d, d)
        s.v = nn.Linear(d, d)
        s.o = nn.Linear(d, d)
        s.a = nn.Linear(d, ff)
        s.b = nn.Linear(ff, d)
        s.g = nn.Linear(s.k, 8)
        s.c = nn.Parameter(torch.ones(1, h, 1, 1))

    def forward(s, x, bias):  # x [B, T, D], bias [1, h, T, T]
        B, T, D = x.shape
        y = s.n1(x)
        sh = lambda z: z.reshape(B, T, s.h, s.k).transpose(1, 2)
        q = sh(y)
        g = torch.sigmoid(s.g(q).reshape(B, s.h, T, 2, 4).sum(-1))
        a, b = g[..., :1], g[..., 1:]
        gate = a * (b * s.c - 1.0) + 2.0  # a learned switch: how much the distance between two moments counts
        w = torch.softmax(sh(s.q(y)) @ sh(s.key(y)).transpose(2, 3) / math.sqrt(s.k) + gate * bias, -1)
        x = x + s.o((w @ sh(s.v(y))).transpose(1, 2).reshape(B, T, D))
        return x + s.b(F.gelu(s.a(s.n2(x))))


class Ear(nn.Module):
    def __init__(s, n=12):
        super().__init__()
        K = [(10, 5)] + [(3, 2)] * 4 + [(2, 2)] * 2
        s.conv = nn.ModuleList(
            [nn.Conv1d(1 if i == 0 else 512, 512, k, st, bias=False) for i, (k, st) in enumerate(K)]
        )
        s.cn = nn.ModuleList([nn.LayerNorm(512) for _ in K])
        s.ln = nn.LayerNorm(512)
        s.proj = nn.Linear(512, 1024)
        s.pos = nn.Conv1d(1024, 1024, 128, padding=64, groups=16)
        s.rel = nn.Embedding(320, 16)
        s.L = nn.ModuleList([Layer() for _ in range(n)])

    def bias(s, T):
        d = torch.arange(T)[None] - torch.arange(T)[:, None]
        m = d.abs()
        big = 80 + (torch.log(m.float().clamp(min=1) / 80) / math.log(800 / 80) * 80).long()
        return s.rel((d > 0).long() * 160 + torch.where(m < 80, m, big.clamp(max=159))).permute(2, 0, 1)[None]

    def front(
        s, x
    ):  # the seven "sliding window" layers, written as matrix products with time first (much faster on processors with a matrix unit)
        x = F.layer_norm(x, x.shape[-1:])[..., None]
        for c, n in zip(s.conv, s.cn):
            k, st = c.kernel_size[0], c.stride[0]
            T = (x.shape[1] - k) // st + 1
            z = torch.cat([x[:, i : i + (T - 1) * st + 1 : st] for i in range(k)], -1)
            x = F.gelu(
                F.layer_norm(
                    F.linear(z, c.weight.permute(0, 2, 1).reshape(512, -1)).float(), (512,), n.weight, n.bias
                )
            )
        x = s.proj(s.ln(x))
        return x + F.gelu(s.pos(x.transpose(1, 2))[..., :-1]).transpose(1, 2)

    def forward(s, x):
        x = s.front(x)
        b = s.bias(x.shape[1])
        H = [x]
        for l in s.L:
            x = l(x, b)
            H.append(x)
        return H


def load(n=12):
    c = torch.load(CK, map_location="cpu", weights_only=True)["model"]
    e = Ear(n)
    S = {}
    for i in range(7):
        S[f"conv.{i}.weight"] = c[f"feature_extractor.conv_layers.{i}.0.weight"]
        S[f"cn.{i}.weight"] = c[f"feature_extractor.conv_layers.{i}.2.1.weight"]
        S[f"cn.{i}.bias"] = c[f"feature_extractor.conv_layers.{i}.2.1.bias"]
    for a, b in (("ln", "layer_norm"), ("proj", "post_extract_proj")):
        S[a + ".weight"], S[a + ".bias"] = c[b + ".weight"], c[b + ".bias"]
    g, v = c["encoder.pos_conv.0.weight_g"], c["encoder.pos_conv.0.weight_v"]
    S["pos.weight"] = g * v / v.norm(dim=(0, 1), keepdim=True)
    S["pos.bias"] = c["encoder.pos_conv.0.bias"]
    S["rel.weight"] = c["encoder.layers.0.self_attn.relative_attention_bias.weight"]
    for i in range(n):
        p = f"encoder.layers.{i}."
        M = {
            "n1": "self_attn_layer_norm",
            "n2": "final_layer_norm",
            "q": "self_attn.q_proj",
            "key": "self_attn.k_proj",
            "v": "self_attn.v_proj",
            "o": "self_attn.out_proj",
            "a": "fc1",
            "b": "fc2",
            "g": "self_attn.grep_linear",
        }
        for a, b in M.items():
            S[f"L.{i}.{a}.weight"], S[f"L.{i}.{a}.bias"] = c[p + b + ".weight"], c[p + b + ".bias"]
        S[f"L.{i}.c"] = c[p + "self_attn.grep_a"].reshape(1, 16, 1, 1)
    print(e.load_state_dict(S, strict=True))
    return e.eval()


if __name__ == "__main__":
    import sys, time, numpy as np

    sys.path.insert(0, "/voxguard/raw/knn-vc")
    from wavlm.WavLM import WavLM, WavLMConfig

    ck = torch.load(CK, map_location="cpu", weights_only=True)
    print(
        {
            k: v
            for k, v in ck["cfg"].items()
            if k
            in (
                "extractor_mode",
                "encoder_layers",
                "num_buckets",
                "max_distance",
                "gru_rel_pos",
                "normalize",
                "layer_norm_first",
                "activation_fn",
                "conv_bias",
                "conv_feature_layers",
                "conv_pos",
                "conv_pos_groups",
                "encoder_attention_heads",
            )
        }
    )
    m = WavLM(WavLMConfig(ck["cfg"]))
    m.load_state_dict(ck["model"])
    m.eval()
    e = load(12)
    x = torch.randn(1, 163840) * 0.05
    with torch.inference_mode():
        y = F.layer_norm(x, x.shape[-1:])
        (r, L), _ = m.extract_features(y.clone(), output_layer=12, ret_layer_results=True)
        t = time.time()
        H = e(x)
        print(
            "12 layers,",
            x.shape[1] / 16000,
            "s of sound:",
            round(time.time() - t, 2),
            "s,",
            torch.get_num_threads(),
            "threads",
        )
        for i in (0, 1, 4, 8, 12):
            print(
                "layer",
                i,
                "largest difference",
                float((L[i][0].transpose(0, 1) - H[i]).abs().max()),
                "typical size",
                float(H[i].abs().mean()),
            )
