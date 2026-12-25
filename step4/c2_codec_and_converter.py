"""Step 4, improvement round 1, second part (needs PyTorch).
  re_dac   real recordings squeezed through a neural sound codec (Descript Audio Codec, MIT) at a random low data rate. Many new voice systems build their sound this way.
  freevc   FreeVC voice converter (MIT): the words of one person in the voice of another person of the same group
usage: python c2_codec_and_converter.py re_dac|freevc worker n_workers"""

import sys, os, csv, json, time, types, numpy as np, soundfile as sf, soxr, torch

B = "/voxguard"
S = f"{B}/step4"
RAW = f"{S}/more/raw"
MM = f"{B}/models/more"
CODE = f"{B}/raw/code"
torch.set_num_threads(1)
kind, k, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
jobs = [r for r in csv.DictReader(open(f"{S}/more/plan.csv")) if r["system"] == kind][k::n]


def read(p, rate=16000):
    x, sr = sf.read(p)
    x = x if x.ndim == 1 else x.mean(1)
    return (x if sr == rate else soxr.resample(x, sr, rate)).astype(np.float32)


def part(
    x, rate, q, longest=5.5
):  # these two are slow, so they get a random stretch of 5.5 seconds instead of the whole recording
    n = int(longest * rate)
    a = np.random.default_rng(int(q["seed"]) + 1).integers(max(1, len(x) - n))
    return x[a : a + n]


if kind == "re_dac":
    tq = types.ModuleType("tqdm")
    tq.tqdm = lambda q, **_: q
    sys.modules.setdefault("tqdm", tq)

    def rearrange(t, pattern, b=None, **_):  # the two re-orderings that the codec uses
        if pattern == "b d t -> (b t) d":
            return t.permute(0, 2, 1).reshape(-1, t.shape[1])
        if pattern == "(b t) -> b t":
            return t.reshape(b, -1)
        if pattern in ("b d t -> b t d", "b t d -> b d t"):
            return t.transpose(1, 2)
        raise ValueError(pattern)

    ei = types.ModuleType("einops")
    ei.rearrange = rearrange
    sys.modules.setdefault("einops", ei)
    a = types.ModuleType("audiotools")
    a.AudioSignal = object
    ml = types.ModuleType("audiotools.ml")
    ml.BaseModel = torch.nn.Module
    a.ml = ml
    sys.modules.update(
        {"audiotools": a, "audiotools.ml": ml}
    )  # only two names of that helper library are needed
    pk = types.ModuleType("dac")
    pk.__path__ = [f"{CODE}/descript-audio-codec/dac"]
    sys.modules["dac"] = pk
    nn_ = types.ModuleType("dac.nn")
    nn_.__path__ = [f"{CODE}/descript-audio-codec/dac/nn"]
    sys.modules["dac.nn"] = nn_
    mo = types.ModuleType("dac.model")
    mo.__path__ = [f"{CODE}/descript-audio-codec/dac/model"]
    sys.modules["dac.model"] = mo
    from dac.model.dac import DAC

    nets = {}
    for rate, f in ((16000, "weights_16khz.pth"), (24000, "weights_24khz.pth")):
        c = torch.load(f"{MM}/{f}", map_location="cpu", weights_only=False)
        m = DAC(**c["metadata"]["kwargs"])
        m.load_state_dict(c["state_dict"])
        nets[rate] = m.eval()

    def run(q):
        g = np.random.default_rng(int(q["seed"]))
        rate = 16000 if g.random() < 0.6 else 24000
        books = int(g.integers(2, 9))
        x = torch.from_numpy(part(read(q["source"], rate), rate, q))[None, None]
        m = nets[rate]
        hop = int(m.hop_length)
        x = torch.nn.functional.pad(x, (0, -x.shape[-1] % hop))
        z = m.encode(x, books)[0]
        return m.decode(z)[0, 0].numpy(), rate

else:
    sys.path.insert(0, f"{CODE}/FreeVC")
    import importlib
    from wavlm.WavLM import WavLM, WavLMConfig
    from models import SynthesizerTrn
    import librosa

    ck = torch.load(f"{B}/models/knnvc/WavLM-Large.pt", map_location="cpu", weights_only=True)
    content = WavLM(WavLMConfig(ck["cfg"]))
    content.load_state_dict(ck["model"])
    content.eval()
    a = json.load(open(f"{MM}/freevc/config.json"))["model_args"]
    seg = a.pop("segment_size")
    a.pop("num_spks", None)
    spec = a.pop("spec_channels")
    net = SynthesizerTrn(spec, seg // 320, **a)
    st = torch.load(f"{MM}/freevc/model.pth", map_location="cpu", weights_only=False)["model"]
    r = net.load_state_dict(
        {q: v for q, v in st.items() if not q.startswith(("enc_spk_ex", "wavlm"))}, strict=False
    )
    net.eval()
    print(
        "missing",
        [q for q in r.missing_keys if not q.startswith("enc_q")][:5],
        "unexpected",
        r.unexpected_keys[:5],
        flush=True,
    )

    class Speaker(torch.nn.Module):  # the voice-print network that comes with FreeVC
        def __init__(s):
            super().__init__()
            s.lstm = torch.nn.LSTM(40, 256, 3, batch_first=True)
            s.linear = torch.nn.Linear(256, 256)
            s.relu = torch.nn.ReLU()

        def forward(s, m):
            _, (h, _) = s.lstm(m)
            e = s.relu(s.linear(h[-1]))
            return e / e.norm(dim=1, keepdim=True)

    sp = Speaker()
    q_ = torch.load(
        f"{CODE}/FreeVC/speaker_encoder/ckpt/pretrained_bak_5805000.pt",
        map_location="cpu",
        weights_only=False,
    )["model_state"]
    sp.load_state_dict({a_: v for a_, v in q_.items() if not a_.startswith("similarity")})
    sp.eval()

    def print_of(x):
        M = (
            librosa.feature.melspectrogram(
                y=x * (10 ** (-30 / 20) / (np.sqrt(np.mean(x**2)) + 1e-9)),
                sr=16000,
                n_fft=400,
                hop_length=160,
                n_mels=40,
            )
            .astype(np.float32)
            .T
        )
        s = [M[i : i + 160] for i in range(0, max(1, len(M) - 159), 80)]
        e = sp(
            torch.from_numpy(
                np.stack([q if len(q) == 160 else np.pad(q, ((0, 160 - len(q)), (0, 0))) for q in s])
            )
        ).mean(0)
        return (e / e.norm())[None]

    def run(q):
        x = part(read(q["source"]), 16000, q)
        c = content.extract_features(torch.from_numpy(x)[None])[0].transpose(1, 2)
        return (
            net.infer(c, g=print_of(librosa.effects.trim(read(q["target"])[:160000], top_db=20)[0]))[
                0, 0
            ].numpy(),
            24000,
        )


t = time.time()
done = 0
with torch.inference_mode():
    for q in jobs:
        o = f"{RAW}/{q['id']}.wav"
        if os.path.exists(o):
            continue
        y, sr = run(q)
        sf.write(o, y / max(1.0, float(np.abs(y).max()) / 0.97), sr, subtype="PCM_16")
        done += 1
        if done % 25 == 0 or done == 1:
            print(done, len(jobs), round((time.time() - t) / done, 2), "s each", flush=True)
        if len(sys.argv) > 4 and done >= int(sys.argv[4]):
            break
print("DONE", kind, done, round((time.time() - t) / 60, 1), "min", flush=True)
