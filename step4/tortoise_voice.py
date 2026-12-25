import sys, os, time, warnings, numpy as np, torch, soundfile as sf, librosa

warnings.filterwarnings("ignore")
torch.set_num_threads(1)
torch.set_flush_denormal(True)
_l = torch.load
torch.load = lambda *a, **k: _l(*a, **{**k, "weights_only": False, "map_location": "cpu"})
from TTS.tts.models.tortoise import Tortoise
from TTS.tts.configs.tortoise_config import TortoiseConfig

D = "/voxguard/coqui/tortoise"


class Skip(torch.nn.Module):  # the judge that ranks several tries is not needed: we take one try
    def __init__(s):
        super().__init__()
        s.p = torch.nn.Parameter(torch.zeros(1))

    def forward(s, t, c, return_loss=False):
        return torch.zeros(len(c))


def load():
    c = TortoiseConfig()
    c.load_json(f"{D}/config.json")
    c.model_args.autoregressive_batch_size = 1
    c.model_args.high_vram = True
    m = Tortoise(c)
    m.clvp = Skip()
    m.load_checkpoint(c, D, eval=True)
    m.autoregressive_batch_size = 1
    return m


def speak(m, text, refs, seed, steps=20):
    """refs: list of 22,050 Hz arrays of one person."""
    v = [
        (
            torch.from_numpy(np.asarray(r, np.float32))[None],
            torch.from_numpy(librosa.resample(np.asarray(r, np.float32), orig_sr=22050, target_sr=24000))[
                None
            ],
        )
        for r in refs
    ]
    with torch.no_grad():
        lat = m.get_conditioning_latents(v)
        r = m.inference(
            text,
            conditioning_latents=lat,
            k=1,
            verbose=False,
            use_deterministic_seed=seed,
            num_autoregressive_samples=1,
            diffusion_iterations=steps,
            cond_free=True,
            half=False,
            max_mel_tokens=300,
        )
    return r["wav"].squeeze().numpy(), 24000


if __name__ == "__main__":
    t = time.time()
    m = load()
    print("loaded %.0f s" % (time.time() - t), flush=True)
    t = time.time()
    x = librosa.load("/voxguard/audio/clean/R_L_1088-134315-0004.flac", sr=22050)[0]
    w, sr = speak(
        m,
        "She had gone knowing that this meant that it pleased her.",
        [x[: 22050 * 8]],
        1,
        int(sys.argv[1]) if len(sys.argv) > 1 else 20,
    )
    print("sound %.1f s in %.0f s" % (len(w) / sr, time.time() - t), np.abs(w).max(), flush=True)
    sf.write("/voxguard/coqui/try/tortoise.wav", w / max(1, np.abs(w).max()), sr)
