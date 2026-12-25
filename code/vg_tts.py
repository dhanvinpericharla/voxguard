"""VoxGuard: one wrapper around every open voice generator we use.

Key setting: silence_scale = 1.0 everywhere. sherpa-onnx shrinks pauses to 20 % by default
(silence_scale = 0.2). Leaving that on would have faked our "clones pause less" clue.
"""

import os, time, numpy as np, soundfile as sf, sherpa_onnx as so

M = os.environ.get("VG_MODELS", "/voxguard/models")
_ph = None


def ipa(text):
    """Spelling to phonemes with espeak-ng (through Piper), as these generators were trained. One flat list for the whole passage,
    so pauses between sentences are the generator's own. (The toolkit's word-list route silently drops words such as 'or'.)
    """
    global _ph
    if _ph is None:
        from piper.phonemize_espeak import EspeakPhonemizer

        _ph = EspeakPhonemizer()
    out = []
    for s in _ph.phonemize("en-us", text):
        if out and out[-1] != " ":
            out.append(" ")
        out += list(s)
    return out


def _cfg(model_kw, threads, max_sent=1):
    c = so.OfflineTtsConfig(
        model=so.OfflineTtsModelConfig(debug=False, num_threads=threads, provider="cpu", **model_kw),
        max_num_sentences=max_sent,
        silence_scale=1.0,
    )
    if not c.validate():
        raise ValueError("bad TTS config: %s" % list(model_kw))
    return so.OfflineTts(c)


def load(name, threads=1):
    if name == "zipvoice":
        d = f"{M}/sherpa-onnx-zipvoice-distill-int8-zh-en-emilia"
        return _cfg(
            dict(
                zipvoice=so.OfflineTtsZipvoiceModelConfig(
                    tokens=f"{d}/tokens.txt",
                    encoder=f"{d}/encoder.int8.onnx",
                    decoder=f"{d}/decoder.int8.onnx",
                    vocoder=f"{M}/vocos_24khz.onnx",
                )
            ),
            threads,
        )
    if name == "pocket":
        d = f"{M}/sherpa-onnx-pocket-tts-int8-2026-01-26"
        return _cfg(
            dict(
                pocket=so.OfflineTtsPocketModelConfig(
                    lm_flow=f"{d}/lm_flow.int8.onnx",
                    lm_main=f"{d}/lm_main.int8.onnx",
                    encoder=f"{d}/encoder.onnx",
                    decoder=f"{d}/decoder.int8.onnx",
                    text_conditioner=f"{d}/text_conditioner.onnx",
                    vocab_json=f"{d}/vocab.json",
                    token_scores_json=f"{d}/token_scores.json",
                )
            ),
            threads,
        )
    if name == "kokoro":
        d = f"{M}/kokoro-en-v0_19"
        return _cfg(
            dict(
                kokoro=so.OfflineTtsKokoroModelConfig(
                    model=f"{d}/model.onnx", voices=f"{d}/voices.bin", tokens=f"{d}/tokens.txt"
                )
            ),
            threads,
        )
    if name == "kitten":
        d = f"{M}/kitten-nano-en-v0_1-fp16"
        return _cfg(
            dict(
                kitten=so.OfflineTtsKittenModelConfig(
                    model=f"{d}/model.fp16.onnx", voices=f"{d}/voices.bin", tokens=f"{d}/tokens.txt"
                )
            ),
            threads,
        )
    if name == "vits_vctk":
        d = f"{M}/vits-vctk"
        return _cfg(
            dict(
                vits=so.OfflineTtsVitsModelConfig(
                    model=f"{d}/vits-vctk.onnx", lexicon=f"{d}/lexicon.txt", tokens=f"{d}/tokens.txt"
                )
            ),
            threads,
        )
    if name == "matcha_lj":
        d = f"{M}/matcha-icefall-en_US-ljspeech"
        return _cfg(
            dict(
                matcha=so.OfflineTtsMatchaModelConfig(
                    acoustic_model=f"{d}/model-steps-3.onnx",
                    vocoder=f"{M}/hifigan_v2.onnx",
                    tokens=f"{d}/tokens.txt",
                )
            ),
            threads,
        )
    raise KeyError(name)


def synth(tts, name, text, sid=0, ref=None, ref_sr=None, ref_text="", speed=1.0, seed=None):
    g = so.GenerationConfig()
    g.silence_scale = 1.0
    g.speed = float(speed)
    g.sid = int(sid)
    if ref is not None:
        g.reference_audio = np.asarray(ref, dtype=np.float32)
        g.reference_sample_rate = int(ref_sr)
    if name == "zipvoice":
        g.reference_text = ref_text
        g.num_steps = 4
        g.tokens = [ipa(ref_text), ipa(text)]
        text = ""
    elif name in ("kokoro", "kitten", "matcha_lj"):
        g.phoneme_codepoints = [[ord(c) for t in ipa(text) for c in t]]
        if name == "matcha_lj":
            g.extra["max_codepoints_in_sentence"] = "2000"
        text = ""
    elif name == "pocket":
        g.num_steps = 5
        if seed is not None:
            g.extra["seed"] = str(int(seed))
    a = tts.generate(text, g)
    return np.asarray(a.samples, dtype=np.float32), a.sample_rate
