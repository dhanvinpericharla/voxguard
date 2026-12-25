"""The example clips of the website, version 3. They only show how the page works. They are not a proof: the proof is the sealed test.
Three clips stay as in version 2 (first in the alphabet among the recordings of 9 to 18 seconds, see make_examples.py).
The old phone clip got "not sure" from version 3. It is one of 4 such cases among 431 practice calls (427 "likely real", none "likely fake"). It stays on the page as the hard one,
and a second phone clip joins it: a practice call of 9 seconds or more with the usual answer and without a name, a number or an address in it.
Only stock AI voices are used. A copied voice of a real person is never put on the website.
usage: python make_examples3.py        writes site3/examples"""

import json, soundfile as sf

B = "/voxguard"
O = f"{B}/site3/examples"
CALL = "From a practice call with a made-up bank. HarperValleyBank, CC BY 4.0."
for name, clip in (("caller", "R_H_38_0288"), ("hard", "R_H_12_0092")):
    x, sr = sf.read(f"{B}/audio/real_call/{clip}.flac")
    sf.write(f"{O}/{name}.wav", x, sr, subtype="PCM_16")
    print(name, clip, sr, round(len(x) / sr, 1), "s")
json.dump(
    [
        dict(
            name="Real person, reading aloud",
            about="A volunteer reads a book. From LibriSpeech, CC BY 4.0.",
            file="reader.wav",
            truth="real",
        ),
        dict(name="Real person on the phone", about=CALL, file="caller.wav", truth="real"),
        dict(
            name="AI voice from Kokoro",
            about="A free voice program. This is a stock voice, not a copy of a person.",
            file="kokoro.wav",
            truth="ai",
        ),
        dict(
            name="AI voice from Matcha-TTS",
            about="Another free voice program, with a stock voice.",
            file="matcha.wav",
            truth="ai",
        ),
        dict(
            name="A hard one, also a real person",
            about="VoxGuard is not sure about this phone call. HarperValleyBank, CC BY 4.0.",
            file="hard.wav",
            truth="real",
        ),
    ],
    open(f"{O}/examples.json", "w"),
    indent=1,
)
