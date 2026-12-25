"""Chooses the four example clips of the website by a fixed rule, so that nobody can pick only the ones that VoxGuard gets right:
the first recording in alphabetical order with a length of 9 to 18 seconds, for each of four kinds. All of them come from the test group.
The phone clip must not hold a name, a number or an address (they are invented in these practice calls, but a visitor could not know that).
Only stock AI voices are used. A copied voice of a real person is never put on the website.
usage: python make_examples.py        writes site/examples/*.wav and examples.json"""

import json, os, pandas as pd, soundfile as sf

B = "/voxguard"
O = f"{B}/site/examples"
os.makedirs(O, exist_ok=True)
t = pd.read_csv(f"{B}/package/VoxGuard_Step4_Package/data/clues_all_clips.csv", low_memory=False)
end = set(json.load(open(f"{B}/step4/real_call_people.json"))["only_at_the_end"])
test = t[(t.split == "test") & (t.version == "clean")]
text = (
    pd.read_csv(f"{B}/package/VoxGuard_Step4_Package/data/clip_manifest.csv", low_memory=False)
    .drop_duplicates("clip_id")
    .set_index("clip_id")
    .text
)
PRIVATE = set(
    "zero one two three four five six seven eight nine ten eleven twelve twenty thirty forty fifty sixty seventy eighty ninety hundred thousand address name number street".split()
)
calls = t[(t.version == "real_call") & t.person_group.isin(end)]
calls = calls[[not set(str(text[c]).lower().split()) & PRIVATE for c in calls.clip_id]]
out = []
for name, q, title, about in (
    (
        "reader",
        test[test.label == 0],
        "Real person, reading aloud",
        "A volunteer reads a book. From LibriSpeech, CC BY 4.0.",
    ),
    (
        "caller",
        calls,
        "Real person on the phone",
        "From a practice call with a made-up bank. HarperValleyBank, CC BY 4.0.",
    ),
    (
        "kokoro",
        test[test.ai_system == "kokoro"],
        "AI voice, a new kind",
        "Made with Kokoro. VoxGuard never trained on it.",
    ),
    (
        "matcha",
        test[test.ai_system == "matcha_lj"],
        "AI voice, a known kind",
        "Made with Matcha-TTS. VoxGuard trained on this kind of voice.",
    ),
):
    c = q[q.duration_s.between(9, 18)].sort_values("clip_id").iloc[0]
    x, sr = sf.read(f"{B}/audio/{'real_call' if name == 'caller' else 'clean'}/{c.clip_id}.flac")
    sf.write(f"{O}/{name}.wav", x, sr, subtype="PCM_16")
    out.append(
        dict(
            name=title,
            about=about,
            file=f"{name}.wav",
            truth="ai" if name in ("kokoro", "matcha") else "real",
        )
    )
    print(name, c.clip_id, sr, round(c.duration_s, 1), "s")
json.dump(out, open(f"{O}/examples.json", "w"), indent=1)
