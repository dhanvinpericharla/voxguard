"""Plain-language names, units and one-line meanings for every clue (used in the figures, the tables and the clue dictionary)."""

LABEL = {
    # frequency
    "band_300_800": (
        "Energy 300-800 Hz",
        "dB",
        "Share of speech energy in the lowest quarter of the phone band",
    ),
    "band_800_1500": ("Energy 800-1,500 Hz", "dB", "Share of speech energy in the lower-middle band"),
    "band_1500_2500": ("Energy 1,500-2,500 Hz", "dB", "Share of speech energy in the upper-middle band"),
    "band_2500_3400": ("Energy 2,500-3,400 Hz", "dB", "Share of speech energy at the top of the phone band"),
    "centroid_mean": (
        "Spectral center, average",
        "Hz",
        "Balance point of the energy: higher means a brighter voice",
    ),
    "centroid_sd": (
        "Spectral center, variation",
        "Hz",
        "How much that balance point moves from sound to sound",
    ),
    "tilt_db_oct": ("Spectral tilt", "dB per octave", "How fast energy falls as frequency rises"),
    "flatness_db": ("Spectral flatness", "dB", "Noise-like (near 0) against tone-like (very negative) sound"),
    "rolloff85": ("85% roll-off frequency", "Hz", "Frequency below which 85% of the energy lies"),
    "flux_mean": ("Spectral change, average", "0 to 1.4", "How much the spectrum changes every 10 ms"),
    "flux_sd": ("Spectral change, variation", "0 to 1.4", "How uneven those changes are"),
    "f1_mean": ("First formant (F1), average", "Hz", "Average of the lowest mouth resonance"),
    "f1_sd": ("F1, variation (SD)", "Hz", "Spread of F1 across the clip"),
    "f1_iqr": ("F1, middle-half spread", "Hz", "Spread of the middle 50% of F1 values"),
    "f1_bw": ("F1 bandwidth", "Hz", "Sharp (small) or blurred (large) first resonance"),
    "f1_speed": ("F1 movement speed", "Hz per s", "How fast F1 glides inside voiced sounds"),
    "f2_mean": ("Second formant (F2), average", "Hz", "Average of the second mouth resonance"),
    "f2_sd": ("F2, variation (SD)", "Hz", "Spread of F2 across the clip"),
    # pitch
    "f0_mean": ("Pitch, average", "Hz", "Average vibration rate of the vocal folds"),
    "f0_sd_st": ("Pitch variation (SD)", "semitones", "Spread of pitch around the talker's own middle"),
    "f0_range_st": ("Pitch range", "semitones", "Distance from the 5th to the 95th percentile of pitch"),
    "f0_slope_st_s": (
        "Pitch movement speed",
        "semitones per s",
        "How fast pitch glides inside voiced sounds",
    ),
    "jitter_local": ("Jitter (local)", "%", "Cycle-to-cycle wobble in the length of voice cycles"),
    "jitter_rap": ("Jitter (3-cycle)", "%", "The same wobble, smoothed over 3 cycles"),
    "shimmer_local": ("Shimmer (local)", "%", "Cycle-to-cycle wobble in the loudness of voice cycles"),
    "shimmer_apq5": ("Shimmer (5-cycle)", "%", "The same wobble, smoothed over 5 cycles"),
    "hnr_mean": (
        "Harmonics-to-noise, average",
        "dB",
        "Clear voice (high) against breathy or rough voice (low)",
    ),
    "hnr_sd": ("Harmonics-to-noise, variation", "dB", "How much that clearness changes during the clip"),
    "voiced_prop": (
        "Voiced share of speech",
        "0 to 1",
        "Part of the talking time in which the vocal folds vibrate",
    ),
    # timing
    "micro_per_min": ("Micropauses per minute", "per min", "Pauses from 0.1 s to under 0.5 s"),
    "macro_per_min": ("Macropauses per minute", "per min", "Pauses of 0.5 s or longer"),
    "pause_per_min": ("All pauses per minute", "per min", "Pauses of 0.1 s or longer"),
    "speech_prop": ("Share of time speaking", "0 to 1", "Talking time divided by clip length"),
    "speech_seg_mean": ("Speech run length, average", "s", "Average talking time between two pauses"),
    "speech_seg_sd": ("Speech run length, variation", "s", "How uneven those runs are"),
    "pause_mean_s": ("Pause length, average", "s", "Average length of a pause"),
    "pause_sd_s": ("Pause length, variation", "s", "How uneven the pauses are"),
    "pause_max_s": ("Longest pause", "s", "Length of the longest pause in the clip"),
    "breath_per_min": ("Breaths per minute", "per min", "Audible breaths found inside pauses"),
    "breath_s_mean": ("Breath length, average", "s", "Average length of those breaths"),
    "breath_pause_share": (
        "Pauses with a breath",
        "0 to 1",
        "Share of pauses of 0.2 s or more that hold a breath",
    ),
}
NAME = {k: v[0] for k, v in LABEL.items()}
UNIT = {k: v[1] for k, v in LABEL.items()}
MEANS = {k: v[2] for k, v in LABEL.items()}
GEN = dict(
    zipvoice="ZipVoice",
    pocket="Pocket TTS",
    knnvc="kNN-VC",
    vits_vctk="VITS",
    kokoro="Kokoro",
    kitten="KittenTTS",
    matcha_lj="Matcha-TTS",
    human="Human",
)
GEN_ORDER = ["zipvoice", "pocket", "knnvc", "vits_vctk", "kokoro", "kitten", "matcha_lj"]
VERSION = dict(
    clean="clean", phone_ideal="ideal phone copy", phone_real="rough phone copy", real_call="real phone calls"
)
