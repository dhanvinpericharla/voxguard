// SoundJudge: every clue in plain words. [name, unit, digits, what it is, factor]
// Copyright (C) 2026 the SoundJudge team (written with Claude). License: GPL-3.0-or-later.
const color = (k, make) => Object.fromEntries(Array.from({ length: k }, (_, i) => make(i + 1)));
export const WORDS = {
  // ---------------------------------------------------------------- frequency
  band_300_800: ["Low tones", "dB", 1, "Share of the voice between 300 and 800 hertz."],
  band_800_1500: ["Low-middle tones", "dB", 1, "Share of the voice between 800 and 1,500 hertz."],
  band_1500_2500: ["Middle tones", "dB", 1, "Share of the voice between 1,500 and 2,500 hertz."],
  band_2500_3400: ["High tones", "dB", 1, "Share of the voice between 2,500 and 3,400 hertz."],
  centroid_mean: ["Brightness", "Hz", 0, "The balance point of all tones. Higher means a brighter voice."],
  centroid_sd: ["Changes in brightness", "Hz", 0, "How much the balance point moves from sound to sound."],
  tilt_db_oct: [
    "Fall-off to high tones",
    "dB per octave",
    1,
    "How fast the voice gets weaker toward high tones.",
  ],
  flatness_db: [
    "Hiss in the voice",
    "dB",
    1,
    "Closer to zero means more like hiss, lower means more like a clear tone.",
  ],
  rolloff85: ["Upper edge", "Hz", 0, "85% of the voice’s energy lies below this tone."],
  flux_mean: ["Speed of sound changes", "", 3, "How much the sound changes every hundredth of a second."],
  flux_sd: ["Unevenness of sound changes", "", 3, "How much that speed goes up and down."],
  f1_mean: [
    "First mouth tone",
    "Hz",
    0,
    "The throat and mouth make some tones ring. This is the lowest one.",
  ],
  f1_sd: [
    "Movement of the first mouth tone",
    "Hz",
    0,
    "How far the lowest ringing tone moves while talking.",
  ],
  f1_iqr: ["Usual range of the first mouth tone", "Hz", 0, "The middle half of all its values."],
  f1_bw: [
    "Sharpness of the first mouth tone",
    "Hz",
    0,
    "Small means it rings clearly, large means it is blurred.",
  ],
  f1_speed: ["Speed of mouth movement", "Hz per s", 0, "How fast the lowest ringing tone moves."],
  f2_mean: ["Second mouth tone", "Hz", 0, "The second ringing tone of the mouth."],
  f2_sd: [
    "Movement of the second mouth tone",
    "Hz",
    0,
    "How far the second ringing tone moves while talking.",
  ],
  ...color(11, (k) => [
    `colour_${k}`,
    [
      `Sound color ${k}`,
      "",
      1,
      k === 1
        ? "Sound colors describe which tones are strong. Color 1 compares all low tones with all high tones."
        : k < 5
          ? `Sound color ${k} describes broad hills and valleys in the tones of the voice.`
          : `Sound color ${k} describes finer ripples in the tones of the voice.`,
    ],
  ]),
  ...color(11, (k) => [
    `colour_sd_${k}`,
    [`Changes of sound color ${k}`, "", 1, `How much sound color ${k} goes up and down while talking.`],
  ]),
  ...color(11, (k) => [
    `colour_move_${k}`,
    [`Speed of sound color ${k}`, "", 2, `How far sound color ${k} moves in two hundredths of a second.`],
  ]),
  // ---------------------------------------------------------------- pitch
  f0_mean: ["Average pitch", "Hz", 0, "How high or low the voice is."],
  f0_sd_st: [
    "Pitch variation",
    "semitones",
    1,
    "How much the voice goes up and down. One semitone is one piano key.",
  ],
  f0_range_st: ["Pitch range", "semitones", 1, "From the lowest to the highest usual pitch."],
  f0_slope_st_s: ["Speed of pitch glides", "semitones per s", 0, "How fast the voice slides up and down."],
  jitter_local: ["Pitch wobble", "%", 2, "Tiny differences from one beat of the voice to the next."],
  jitter_rap: ["Pitch wobble over three beats", "%", 2, "The same, compared with the beats next to it."],
  shimmer_local: [
    "Loudness wobble",
    "%",
    1,
    "Tiny loudness differences from one beat of the voice to the next.",
  ],
  shimmer_apq5: ["Loudness wobble over five beats", "%", 1, "The same, compared with the beats around it."],
  hnr_mean: ["Clearness", "dB", 1, "Clear tone compared with breathy noise. Higher is clearer."],
  hnr_sd: ["Changes in clearness", "dB", 1, "How much the clearness goes up and down."],
  voiced_prop: [
    "Humming share",
    "%",
    0,
    "Share of the talking in which the voice hums, as in “mmm” or “ah”.",
    100,
  ],
  f0_micro_50: [
    "Tiny pitch shakes",
    "hundredths of a semitone",
    1,
    "How far the pitch strays from its own smooth line.",
  ],
  f0_micro_110: [
    "Small pitch shakes",
    "hundredths of a semitone",
    1,
    "The same, compared with an even smoother line.",
  ],
  f0_bend: [
    "Pitch bends",
    "hundredths of a semitone",
    1,
    "How sharply the pitch line turns from one hundredth of a second to the next.",
  ],
  f0_flat_share: ["Flat pitch", "%", 0, "Share of the time in which the pitch hardly moves.", 100],
  f0_fast_share: ["Fast pitch slides", "%", 0, "Share of the time in which the pitch slides very fast.", 100],
  f0_run_range: ["Pitch range inside one sound", "semitones", 1, "From low to high while the voice hums on."],
  f0_run_spread: ["Pitch steps between sounds", "semitones", 1, "How different the sounds are in pitch."],
  f0_fall: ["Rise or fall inside a sound", "semitones", 1, "Below zero means that the voice usually falls."],
  f0_skew: ["Lean of the pitch", "", 2, "Above zero means many low notes and a few high ones."],
  f0_jump_share: ["Pitch jumps", "%", 1, "Share of sudden jumps of more than four semitones.", 100],
  voiced_run_s: ["Length of a hum", "s", 2, "Average time that the voice hums without a break."],
  voiced_run_sd: ["Unevenness of the hums", "s", 2, "How different these times are from each other."],
  clarity_mean: [
    "Strength of the vocal cord beat",
    "dB",
    1,
    "How clearly the regular beat of the vocal cords stands out.",
  ],
  clarity_sd: ["Changes in that strength", "dB", 1, "How much the strength goes up and down."],
  loud_pitch_link: [
    "Louder when higher",
    "",
    2,
    "Near 1: the voice gets louder when it goes higher. Near 0: the two have nothing to do with each other.",
  ],
  // ---------------------------------------------------------------- timing
  micro_per_min: ["Short pauses", "per minute", 0, "Pauses under half a second."],
  macro_per_min: ["Long pauses", "per minute", 0, "Pauses of half a second or more."],
  pause_per_min: ["All pauses", "per minute", 0, "Every gap in the talking."],
  speech_prop: ["Time spent talking", "%", 0, "The rest is pauses.", 100],
  speech_seg_mean: ["Talking without a stop", "s", 1, "Average time between two pauses."],
  speech_seg_sd: [
    "Unevenness of talking stretches",
    "s",
    1,
    "How different the stretches are from each other.",
  ],
  pause_mean_s: ["Average pause", "s", 2, "Length of a usual pause."],
  pause_sd_s: ["Unevenness of pauses", "s", 2, "How different the pauses are from each other."],
  pause_max_s: ["Longest pause", "s", 2, "The longest gap in a piece."],
  swing_1_2: ["Slow loudness swings", "dB", 1, "Share of loudness changes at the speed of phrases (1 to 2 a second)."],
  swing_2_4: ["Swings at word speed", "dB", 1, "Share of loudness changes that come 2 to 4 times a second."],
  swing_4_6: ["Swings at syllable speed", "dB", 1, "Share of loudness changes that come 4 to 6 times a second."],
  swing_6_10: ["Fast swings", "dB", 1, "Share of loudness changes that come 6 to 10 times a second."],
  swing_10_16: ["Very fast swings", "dB", 1, "Share of loudness changes that come 10 to 16 times a second."],
  swing_16_30: ["Flutter", "dB", 1, "Share of loudness changes that come 16 to 30 times a second."],
  beat_rate: ["Syllable beats", "per second", 1, "Loud spots per second of talking, close to the number of syllables."],
  beat_gap_sd: ["Unevenness of the beat", "", 2, "How different the gaps between the beats are."],
  beat_npvi: ["Beat changes", "", 0, "Difference between one gap and the next. 0 means a perfectly even beat."],
  beat_level_sd: ["Loud and soft beats", "dB", 1, "How different the beats are in loudness."],
  beat_dip: ["Depth between beats", "dB", 1, "How much softer the voice gets between two beats."],
  rise_speed: ["Speed of getting louder", "dB per 10 ms", 1, "How fast sounds start."],
  fall_speed: ["Speed of getting softer", "dB per 10 ms", 1, "How fast sounds end."],
  seg_cv: ["Variety of talking stretches", "", 2, "0 means that all stretches are equally long."],
  pause_cv: ["Variety of pauses", "", 2, "0 means that all pauses are equally long."],
  // ---------------------------------------------------------------- breath
  breath_per_min: ["Breaths heard", "per minute", 0, "Soft air sounds inside the pauses."],
  breath_s_mean: ["Length of breaths", "s", 2, "Average length of the breaths that were heard."],
  breath_pause_share: [
    "Pauses with a breath",
    "%",
    0,
    "Share of the pauses in which somebody breathes in.",
    100,
  ],
  breath_level: ["Loudness of breaths", "dB", 0, "Compared with the loudest talking."],
  breath_level_sd: ["Loud and soft breaths", "dB", 1, "How different the breaths are in loudness."],
  breath_s_sd: ["Long and short breaths", "s", 2, "How different the breaths are in length."],
  breath_to_word: ["From breath to word", "s", 2, "Time between a breath and the next word."],
  // ---------------------------------------------------------------- background
  gap_level: ["Loudness of the background", "dB", 0, "The sound in the pauses, compared with the voice."],
  gap_level_sd: ["Changes of the background", "dB", 1, "How much the sound in the pauses goes up and down."],
  gap_flat: ["Kind of background", "dB", 1, "Near 0 means even hiss. Lower means hum, tones or voices."],
  gap_tilt: ["Brightness of the background", "dB", 1, "Above 0 means that the background is brighter than the voice."],
  gap_change: ["Background from pause to pause", "dB", 1, "0 means that every pause sounds the same."],
};
export const GROUPS = {
  frequency: "Frequency",
  pitch: "Pitch",
  timing: "Timing",
  breath: "Breath",
  background: "Extra check: background",
};
/** The 4 kinds of voice clues. The background is not the voice, so it is an extra check. */
export const KINDS = ["frequency", "pitch", "timing", "breath"];
/** The kind of every clue. The list above is sorted by kind, and each kind starts with the clue named here. */
const START = {
  band_300_800: "frequency",
  f0_mean: "pitch",
  micro_per_min: "timing",
  breath_per_min: "breath",
  gap_level: "background",
};
let kind;
export const KIND = Object.fromEntries(Object.keys(WORDS).map((c) => [c, (kind = START[c] || kind)]));
export function amount(clue, v, unit = true) {
  if (!Number.isFinite(v)) return "not measured";
  const [, u, d, , k = 1] = WORDS[clue];
  let s = (v * k).toFixed(d);
  if (Number(s) === 0) s = (0).toFixed(d);
  s = s.replace("-", "\u2212");
  if (d === 0 && Math.abs(v * k) >= 1000)
    s = Math.round(v * k)
      .toLocaleString("en-US")
      .replace("-", "\u2212");
  return unit && u ? s + (u === "%" ? "%" : "\u00a0" + u) : s;
}
export const PROBLEMS = {
  empty: ["Nothing to check", "This recording is shorter than half a second. Choose a longer one."],
  silent: ["Only silence", "No sound was found in this recording. Check that it plays, then try again."],
  no_talk: [
    "No talking found",
    "SoundJudge could not hear anybody talking. Music, noise and very faint voices don’t work. Choose a part where one person talks.",
  ],
  too_short: [
    "Too little talking",
    "SoundJudge needs at least 2 seconds of talking. This recording has {talk}. Choose a longer one.",
  ],
  unreadable: [
    "Can’t open this file",
    "This browser can’t read this kind of sound file. Save it as MP3, M4A or WAV and try again.",
  ],
  big: ["File too large", "This file is over 300 MB. Cut out the part with the voice and try again."],
  no_mic: [
    "No microphone",
    "The browser did not get permission to use the microphone, or there is none. Allow it in the browser’s settings, or choose a recording.",
  ],
  no_tab: [
    "No tab chosen",
    "Press “Listen to a tab” again, pick the tab with the voice, and leave “Also share tab audio” switched on.",
  ],
  tab_silent: [
    "The tab came without sound",
    "Press “Listen to a tab” again and switch on “Also share tab audio” before you press “Share”.",
  ],
  no_sound: [
    "No sound from the microphone",
    "The microphone is on, but no sound arrives. Close other programs that use it and try again, or choose a recording.",
  ],
  load: [
    "SoundJudge could not start",
    "Check the connection and reload the page. If that does not help, update the browser: SoundJudge needs Chrome or Edge 91, Safari 16.4, Firefox 114, or newer.",
  ],
  crash: [
    "Something broke",
    "SoundJudge stopped while checking this recording. Reload the page and try again. If it happens again, try another file.",
  ],
};
export const ADVICE = {
  fake: "This voice sounds made by AI. If it was a call, hang up and call the person back on a number you already know.",
  real: "This voice sounds like a person. That is not proof: a good copy of a voice can still fool SoundJudge. If the caller wants money or codes, call back on a number you know.",
  unsure:
    "The clues point both ways. Treat the call with care, and call back on a number you already know. A longer recording can help.",
};
