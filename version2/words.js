// VoxGuard: every clue in plain words. [name, unit, digits, what it is, factor]
// Copyright (C) 2026 the VoxGuard team (written with Claude). License: GPL-3.0-or-later.
export const WORDS = {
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
  breath_per_min: ["Breaths heard", "per minute", 0, "Soft air sounds inside the pauses."],
  breath_s_mean: ["Length of breaths", "s", 2, "Average length of the breaths that were heard."],
  breath_pause_share: [
    "Pauses with a breath",
    "%",
    0,
    "Share of the pauses in which somebody breathes in.",
    100,
  ],
};
export const GROUPS = { frequency: "Frequency", pitch: "Pitch", timing: "Timing" };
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
    "VoxGuard could not hear anybody talking. Music, noise and very faint voices don’t work. Choose a part where one person talks.",
  ],
  too_short: [
    "Too little talking",
    "VoxGuard needs at least 4 seconds of talking to measure pauses and pitch. This recording has {talk}. Choose a longer one.",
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
  no_sound: [
    "No sound from the microphone",
    "The microphone is on, but no sound arrives. Close other programs that use it and try again, or choose a recording.",
  ],
  load: [
    "VoxGuard could not start",
    "Check the connection and reload the page. If that does not help, update the browser: VoxGuard needs Chrome or Edge 91, Safari 16.4, Firefox 114, or newer.",
  ],
  crash: [
    "Something broke",
    "VoxGuard stopped while checking this recording. Reload the page and try again. If it happens again, try another file.",
  ],
};
export const ADVICE = {
  fake: "This voice sounds made by AI. If it was a call, hang up and call the person back on a number you already know.",
  real: "This voice sounds like a person. That is not proof. If the caller wants money or codes, still call back on a number you know.",
  unsure:
    "The clues point both ways. Treat the call with care, and call back on a number you already know. A longer recording can help.",
};
