// VoxGuard engine: how a recording is cut. Twin of pieces() in a1_cut_pieces.py.
// Pieces of 10 seconds. A leftover of 4 seconds or more is its own piece, a shorter one joins the piece before it.
// Copyright (C) 2026 the VoxGuard team (written with Claude). License: GPL-3.0-or-later.
export const SIZE = 10,
  LEAST = 4;
export function pieces(seconds) {
  const n = Math.floor(seconds / SIZE);
  if (n === 0) return [[0, seconds]];
  const cut = Array.from({ length: n }, (_, i) => [i * SIZE, (i + 1) * SIZE]);
  if (seconds - n * SIZE >= LEAST) cut.push([n * SIZE, seconds]);
  else cut[n - 1][1] = seconds;
  return cut;
}
