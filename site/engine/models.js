// VoxGuard engine, part 7: the clue judge, a forest of decision trees that reads the 41 clues.
// Copyright (C) 2026 the VoxGuard team (written with Claude). License: GPL-3.0-or-later.
import { ALL_CLUES } from "./clues.js";
export const sigmoid = (v) => 1 / (1 + Math.exp(-v));
/** Turns the value of the judges into a chance of AI. "low" and "high" are the ends of the scale: how often such an answer was wrong with voices that VoxGuard had never heard. So it can never claim to be more certain than it was in our checks. */
export const chance = ({ a, b, low = 0, high = 1 }, v) => low + (high - low) * sigmoid(a * v + b);
export const logit = (p) => Math.log(p / (1 - p));

/** Many small decision trees. Each tree asks yes/no questions about the clues; the answer is the average over all trees.
 *  explain() also adds up how much every clue pushed the answer toward AI (+) or human (-) on the way down the trees. */
export class Forest {
  constructor(m, bytes) {
    // m: {clues, fill, roots, nodes: {feature, threshold, left, right, value}}, each [start byte, count]
    const at = (T, [start, n]) => new T(bytes.buffer, bytes.byteOffset + start, n),
      N = m.nodes;
    this.clues = m.clues;
    this.fill = m.fill;
    this.roots = at(Uint32Array, m.roots);
    this.feature = at(Int8Array, N.feature);
    this.threshold = at(Float32Array, N.threshold);
    this.left = at(Uint32Array, N.left);
    this.right = at(Uint32Array, N.right);
    this.value = at(Float32Array, N.value);
  }
  explain(clues) {
    const x = Float32Array.from(this.clues, (c, i) => (Number.isFinite(clues[c]) ? clues[c] : this.fill[i])),
      push = new Float64Array(x.length);
    let p = 0,
      start = 0;
    for (const root of this.roots) {
      let n = root;
      start += this.value[n];
      while (this.feature[n] >= 0) {
        const f = this.feature[n],
          next = x[f] <= this.threshold[n] ? this.left[n] : this.right[n];
        push[f] += this.value[next] - this.value[n];
        n = next;
      }
      p += this.value[n];
    }
    const T = this.roots.length;
    return {
      p: p / T,
      start: start / T,
      push: Object.fromEntries(this.clues.map((c, i) => [c, push[i] / T])),
    };
  }
}
export { ALL_CLUES };
