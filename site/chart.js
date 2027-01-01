// SoundJudge: the strip chart. Four pens on one roll of paper: the voice, its pitch, the picture of the sound, and the answer for every second.
// Copyright (C) 2026 the SoundJudge team (written with Claude). License: GPL-3.0-or-later.
const LANES = [
    ["Voice", 116],
    ["Pitch", 66],
    ["Sound picture", 92],
    ["Every second", 30],
  ],
  TOP = 26,
  GAP = 24,
  AXIS = 24;
const HEIGHT = TOP + LANES.reduce((s, l) => s + l[1], 0) + GAP * (LANES.length - 1) + AXIS;

export class Chart {
  constructor(box, canvas, onSeek) {
    this.box = box;
    this.canvas = canvas;
    this.list = [];
    this.time = null;
    this.still = document.createElement("canvas");
    canvas.addEventListener("click", (e) => {
      if (this.seconds)
        onSeek(
          Math.max(
            0,
            Math.min(this.seconds - 0.05, (e.clientX - canvas.getBoundingClientRect().left) / this.scale),
          ),
        );
    });
    new ResizeObserver(() => {
      if (this.seconds && box.clientWidth !== this.wide) this.draw();
    }).observe(box);
    matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => this.seconds && this.draw());
  }
  begin({ audio, seconds, pieces }, limits) {
    Object.assign(this, { audio, seconds, pieces, limits, list: [], time: null });
    this.peak = 0;
    for (let i = 0; i < audio.length; i += 3) {
      const v = Math.abs(audio[i]);
      if (v > this.peak) this.peak = v;
    }
    this.draw();
    this.box.scrollLeft = 0;
  }
  add(i, piece) {
    this.list[i] = piece;
    this.draw();
  }
  colours() {
    const c = getComputedStyle(document.documentElement),
      v = (n) => c.getPropertyValue("--" + n).trim();
    return {
      ink: v("ink"),
      ink2: v("ink-2"),
      line: v("line"),
      sunk: v("sunk"),
      panel: v("panel"),
      ai: v("ai"),
      human: v("human"),
      maybe: v("maybe"),
      soft: v("maybe-soft"),
    };
  }

  draw() {
    const D = Math.min(3, devicePixelRatio || 1),
      box = (this.wide = this.box.clientWidth),
      k = (this.scale = Math.max(box / this.seconds, 13)),
      W = Math.round(k * this.seconds),
      S = this.still,
      C = this.colours();
    if (!box) return;
    for (const c of [S, this.canvas]) {
      c.width = Math.round(W * D);
      c.height = HEIGHT * D;
    }
    this.canvas.style.width = W + "px";
    this.canvas.style.height = HEIGHT + "px";
    const g = S.getContext("2d");
    g.scale(D, D);
    g.font = "600 15px 'Atkinson Next', Verdana, sans-serif";
    g.textBaseline = "alphabetic";
    let y = TOP;
    const at = LANES.map(([, h]) => {
      const t = y;
      y += h + GAP;
      return t;
    });
    g.fillStyle = C.sunk;
    LANES.forEach(([, h], i) => g.fillRect(0, at[i], W, h));
    this.voice(g, C, at[0], LANES[0][1], k, W);
    const step = [1, 2, 5, 10, 30, 60].find((s) => s * k >= 48) || 60;
    g.fillStyle = C.ink2;
    g.font = "15px 'Atkinson Next', Verdana, sans-serif";
    for (let t = 0; t <= this.seconds; t += step) {
      const x = t * k,
        s = t >= 60 ? `${Math.floor(t / 60)}:${String(t % 60).padStart(2, "0")}` : `${t} s`;
      g.fillRect(Math.min(W - 1, x), y - GAP + 4, 1.5, 5);
      g.textAlign = t === 0 ? "left" : x > W - 24 ? "right" : "center";
      g.fillText(s, Math.min(W, x), y - GAP + 22);
    }
    this.list.forEach((p) => p && this.piece(g, C, at, p, k));
    this.pieces.forEach(([a], i) => {
      if (i) {
        g.fillStyle = C.ink;
        g.fillRect(a * k - 0.75, TOP - 6, 1.5, y - GAP - TOP + 10);
      }
    });
    g.textAlign = "left";
    g.font = "600 15px 'Atkinson Next', Verdana, sans-serif";
    g.fillStyle = C.ink;
    LANES.forEach(([n], i) => g.fillText(n, 0, at[i] - 7));
    this.show();
  }
  voice(g, C, top, h, k, W) {
    const x = this.audio,
      mid = top + h / 2,
      a = ((h / 2) * 0.94) / (this.peak || 1),
      n = x.length / W;
    g.fillStyle = C.ink;
    for (let i = 0; i < W; i++) {
      let lo = 0,
        hi = 0;
      for (let j = Math.floor(i * n), e = Math.min(x.length, Math.ceil((i + 1) * n)); j < e; j++) {
        if (x[j] < lo) lo = x[j];
        if (x[j] > hi) hi = x[j];
      }
      g.fillRect(i, mid - hi * a, 1, Math.max(1, (hi - lo) * a));
    }
  }
  piece(g, C, at, p, k) {
    const x0 = p.from * k,
      [v, f, s, e] = at,
      [vh, fh, sh, eh] = LANES.map((l) => l[1]);
    for (const [a, b] of p.pauses) {
      g.fillStyle = C.line;
      g.globalAlpha = 0.75;
      g.fillRect(x0 + a * k, v, (b - a) * k, vh);
      g.globalAlpha = 1;
    } // pauses
    g.strokeStyle = C.ink;
    g.lineWidth = 2.2;
    g.lineCap = "round";
    for (const [a, b] of p.breaths) {
      const m = x0 + ((a + b) / 2) * k,
        y = v + 13;
      g.beginPath();
      for (const d of [0, 6]) {
        g.moveTo(m - 7, y + d);
        g.quadraticCurveTo(m - 3.5, y + d - 5, m, y + d);
        g.quadraticCurveTo(m + 3.5, y + d + 5, m + 7, y + d);
      }
      g.stroke();
    } // breaths
    if (p.pitch) {
      const V = p.pitch.filter((q) => q > 0);
      if (V.length) {
        const o = Float32Array.from(V).sort(),
          lo = Math.log2(o[Math.floor(o.length * 0.02)]) - 0.15,
          hi = Math.log2(o[Math.floor(o.length * 0.98)]) + 0.15;
        g.strokeStyle = C.ink;
        g.lineWidth = 2;
        g.lineJoin = "round";
        g.beginPath();
        let on = false;
        p.pitch.forEach((q, i) => {
          if (q > 0) {
            const x = x0 + (i * k) / 100,
              y = f + fh - 4 - Math.min(1, Math.max(0, (Math.log2(q) - lo) / (hi - lo))) * (fh - 8);
            if (on) g.lineTo(x, y);
            else g.moveTo(x, y);
          }
          on = q > 0;
        });
        g.stroke();
      }
    }
    const { M, bands, n } = p.picture,
      c = document.createElement("canvas");
    c.width = n;
    c.height = bands;
    const q = c.getContext("2d"),
      I = q.createImageData(n, bands),
      ink = rgb(C.ink);
    for (let b = 0; b < bands; b++)
      for (let t = 0; t < n; t++) {
        const i = ((bands - 1 - b) * n + t) * 4,
          w = Math.min(1, Math.max(0, (M[t * bands + b] - 0.15) / 0.95));
        I.data[i] = ink[0];
        I.data[i + 1] = ink[1];
        I.data[i + 2] = ink[2];
        I.data[i + 3] = 255 * w * w;
      }
    q.putImageData(I, 0, 0);
    g.drawImage(c, x0, s, (p.to - p.from) * k, sh);
    const w = ((p.to - p.from) * k) / p.moments.length;
    p.moments.forEach((m, i) => {
      const x = x0 + i * w;
      if (m >= this.limits.fake || m <= this.limits.real) {
        g.fillStyle = m >= this.limits.fake ? C.ai : C.human;
        g.fillRect(x + 1, e, w - 2, eh);
      } else {
        g.save();
        g.beginPath();
        g.rect(x + 1, e, w - 2, eh);
        g.clip();
        g.fillStyle = C.soft;
        g.fillRect(x, e, w, eh);
        g.strokeStyle = C.maybe;
        g.lineWidth = 2;
        g.beginPath();
        for (let d = -eh; d < w + eh; d += 8) {
          g.moveTo(x + d, e + eh);
          g.lineTo(x + d + eh * 0.7, e);
        }
        g.stroke();
        g.restore();
      }
    });
  }
  /** Copies the finished paper to the screen and draws the playing line on top. */
  show(t = this.time) {
    this.time = t;
    const c = this.canvas,
      g = c.getContext("2d"),
      D = c.width / parseFloat(c.style.width);
    g.setTransform(1, 0, 0, 1, 0, 0);
    g.clearRect(0, 0, c.width, c.height);
    g.drawImage(this.still, 0, 0);
    if (t === null) return;
    const x = t * this.scale;
    g.fillStyle = this.colours().ai;
    g.fillStyle = getComputedStyle(document.documentElement).getPropertyValue("--ink");
    g.fillRect(x * D - 1.5 * D, (TOP - 8) * D, 3 * D, (HEIGHT - TOP - AXIS + 10) * D);
    if (x < this.box.scrollLeft || x > this.box.scrollLeft + this.box.clientWidth - 30)
      this.box.scrollLeft = x - 40;
  }
}
function rgb(c) {
  const g = (rgb.c ||= document.createElement("canvas").getContext("2d"));
  g.fillStyle = c;
  const s = g.fillStyle;
  return [1, 3, 5].map((i) => parseInt(s.slice(i, i + 2), 16));
}
