// VoxGuard engine: the trained ear, in C, compiled to WebAssembly so that a browser runs it fast.
// It is the beginning of the listening half of Whisper base.en (OpenAI, MIT license): two filter layers and N
// attention blocks. Input: a picture of the sound (80 mel bands, 100 columns a second). Output: 512 numbers
// for every 20 milliseconds. Copyright (C) 2026 the VoxGuard team (written with Claude). License:
// GPL-3.0-or-later. Build: clang --target=wasm32 -O3 -msimd128 -ffast-math -nostdlib -Wl,--no-entry
// -Wl,--export-dynamic -Wl,-z,stack-size=65536 -o ear.wasm ear.c
#include <wasm_simd128.h>
#define OUT __attribute__((visibility("default")))
#define D 512 // numbers per time step
#define HEADS 8
#define HD (D / HEADS)
typedef v128_t V;
extern unsigned char __heap_base;
static unsigned long top = 0;
OUT float *room(unsigned long floats) { // hands out memory; nothing is ever given back except by clear()
  if (!top)
    top = ((unsigned long)&__heap_base + 63) & ~63ul;
  unsigned long at = top;
  top = (top + floats * 4 + 63) & ~63ul;
  unsigned long pages = (top + 65535) / 65536, have = __builtin_wasm_memory_size(0);
  if (pages > have && __builtin_wasm_memory_grow(0, pages - have) == (unsigned long)-1)
    return 0;
  return (float *)at;
}
OUT unsigned long mark(void) { return top; }
OUT void clear(unsigned long to) { top = to; }

// ------------------------------------------------ e to the power x, and the soft switch GELU
static inline V vexp(V x) {
  x = wasm_f32x4_max(wasm_f32x4_min(x, wasm_f32x4_splat(88.f)), wasm_f32x4_splat(-87.f));
  V n = wasm_f32x4_nearest(wasm_f32x4_mul(x, wasm_f32x4_splat(1.44269504f))),
    r = wasm_f32x4_sub(x, wasm_f32x4_mul(n, wasm_f32x4_splat(0.693359375f)));
  r = wasm_f32x4_add(r, wasm_f32x4_mul(n, wasm_f32x4_splat(2.12194440e-4f)));
  V p = wasm_f32x4_splat(1.9875691500e-4f);
  static const float c[] = {
      1.3981999507e-3f, 8.3334519073e-3f, 4.1665795894e-2f, 1.6666665459e-1f, 5.0000001201e-1f, 1.f, 1.f};
  for (int i = 0; i < 7; i++)
    p = wasm_f32x4_add(wasm_f32x4_mul(p, r), wasm_f32x4_splat(c[i]));
  return wasm_f32x4_mul(
      p, wasm_i32x4_shl(wasm_i32x4_add(wasm_i32x4_trunc_sat_f32x4(n), wasm_i32x4_splat(127)), 23));
}
static void gelu(float *x, long n) { // x times the normal distribution, with the classic formula for erf
                                     // (Abramowitz and Stegun 7.1.26, error below 0.00000015)
  for (long i = 0; i < n; i += 4) {
    V v = wasm_v128_load(x + i), a = wasm_f32x4_mul(wasm_f32x4_abs(v), wasm_f32x4_splat(0.70710678f)),
      t = wasm_f32x4_div(
          wasm_f32x4_splat(1.f),
          wasm_f32x4_add(wasm_f32x4_splat(1.f), wasm_f32x4_mul(a, wasm_f32x4_splat(0.3275911f)))),
      p = wasm_f32x4_splat(1.061405429f);
    static const float c[] = {-1.453152027f, 1.421413741f, -0.284496736f, 0.254829592f};
    for (int k = 0; k < 4; k++)
      p = wasm_f32x4_add(wasm_f32x4_mul(p, t), wasm_f32x4_splat(c[k]));
    V q = wasm_f32x4_mul(wasm_f32x4_splat(0.5f),
                         wasm_f32x4_mul(wasm_f32x4_mul(p, t), vexp(wasm_f32x4_neg(wasm_f32x4_mul(a, a))))),
      neg = wasm_f32x4_lt(v, wasm_f32x4_splat(0.f)); // q = share of the normal distribution beyond |x|
    wasm_v128_store(x + i,
                    wasm_f32x4_mul(v, wasm_v128_bitselect(q, wasm_f32x4_sub(wasm_f32x4_splat(1.f), q), neg)));
  }
}

// ------------------------------------------------ y = x W + b for many rows; W lies in strips of 8 outputs:
// strip s, input i, output 0..7
static void rows4(const float *x, long step, const float *w, const float *b, float *y, long out, long ystep,
                  long in, int n) {
  for (long o = 0; o < out; o += 8, w += in * 8) {
    V a[4], c[4];
    for (int r = 0; r < 4; r++) {
      a[r] = b ? wasm_v128_load(b + o) : wasm_f32x4_splat(0.f);
      c[r] = b ? wasm_v128_load(b + o + 4) : wasm_f32x4_splat(0.f);
    }
    V a0 = a[0], a1 = a[1], a2 = a[2], a3 = a[3], c0 = c[0], c1 = c[1], c2 = c[2], c3 = c[3];
    const float *x0 = x, *x1 = n > 1 ? x + step : x, *x2 = n > 2 ? x + 2 * step : x,
                *x3 = n > 3 ? x + 3 * step : x;
    for (long i = 0; i < in; i++) {
      V u = wasm_v128_load(w + i * 8), v = wasm_v128_load(w + i * 8 + 4), q;
      q = wasm_v128_load32_splat(x0 + i);
      a0 = wasm_f32x4_add(a0, wasm_f32x4_mul(q, u));
      c0 = wasm_f32x4_add(c0, wasm_f32x4_mul(q, v));
      q = wasm_v128_load32_splat(x1 + i);
      a1 = wasm_f32x4_add(a1, wasm_f32x4_mul(q, u));
      c1 = wasm_f32x4_add(c1, wasm_f32x4_mul(q, v));
      q = wasm_v128_load32_splat(x2 + i);
      a2 = wasm_f32x4_add(a2, wasm_f32x4_mul(q, u));
      c2 = wasm_f32x4_add(c2, wasm_f32x4_mul(q, v));
      q = wasm_v128_load32_splat(x3 + i);
      a3 = wasm_f32x4_add(a3, wasm_f32x4_mul(q, u));
      c3 = wasm_f32x4_add(c3, wasm_f32x4_mul(q, v));
    }
    wasm_v128_store(y + o, a0);
    wasm_v128_store(y + o + 4, c0);
    if (n > 1) {
      wasm_v128_store(y + ystep + o, a1);
      wasm_v128_store(y + ystep + o + 4, c1);
    }
    if (n > 2) {
      wasm_v128_store(y + 2 * ystep + o, a2);
      wasm_v128_store(y + 2 * ystep + o + 4, c2);
    }
    if (n > 3) {
      wasm_v128_store(y + 3 * ystep + o, a3);
      wasm_v128_store(y + 3 * ystep + o + 4, c3);
    }
  }
}
static void linear(const float *x, long step, long rows, const float *w, const float *b, float *y, long in,
                   long out) {
  for (long r = 0; r < rows; r += 4)
    rows4(x + r * step, step, w, b, y + r * out, out, out, in, rows - r < 4 ? (int)(rows - r) : 4);
}
/** Sorts a plain table of weights [outputs][inputs] into those strips. */
OUT void strips(const float *plain, float *w, long in, long out) {
  for (long o = 0; o < out; o += 8, w += in * 8)
    for (long i = 0; i < in; i++)
      for (int k = 0; k < 8; k++)
        w[i * 8 + k] = plain[(o + k) * in + i];
}

static void
norm(const float *x, float *y, long rows, const float *w,
     const float *b) { // layer normalisation: every time step gets average 0 and spread 1, then its own scale
  for (long r = 0; r < rows; r++, x += D, y += D) {
    V s = wasm_f32x4_splat(0.f), q = s;
    for (int i = 0; i < D; i += 4)
      s = wasm_f32x4_add(s, wasm_v128_load(x + i));
    float m = (wasm_f32x4_extract_lane(s, 0) + wasm_f32x4_extract_lane(s, 1) + wasm_f32x4_extract_lane(s, 2) +
               wasm_f32x4_extract_lane(s, 3)) /
              D;
    V mm = wasm_f32x4_splat(m);
    for (int i = 0; i < D; i += 4) {
      V d = wasm_f32x4_sub(wasm_v128_load(x + i), mm);
      q = wasm_f32x4_add(q, wasm_f32x4_mul(d, d));
    }
    float v = (wasm_f32x4_extract_lane(q, 0) + wasm_f32x4_extract_lane(q, 1) + wasm_f32x4_extract_lane(q, 2) +
               wasm_f32x4_extract_lane(q, 3)) /
              D;
    V k = wasm_f32x4_splat(1.f / __builtin_sqrtf(v + 1e-5f));
    for (int i = 0; i < D; i += 4)
      wasm_v128_store(
          y + i, wasm_f32x4_add(wasm_f32x4_mul(wasm_f32x4_mul(wasm_f32x4_sub(wasm_v128_load(x + i), mm), k),
                                               wasm_v128_load(w + i)),
                                wasm_v128_load(b + i)));
  }
}

// ------------------------------------------------ the two filter layers: mel [T][80] -> x [T/2][512]
OUT long begin(const float *mel, long T, const float *w1, const float *b1, const float *w2, const float *b2,
               float *x) {
  unsigned long m = top;
  float *p = room((T + 2) * 80), *q = room((T + 2) * D);
  for (long i = 0; i < (T + 2) * 80; i++)
    p[i] = (i < 80 || i >= (T + 1) * 80) ? 0.f : mel[i - 80];
  for (int i = 0; i < D; i++)
    q[i] = q[(T + 1) * D + i] = 0.f;
  linear(p, 80, T, w1, b1, q + D, 240, D);
  gelu(q + D, T * D);
  long n = (T + 1) / 2;
  linear(q, 2 * D, n, w2, b2, x, 3 * D, D);
  gelu(x, n * D);
  top = m;
  return n;
}
// ------------------------------------------------ one attention block, in place. W: 16 pointers, see ear.js
OUT void block(float *x, long n, const float **W) {
  unsigned long m = top;
  float *h = room(n * D), *q = room(n * D), *k = room(n * D), *v = room(n * D), *a = room(n * n + 4),
        *o = room(n * D), *kp = room(((n + 7) & ~7l) * HD + 8), *big = room(n * 4 * D);
  norm(x, h, n, W[0], W[1]);
  linear(h, D, n, W[2], W[3], q, D, D);
  linear(h, D, n, W[4], 0, k, D, D);
  linear(h, D, n, W[5], W[6], v, D, D);
  const float scale = 1.f / __builtin_sqrtf((float)HD);
  long nn = (n + 7) & ~7l;
  float *line = room(nn * 4), *vp = room(n * HD);
  for (int e = 0; e < HEADS; e++) {
    for (long s = 0; s < nn; s += 8)
      for (int i = 0; i < HD; i++)
        for (int j = 0; j < 8; j++)
          kp[s * HD + i * 8 + j] = s + j < n
                                       ? k[(s + j) * D + e * HD + i] * scale
                                       : 0.f; // keys as strips, so that the same fast multiplication works
    for (int st = 0; st < HD; st += 8)
      for (long i = 0; i < n; i++)
        for (int j = 0; j < 8; j++)
          vp[st * n + i * 8 + j] = v[i * D + e * HD + st + j];
    for (long r = 0; r < n; r += 4) {
      int c = n - r < 4 ? (int)(n - r) : 4;
      rows4(q + r * D + e * HD, D, kp, 0, line, nn, nn, HD, c);
      for (int u = 0; u < c; u++) {
        float *l = line + u * nn;
        for (long i = n; i < nn; i++)
          l[i] = -1e30f;
        V top4 = wasm_v128_load(l);
        for (long i = 4; i < nn; i += 4)
          top4 = wasm_f32x4_max(top4, wasm_v128_load(l + i));
        float t = wasm_f32x4_extract_lane(top4, 0);
        for (int i = 1; i < 4; i++) {
          float z = ((float *)&top4)[i];
          if (z > t)
            t = z;
        }
        V sum = wasm_f32x4_splat(0.f), tt = wasm_f32x4_splat(t);
        for (long i = 0; i < nn; i += 4) {
          V z = vexp(wasm_f32x4_sub(wasm_v128_load(l + i), tt));
          wasm_v128_store(l + i, z);
          sum = wasm_f32x4_add(sum, z);
        }
        float g = 1.f / (((float *)&sum)[0] + ((float *)&sum)[1] + ((float *)&sum)[2] + ((float *)&sum)[3]);
        V gg = wasm_f32x4_splat(g);
        for (long i = 0; i < nn; i += 4)
          wasm_v128_store(l + i, wasm_f32x4_mul(wasm_v128_load(l + i), gg));
      }
      rows4(line, nn, vp, 0, o + r * D + e * HD, HD, D, n, c);
    }
  }
  linear(o, D, n, W[7], W[8], h, D, D);
  for (long i = 0; i < n * D; i += 4)
    wasm_v128_store(x + i, wasm_f32x4_add(wasm_v128_load(x + i), wasm_v128_load(h + i)));
  norm(x, h, n, W[9], W[10]);
  linear(h, D, n, W[11], W[12], big, D, 4 * D);
  gelu(big, n * 4 * D);
  linear(big, 4 * D, n, W[13], W[14], h, 4 * D, D);
  for (long i = 0; i < n * D; i += 4)
    wasm_v128_store(x + i, wasm_f32x4_add(wasm_v128_load(x + i), wasm_v128_load(h + i)));
  top = m;
}
