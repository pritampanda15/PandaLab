/**
 * Pure-TypeScript numerical fallbacks mirroring `rust/wetmap-core/src/lib.rs`.
 *
 * Used automatically whenever WebAssembly is unavailable, still initializing, or
 * restricted by runtime policy. Algorithms and boundary conditions are kept strictly
 * identical to the Rust/WASM implementations so numerical outputs match within f32 precision.
 */

/**
 * Bin 2D normalized coordinates `xs, ys ∈ [0, 1]` onto a `gridSize × gridSize` density grid.
 * Follows image/canvas row orientation (`y = 1` → row `0`, `y = 0` → row `gridSize - 1`).
 * When `smooth` is `true`, applies separable 3×3 binomial Gaussian smoothing
 * `([1, 2, 1] ⊗ [1, 2, 1]) / 16` with clamped-edge boundaries.
 */
export function binDensity2dFallback(
  xs: Float32Array,
  ys: Float32Array,
  gridSize: number,
  smooth = true,
): Float32Array {
  const g = Math.max(0, Math.floor(gridSize));
  if (g === 0) return new Float32Array(0);

  const n = Math.min(xs.length, ys.length);
  const total = g * g;
  const grid = new Float32Array(total);
  const scale = g > 1 ? g - 1 : 0;

  for (let i = 0; i < n; i++) {
    const x = xs[i];
    const y = ys[i];
    if (!Number.isFinite(x) || !Number.isFinite(y) || x < 0 || x > 1 || y < 0 || y > 1) {
      continue;
    }
    const gx = Math.min(g - 1, Math.floor(x * scale));
    const gy = Math.min(g - 1, Math.floor((1 - y) * scale));
    grid[gy * g + gx] += 1;
  }

  if (!smooth || g < 2) return grid;

  const tmp = new Float32Array(total);
  for (let y = 0; y < g; y++) {
    const row = y * g;
    for (let x = 0; x < g; x++) {
      const xm = x > 0 ? x - 1 : 0;
      const xp = x + 1 < g ? x + 1 : g - 1;
      tmp[row + x] = 0.25 * (grid[row + xm] + 2 * grid[row + x] + grid[row + xp]);
    }
  }

  const out = new Float32Array(total);
  for (let y = 0; y < g; y++) {
    const ym = (y > 0 ? y - 1 : 0) * g;
    const yc = y * g;
    const yp = (y + 1 < g ? y + 1 : g - 1) * g;
    for (let x = 0; x < g; x++) {
      out[yc + x] = 0.25 * (tmp[ym + x] + 2 * tmp[yc + x] + tmp[yp + x]);
    }
  }

  return out;
}

/**
 * In-place Cooley-Tukey radix-2 decimation-in-time forward complex FFT:
 * `X[k] = Σ_{m=0}^{N-1} x[m] · exp(-i · 2π · k · m / N)`.
 */
export function fftRadix2Fallback(re: Float32Array, im: Float32Array): void {
  if (re.length !== im.length) {
    throw new Error('fft_radix2: real and imaginary slices must have identical length');
  }
  const n = re.length;
  if (n <= 1) return;
  if ((n & (n - 1)) !== 0) {
    throw new Error('fft_radix2: input length must be a power of 2');
  }

  // Bit-reversal permutation
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; (j & bit) !== 0; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      const tr = re[i];
      re[i] = re[j];
      re[j] = tr;
      const ti = im[i];
      im[i] = im[j];
      im[j] = ti;
    }
  }

  // Iterative butterflies with per-stage f64 twiddles
  const twRe = new Float64Array(n >> 1);
  const twIm = new Float64Array(n >> 1);

  for (let len = 2; len <= n; len <<= 1) {
    const half = len >> 1;
    const ang = (-2 * Math.PI) / len;
    for (let k = 0; k < half; k++) {
      const theta = ang * k;
      twRe[k] = Math.cos(theta);
      twIm[k] = Math.sin(theta);
    }

    for (let i = 0; i < n; i += len) {
      for (let k = 0; k < half; k++) {
        const wRe = twRe[k];
        const wIm = twIm[k];
        const idxEven = i + k;
        const idxOdd = idxEven + half;

        const uRe = re[idxEven];
        const uIm = im[idxEven];
        const oRe = re[idxOdd];
        const oIm = im[idxOdd];

        const vRe = oRe * wRe - oIm * wIm;
        const vIm = oRe * wIm + oIm * wRe;

        re[idxEven] = uRe + vRe;
        im[idxEven] = uIm + vIm;
        re[idxOdd] = uRe - vRe;
        im[idxOdd] = uIm - vIm;
      }
    }
  }
}

/**
 * Separable morphological rolling-ball background subtraction (Sternberg 1983).
 *
 * Computes exact 4-pass separable grayscale morphological opening
 * (`erode_x → erode_y → dilate_x → dilate_y`) with a semicircular structuring element
 * of pixel `radius`, intensity-scaled by `(max - min) / 255` for affine invariance across
 * `[0, 1]`, 8-bit, and 16-bit images. Returns non-negative `max(0, gray - background)`.
 */
export function rollingBallBgFallback(
  gray: Float32Array,
  width: number,
  height: number,
  radius: number,
): Float32Array {
  const w = Math.max(0, Math.floor(width));
  const h = Math.max(0, Math.floor(height));
  if (w === 0 || h === 0) return new Float32Array(0);
  const n = w * h;
  if (gray.length < n) return new Float32Array(0);
  if (!Number.isFinite(radius) || radius <= 0) return new Float32Array(n);

  let vmin = Infinity;
  let vmax = -Infinity;
  for (let i = 0; i < n; i++) {
    const v = gray[i];
    if (Number.isFinite(v)) {
      if (v < vmin) vmin = v;
      if (v > vmax) vmax = v;
    }
  }

  const range = vmax - vmin;
  if (!Number.isFinite(vmin) || !Number.isFinite(vmax) || range <= 1e-12) {
    return new Float32Array(n);
  }

  const zScale = range / 255;
  const r2 = radius * radius;
  const maxSpan = Math.max(w, h);
  const rInt = Math.max(1, Math.min(maxSpan, Math.ceil(radius)));

  const drop = new Float32Array(rInt + 1);
  for (let d = 0; d <= rInt; d++) {
    const hBall = Math.sqrt(Math.max(0, r2 - d * d));
    drop[d] = (radius - hBall) * zScale;
  }

  const src = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const v = gray[i];
    src[i] = Number.isFinite(v) ? v : vmin;
  }

  // Pass 1: Horizontal erosion
  const eRow = new Float32Array(n);
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      const x0 = Math.max(0, x - rInt);
      const x1 = Math.min(w - 1, x + rInt);
      let m = Infinity;
      for (let xi = x0; xi <= x1; xi++) {
        const d = xi >= x ? xi - x : x - xi;
        const cand = src[row + xi] + drop[d];
        if (cand < m) m = cand;
      }
      eRow[row + x] = m;
    }
  }

  // Pass 2: Vertical erosion
  const eroded = new Float32Array(n);
  for (let y = 0; y < h; y++) {
    const y0 = Math.max(0, y - rInt);
    const y1 = Math.min(h - 1, y + rInt);
    const dstRow = y * w;
    for (let x = 0; x < w; x++) {
      let m = Infinity;
      for (let yi = y0; yi <= y1; yi++) {
        const d = yi >= y ? yi - y : y - yi;
        const cand = eRow[yi * w + x] + drop[d];
        if (cand < m) m = cand;
      }
      eroded[dstRow + x] = m;
    }
  }

  // Pass 3: Horizontal dilation
  const dRow = new Float32Array(n);
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      const x0 = Math.max(0, x - rInt);
      const x1 = Math.min(w - 1, x + rInt);
      let m = -Infinity;
      for (let xi = x0; xi <= x1; xi++) {
        const d = xi >= x ? xi - x : x - xi;
        const cand = eroded[row + xi] - drop[d];
        if (cand > m) m = cand;
      }
      dRow[row + x] = m;
    }
  }

  // Pass 4: Vertical dilation + subtraction
  const out = new Float32Array(n);
  for (let y = 0; y < h; y++) {
    const y0 = Math.max(0, y - rInt);
    const y1 = Math.min(h - 1, y + rInt);
    const dstRow = y * w;
    for (let x = 0; x < w; x++) {
      let bg = -Infinity;
      for (let yi = y0; yi <= y1; yi++) {
        const d = yi >= y ? yi - y : y - yi;
        const cand = dRow[yi * w + x] - drop[d];
        if (cand > bg) bg = cand;
      }
      const diff = src[dstRow + x] - bg;
      out[dstRow + x] = diff > 0 ? diff : 0;
    }
  }

  return out;
}

/**
 * Biexponential inverse hyperbolic sine transformation: `asinh(x / cofactor)`.
 * Defaults to `cofactor = 150` if non-positive or non-finite.
 */
export function asinhTransformFallback(vals: Float32Array, cofactor = 150): Float32Array {
  const c = Number.isFinite(cofactor) && cofactor > 0 ? cofactor : 150;
  const n = vals.length;
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const v = vals[i];
    out[i] = Number.isFinite(v) ? Math.asinh(v / c) : 0;
  }
  return out;
}
