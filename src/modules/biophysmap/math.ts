/**
 * BiophysMap Numerical Math Primitives
 *  - Householder QR least-squares solver (avoids squaring condition numbers)
 *  - Exact Lawson–Hanson active-set Non-Negative Least Squares (NNLS, 1974)
 *  - Tikhonov-regularized NNLS (CONTIN-style second-difference smoothing)
 *  - Scaled Weighted Polynomial Least Squares (for ISO 22412 DLS cumulants)
 *  - Bounded Levenberg–Marquardt nonlinear least squares (for CD thermal melts)
 *  - Deterministic PRNG & linear interpolation helpers
 */

import { invertSquare } from '../../lib/stats';

/** Solve min ||A x - b||_2 via Householder QR decomposition. A is m x n (m >= n). */
export function solveLeastSquaresQR(A: number[][], b: number[]): number[] {
  const m = A.length;
  if (m === 0) return [];
  const n = A[0].length;
  if (n === 0) return [];

  // Copy A and b so callers are not mutated
  const R: number[][] = A.map((row) => [...row]);
  const rhs = [...b];

  const kMax = Math.min(m, n);
  for (let k = 0; k < kMax; k++) {
    // Compute column norm from row k..m-1
    let normSq = 0;
    for (let i = k; i < m; i++) normSq += R[i][k] * R[i][k];
    const norm = Math.sqrt(normSq);
    if (norm < 1e-15) continue;

    const sign = R[k][k] >= 0 ? 1 : -1;
    const u0 = R[k][k] + sign * norm;
    const v = new Float64Array(m - k);
    v[0] = 1;
    for (let i = k + 1; i < m; i++) v[i - k] = R[i][k] / u0;
    let vNormSq = 1;
    for (let i = 1; i < v.length; i++) vNormSq += v[i] * v[i];
    const beta = 2 / vNormSq;

    // Apply reflector to remaining columns of R
    for (let j = k; j < n; j++) {
      let dot = 0;
      for (let i = k; i < m; i++) dot += v[i - k] * R[i][j];
      const scale = beta * dot;
      for (let i = k; i < m; i++) R[i][j] -= scale * v[i - k];
    }
    // Apply reflector to rhs
    let dotRhs = 0;
    for (let i = k; i < m; i++) dotRhs += v[i - k] * rhs[i];
    const scaleRhs = beta * dotRhs;
    for (let i = k; i < m; i++) rhs[i] -= scaleRhs * v[i - k];
  }

  // Back-substitution on upper-triangular R[0..n-1][0..n-1]
  const x = new Array<number>(n).fill(0);
  for (let i = Math.min(m, n) - 1; i >= 0; i--) {
    let sum = rhs[i];
    for (let j = i + 1; j < n; j++) sum -= R[i][j] * x[j];
    const diag = R[i][i];
    x[i] = Math.abs(diag) > 1e-13 ? sum / diag : 0;
  }
  return x;
}

export interface NnlsResult {
  x: number[];
  residualNorm: number;
  iterations: number;
}

/**
 * Lawson–Hanson Active-Set Non-Negative Least Squares (Algorithm 23.10, 1974).
 * Solves: minimize ||A x - b||_2^2 subject to x_j >= 0 for all j.
 */
export function lawsonHansonNnls(A: number[][], b: number[], maxIter?: number): NnlsResult {
  const m = A.length;
  if (m === 0) return { x: [], residualNorm: 0, iterations: 0 };
  const n = A[0].length;
  if (n === 0) return { x: [], residualNorm: Math.hypot(...b), iterations: 0 };

  const iterLimit = maxIter ?? Math.max(50, 5 * n);
  const x = new Array<number>(n).fill(0);
  const passive = new Array<boolean>(n).fill(false);

  // Precompute column norms for scale-aware tolerance
  let maxColNorm = 0;
  for (let j = 0; j < n; j++) {
    let s = 0;
    for (let i = 0; i < m; i++) s += A[i][j] * A[i][j];
    maxColNorm = Math.max(maxColNorm, Math.sqrt(s));
  }
  const bNorm = Math.sqrt(b.reduce((acc, v) => acc + v * v, 0));
  const tol = 1e-11 * Math.max(1, maxColNorm * bNorm);

  let iterations = 0;

  while (iterations < iterLimit) {
    // Compute residual r = b - A x and dual gradient w = A^T r
    const r = new Array<number>(m);
    for (let i = 0; i < m; i++) {
      let ax = 0;
      const row = A[i];
      for (let j = 0; j < n; j++) {
        if (passive[j]) ax += row[j] * x[j];
      }
      r[i] = b[i] - ax;
    }

    let bestIdx = -1;
    let bestGrad = tol;
    for (let j = 0; j < n; j++) {
      if (passive[j]) continue;
      let wj = 0;
      for (let i = 0; i < m; i++) wj += A[i][j] * r[i];
      if (wj > bestGrad) {
        bestGrad = wj;
        bestIdx = j;
      }
    }

    if (bestIdx === -1) break; // KKT optimality conditions satisfied

    passive[bestIdx] = true;
    iterations++;

    // Inner loop: solve unrestricted LS on passive set and maintain feasibility
    let innerGuard = 0;
    const maxInner = Math.max(30, 5 * n);
    while (innerGuard++ < maxInner) {
      const pCols: number[] = [];
      for (let j = 0; j < n; j++) if (passive[j]) pCols.push(j);
      if (pCols.length === 0) break;

      const Ap: number[][] = new Array(m);
      for (let i = 0; i < m; i++) {
        const row = new Array<number>(pCols.length);
        const src = A[i];
        for (let k = 0; k < pCols.length; k++) row[k] = src[pCols[k]];
        Ap[i] = row;
      }

      const sp = solveLeastSquaresQR(Ap, b);
      let allPos = true;
      for (let k = 0; k < sp.length; k++) {
        if (sp[k] <= 0) {
          allPos = false;
          break;
        }
      }

      if (allPos) {
        for (let j = 0; j < n; j++) x[j] = 0;
        for (let k = 0; k < pCols.length; k++) x[pCols[k]] = sp[k];
        break;
      }

      // Compute maximum feasible step alpha in [0, 1]
      let alpha = Infinity;
      for (let k = 0; k < pCols.length; k++) {
        if (sp[k] <= 0) {
          const j = pCols[k];
          const denom = x[j] - sp[k];
          if (denom > 0) {
            const ratio = x[j] / denom;
            if (ratio < alpha) alpha = ratio;
          }
        }
      }
      if (!Number.isFinite(alpha) || alpha <= 0) {
        // Numerical degenerate step: drop the most negative passive index
        let worstIdx = pCols[0];
        let worstVal = sp[0];
        for (let k = 1; k < pCols.length; k++) {
          if (sp[k] < worstVal) {
            worstVal = sp[k];
            worstIdx = pCols[k];
          }
        }
        passive[worstIdx] = false;
        x[worstIdx] = 0;
        continue;
      }

      const sFull = new Array<number>(n).fill(0);
      for (let k = 0; k < pCols.length; k++) sFull[pCols[k]] = sp[k];

      for (let k = 0; k < pCols.length; k++) {
        const j = pCols[k];
        x[j] = x[j] + alpha * (sFull[j] - x[j]);
        if (x[j] <= 1e-14) {
          x[j] = 0;
          passive[j] = false;
        }
      }
    }
  }

  let rss = 0;
  for (let i = 0; i < m; i++) {
    let ax = 0;
    for (let j = 0; j < n; j++) ax += A[i][j] * x[j];
    const diff = b[i] - ax;
    rss += diff * diff;
  }

  return { x, residualNorm: Math.sqrt(rss), iterations };
}

/**
 * Tikhonov-regularized NNLS (CONTIN-style smooth inversion):
 * minimize ||K a - y||_2^2 + alpha^2 ||L_order a||_2^2  subject to a >= 0
 */
export function tikhonovNnls(
  K: number[][],
  y: number[],
  alpha: number,
  diffOrder: 0 | 1 | 2 = 2,
): NnlsResult {
  const m = K.length;
  const n = m > 0 ? K[0].length : 0;
  if (m === 0 || n === 0) return { x: [], residualNorm: 0, iterations: 0 };

  const reg = Math.max(0, alpha);
  const Aaug: number[][] = K.map((row) => [...row]);
  const baug: number[] = [...y];

  if (reg > 0) {
    if (diffOrder === 2 && n >= 3) {
      for (let j = 0; j < n - 2; j++) {
        const row = new Array<number>(n).fill(0);
        row[j] = reg;
        row[j + 1] = -2 * reg;
        row[j + 2] = reg;
        Aaug.push(row);
        baug.push(0);
      }
    } else if (diffOrder === 1 && n >= 2) {
      for (let j = 0; j < n - 1; j++) {
        const row = new Array<number>(n).fill(0);
        row[j] = -reg;
        row[j + 1] = reg;
        Aaug.push(row);
        baug.push(0);
      }
    } else {
      for (let j = 0; j < n; j++) {
        const row = new Array<number>(n).fill(0);
        row[j] = reg;
        Aaug.push(row);
        baug.push(0);
      }
    }
  }

  const sol = lawsonHansonNnls(Aaug, baug, Math.max(120, 6 * n));
  // Recompute unregularized data residual norm ||K a - y||_2
  let rss = 0;
  for (let i = 0; i < m; i++) {
    let pred = 0;
    for (let j = 0; j < n; j++) pred += K[i][j] * sol.x[j];
    rss += (y[i] - pred) ** 2;
  }
  return { x: sol.x, residualNorm: Math.sqrt(rss), iterations: sol.iterations };
}

export interface WeightedPolyResult {
  coeffs: number[]; // c0 + c1*x + c2*x^2 + ...
  se: number[];
  fitted: number[];
  rSquared: number;
  dof: number;
}

/**
 * Scaled weighted polynomial least squares: minimize sum_i w_i (y_i - sum_k c_k x_i^k)^2.
 * Scales x internally by max(|x|) to maintain conditioning across microsecond/millisecond scales.
 */
export function weightedPolyFit(
  x: number[],
  y: number[],
  weights: number[],
  degree: number,
): WeightedPolyResult {
  const n = Math.min(x.length, y.length, weights.length);
  const p = degree + 1;
  if (n < p) {
    return {
      coeffs: new Array<number>(p).fill(0),
      se: new Array<number>(p).fill(NaN),
      fitted: new Array<number>(n).fill(0),
      rSquared: 0,
      dof: 0,
    };
  }

  let xScale = 0;
  for (let i = 0; i < n; i++) xScale = Math.max(xScale, Math.abs(x[i]));
  if (xScale === 0) xScale = 1;

  // Build weighted design matrix W^(1/2) X_scaled and W^(1/2) y
  const Aw: number[][] = new Array(n);
  const bw: number[] = new Array(n);
  for (let i = 0; i < n; i++) {
    const sw = Math.sqrt(Math.max(0, weights[i]));
    const u = x[i] / xScale;
    const row = new Array<number>(p);
    let upow = 1;
    for (let k = 0; k < p; k++) {
      row[k] = sw * upow;
      upow *= u;
    }
    Aw[i] = row;
    bw[i] = sw * y[i];
  }

  const cScaled = solveLeastSquaresQR(Aw, bw);

  // Covariance in scaled space: (Aw^T Aw)^-1 * s^2
  const XtWX: number[][] = Array.from({ length: p }, () => new Array<number>(p).fill(0));
  for (let a = 0; a < p; a++) {
    for (let b = 0; b < p; b++) {
      let s = 0;
      for (let i = 0; i < n; i++) s += Aw[i][a] * Aw[i][b];
      XtWX[a][b] = s;
    }
  }

  const coeffs = cScaled.map((c, k) => c / Math.pow(xScale, k));
  const fitted = x.slice(0, n).map((xi) => {
    let val = 0;
    let xp = 1;
    for (let k = 0; k < p; k++) {
      val += coeffs[k] * xp;
      xp *= xi;
    }
    return val;
  });

  // Weighted R^2 and residual variance
  let wSum = 0;
  let wySum = 0;
  for (let i = 0; i < n; i++) {
    const w = Math.max(0, weights[i]);
    wSum += w;
    wySum += w * y[i];
  }
  const yMeanW = wSum > 0 ? wySum / wSum : 0;
  let sseW = 0;
  let sstW = 0;
  for (let i = 0; i < n; i++) {
    const w = Math.max(0, weights[i]);
    sseW += w * (y[i] - fitted[i]) ** 2;
    sstW += w * (y[i] - yMeanW) ** 2;
  }
  const dof = Math.max(1, n - p);
  const s2 = sseW / dof;
  const inv = invertSquare(XtWX);
  const se = coeffs.map((_, k) =>
    inv ? Math.sqrt(Math.max(0, inv[k][k] * s2)) / Math.pow(xScale, k) : NaN,
  );

  return {
    coeffs,
    se,
    fitted,
    rSquared: sstW > 0 ? Math.max(0, 1 - sseW / sstW) : 1,
    dof,
  };
}

export interface LmOptions {
  lower?: number[];
  upper?: number[];
  maxIter?: number;
  tol?: number;
}

export interface LmResult {
  params: number[];
  sse: number;
  iterations: number;
  converged: boolean;
}

/**
 * Bounded Levenberg–Marquardt nonlinear least squares.
 * Minimizes sum_i (y_i - f(x_i, p))^2.
 */
export function levenbergMarquardt(
  model: (x: number, p: number[]) => number,
  xs: number[],
  ys: number[],
  p0: number[],
  opts: LmOptions = {},
): LmResult {
  const n = Math.min(xs.length, ys.length);
  const k = p0.length;
  const maxIter = opts.maxIter ?? 120;
  const tol = opts.tol ?? 1e-9;

  const clamp = (p: number[]) =>
    p.map((v, j) => {
      let val = v;
      if (opts.lower && Number.isFinite(opts.lower[j])) val = Math.max(opts.lower[j], val);
      if (opts.upper && Number.isFinite(opts.upper[j])) val = Math.min(opts.upper[j], val);
      return val;
    });

  let p = clamp([...p0]);
  const evalResid = (params: number[]) => {
    const r = new Array<number>(n);
    let sse = 0;
    for (let i = 0; i < n; i++) {
      const ri = ys[i] - model(xs[i], params);
      r[i] = ri;
      sse += ri * ri;
    }
    return { r, sse };
  };

  let { r, sse } = evalResid(p);
  let lambda = 1e-2;
  let converged = false;
  let iter = 0;

  for (iter = 0; iter < maxIter; iter++) {
    // Central-difference Jacobian J[i][j] = df(x_i, p) / dp_j
    const J: number[][] = Array.from({ length: n }, () => new Array<number>(k).fill(0));
    for (let j = 0; j < k; j++) {
      const h = Math.max(1e-7, Math.abs(p[j]) * 1e-5);
      const pp = [...p];
      const pm = [...p];
      pp[j] += h;
      pm[j] -= h;
      for (let i = 0; i < n; i++) {
        J[i][j] = (model(xs[i], pp) - model(xs[i], pm)) / (2 * h);
      }
    }

    // Normal equations: (J^T J + lambda * diag(J^T J)) delta = J^T r
    const A: number[][] = Array.from({ length: k }, () => new Array<number>(k).fill(0));
    const g = new Array<number>(k).fill(0);
    for (let a = 0; a < k; a++) {
      let ga = 0;
      for (let i = 0; i < n; i++) ga += J[i][a] * r[i];
      g[a] = ga;
      for (let b = 0; b < k; b++) {
        let s = 0;
        for (let i = 0; i < n; i++) s += J[i][a] * J[i][b];
        A[a][b] = s;
      }
    }

    let accepted = false;
    for (let tries = 0; tries < 12; tries++) {
      const Adamped = A.map((row, a) =>
        row.map((v, b) => (a === b ? v + lambda * Math.max(v, 1e-6) : v)),
      );
      const inv = invertSquare(Adamped);
      if (!inv) {
        lambda *= 10;
        continue;
      }
      const delta = new Array<number>(k).fill(0);
      for (let a = 0; a < k; a++) {
        let s = 0;
        for (let b = 0; b < k; b++) s += inv[a][b] * g[b];
        delta[a] = s;
      }
      const pCand = clamp(p.map((v, j) => v + delta[j]));
      const cand = evalResid(pCand);
      if (Number.isFinite(cand.sse) && cand.sse < sse) {
        const relStep = Math.max(...pCand.map((v, j) => Math.abs(v - p[j]) / Math.max(1e-6, Math.abs(p[j]))));
        const relImp = (sse - cand.sse) / Math.max(1e-12, sse);
        p = pCand;
        r = cand.r;
        sse = cand.sse;
        lambda = Math.max(1e-7, lambda * 0.35);
        accepted = true;
        if (relStep < tol || relImp < tol * 1e-2) converged = true;
        break;
      } else {
        lambda = Math.min(1e9, lambda * 5);
      }
    }

    if (converged || !accepted) {
      if (!accepted) converged = true;
      break;
    }
  }

  return { params: p, sse, iterations: iter + 1, converged };
}

/** Deterministic PRNG (Mulberry32) for reproducible simulated demos. */
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Box–Muller standard normal sample from uniform PRNG. */
export function randn(rng: () => number): number {
  let u = 0;
  let v = 0;
  while (u <= 1e-12) u = rng();
  while (v <= 1e-12) v = rng();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

/** Piecewise linear interpolation (clamps at endpoints). Assumes xs is sorted ascending. */
export function linearInterpolate(xs: number[], ys: number[], target: number): number {
  const n = xs.length;
  if (n === 0) return 0;
  if (n === 1 || target <= xs[0]) return ys[0];
  if (target >= xs[n - 1]) return ys[n - 1];
  let lo = 0;
  let hi = n - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (xs[mid] <= target) lo = mid;
    else hi = mid;
  }
  const span = xs[hi] - xs[lo];
  if (span === 0) return ys[lo];
  const t = (target - xs[lo]) / span;
  return ys[lo] + t * (ys[hi] - ys[lo]);
}
