/**
 * PandaLab Shared Statistics Library
 * Exact (not approximated) distribution functions used across all studios:
 *  - Regularized incomplete beta / gamma (Lentz continued fractions, Numerical Recipes)
 *  - Student t, F, chi-square, normal CDFs and quantiles
 *  - Welch / Student / paired t-tests, one-way ANOVA, linear regression with CIs
 *  - Nonlinear least-squares parameter standard errors & 95% CIs from numeric Jacobian
 *  - Benjamini–Hochberg FDR, Holm correction
 */

export function logGamma(x: number): number {
  const c = [
    76.18009172947146, -86.50532032941677, 24.01409824083091, -1.231739572450155, 0.1208650973866179e-2,
    -0.5395239384953e-5,
  ];
  let y = x;
  const tmp = x + 5.5 - (x + 0.5) * Math.log(x + 5.5);
  let ser = 1.000000000190015;
  for (let j = 0; j < 6; j++) ser += c[j] / ++y;
  return -tmp + Math.log((2.5066282746310005 * ser) / x);
}

function betaContinuedFraction(a: number, b: number, x: number): number {
  const MAXIT = 300;
  const EPS = 3e-14;
  const FPMIN = 1e-300;
  const qab = a + b;
  const qap = a + 1;
  const qam = a - 1;
  let c = 1;
  let d = 1 - (qab * x) / qap;
  if (Math.abs(d) < FPMIN) d = FPMIN;
  d = 1 / d;
  let h = d;
  for (let m = 1; m <= MAXIT; m++) {
    const m2 = 2 * m;
    let aa = (m * (b - m) * x) / ((qam + m2) * (a + m2));
    d = 1 + aa * d;
    if (Math.abs(d) < FPMIN) d = FPMIN;
    c = 1 + aa / c;
    if (Math.abs(c) < FPMIN) c = FPMIN;
    d = 1 / d;
    h *= d * c;
    aa = (-(a + m) * (qab + m) * x) / ((a + m2) * (qap + m2));
    d = 1 + aa * d;
    if (Math.abs(d) < FPMIN) d = FPMIN;
    c = 1 + aa / c;
    if (Math.abs(c) < FPMIN) c = FPMIN;
    d = 1 / d;
    const del = d * c;
    h *= del;
    if (Math.abs(del - 1) < EPS) break;
  }
  return h;
}

/** Regularized incomplete beta function I_x(a, b) */
export function incompleteBeta(x: number, a: number, b: number): number {
  if (x <= 0) return 0;
  if (x >= 1) return 1;
  const bt = Math.exp(logGamma(a + b) - logGamma(a) - logGamma(b) + a * Math.log(x) + b * Math.log(1 - x));
  if (x < (a + 1) / (a + b + 2)) return (bt * betaContinuedFraction(a, b, x)) / a;
  return 1 - (bt * betaContinuedFraction(b, a, 1 - x)) / b;
}

/** Regularized lower incomplete gamma P(a, x) */
export function incompleteGammaP(a: number, x: number): number {
  if (x <= 0) return 0;
  if (x < a + 1) {
    let sum = 1 / a;
    let del = sum;
    let ap = a;
    for (let n = 0; n < 500; n++) {
      ap += 1;
      del *= x / ap;
      sum += del;
      if (Math.abs(del) < Math.abs(sum) * 3e-14) break;
    }
    return sum * Math.exp(-x + a * Math.log(x) - logGamma(a));
  }
  // Continued fraction for Q, return 1 - Q
  let b = x + 1 - a;
  let c = 1 / 1e-300;
  let d = 1 / b;
  let h = d;
  for (let i = 1; i < 500; i++) {
    const an = -i * (i - a);
    b += 2;
    d = an * d + b;
    if (Math.abs(d) < 1e-300) d = 1e-300;
    c = b + an / c;
    if (Math.abs(c) < 1e-300) c = 1e-300;
    d = 1 / d;
    const del = d * c;
    h *= del;
    if (Math.abs(del - 1) < 3e-14) break;
  }
  return 1 - Math.exp(-x + a * Math.log(x) - logGamma(a)) * h;
}

export function normalCdf(z: number): number {
  // erf via incomplete gamma: erf(x) = P(0.5, x^2)
  const e = incompleteGammaP(0.5, (z * z) / 2);
  return z >= 0 ? 0.5 + 0.5 * e : 0.5 - 0.5 * e;
}

/** Acklam's inverse normal CDF (rel. error < 1.15e-9) */
export function normalQuantile(p: number): number {
  if (p <= 0) return -Infinity;
  if (p >= 1) return Infinity;
  const a = [-39.69683028665376, 220.9460984245205, -275.9285104469687, 138.357751867269, -30.66479806614716, 2.506628277459239];
  const b = [-54.47609879822406, 161.5858368580409, -155.6989798598866, 66.80131188771972, -13.28068155288572];
  const c = [-0.007784894002430293, -0.3223964580411365, -2.400758277161838, -2.549732539343734, 4.374664141464968, 2.938163982698783];
  const d = [0.007784695709041462, 0.3224671290700398, 2.445134137142996, 3.754408661907416];
  const pl = 0.02425;
  let q: number;
  let r: number;
  if (p < pl) {
    q = Math.sqrt(-2 * Math.log(p));
    return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
  }
  if (p <= 1 - pl) {
    q = p - 0.5;
    r = q * q;
    return ((((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q) / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1);
  }
  q = Math.sqrt(-2 * Math.log(1 - p));
  return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
}

/** Student t CDF with df degrees of freedom */
export function tCdf(t: number, df: number): number {
  if (!Number.isFinite(t)) return t > 0 ? 1 : 0;
  const x = df / (df + t * t);
  const tail = 0.5 * incompleteBeta(x, df / 2, 0.5);
  return t > 0 ? 1 - tail : tail;
}

/** Two-tailed P value for Student t statistic */
export function tTwoTailedP(t: number, df: number): number {
  if (!Number.isFinite(t) || df <= 0) return NaN;
  return incompleteBeta(df / (df + t * t), df / 2, 0.5);
}

/** Student t quantile via bisection on the exact CDF */
export function tQuantile(p: number, df: number): number {
  if (p <= 0) return -Infinity;
  if (p >= 1) return Infinity;
  let lo = -1000;
  let hi = 1000;
  for (let i = 0; i < 200; i++) {
    const mid = (lo + hi) / 2;
    if (tCdf(mid, df) < p) lo = mid;
    else hi = mid;
    if (hi - lo < 1e-10) break;
  }
  return (lo + hi) / 2;
}

/** Upper-tail F distribution P(F > f) */
export function fUpperP(f: number, df1: number, df2: number): number {
  if (!(f > 0)) return 1;
  return incompleteBeta(df2 / (df2 + df1 * f), df2 / 2, df1 / 2);
}

export function chiSquareUpperP(x: number, df: number): number {
  if (!(x > 0)) return 1;
  return 1 - incompleteGammaP(df / 2, x / 2);
}

export interface Summary {
  n: number;
  mean: number;
  sd: number;
  sem: number;
  variance: number;
  ci95: [number, number];
  median: number;
  min: number;
  max: number;
}

export function summarize(values: number[]): Summary {
  const v = values.filter((x) => Number.isFinite(x));
  const n = v.length;
  if (n === 0) return { n: 0, mean: NaN, sd: NaN, sem: NaN, variance: NaN, ci95: [NaN, NaN], median: NaN, min: NaN, max: NaN };
  const mean = v.reduce((a, b) => a + b, 0) / n;
  const variance = n > 1 ? v.reduce((a, b) => a + (b - mean) ** 2, 0) / (n - 1) : 0;
  const sd = Math.sqrt(variance);
  const sem = n > 0 ? sd / Math.sqrt(n) : NaN;
  const tq = n > 1 ? tQuantile(0.975, n - 1) : NaN;
  const sorted = [...v].sort((a, b) => a - b);
  const median = n % 2 ? sorted[(n - 1) / 2] : (sorted[n / 2 - 1] + sorted[n / 2]) / 2;
  return {
    n,
    mean,
    sd,
    sem,
    variance,
    ci95: [mean - tq * sem, mean + tq * sem],
    median,
    min: sorted[0],
    max: sorted[n - 1],
  };
}

export interface TTestResult {
  test: 'Welch' | 'Student' | 'Paired';
  t: number;
  df: number;
  p: number;
  meanDiff: number;
  ci95: [number, number];
  cohensD: number;
}

/** Welch's unequal-variance two-sample t-test with Welch–Satterthwaite df */
export function welchTTest(a: number[], b: number[]): TTestResult {
  const A = summarize(a);
  const B = summarize(b);
  const va = A.variance / A.n;
  const vb = B.variance / B.n;
  const se = Math.sqrt(va + vb);
  const t = (A.mean - B.mean) / se;
  const df = (va + vb) ** 2 / ((va * va) / (A.n - 1) + (vb * vb) / (B.n - 1));
  const tq = tQuantile(0.975, df);
  const pooledSd = Math.sqrt(((A.n - 1) * A.variance + (B.n - 1) * B.variance) / (A.n + B.n - 2));
  return {
    test: 'Welch',
    t,
    df,
    p: tTwoTailedP(t, df),
    meanDiff: A.mean - B.mean,
    ci95: [A.mean - B.mean - tq * se, A.mean - B.mean + tq * se],
    cohensD: pooledSd > 0 ? (A.mean - B.mean) / pooledSd : NaN,
  };
}

export function studentTTest(a: number[], b: number[]): TTestResult {
  const A = summarize(a);
  const B = summarize(b);
  const df = A.n + B.n - 2;
  const sp2 = ((A.n - 1) * A.variance + (B.n - 1) * B.variance) / df;
  const se = Math.sqrt(sp2 * (1 / A.n + 1 / B.n));
  const t = (A.mean - B.mean) / se;
  const tq = tQuantile(0.975, df);
  return {
    test: 'Student',
    t,
    df,
    p: tTwoTailedP(t, df),
    meanDiff: A.mean - B.mean,
    ci95: [A.mean - B.mean - tq * se, A.mean - B.mean + tq * se],
    cohensD: (A.mean - B.mean) / Math.sqrt(sp2),
  };
}

export function pairedTTest(a: number[], b: number[]): TTestResult {
  const diffs = a.map((x, i) => x - b[i]).filter((x) => Number.isFinite(x));
  const D = summarize(diffs);
  const t = D.mean / D.sem;
  const df = D.n - 1;
  const tq = tQuantile(0.975, df);
  return {
    test: 'Paired',
    t,
    df,
    p: tTwoTailedP(t, df),
    meanDiff: D.mean,
    ci95: [D.mean - tq * D.sem, D.mean + tq * D.sem],
    cohensD: D.sd > 0 ? D.mean / D.sd : NaN,
  };
}

export interface AnovaResult {
  f: number;
  dfBetween: number;
  dfWithin: number;
  p: number;
  etaSquared: number;
}

export function oneWayAnova(groups: number[][]): AnovaResult {
  const all = groups.flat();
  const grand = all.reduce((a, b) => a + b, 0) / all.length;
  let ssb = 0;
  let ssw = 0;
  for (const g of groups) {
    const m = g.reduce((a, b) => a + b, 0) / g.length;
    ssb += g.length * (m - grand) ** 2;
    ssw += g.reduce((a, x) => a + (x - m) ** 2, 0);
  }
  const dfb = groups.length - 1;
  const dfw = all.length - groups.length;
  const f = ssb / dfb / (ssw / dfw);
  return { f, dfBetween: dfb, dfWithin: dfw, p: fUpperP(f, dfb, dfw), etaSquared: ssb / (ssb + ssw) };
}

export interface LinearFit {
  slope: number;
  intercept: number;
  r2: number;
  slopeSe: number;
  interceptSe: number;
  slopeCi95: [number, number];
  interceptCi95: [number, number];
  residualSd: number;
  n: number;
}

export function linearRegression(x: number[], y: number[]): LinearFit {
  const n = Math.min(x.length, y.length);
  const mx = x.slice(0, n).reduce((a, b) => a + b, 0) / n;
  const my = y.slice(0, n).reduce((a, b) => a + b, 0) / n;
  let sxx = 0;
  let sxy = 0;
  let syy = 0;
  for (let i = 0; i < n; i++) {
    sxx += (x[i] - mx) ** 2;
    sxy += (x[i] - mx) * (y[i] - my);
    syy += (y[i] - my) ** 2;
  }
  const slope = sxy / sxx;
  const intercept = my - slope * mx;
  let sse = 0;
  for (let i = 0; i < n; i++) sse += (y[i] - (intercept + slope * x[i])) ** 2;
  const df = Math.max(1, n - 2);
  const s2 = sse / df;
  const slopeSe = Math.sqrt(s2 / sxx);
  const interceptSe = Math.sqrt(s2 * (1 / n + (mx * mx) / sxx));
  const tq = tQuantile(0.975, df);
  return {
    slope,
    intercept,
    r2: syy > 0 ? 1 - sse / syy : 1,
    slopeSe,
    interceptSe,
    slopeCi95: [slope - tq * slopeSe, slope + tq * slopeSe],
    interceptCi95: [intercept - tq * interceptSe, intercept + tq * interceptSe],
    residualSd: Math.sqrt(s2),
    n,
  };
}

/** Invert a symmetric positive-definite (or general) matrix via Gauss–Jordan */
export function invertSquare(M: number[][]): number[][] | null {
  const n = M.length;
  const aug = M.map((row, i) => [...row, ...Array.from({ length: n }, (_, j) => (i === j ? 1 : 0))]);
  for (let i = 0; i < n; i++) {
    let p = i;
    for (let r = i + 1; r < n; r++) if (Math.abs(aug[r][i]) > Math.abs(aug[p][i])) p = r;
    if (Math.abs(aug[p][i]) < 1e-300) return null;
    [aug[i], aug[p]] = [aug[p], aug[i]];
    const piv = aug[i][i];
    for (let c = 0; c < 2 * n; c++) aug[i][c] /= piv;
    for (let r = 0; r < n; r++) {
      if (r === i) continue;
      const f = aug[r][i];
      for (let c = 0; c < 2 * n; c++) aug[r][c] -= f * aug[i][c];
    }
  }
  return aug.map((row) => row.slice(n));
}

export interface ParamUncertainty {
  se: number[];
  ci95: [number, number][];
  dof: number;
  sigma2: number;
  covariance: number[][] | null;
}

/**
 * Asymptotic standard errors & 95% CIs for nonlinear least-squares parameters.
 * Cov = sigma^2 (J^T J)^-1 with central-difference numeric Jacobian of residuals.
 * `residuals(p)` must return the residual vector (observed - predicted).
 */
export function nonlinearParamUncertainty(
  residuals: (p: number[]) => number[],
  pBest: number[],
): ParamUncertainty {
  const r0 = residuals(pBest);
  const n = r0.length;
  const k = pBest.length;
  const J: number[][] = Array.from({ length: n }, () => new Array<number>(k).fill(0));
  for (let j = 0; j < k; j++) {
    const h = Math.max(1e-8, Math.abs(pBest[j]) * 1e-5);
    const pp = [...pBest];
    const pm = [...pBest];
    pp[j] += h;
    pm[j] -= h;
    const rp = residuals(pp);
    const rm = residuals(pm);
    // residual = y - f  =>  d f / d p = -(d r / d p)
    for (let i = 0; i < n; i++) J[i][j] = -(rp[i] - rm[i]) / (2 * h);
  }
  const JtJ: number[][] = Array.from({ length: k }, () => new Array<number>(k).fill(0));
  for (let a = 0; a < k; a++) {
    for (let b = 0; b < k; b++) {
      let s = 0;
      for (let i = 0; i < n; i++) s += J[i][a] * J[i][b];
      JtJ[a][b] = s;
    }
  }
  const dof = Math.max(1, n - k);
  const sse = r0.reduce((a, r) => a + r * r, 0);
  const sigma2 = sse / dof;
  const inv = invertSquare(JtJ);
  const tq = tQuantile(0.975, dof);
  if (!inv) {
    return { se: pBest.map(() => NaN), ci95: pBest.map(() => [NaN, NaN] as [number, number]), dof, sigma2, covariance: null };
  }
  const cov = inv.map((row) => row.map((v) => v * sigma2));
  const se = pBest.map((_, j) => Math.sqrt(Math.max(0, cov[j][j])));
  return {
    se,
    ci95: pBest.map((p, j) => [p - tq * se[j], p + tq * se[j]] as [number, number]),
    dof,
    sigma2,
    covariance: cov,
  };
}

export function benjaminiHochberg(pvals: number[]): number[] {
  const m = pvals.length;
  const order = pvals.map((p, i) => ({ p, i })).sort((a, b) => a.p - b.p);
  const adj = new Array<number>(m);
  let prev = 1;
  for (let r = m - 1; r >= 0; r--) {
    const val = Math.min(prev, (order[r].p * m) / (r + 1));
    adj[order[r].i] = val;
    prev = val;
  }
  return adj;
}

export function holmCorrection(pvals: number[]): number[] {
  const m = pvals.length;
  const order = pvals.map((p, i) => ({ p, i })).sort((a, b) => a.p - b.p);
  const adj = new Array<number>(m);
  let running = 0;
  order.forEach((o, r) => {
    running = Math.max(running, Math.min(1, (m - r) * o.p));
    adj[o.i] = running;
  });
  return adj;
}

/** Journal-style P value formatting (P < 0.001, P = 0.012, two significant digits) */
export function formatP(p: number): string {
  if (!Number.isFinite(p)) return 'P = n/a';
  if (p < 0.001) return 'P < 0.001';
  if (p < 0.01) return `P = ${p.toFixed(3)}`;
  return `P = ${p.toFixed(2)}`;
}
