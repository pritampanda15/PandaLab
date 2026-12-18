/**
 * BindMap Nonlinear Least-Squares Optimizer, Uncertainty Propagation & Model Selection
 *  - Deterministic Nelder-Mead simplex search + Levenberg-Marquardt (damped Gauss-Newton) refinement
 *  - Exact asymptotic SE and Student-t 95% CIs via `nonlinearParamUncertainty` (`src/lib/stats.ts`)
 *  - Delta-method & log-scale covariance propagation for derived/strictly-positive parameters
 *  - Gaussian-likelihood AIC, finite-sample AICc, BIC, and Akaike weights
 */

import { invertSquare, nonlinearParamUncertainty, ParamUncertainty, tQuantile } from '../../lib/stats';

export interface ParameterEstimate {
  value: number;
  se: number;
  ci95: [number, number];
}

export interface ModelCriterion {
  n: number;
  /** Number of fitted model parameters (excluding residual variance sigma^2) */
  k: number;
  sse: number;
  rmse: number;
  rSquared: number;
  aic: number;
  aicc: number;
  bic: number;
}

/** Deterministic Nelder-Mead simplex optimizer for 2–8 parameter biophysical fits */
export function nelderMead(
  fn: (x: number[]) => number,
  initial: number[],
  steps: number[],
  maxIter = 280,
): number[] {
  const n = initial.length;
  const simplex: { x: number[]; f: number }[] = [{ x: [...initial], f: fn(initial) }];
  for (let i = 0; i < n; i++) {
    const p = [...initial];
    p[i] += steps[i] || 0.1;
    simplex.push({ x: p, f: fn(p) });
  }

  for (let iter = 0; iter < maxIter; iter++) {
    simplex.sort((a, b) => a.f - b.f);
    if (Math.abs(simplex[n].f - simplex[0].f) < 1e-12 * Math.max(1, Math.abs(simplex[0].f))) break;

    const centroid = new Array<number>(n).fill(0);
    for (let i = 0; i < n; i++) {
      for (let d = 0; d < n; d++) centroid[d] += simplex[i].x[d] / n;
    }

    const reflect = centroid.map((c, d) => c + (c - simplex[n].x[d]));
    const fRef = fn(reflect);

    if (fRef < simplex[0].f) {
      const expand = centroid.map((c, d) => c + 2 * (reflect[d] - c));
      const fExp = fn(expand);
      simplex[n] = fExp < fRef ? { x: expand, f: fExp } : { x: reflect, f: fRef };
    } else if (fRef < simplex[n - 1].f) {
      simplex[n] = { x: reflect, f: fRef };
    } else {
      const contract = centroid.map((c, d) => c + 0.5 * (simplex[n].x[d] - c));
      const fCon = fn(contract);
      if (fCon < simplex[n].f) {
        simplex[n] = { x: contract, f: fCon };
      } else {
        for (let i = 1; i <= n; i++) {
          simplex[i].x = simplex[i].x.map((v, d) => simplex[0].x[d] + 0.5 * (v - simplex[0].x[d]));
          simplex[i].f = fn(simplex[i].x);
        }
      }
    }
  }
  simplex.sort((a, b) => a.f - b.f);
  return simplex[0].x;
}

export interface BoundPair {
  min: number;
  max: number;
}

/**
 * Bounded Levenberg-Marquardt nonlinear least-squares solver.
 * `residuals(p)` returns `observed[i] - predicted[i]`.
 * Polishes an initial estimate (e.g. from Nelder-Mead) to high precision so that
 * `nonlinearParamUncertainty` evaluates at the true least-squares optimum.
 */
export function levenbergMarquardt(
  residuals: (p: number[]) => number[],
  initial: number[],
  bounds?: BoundPair[],
  maxIter = 45,
): number[] {
  const k = initial.length;
  const clamp = (p: number[]) =>
    bounds ? p.map((v, j) => Math.max(bounds[j].min, Math.min(bounds[j].max, v))) : [...p];

  let p = clamp(initial);
  let r = residuals(p);
  let sse = r.reduce((s, v) => s + v * v, 0);
  if (!Number.isFinite(sse)) return p;

  let lambda = 1e-2;
  const n = r.length;

  for (let iter = 0; iter < maxIter; iter++) {
    // Central-difference Jacobian of predicted values: J_ij = d f_i / d p_j = -d r_i / d p_j
    const J: number[][] = Array.from({ length: n }, () => new Array<number>(k).fill(0));
    for (let j = 0; j < k; j++) {
      const h = Math.max(1e-7, Math.abs(p[j]) * 1e-5);
      const pp = [...p];
      const pm = [...p];
      pp[j] = bounds ? Math.min(bounds[j].max, p[j] + h) : p[j] + h;
      pm[j] = bounds ? Math.max(bounds[j].min, p[j] - h) : p[j] - h;
      const denom = pp[j] - pm[j];
      if (denom <= 0) continue;
      const rp = residuals(pp);
      const rm = residuals(pm);
      for (let i = 0; i < n; i++) {
        J[i][j] = -(rp[i] - rm[i]) / denom;
      }
    }

    // Normal equations: (J^T J + lambda * diag(J^T J)) delta = J^T r
    const JtJ: number[][] = Array.from({ length: k }, () => new Array<number>(k).fill(0));
    const Jtr: number[] = new Array<number>(k).fill(0);
    for (let a = 0; a < k; a++) {
      let g = 0;
      for (let i = 0; i < n; i++) g += J[i][a] * r[i];
      Jtr[a] = g;
      for (let b = a; b < k; b++) {
        let s = 0;
        for (let i = 0; i < n; i++) s += J[i][a] * J[i][b];
        JtJ[a][b] = s;
        JtJ[b][a] = s;
      }
    }

    let accepted = false;
    for (let attempt = 0; attempt < 8; attempt++) {
      const A = JtJ.map((row, a) =>
        row.map((val, b) => (a === b ? val + lambda * Math.max(val, 1e-8) : val)),
      );
      const inv = invertSquare(A);
      if (!inv) {
        lambda *= 10;
        continue;
      }
      const delta = new Array<number>(k).fill(0);
      for (let a = 0; a < k; a++) {
        let s = 0;
        for (let b = 0; b < k; b++) s += inv[a][b] * Jtr[b];
        delta[a] = s;
      }
      const pTry = clamp(p.map((v, j) => v + delta[j]));
      const rTry = residuals(pTry);
      const sseTry = rTry.reduce((s, v) => s + v * v, 0);
      if (Number.isFinite(sseTry) && sseTry < sse) {
        const relImprove = (sse - sseTry) / Math.max(1e-18, sse);
        const maxStep = Math.max(...delta.map((d, j) => Math.abs(d) / Math.max(1e-6, Math.abs(p[j]))));
        p = pTry;
        r = rTry;
        sse = sseTry;
        lambda = Math.max(1e-9, lambda * 0.3);
        accepted = true;
        if (relImprove < 1e-11 && maxStep < 1e-7) return p;
        break;
      }
      lambda = Math.min(1e9, lambda * 5);
    }

    if (!accepted && lambda >= 1e8) break;
  }

  return p;
}

/**
 * Hybrid global-then-local least-squares optimizer:
 *  1. Evaluates one or more starting guesses with Nelder-Mead
 *  2. Polishes the best solution with bounded Levenberg-Marquardt
 */
export function fitNonlinearLeastSquares(
  residuals: (p: number[]) => number[],
  starts: { initial: number[]; steps: number[] }[],
  bounds: BoundPair[],
  nmIter = 260,
  lmIter = 45,
): { params: number[]; sse: number; residuals: number[]; uncertainty: ParamUncertainty } {
  const loss = (p: number[]) => {
    for (let j = 0; j < p.length; j++) {
      if (!Number.isFinite(p[j]) || p[j] < bounds[j].min || p[j] > bounds[j].max) return 1e30;
    }
    const r = residuals(p);
    let s = 0;
    for (let i = 0; i < r.length; i++) s += r[i] * r[i];
    return Number.isFinite(s) ? s : 1e30;
  };

  let bestP = starts[0].initial;
  let bestSse = Infinity;

  for (const st of starts) {
    const nmP = nelderMead(loss, st.initial, st.steps, nmIter);
    const lmP = levenbergMarquardt(residuals, nmP, bounds, lmIter);
    const sse = loss(lmP);
    if (sse < bestSse) {
      bestSse = sse;
      bestP = lmP;
    }
  }

  // Final micro-polish via Nelder-Mead if LM stopped slightly off-bound, then LM
  const finalR = residuals(bestP);
  const finalSse = finalR.reduce((s, v) => s + v * v, 0);
  const uncertainty = nonlinearParamUncertainty(residuals, bestP);

  return { params: bestP, sse: finalSse, residuals: finalR, uncertainty };
}

/** Extract a linear-scale ParameterEstimate from `nonlinearParamUncertainty` */
export function linearParamEstimate(pBest: number[], unc: ParamUncertainty, index: number): ParameterEstimate {
  return {
    value: pBest[index],
    se: unc.se[index] ?? NaN,
    ci95: unc.ci95[index] ?? [NaN, NaN],
  };
}

/**
 * Extract a strictly-positive ParameterEstimate when the fitted parameter is `ln(x)`.
 * Uses delta-method SE (`x * SE(ln x)`) and exact back-transformed Student-t 95% CI
 * (`[exp(lo), exp(hi)]`) which guarantees strictly positive bounds.
 */
export function expParamEstimate(pBest: number[], unc: ParamUncertainty, index: number, scale = 1): ParameterEstimate {
  const lnVal = pBest[index];
  const val = Math.exp(lnVal) * scale;
  const seLn = unc.se[index];
  const ciLn = unc.ci95[index];
  if (!Number.isFinite(seLn) || !ciLn || !Number.isFinite(ciLn[0]) || !Number.isFinite(ciLn[1])) {
    return { value: val, se: NaN, ci95: [NaN, NaN] };
  }
  const clampedLo = Math.max(-700, Math.min(700, ciLn[0]));
  const clampedHi = Math.max(-700, Math.min(700, ciLn[1]));
  return {
    value: val,
    se: val * seLn,
    ci95: [Math.exp(clampedLo) * scale, Math.exp(clampedHi) * scale],
  };
}

/**
 * Propagate exact covariance from `nonlinearParamUncertainty` to a log-ratio
 * `Y = scale * exp(p[numIdx] - p[denIdx])`, e.g. KD = koff / kon.
 */
export function expRatioEstimate(
  pBest: number[],
  unc: ParamUncertainty,
  numIdx: number,
  denIdx: number,
  scale = 1,
): ParameterEstimate {
  const lnRatio = pBest[numIdx] - pBest[denIdx];
  const val = Math.exp(lnRatio) * scale;
  const cov = unc.covariance;
  if (!cov) return { value: val, se: NaN, ci95: [NaN, NaN] };
  const varLn = cov[numIdx][numIdx] + cov[denIdx][denIdx] - 2 * cov[numIdx][denIdx];
  if (!Number.isFinite(varLn) || varLn < 0) {
    return { value: val, se: NaN, ci95: [NaN, NaN] };
  }
  const seLn = Math.sqrt(varLn);
  const tq = tQuantile(0.975, unc.dof);
  const lo = Math.max(-700, Math.min(700, lnRatio - tq * seLn));
  const hi = Math.max(-700, Math.min(700, lnRatio + tq * seLn));
  return {
    value: val,
    se: val * seLn,
    ci95: [Math.exp(lo) * scale, Math.exp(hi) * scale],
  };
}

/**
 * Propagate exact covariance to a linear combination `w^T p` (e.g. Rmax1 + Rmax2, or dG - dH).
 */
export function linearComboEstimate(
  pBest: number[],
  unc: ParamUncertainty,
  weights: number[],
): ParameterEstimate {
  let val = 0;
  for (let i = 0; i < weights.length; i++) val += weights[i] * pBest[i];
  const cov = unc.covariance;
  if (!cov) return { value: val, se: NaN, ci95: [NaN, NaN] };
  let variance = 0;
  for (let a = 0; a < weights.length; a++) {
    if (weights[a] === 0) continue;
    for (let b = 0; b < weights.length; b++) {
      if (weights[b] === 0) continue;
      variance += weights[a] * weights[b] * cov[a][b];
    }
  }
  const se = Math.sqrt(Math.max(0, variance));
  const tq = tQuantile(0.975, unc.dof);
  return { value: val, se, ci95: [val - tq * se, val + tq * se] };
}

/**
 * Compute Gaussian-likelihood AIC, small-sample AICc, BIC, RMSE, and R^2.
 * Includes the estimated error variance sigma^2 in the parameter count (`p = k + 1`).
 */
export function computeModelCriteria(observed: number[], predicted: number[], k: number): ModelCriterion {
  const n = Math.min(observed.length, predicted.length);
  if (n === 0) {
    return { n: 0, k, sse: NaN, rmse: NaN, rSquared: NaN, aic: NaN, aicc: NaN, bic: NaN };
  }
  let meanY = 0;
  for (let i = 0; i < n; i++) meanY += observed[i];
  meanY /= n;

  let sse = 0;
  let sst = 0;
  for (let i = 0; i < n; i++) {
    const d = observed[i] - predicted[i];
    sse += d * d;
    const dy = observed[i] - meanY;
    sst += dy * dy;
  }

  const dof = Math.max(1, n - k);
  const rmse = Math.sqrt(sse / dof);
  const rSquared = sst > 0 ? Math.max(0, 1 - sse / sst) : 1;

  // Guard log(0) for noiseless synthetic data
  const effSse = Math.max(sse, 1e-18 * Math.max(1, sst));
  const p = k + 1; // k model parameters + residual variance sigma^2
  const aic = n * Math.log(effSse / n) + 2 * p;
  const aicc = n > p + 1 ? aic + (2 * p * (p + 1)) / (n - p - 1) : aic + 2 * p * (p + 1);
  const bic = n * Math.log(effSse / n) + p * Math.log(n);

  return { n, k, sse, rmse, rSquared, aic, aicc, bic };
}

/** Compute Akaike weights from an array of AICc (or BIC) scores */
export function akaikeWeights(scores: number[]): number[] {
  const finite = scores.filter((s) => Number.isFinite(s));
  if (finite.length === 0) return scores.map(() => 0);
  const minScore = Math.min(...finite);
  const exps = scores.map((s) => (Number.isFinite(s) ? Math.exp(-0.5 * Math.min(500, s - minScore)) : 0));
  const total = exps.reduce((a, b) => a + b, 0) || 1;
  return exps.map((e) => e / total);
}

/** Format a ParameterEstimate concisely for UI/tables/Methods */
export function formatSciValue(v: number, digits = 2): string {
  if (!Number.isFinite(v)) return 'n/a';
  if (v === 0) return '0';
  const exp = Math.floor(Math.log10(Math.abs(v)));
  const mant = v / Math.pow(10, exp);
  return `${mant.toFixed(digits)}×10^${exp}`;
}

export function formatEstimateFixed(est: ParameterEstimate, digits = 2, unit = ''): string {
  if (!Number.isFinite(est.value)) return 'n/a';
  const u = unit ? ` ${unit}` : '';
  const seStr = Number.isFinite(est.se) ? ` ± ${est.se.toFixed(digits)}` : '';
  const ciStr =
    Number.isFinite(est.ci95[0]) && Number.isFinite(est.ci95[1])
      ? ` (95% CI: ${est.ci95[0].toFixed(digits)}–${est.ci95[1].toFixed(digits)})`
      : '';
  return `${est.value.toFixed(digits)}${seStr}${u}${ciStr}`;
}

export function formatEstimateSci(est: ParameterEstimate, digits = 2, unit = ''): string {
  if (!Number.isFinite(est.value)) return 'n/a';
  const u = unit ? ` ${unit}` : '';
  const seStr = Number.isFinite(est.se) ? ` ± ${formatSciValue(est.se, digits)}` : '';
  const ciStr =
    Number.isFinite(est.ci95[0]) && Number.isFinite(est.ci95[1])
      ? ` (95% CI: ${formatSciValue(est.ci95[0], digits)}–${formatSciValue(est.ci95[1], digits)})`
      : '';
  return `${formatSciValue(est.value, digits)}${seStr}${u}${ciStr}`;
}

/** Format concentration smartly across pM / nM / µM / mM from nM */
export function formatConcNm(nm: number, digits = 2): string {
  if (!Number.isFinite(nm)) return 'n/a';
  const abs = Math.abs(nm);
  if (abs === 0) return '0 nM';
  if (abs < 1) return `${(nm * 1000).toFixed(digits)} pM`;
  if (abs < 1000) return `${nm.toFixed(digits)} nM`;
  if (abs < 1e6) return `${(nm / 1000).toFixed(digits)} µM`;
  return `${(nm / 1e6).toFixed(digits)} mM`;
}
