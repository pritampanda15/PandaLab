/**
 * BindMap NanoDSF Thermal Unfolding Engine
 *  - Two-state Boltzmann unfolding sigmoid with sloped pre- and post-transition baselines
 *    (Santoro & Bolen 1988; Niesen et al. 2007 Nat. Protoc.)
 *  - Savitzky-Golay / local-linear first derivative with parabolic sub-grid peak refinement
 *  - Exact Tm SE & Student-t 95% CI via `nonlinearParamUncertainty` (`src/lib/stats.ts`)
 *  - Multi-concentration Tm vs [Ligand] thermal-shift saturation analysis
 */

import { tQuantile } from '../../lib/stats';
import {
  BoundPair,
  computeModelCriteria,
  expParamEstimate,
  fitNonlinearLeastSquares,
  linearParamEstimate,
  ParameterEstimate,
} from './optimizer';

export interface DsfCurveInput {
  label: string;
  /** Ligand concentration in µM (0 for Apo, null if unspecified) */
  concUm: number | null;
  ratio: number[];
}

export interface DsfCurveResult {
  label: string;
  concUm: number | null;
  ratio: number[];
  fitted: number[];
  residuals: number[];
  deriv: number[];
  /** Two-state Boltzmann midpoint Tm (°C) with exact SE & 95% CI */
  tmBoltzmann: ParameterEstimate;
  /** First-derivative peak Tm (°C) via Savitzky-Golay + parabolic refinement */
  tmDeriv: number;
  /** Transition cooperativity width s (°C) */
  slopeWidth: ParameterEstimate;
  /** Native baseline intercept (at T_ref) & slope (/°C) */
  nativeIntercept: number;
  nativeSlope: number;
  /** Unfolded baseline intercept (at T_ref) & slope (/°C) */
  unfoldedIntercept: number;
  unfoldedSlope: number;
  tRef: number;
  rSquared: number;
  rmse: number;
  dof: number;
}

export interface DsfTitrationFit {
  points: { label: string; concUm: number; tmBoltz: ParameterEstimate; tmDeriv: number }[];
  tm0: ParameterEstimate;
  deltaTmMax: ParameterEstimate;
  /** Apparent half-maximal thermal-shift concentration at Tm (µM) */
  ec50Um: ParameterEstimate;
  rSquared: number;
  rmse: number;
}

export interface DsfResult {
  name: string;
  temps: number[];
  /** Legacy/convenience fields (Apo = lowest conc / first curve, Ligand = highest conc / last curve) */
  apoRatio: number[];
  ligRatio: number[];
  apoDeriv: number[];
  ligDeriv: number[];
  /** Primary Tm reported from two-state Boltzmann fit (°C) */
  tmApo: number;
  tmLig: number;
  deltaTm: number;
  /** Exact SE & 95% CI for Apo, saturating Ligand, and ΔTm */
  tmApoEst: ParameterEstimate;
  tmLigEst: ParameterEstimate;
  deltaTmEst: ParameterEstimate;
  /** First-derivative peak values reported alongside Boltzmann Tm */
  tmApoDeriv: number;
  tmLigDeriv: number;
  deltaTmDeriv: number;
  /** All analyzed thermal unfolding curves (2 for pair, ≥3 for titration series) */
  curves: DsfCurveResult[];
  /** Multi-concentration Tm vs [Ligand] thermal-shift fit (when ≥3 concentration points exist) */
  titration: DsfTitrationFit | null;
}

/**
 * Evaluate two-state Boltzmann unfolding curve with sloped pre- and post-transition baselines:
 *   f_U(T) = 1 / (1 + exp(-(T - Tm) / s))
 *   F(T)   = (1 - f_U(T)) * (yN + mN*(T - Tref)) + f_U(T) * (yU + mU*(T - Tref))
 */
export function evalDsfBoltzmann(
  tempC: number,
  tm: number,
  slopeWidth: number,
  yN: number,
  mN: number,
  yU: number,
  mU: number,
  tRef: number,
): number {
  const z = (tempC - tm) / Math.max(0.05, slopeWidth);
  const fU = z > 40 ? 1 : z < -40 ? 0 : 1 / (1 + Math.exp(-z));
  const dt = tempC - tRef;
  return (1 - fU) * (yN + mN * dt) + fU * (yU + mU * dt);
}

/**
 * Smooth 5-point local-linear (Savitzky-Golay order 1) first derivative dF/dT
 * supporting both uniform and non-uniform temperature grids.
 */
export function computeSmoothDerivative(temps: number[], values: number[]): number[] {
  const n = Math.min(temps.length, values.length);
  const out = new Array<number>(n).fill(0);
  if (n < 2) return out;
  for (let i = 0; i < n; i++) {
    const i0 = Math.max(0, i - 2);
    const i1 = Math.min(n - 1, i + 2);
    let mx = 0;
    let my = 0;
    const cnt = i1 - i0 + 1;
    for (let k = i0; k <= i1; k++) {
      mx += temps[k];
      my += values[k];
    }
    mx /= cnt;
    my /= cnt;
    let sxx = 0;
    let sxy = 0;
    for (let k = i0; k <= i1; k++) {
      const dx = temps[k] - mx;
      sxx += dx * dx;
      sxy += dx * (values[k] - my);
    }
    out[i] = sxx > 1e-12 ? sxy / sxx : 0;
  }
  return out;
}

/** Locate first-derivative extremum with 3-point parabolic sub-grid refinement */
function findDerivativePeakTm(temps: number[], values: number[], deriv: number[]): number {
  const n = temps.length;
  if (n < 3) return temps[0] ?? 55;
  // Determine transition polarity from start vs end quartiles
  const q = Math.max(1, Math.floor(n * 0.15));
  const lowMean = values.slice(0, q).reduce((a, b) => a + b, 0) / q;
  const highMean = values.slice(n - q).reduce((a, b) => a + b, 0) / q;
  const polarity = highMean >= lowMean ? 1 : -1;

  const startIdx = Math.min(2, n - 1);
  const endIdx = Math.max(startIdx, n - 3);
  let bestI = startIdx;
  let bestVal = -Infinity;
  for (let i = startIdx; i <= endIdx; i++) {
    const score = polarity * deriv[i];
    if (score > bestVal) {
      bestVal = score;
      bestI = i;
    }
  }

  // Parabolic vertex refinement using (bestI - 1, bestI, bestI + 1)
  if (bestI > 0 && bestI < n - 1) {
    const y0 = polarity * deriv[bestI - 1];
    const y1 = polarity * deriv[bestI];
    const y2 = polarity * deriv[bestI + 1];
    const denom = y0 - 2 * y1 + y2;
    if (Math.abs(denom) > 1e-12) {
      const offset = 0.5 * (y0 - y2) / denom;
      if (Math.abs(offset) <= 1) {
        const dt = offset >= 0 ? temps[bestI + 1] - temps[bestI] : temps[bestI] - temps[bestI - 1];
        return temps[bestI] + offset * dt;
      }
    }
  }

  return temps[bestI];
}

/** Fit a single NanoDSF unfolding curve to the 6-parameter sloped-baseline Boltzmann model */
export function fitDsfCurve(temps: number[], input: DsfCurveInput): DsfCurveResult {
  const n = Math.min(temps.length, input.ratio.length);
  const tArr = temps.slice(0, n);
  const yArr = input.ratio.slice(0, n);
  const minT = Math.min(...tArr);
  const maxT = Math.max(...tArr);
  const tRef = 0.5 * (minT + maxT);

  const deriv = computeSmoothDerivative(tArr, yArr);
  const tmDeriv = findDerivativePeakTm(tArr, yArr, deriv);

  // Estimate initial native & unfolded baselines from lower & upper temperature tails
  const tailN = Math.max(3, Math.floor(n * 0.18));
  const yNInit = yArr.slice(0, tailN).reduce((a, b) => a + b, 0) / tailN;
  const yUInit = yArr.slice(n - tailN).reduce((a, b) => a + b, 0) / tailN;
  const mNInit =
    tailN >= 2
      ? (yArr[tailN - 1] - yArr[0]) / Math.max(1, tArr[tailN - 1] - tArr[0])
      : 0;
  const mUInit =
    tailN >= 2
      ? (yArr[n - 1] - yArr[n - tailN]) / Math.max(1, tArr[n - 1] - tArr[n - tailN])
      : 0;

  // Center intercepts at tRef
  const yNRef = yNInit + mNInit * (tRef - tArr[Math.floor(tailN / 2)]);
  const yURef = yUInit + mUInit * (tRef - tArr[n - 1 - Math.floor(tailN / 2)]);
  const ySpan = Math.max(0.05, Math.abs(yUInit - yNInit));

  // Parameters: [Tm, slopeWidth, yN, mN, yU, mU]
  const residuals = (p: number[]) =>
    tArr.map((T, i) => yArr[i] - evalDsfBoltzmann(T, p[0], p[1], p[2], p[3], p[4], p[5], tRef));

  const bounds: BoundPair[] = [
    { min: minT + 1, max: maxT - 1 },
    { min: 0.25, max: 18 },
    { min: Math.min(...yArr) - ySpan * 4, max: Math.max(...yArr) + ySpan * 4 },
    { min: -0.1 * ySpan, max: 0.1 * ySpan },
    { min: Math.min(...yArr) - ySpan * 4, max: Math.max(...yArr) + ySpan * 4 },
    { min: -0.1 * ySpan, max: 0.1 * ySpan },
  ];

  const fit = fitNonlinearLeastSquares(
    residuals,
    [
      {
        initial: [tmDeriv, 2.2, yNRef, mNInit, yURef, mUInit],
        steps: [1.5, 0.7, ySpan * 0.15, 0.001, ySpan * 0.15, 0.001],
      },
      {
        initial: [tmDeriv, 3.5, yNInit, 0, yUInit, 0],
        steps: [2.0, 1.0, ySpan * 0.2, 0.002, ySpan * 0.2, 0.002],
      },
    ],
    bounds,
    240,
    50,
  );

  const [tm, slopeWidth, yN, mN, yU, mU] = fit.params;
  const fitted = tArr.map((T) => evalDsfBoltzmann(T, tm, slopeWidth, yN, mN, yU, mU, tRef));
  const res = yArr.map((y, i) => y - fitted[i]);
  const crit = computeModelCriteria(yArr, fitted, 6);

  return {
    label: input.label,
    concUm: input.concUm,
    ratio: yArr,
    fitted,
    residuals: res,
    deriv,
    tmBoltzmann: linearParamEstimate(fit.params, fit.uncertainty, 0),
    tmDeriv,
    slopeWidth: linearParamEstimate(fit.params, fit.uncertainty, 1),
    nativeIntercept: yN,
    nativeSlope: mN,
    unfoldedIntercept: yU,
    unfoldedSlope: mU,
    tRef,
    rSquared: crit.rSquared,
    rmse: crit.rmse,
    dof: fit.uncertainty.dof,
  };
}

/**
 * Fit hyperbolic ligand-induced thermal shift curve:
 *   Tm([L]) = Tm0 + (deltaTmMax * [L]) / (EC50_DSF + [L])
 */
export function fitDsfTitration(curves: DsfCurveResult[]): DsfTitrationFit | null {
  const withConc = curves
    .filter((c): c is DsfCurveResult & { concUm: number } => c.concUm !== null && Number.isFinite(c.concUm))
    .sort((a, b) => a.concUm - b.concUm);

  const posConcs = withConc.filter((c) => c.concUm > 0);
  if (withConc.length < 3 || posConcs.length < 2) return null;

  const tm0Init = withConc[0].tmBoltzmann.value;
  const tmMaxInit = withConc[withConc.length - 1].tmBoltzmann.value;
  const dTmInit = tmMaxInit - tm0Init;
  const midConc = posConcs[Math.floor(posConcs.length / 2)].concUm;
  const minPos = Math.min(...posConcs.map((c) => c.concUm));
  const maxPos = Math.max(...posConcs.map((c) => c.concUm));

  // Parameters: [Tm0, deltaTmMax, ln(EC50_uM)]
  const residuals = (p: number[]) => {
    const ec50 = Math.exp(p[2]);
    return withConc.map((c) => {
      const pred = c.concUm <= 0 ? p[0] : p[0] + (p[1] * c.concUm) / (ec50 + c.concUm);
      return c.tmBoltzmann.value - pred;
    });
  };

  const bounds: BoundPair[] = [
    { min: tm0Init - 25, max: tm0Init + 25 },
    { min: -40, max: 40 },
    { min: Math.log(minPos * 1e-3), max: Math.log(maxPos * 1e3) },
  ];

  const fit = fitNonlinearLeastSquares(
    residuals,
    [
      { initial: [tm0Init, dTmInit || 5, Math.log(midConc)], steps: [1.0, 2.0, 1.2] },
      { initial: [tm0Init, dTmInit * 1.15 || 6, Math.log(midConc * 0.25)], steps: [1.0, 2.5, 1.4] },
    ],
    bounds,
    220,
    45,
  );

  const ec50Val = Math.exp(fit.params[2]);
  const preds = withConc.map((c) =>
    c.concUm <= 0 ? fit.params[0] : fit.params[0] + (fit.params[1] * c.concUm) / (ec50Val + c.concUm),
  );
  const obs = withConc.map((c) => c.tmBoltzmann.value);
  const crit = computeModelCriteria(obs, preds, 3);

  return {
    points: withConc.map((c) => ({
      label: c.label,
      concUm: c.concUm,
      tmBoltz: c.tmBoltzmann,
      tmDeriv: c.tmDeriv,
    })),
    tm0: linearParamEstimate(fit.params, fit.uncertainty, 0),
    deltaTmMax: linearParamEstimate(fit.params, fit.uncertainty, 1),
    ec50Um: expParamEstimate(fit.params, fit.uncertainty, 2),
    rSquared: crit.rSquared,
    rmse: crit.rmse,
  };
}

/** Analyze a set of NanoDSF thermal unfolding traces (2 curves or multi-concentration series) */
export function analyzeDsfSeries(
  name: string,
  temps: number[],
  inputs: DsfCurveInput[],
): DsfResult {
  if (inputs.length === 0) {
    throw new Error('NanoDSF dataset requires at least one fluorescence ratio column.');
  }

  const curves = inputs.map((inp) => fitDsfCurve(temps, inp));
  const apoCurve = curves[0];
  const ligCurve = curves[curves.length - 1];

  const deltaVal = ligCurve.tmBoltzmann.value - apoCurve.tmBoltzmann.value;
  const seA = apoCurve.tmBoltzmann.se;
  const seL = ligCurve.tmBoltzmann.se;
  const deltaSe = Number.isFinite(seA) && Number.isFinite(seL) ? Math.sqrt(seA * seA + seL * seL) : NaN;
  const dofSum = Math.max(1, apoCurve.dof + ligCurve.dof);
  const tq = tQuantile(0.975, dofSum);
  const deltaTmEst: ParameterEstimate = {
    value: deltaVal,
    se: deltaSe,
    ci95: Number.isFinite(deltaSe) ? [deltaVal - tq * deltaSe, deltaVal + tq * deltaSe] : [NaN, NaN],
  };

  const titration = fitDsfTitration(curves);

  return {
    name,
    temps,
    apoRatio: apoCurve.ratio,
    ligRatio: ligCurve.ratio,
    apoDeriv: apoCurve.deriv,
    ligDeriv: ligCurve.deriv,
    tmApo: apoCurve.tmBoltzmann.value,
    tmLig: ligCurve.tmBoltzmann.value,
    deltaTm: Number(deltaVal.toFixed(2)),
    tmApoEst: apoCurve.tmBoltzmann,
    tmLigEst: ligCurve.tmBoltzmann,
    deltaTmEst,
    tmApoDeriv: apoCurve.tmDeriv,
    tmLigDeriv: ligCurve.tmDeriv,
    deltaTmDeriv: Number((ligCurve.tmDeriv - apoCurve.tmDeriv).toFixed(2)),
    curves,
    titration,
  };
}

/** Generate realistic multi-concentration NanoDSF thermal-shift titration with sloped baselines */
export function generateDemoDsf(): DsfResult {
  const temps: number[] = [];
  for (let T = 30; T <= 90; T += 0.5) temps.push(T);
  const tRef = 60;

  const tm0 = 54.4;
  const dTmMax = 9.2;
  const ec50Um = 3.2; // µM apparent thermal-shift midpoint
  const specs: { label: string; concUm: number }[] = [
    { label: 'Apo (0 µM)', concUm: 0 },
    { label: '0.25 µM', concUm: 0.25 },
    { label: '1 µM', concUm: 1 },
    { label: '4 µM', concUm: 4 },
    { label: '16 µM', concUm: 16 },
    { label: '64 µM', concUm: 64 },
    { label: '250 µM', concUm: 250 },
  ];

  let s = 12345;
  const noise = () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return (s / 4294967296 - 0.5) * 0.0042;
  };

  const inputs: DsfCurveInput[] = specs.map((sp) => {
    const tmTrue = sp.concUm <= 0 ? tm0 : tm0 + (dTmMax * sp.concUm) / (ec50Um + sp.concUm);
    const width = sp.concUm <= 0 ? 2.2 : 2.05;
    // Realistic sloped native and unfolded baselines (thermal quenching of Trp fluorescence)
    const ratio = temps.map(
      (T) => evalDsfBoltzmann(T, tmTrue, width, 0.54, -0.0011, 0.89, -0.0008, tRef) + noise(),
    );
    return { label: sp.label, concUm: sp.concUm, ratio };
  });

  return analyzeDsfSeries('Kinase_Inhibitor_Titration_NanoDSF.csv', temps, inputs);
}
