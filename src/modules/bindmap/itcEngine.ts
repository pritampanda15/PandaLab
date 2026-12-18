/**
 * BindMap ITC Thermodynamics Engine
 *  - User-configurable experimental parameters: cell conc (µM), syringe conc (µM),
 *    temperature (K), injection volume (µL), active cell volume (µL)
 *  - Exact raw differential power (µcal/s or µW) baseline estimation, peak detection,
 *    and trapezoidal peak integration to molar heats (kcal/mol)
 *  - Single-site Wiseman/MicroCal discrete-injection model with exact dilution correction
 *  - Two-sets-of-independent-sites model via exact safeguarded Newton-Raphson free-ligand solver
 *  - Exact SE & Student-t 95% CIs via `nonlinearParamUncertainty` + covariance propagation
 *    for N, KD, ΔH, ΔG, and −TΔS
 *  - AICc / BIC comparison between Single-Site and Two-Sets-of-Sites models
 */

import {
  akaikeWeights,
  BoundPair,
  computeModelCriteria,
  expParamEstimate,
  fitNonlinearLeastSquares,
  linearComboEstimate,
  linearParamEstimate,
  ParameterEstimate,
} from './optimizer';

const R_KCAL_MOL_K = 1.98720425864083e-3; // Gas constant in kcal/(mol·K)

export type ItcModelId = 'singleSite' | 'twoSite';
export type ItcDemoPreset = 'single' | 'twosite';

export interface ItcExperimentParams {
  cellConcUm: number;     // [M]_0 in cell (µM)
  syringeConcUm: number;  // [L]_s in syringe (µM)
  tempK: number;          // Temperature (K)
  injVolUl: number;       // Volume per injection (µL)
  cellVolUl: number;      // Active cell volume (µL), default 200 µL (PEAQ-ITC)
}

export const DEFAULT_ITC_PARAMS: ItcExperimentParams = {
  cellConcUm: 20,
  syringeConcUm: 250,
  tempK: 298.15,
  injVolUl: 2.0,
  cellVolUl: 200,
};

export interface ItcPeakWindow {
  injection: number;
  tStartMin: number;
  tEndMin: number;
  tPeakMin: number;
  areaUcal: number;
  heatKcalMol: number;
  baselineStart: number;
  baselineEnd: number;
}

export interface ItcSiteThermo {
  nStoich: ParameterEstimate;
  kdNm: ParameterEstimate;
  deltaH: ParameterEstimate;     // kcal/mol
  deltaG: ParameterEstimate;     // kcal/mol
  negTdeltaS: ParameterEstimate; // kcal/mol
  cValue: number;
}

export interface ItcModelFit {
  modelId: ItcModelId;
  modelLabel: string;
  k: number;
  fittedHeats: number[];
  residuals: number[];
  site1: ItcSiteThermo;
  site2?: ItcSiteThermo;
  sse: number;
  rmse: number;
  rSquared: number;
  aic: number;
  aicc: number;
  bic: number;
  akaikeWeight: number;
  recommended: boolean;
}

export interface ItcResult {
  name: string;
  params: ItcExperimentParams;
  sourceMode: 'raw_power' | 'isotherm';
  /** True only when an isotherm-only CSV had no raw thermogram and a schematic power trace was rendered */
  rawPowerIsSchematic: boolean;
  selectedModel: ItcModelId;
  recommendedModel: ItcModelId;
  tempK: number;
  rawTimeMin: number[];
  rawPowerUcal: number[];
  peakWindows: ItcPeakWindow[];
  molarRatios: number[];
  heatsKcalMol: number[];
  fittedHeats: number[];
  residuals: number[];
  models: Record<ItcModelId, ItcModelFit>;
  activeFit: ItcModelFit;
  // Top-level convenience fields (mirrored from activeFit.site1 for compatibility)
  nStoich: number;
  kdNm: number;
  deltaH: number;
  deltaG: number;
  negTdeltaS: number;
  rSquared: number;
  nStoichEst: ParameterEstimate;
  kdNmEst: ParameterEstimate;
  deltaHEst: ParameterEstimate;
  deltaGEst: ParameterEstimate;
  negTdeltaSEst: ParameterEstimate;
}

/**
 * Compute cell macromolecule Mt(i), total ligand Lt(i), and effective injection volume dv(i)
 * from a sequence of molar ratios X_i = Lt(i) / Mt(i) using exact overflow-cell mass balance:
 *   f_i = ((M0/Ls) * X_i) / (1 + (M0/Ls) * X_i)
 *   Mt(i) = M0 * (1 - f_i),  Lt(i) = Ls * f_i
 */
function buildInjectionSchedule(
  molarRatios: number[],
  params: ItcExperimentParams,
): { mt: number[]; lt: number[]; dv: number[]; v0: number; ls: number } {
  const m0 = Math.max(1e-9, params.cellConcUm * 1e-6);
  const ls = Math.max(1e-9, params.syringeConcUm * 1e-6);
  const v0 = Math.max(1e-9, params.cellVolUl * 1e-6); // L
  const ratioM0Ls = m0 / ls;

  const mt: number[] = [];
  const lt: number[] = [];
  const dv: number[] = [];

  let prevF = 0;
  for (let i = 0; i < molarRatios.length; i++) {
    const x = Math.max(1e-9, molarRatios[i]);
    const f = (ratioM0Ls * x) / (1 + ratioM0Ls * x);
    mt.push(m0 * (1 - f));
    lt.push(ls * f);
    // Exact displaced volume between f_{i-1} and f_i in an overflow cell: dv = V0 * ln((1-f_{i-1})/(1-f_i))
    const dvi =
      f > prevF && f < 0.999
        ? v0 * Math.log((1 - prevF) / (1 - f))
        : Math.max(1e-10, params.injVolUl * 1e-6);
    dv.push(Math.max(1e-11, dvi));
    prevF = f;
  }

  return { mt, lt, dv, v0, ls };
}

/** Exact closed-form single-site occupancy Theta = [ML] / (N * Mt) */
function singleSiteTheta(mt: number, lt: number, nStoich: number, kdM: number): number {
  const nm = Math.max(1e-15, nStoich * mt);
  const b = 1 + lt / nm + kdM / nm;
  const disc = Math.sqrt(Math.max(0, b * b - (4 * lt) / nm));
  return 0.5 * (b - disc);
}

/**
 * Exact safeguarded Newton-Raphson + bisection solver for free ligand concentration [L]
 * in a two-sets-of-independent-sites equilibrium:
 *   g(L) = L + Mt * (N1*L/(KD1 + L) + N2*L/(KD2 + L)) - Lt = 0
 * Strictly increasing on [0, Lt] with g(0) <= 0 and g(Lt) >= 0 -> unique root guaranteed.
 */
export function solveTwoSiteFreeLigand(
  mt: number,
  lt: number,
  n1: number,
  kd1M: number,
  n2: number,
  kd2M: number,
): number {
  if (lt <= 0) return 0;
  let lo = 0;
  let hi = lt;
  let x = Math.min(lt, Math.max(1e-18, lt - mt * (n1 + n2)));
  if (x <= 0 || x >= lt) x = 0.5 * lt;

  for (let iter = 0; iter < 40; iter++) {
    const d1 = kd1M + x;
    const d2 = kd2M + x;
    const f = x + mt * ((n1 * x) / d1 + (n2 * x) / d2) - lt;
    if (Math.abs(f) <= 1e-15 * Math.max(lt, 1e-12)) return x;
    if (f < 0) lo = x;
    else hi = x;

    const df = 1 + mt * ((n1 * kd1M) / (d1 * d1) + (n2 * kd2M) / (d2 * d2));
    const xNewton = x - f / df;
    if (xNewton > lo && xNewton < hi) {
      x = xNewton;
    } else {
      x = 0.5 * (lo + hi);
    }
    if (hi - lo <= 1e-14 * Math.max(lt, 1e-12)) break;
  }
  return x;
}

/** Evaluate discrete MicroCal single-site injection heats (kcal/mol) */
export function evalItcSingleSite(
  molarRatios: number[],
  params: ItcExperimentParams,
  nStoich: number,
  kdM: number,
  deltaH: number,
): number[] {
  const { mt, lt, dv, v0, ls } = buildInjectionSchedule(molarRatios, params);
  const out = new Array<number>(molarRatios.length);
  let qPrev = 0;
  for (let i = 0; i < molarRatios.length; i++) {
    const theta = singleSiteTheta(mt[i], lt[i], nStoich, kdM);
    const qCur = nStoich * theta * mt[i] * v0 * deltaH;
    const dq = qCur + (dv[i] / v0) * 0.5 * (qCur + qPrev) - qPrev;
    out[i] = dq / (dv[i] * ls);
    qPrev = qCur;
  }
  return out;
}

/** Evaluate discrete MicroCal two-sets-of-sites injection heats (kcal/mol) */
export function evalItcTwoSite(
  molarRatios: number[],
  params: ItcExperimentParams,
  n1: number,
  kd1M: number,
  dh1: number,
  n2: number,
  kd2M: number,
  dh2: number,
): number[] {
  const { mt, lt, dv, v0, ls } = buildInjectionSchedule(molarRatios, params);
  const out = new Array<number>(molarRatios.length);
  let qPrev = 0;
  for (let i = 0; i < molarRatios.length; i++) {
    const lFree = solveTwoSiteFreeLigand(mt[i], lt[i], n1, kd1M, n2, kd2M);
    const t1 = lFree / (kd1M + lFree);
    const t2 = lFree / (kd2M + lFree);
    const qCur = mt[i] * v0 * (n1 * t1 * dh1 + n2 * t2 * dh2);
    const dq = qCur + (dv[i] / v0) * 0.5 * (qCur + qPrev) - qPrev;
    out[i] = dq / (dv[i] * ls);
    qPrev = qCur;
  }
  return out;
}

/** Continuous Wiseman differential isotherm (kept exported for reference/tests) */
export function evalWiseman(x: number, nStoich: number, cParam: number, deltaH: number): number {
  const r = 1 / Math.max(0.05, cParam);
  const xn = x / Math.max(0.05, nStoich);
  const b = 1 + xn + r;
  const disc = Math.sqrt(Math.max(1e-12, b * b - 4 * xn));
  return deltaH * 0.5 * (1 + (1 - xn - r) / disc);
}

/**
 * Integrate raw differential power thermogram (µcal/s vs time in min) into per-injection
 * molar ratios and integrated heats (kcal/mol) using robust MAD baseline estimation,
 * peak detection with periodic saturation-tail tracking, and local linear-baseline
 * trapezoidal integration.
 */
export function integrateItcThermogram(
  rawTimeMin: number[],
  rawPowerUcal: number[],
  params: ItcExperimentParams,
): {
  molarRatios: number[];
  heatsKcalMol: number[];
  peakWindows: ItcPeakWindow[];
  baselineLevel: number;
} {
  const n = Math.min(rawTimeMin.length, rawPowerUcal.length);
  if (n < 15) {
    throw new Error('Raw ITC thermogram needs at least 15 time/power samples.');
  }

  // Sort by time ascending
  const order = Array.from({ length: n }, (_, i) => i).sort((a, b) => rawTimeMin[a] - rawTimeMin[b]);
  const times = order.map((i) => rawTimeMin[i]);
  const power = order.map((i) => rawPowerUcal[i]);

  // Robust baseline level & noise estimate (median & MAD)
  const sortedP = [...power].sort((a, b) => a - b);
  const medianP = sortedP[Math.floor(n / 2)];
  const absDev = power.map((v) => Math.abs(v - medianP)).sort((a, b) => a - b);
  const mad = Math.max(1e-6, absDev[Math.floor(n / 2)]);
  const sigmaNoise = 1.4826 * mad;

  // Refine baseline using quiet points within 2.5 sigma of median
  const quiet = power.filter((v) => Math.abs(v - medianP) <= Math.max(2.5 * sigmaNoise, 1e-4));
  const baselineLevel = quiet.length > 0 ? quiet.reduce((a, b) => a + b, 0) / quiet.length : medianP;

  const centered = power.map((v) => v - baselineLevel);
  const maxAbs = Math.max(...centered.map(Math.abs), 1e-6);
  const peakThresh = Math.max(4.0 * sigmaNoise, 0.045 * maxAbs);

  // Detect contiguous excursions above threshold
  const rawPeaks: { startIdx: number; endIdx: number; peakIdx: number; absMax: number }[] = [];
  let inPeak = false;
  let sIdx = 0;
  let pIdx = 0;
  let pMax = 0;

  for (let i = 0; i < n; i++) {
    const a = Math.abs(centered[i]);
    if (!inPeak && a >= peakThresh) {
      inPeak = true;
      sIdx = i;
      pIdx = i;
      pMax = a;
    } else if (inPeak) {
      if (a > pMax) {
        pMax = a;
        pIdx = i;
      }
      if (a < Math.max(1.5 * sigmaNoise, 0.015 * maxAbs) || i === n - 1) {
        if (i - sIdx >= 1) {
          rawPeaks.push({ startIdx: sIdx, endIdx: i, peakIdx: pIdx, absMax: pMax });
        }
        inPeak = false;
      }
    }
  }

  // Merge peaks that are too close together (< 0.35 min)
  const mergedPeaks: typeof rawPeaks = [];
  for (const pk of rawPeaks) {
    const prev = mergedPeaks[mergedPeaks.length - 1];
    if (prev && times[pk.peakIdx] - times[prev.peakIdx] < 0.35) {
      prev.endIdx = pk.endIdx;
      if (pk.absMax > prev.absMax) {
        prev.peakIdx = pk.peakIdx;
        prev.absMax = pk.absMax;
      }
    } else {
      mergedPeaks.push({ ...pk });
    }
  }

  if (mergedPeaks.length < 3) {
    throw new Error('Could not detect at least 3 injection peaks in raw ITC power trace.');
  }

  // Estimate regular injection spacing dtInj from consecutive detected peaks
  const spacings: number[] = [];
  for (let i = 1; i < mergedPeaks.length; i++) {
    spacings.push(times[mergedPeaks[i].peakIdx] - times[mergedPeaks[i - 1].peakIdx]);
  }
  spacings.sort((a, b) => a - b);
  const dtInj = spacings[Math.floor(spacings.length / 2)];
  const totalSpan = times[n - 1] - times[0];

  // Reconstruct complete injection peak times including late near-saturation injections
  const peakTimes: number[] = mergedPeaks.map((p) => times[p.peakIdx]);
  const lastDetected = peakTimes[peakTimes.length - 1];
  if (dtInj > 0.3 && totalSpan > dtInj * 2) {
    let tCand = lastDetected + dtInj;
    while (tCand <= times[n - 1] - dtInj * 0.35 && peakTimes.length < 60) {
      peakTimes.push(tCand);
      tCand += dtInj;
    }
  }

  // Build non-overlapping integration windows around each injection peak and integrate via trapezoid rule
  const vInj = Math.max(1e-6, params.injVolUl);
  const v0 = Math.max(1e-6, params.cellVolUl);
  const m0 = Math.max(1e-6, params.cellConcUm);
  const ls = Math.max(1e-6, params.syringeConcUm);
  const dilBase = Math.max(0.01, 1 - vInj / v0);

  const molarRatios: number[] = [];
  const heatsKcalMol: number[] = [];
  const peakWindows: ItcPeakWindow[] = [];

  for (let k = 0; k < peakTimes.length; k++) {
    const tPeak = peakTimes[k];
    const tPrev = k > 0 ? peakTimes[k - 1] : Math.max(times[0], tPeak - dtInj);
    const tNext = k + 1 < peakTimes.length ? peakTimes[k + 1] : Math.min(times[n - 1], tPeak + dtInj);

    // Window spans from pre-injection baseline to post-injection return to baseline
    const tStart = Math.max(times[0], tPeak - Math.min(0.28 * dtInj, 0.45 * (tPeak - tPrev)));
    const tEnd = Math.min(times[n - 1], tPeak + Math.min(0.72 * dtInj, 0.82 * (tNext - tPeak)));

    // Find indices inside [tStart, tEnd]
    let i0 = 0;
    while (i0 < n - 1 && times[i0] < tStart) i0++;
    let i1 = i0;
    while (i1 < n - 1 && times[i1] < tEnd) i1++;

    // Local linear baseline from pre-edge & post-edge quiet samples
    const bStart = power[i0];
    const bEnd = power[i1];
    const winDur = Math.max(1e-6, times[i1] - times[i0]);

    // Trapezoidal integral in µcal (power in µcal/s, dt in seconds = 60 * dtMin)
    let areaUcal = 0;
    for (let i = i0; i < i1; i++) {
      const fA = (times[i] - times[i0]) / winDur;
      const fB = (times[i + 1] - times[i0]) / winDur;
      const yA = power[i] - (bStart + (bEnd - bStart) * fA);
      const yB = power[i + 1] - (bStart + (bEnd - bStart) * fB);
      const dtSec = (times[i + 1] - times[i]) * 60;
      areaUcal += 0.5 * (yA + yB) * dtSec;
    }

    // Convert µcal -> kcal/mol of injected ligand: q = (areaUcal * 1e-9 kcal) / (ls*1e-6 M * vInj*1e-6 L)
    const heatKcalMol = (areaUcal * 1e3) / (ls * vInj);
    const dil = Math.pow(dilBase, k + 1);
    const mt = m0 * dil;
    const lt = ls * (1 - dil);
    const molarRatio = lt / Math.max(1e-12, mt);

    molarRatios.push(molarRatio);
    heatsKcalMol.push(heatKcalMol);
    peakWindows.push({
      injection: k + 1,
      tStartMin: times[i0],
      tEndMin: times[i1],
      tPeakMin: tPeak,
      areaUcal,
      heatKcalMol,
      baselineStart: bStart,
      baselineEnd: bEnd,
    });
  }

  return { molarRatios, heatsKcalMol, peakWindows, baselineLevel };
}

function fitSingleSiteModel(
  molarRatios: number[],
  heatsKcalMol: number[],
  params: ItcExperimentParams,
): ItcModelFit {
  const cellConcM = Math.max(1e-9, params.cellConcUm * 1e-6);
  const RT = R_KCAL_MOL_K * params.tempK;

  // Initial DH guess from first 2 injections
  const initDh = heatsKcalMol.length >= 2 ? 0.5 * (heatsKcalMol[0] + heatsKcalMol[1]) : heatsKcalMol[0] || -10;
  const dhSign = initDh <= 0 ? -1 : 1;
  const maxAbsH = Math.max(1, ...heatsKcalMol.map(Math.abs));
  const maxX = Math.max(1, ...molarRatios);

  // Estimate midpoint molar ratio for N initial guess
  let nGuess = 1.0;
  const halfH = initDh * 0.5;
  for (let i = 1; i < molarRatios.length; i++) {
    if ((dhSign < 0 && heatsKcalMol[i] > halfH) || (dhSign > 0 && heatsKcalMol[i] < halfH)) {
      nGuess = Math.max(0.25, Math.min(3.5, molarRatios[i]));
      break;
    }
  }

  // Parameters: [N, ln(KD_M), deltaH]
  const residuals = (p: number[]) => {
    const pred = evalItcSingleSite(molarRatios, params, p[0], Math.exp(p[1]), p[2]);
    return heatsKcalMol.map((y, i) => y - pred[i]);
  };

  const bounds: BoundPair[] = [
    { min: 0.05, max: Math.max(6, maxX * 1.5) },
    { min: Math.log(1e-11), max: Math.log(1e-2) },
    { min: -Math.max(40, maxAbsH * 4), max: Math.max(40, maxAbsH * 4) },
  ];

  const fit = fitNonlinearLeastSquares(
    residuals,
    [
      { initial: [nGuess, Math.log(cellConcM / 120), initDh], steps: [0.25, 1.5, Math.max(1.5, Math.abs(initDh) * 0.25)] },
      { initial: [1.0, Math.log(cellConcM / 15), initDh * 1.15], steps: [0.3, 1.5, Math.max(1.5, Math.abs(initDh) * 0.3)] },
    ],
    bounds,
    260,
    50,
  );

  const [nVal, lnKdM, dhVal] = fit.params;
  const kdM = Math.exp(lnKdM);
  const fittedHeats = evalItcSingleSite(molarRatios, params, nVal, kdM, dhVal);
  const res = heatsKcalMol.map((y, i) => y - fittedHeats[i]);
  const crit = computeModelCriteria(heatsKcalMol, fittedHeats, 3);

  const nEst = linearParamEstimate(fit.params, fit.uncertainty, 0);
  const kdNmEst = expParamEstimate(fit.params, fit.uncertainty, 1, 1e9);
  const dhEst = linearParamEstimate(fit.params, fit.uncertainty, 2);
  // Exact linear error propagation: dG = RT * ln(KD_M), -TdS = dG - dH = RT*p[1] - p[2]
  const dgEst = linearComboEstimate(fit.params, fit.uncertainty, [0, RT, 0]);
  const negTdsEst = linearComboEstimate(fit.params, fit.uncertainty, [0, RT, -1]);

  return {
    modelId: 'singleSite',
    modelLabel: 'Single-Site Wiseman',
    k: 3,
    fittedHeats,
    residuals: res,
    site1: {
      nStoich: nEst,
      kdNm: kdNmEst,
      deltaH: dhEst,
      deltaG: dgEst,
      negTdeltaS: negTdsEst,
      cValue: (nVal * cellConcM) / Math.max(1e-15, kdM),
    },
    sse: crit.sse,
    rmse: crit.rmse,
    rSquared: crit.rSquared,
    aic: crit.aic,
    aicc: crit.aicc,
    bic: crit.bic,
    akaikeWeight: 0,
    recommended: false,
  };
}

function fitTwoSiteModel(
  molarRatios: number[],
  heatsKcalMol: number[],
  params: ItcExperimentParams,
  seed: ItcModelFit,
): ItcModelFit {
  const cellConcM = Math.max(1e-9, params.cellConcUm * 1e-6);
  const RT = R_KCAL_MOL_K * params.tempK;
  const maxAbsH = Math.max(1, ...heatsKcalMol.map(Math.abs));
  const maxX = Math.max(1, ...molarRatios);

  // Parameters: [N1, ln(KD1_M), dH1, N2, ln(KD2_M), dH2]
  const residuals = (p: number[]) => {
    const pred = evalItcTwoSite(
      molarRatios,
      params,
      p[0],
      Math.exp(p[1]),
      p[2],
      p[3],
      Math.exp(p[4]),
      p[5],
    );
    return heatsKcalMol.map((y, i) => y - pred[i]);
  };

  const bounds: BoundPair[] = [
    { min: 0.05, max: Math.max(5, maxX * 1.2) },
    { min: Math.log(1e-11), max: Math.log(1e-2) },
    { min: -Math.max(50, maxAbsH * 5), max: Math.max(50, maxAbsH * 5) },
    { min: 0.05, max: Math.max(5, maxX * 1.2) },
    { min: Math.log(1e-11), max: Math.log(1e-2) },
    { min: -Math.max(50, maxAbsH * 5), max: Math.max(50, maxAbsH * 5) },
  ];

  const n0 = Math.max(0.2, seed.site1.nStoich.value);
  const kd0 = Math.max(1e-10, seed.site1.kdNm.value * 1e-9);
  const dh0 = seed.site1.deltaH.value;
  const dhFirst = heatsKcalMol[0] || dh0;

  const fit = fitNonlinearLeastSquares(
    residuals,
    [
      // Start 1: high-affinity + lower-affinity same-sign exothermic/endothermic
      {
        initial: [n0 * 0.65, Math.log(kd0 * 0.25), dhFirst * 1.05, n0 * 0.85, Math.log(kd0 * 25), dhFirst * 0.3],
        steps: [0.2, 1.2, Math.max(1.5, Math.abs(dhFirst) * 0.25), 0.25, 1.4, Math.max(1.5, Math.abs(dhFirst) * 0.25)],
      },
      // Start 2: opposite-sign biphasic (exothermic site 1 + endothermic site 2)
      {
        initial: [Math.min(1.0, n0 * 0.8), Math.log(Math.min(kd0 * 0.3, cellConcM * 0.005)), dhFirst * 1.1, 1.0, Math.log(cellConcM * 0.12), -dhFirst * 0.3],
        steps: [0.2, 1.2, Math.max(1.5, Math.abs(dhFirst) * 0.25), 0.25, 1.4, Math.max(1.5, Math.abs(dhFirst) * 0.25)],
      },
    ],
    bounds,
    260,
    50,
  );

  // Sort so Site 1 is higher-affinity (lower KD1 <= KD2)
  const swap = fit.params[4] < fit.params[1];
  const iN1 = swap ? 3 : 0;
  const iK1 = swap ? 4 : 1;
  const iH1 = swap ? 5 : 2;
  const iN2 = swap ? 0 : 3;
  const iK2 = swap ? 1 : 4;
  const iH2 = swap ? 2 : 5;

  const fittedHeats = evalItcTwoSite(
    molarRatios,
    params,
    fit.params[0],
    Math.exp(fit.params[1]),
    fit.params[2],
    fit.params[3],
    Math.exp(fit.params[4]),
    fit.params[5],
  );
  const res = heatsKcalMol.map((y, i) => y - fittedHeats[i]);
  const crit = computeModelCriteria(heatsKcalMol, fittedHeats, 6);

  const wDg1 = [0, 0, 0, 0, 0, 0];
  wDg1[iK1] = RT;
  const wTds1 = [0, 0, 0, 0, 0, 0];
  wTds1[iK1] = RT;
  wTds1[iH1] = -1;

  const wDg2 = [0, 0, 0, 0, 0, 0];
  wDg2[iK2] = RT;
  const wTds2 = [0, 0, 0, 0, 0, 0];
  wTds2[iK2] = RT;
  wTds2[iH2] = -1;

  const site1: ItcSiteThermo = {
    nStoich: linearParamEstimate(fit.params, fit.uncertainty, iN1),
    kdNm: expParamEstimate(fit.params, fit.uncertainty, iK1, 1e9),
    deltaH: linearParamEstimate(fit.params, fit.uncertainty, iH1),
    deltaG: linearComboEstimate(fit.params, fit.uncertainty, wDg1),
    negTdeltaS: linearComboEstimate(fit.params, fit.uncertainty, wTds1),
    cValue: (fit.params[iN1] * cellConcM) / Math.max(1e-15, Math.exp(fit.params[iK1])),
  };

  const site2: ItcSiteThermo = {
    nStoich: linearParamEstimate(fit.params, fit.uncertainty, iN2),
    kdNm: expParamEstimate(fit.params, fit.uncertainty, iK2, 1e9),
    deltaH: linearParamEstimate(fit.params, fit.uncertainty, iH2),
    deltaG: linearComboEstimate(fit.params, fit.uncertainty, wDg2),
    negTdeltaS: linearComboEstimate(fit.params, fit.uncertainty, wTds2),
    cValue: (fit.params[iN2] * cellConcM) / Math.max(1e-15, Math.exp(fit.params[iK2])),
  };

  return {
    modelId: 'twoSite',
    modelLabel: 'Two Sets of Sites',
    k: 6,
    fittedHeats,
    residuals: res,
    site1,
    site2,
    sse: crit.sse,
    rmse: crit.rmse,
    rSquared: crit.rSquared,
    aic: crit.aic,
    aicc: crit.aicc,
    bic: crit.bic,
    akaikeWeight: 0,
    recommended: false,
  };
}

/** Synthesize physically area-consistent differential power spikes (µcal/s) from molar heats */
function synthesizeConsistentThermogram(
  heatsKcalMol: number[],
  params: ItcExperimentParams,
  seed: number,
  noiseAmp = 0.004,
): { rawTimeMin: number[]; rawPowerUcal: number[] } {
  const dtInj = 2.2; // min between injections
  const tFirst = 2.4;
  const totalTime = tFirst + heatsKcalMol.length * dtInj + 2.0;
  const tauMin = 0.16; // pulse decay time constant in min (9.6 s)
  const tauSec = tauMin * 60;
  // Pulse shape f(u) = (u/tau) * exp(-u/tau), integral_0^inf f(u) du = tau_sec (exact!)
  // Required area in µcal: areaUcal = heatKcalMol * ls(µM) * vInj(µL) / 1000
  const lsV = params.syringeConcUm * params.injVolUl;

  let s = seed;
  const noise = () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return (s / 4294967296 - 0.5) * noiseAmp;
  };

  const rawTimeMin: number[] = [];
  const rawPowerUcal: number[] = [];
  const dt = 0.05; // 3 s sampling -> sharp accurate numerical integral
  for (let t = 0; t <= totalTime; t += dt) {
    rawTimeMin.push(Number(t.toFixed(3)));
    let pwr = 0;
    for (let inj = 0; inj < heatsKcalMol.length; inj++) {
      const dtPeak = t - (tFirst + inj * dtInj);
      if (dtPeak >= 0 && dtPeak < 1.8) {
        const areaUcal = (heatsKcalMol[inj] * lsV) / 1000;
        // Integral of (u/tau)*exp(-u/tau) over [0, 1.8 min] is ~0.99985 * tauSec
        const u = dtPeak / tauMin;
        pwr += (areaUcal / tauSec) * u * Math.exp(-u);
      }
    }
    rawPowerUcal.push(pwr + noise());
  }
  return { rawTimeMin, rawPowerUcal };
}

/**
 * Fit single-site and two-sets-of-sites ITC models to integrated heats (or raw thermogram).
 */
export function fitItcData(
  name: string,
  molarRatios: number[],
  heatsKcalMol: number[],
  params: ItcExperimentParams = DEFAULT_ITC_PARAMS,
  opts?: {
    selectedModel?: ItcModelId;
    rawTimeMin?: number[];
    rawPowerUcal?: number[];
    peakWindows?: ItcPeakWindow[];
    sourceMode?: 'raw_power' | 'isotherm';
    rawPowerIsSchematic?: boolean;
  },
): ItcResult {
  const single = fitSingleSiteModel(molarRatios, heatsKcalMol, params);
  const two = fitTwoSiteModel(molarRatios, heatsKcalMol, params, single);

  const canCompareTwoSite = molarRatios.length >= 9;
  const weights = akaikeWeights(canCompareTwoSite ? [single.aicc, two.aicc] : [single.aicc, Infinity]);
  single.akaikeWeight = weights[0];
  two.akaikeWeight = weights[1];

  const recommendedModel: ItcModelId =
    canCompareTwoSite && two.bic < single.bic - 2 ? 'twoSite' : 'singleSite';
  single.recommended = recommendedModel === 'singleSite';
  two.recommended = recommendedModel === 'twoSite';

  const models: Record<ItcModelId, ItcModelFit> = {
    singleSite: single,
    twoSite: two,
  };

  const selectedModel = opts?.selectedModel ?? recommendedModel;
  const activeFit = models[selectedModel];

  let rawTimeMin = opts?.rawTimeMin;
  let rawPowerUcal = opts?.rawPowerUcal;
  let rawPowerIsSchematic = opts?.rawPowerIsSchematic ?? false;
  if (!rawTimeMin || !rawPowerUcal || rawTimeMin.length === 0) {
    const synth = synthesizeConsistentThermogram(heatsKcalMol, params, 27182, 0);
    rawTimeMin = synth.rawTimeMin;
    rawPowerUcal = synth.rawPowerUcal;
    rawPowerIsSchematic = true;
  }

  return {
    name,
    params: { ...params },
    sourceMode: opts?.sourceMode ?? (rawPowerIsSchematic ? 'isotherm' : 'raw_power'),
    rawPowerIsSchematic,
    selectedModel,
    recommendedModel,
    tempK: params.tempK,
    rawTimeMin,
    rawPowerUcal,
    peakWindows: opts?.peakWindows ?? [],
    molarRatios,
    heatsKcalMol,
    fittedHeats: activeFit.fittedHeats,
    residuals: activeFit.residuals,
    models,
    activeFit,
    nStoich: activeFit.site1.nStoich.value,
    kdNm: activeFit.site1.kdNm.value,
    deltaH: activeFit.site1.deltaH.value,
    deltaG: activeFit.site1.deltaG.value,
    negTdeltaS: activeFit.site1.negTdeltaS.value,
    rSquared: activeFit.rSquared,
    nStoichEst: activeFit.site1.nStoich,
    kdNmEst: activeFit.site1.kdNm,
    deltaHEst: activeFit.site1.deltaH,
    deltaGEst: activeFit.site1.deltaG,
    negTdeltaSEst: activeFit.site1.negTdeltaS,
  };
}

/** Fit directly from raw differential power thermogram (integrating peaks first) */
export function fitItcFromRawThermogram(
  name: string,
  rawTimeMin: number[],
  rawPowerUcal: number[],
  params: ItcExperimentParams = DEFAULT_ITC_PARAMS,
  selectedModel?: ItcModelId,
): ItcResult {
  const integ = integrateItcThermogram(rawTimeMin, rawPowerUcal, params);
  return fitItcData(name, integ.molarRatios, integ.heatsKcalMol, params, {
    selectedModel,
    rawTimeMin,
    rawPowerUcal,
    peakWindows: integ.peakWindows,
    sourceMode: 'raw_power',
    rawPowerIsSchematic: false,
  });
}

/** Refit an existing ITC dataset with updated experimental parameters or model selection */
export function refitItcResult(
  prev: ItcResult,
  newParams: ItcExperimentParams,
  selectedModel?: ItcModelId,
): ItcResult {
  if (prev.sourceMode === 'raw_power' && !prev.rawPowerIsSchematic) {
    return fitItcFromRawThermogram(prev.name, prev.rawTimeMin, prev.rawPowerUcal, newParams, selectedModel);
  }
  return fitItcData(prev.name, prev.molarRatios, prev.heatsKcalMol, newParams, {
    selectedModel,
    sourceMode: 'isotherm',
    rawPowerIsSchematic: true,
  });
}

/** Switch active ITC model (Single-Site vs Two-Sets-of-Sites) without refitting */
export function selectItcModel(result: ItcResult, modelId: ItcModelId): ItcResult {
  const activeFit = result.models[modelId];
  if (!activeFit) return result;
  return {
    ...result,
    selectedModel: modelId,
    activeFit,
    fittedHeats: activeFit.fittedHeats,
    residuals: activeFit.residuals,
    nStoich: activeFit.site1.nStoich.value,
    kdNm: activeFit.site1.kdNm.value,
    deltaH: activeFit.site1.deltaH.value,
    deltaG: activeFit.site1.deltaG.value,
    negTdeltaS: activeFit.site1.negTdeltaS.value,
    rSquared: activeFit.rSquared,
    nStoichEst: activeFit.site1.nStoich,
    kdNmEst: activeFit.site1.kdNm,
    deltaHEst: activeFit.site1.deltaH,
    deltaGEst: activeFit.site1.deltaG,
    negTdeltaSEst: activeFit.site1.negTdeltaS,
  };
}

/** Generate realistic demo ITC dataset (single-site HSP90–Geldanamycin or two-site biphasic) */
export function generateDemoItc(
  preset: ItcDemoPreset = 'single',
  paramsOverride?: Partial<ItcExperimentParams>,
): ItcResult {
  const params: ItcExperimentParams = {
    ...DEFAULT_ITC_PARAMS,
    ...(preset === 'twosite' ? { cellConcUm: 25, syringeConcUm: 380, injVolUl: 2.0, cellVolUl: 200 } : {}),
    ...paramsOverride,
  };

  const nInj = preset === 'twosite' ? 24 : 20;
  const dilBase = 1 - params.injVolUl / params.cellVolUl;
  const molarRatios: number[] = [];
  for (let i = 1; i <= nInj; i++) {
    const dil = Math.pow(dilBase, i);
    const mt = params.cellConcUm * dil;
    const lt = params.syringeConcUm * (1 - dil);
    molarRatios.push(lt / mt);
  }

  let s = preset === 'twosite' ? 42424 : 31415;
  const noise = () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return (s / 4294967296 - 0.5) * (preset === 'twosite' ? 0.35 : 0.48);
  };

  const cleanHeats =
    preset === 'twosite'
      ? evalItcTwoSite(molarRatios, params, 0.92, 22e-9, -13.6, 1.08, 2.4e-6, 3.8)
      : evalItcSingleSite(molarRatios, params, 0.98, 85e-9, -12.4);

  const heats = cleanHeats.map((h) => h + noise());
  const { rawTimeMin, rawPowerUcal } = synthesizeConsistentThermogram(heats, params, s + 77, 0.0025);

  return fitItcData(
    preset === 'twosite' ? 'CaM_Peptide_TwoSite_ITC.csv' : 'HSP90_Geldanamycin_MicroCal_ITC.csv',
    molarRatios,
    heats,
    params,
    {
      selectedModel: preset === 'twosite' ? 'twoSite' : 'singleSite',
      rawTimeMin,
      rawPowerUcal,
      sourceMode: 'raw_power',
      rawPowerIsSchematic: false,
    },
  );
}
