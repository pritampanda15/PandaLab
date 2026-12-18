/**
 * BindMap Dose-Response Engine (4PL & 5PL Richards Nonlinear Regression)
 *  - 4-Parameter Logistic (Hill-Langmuir) and 5-Parameter Richards Asymmetric Logistic fits
 *  - Parameterized directly in true half-maximal potency (IC50 / EC50) so that y(XC50) = (Top + Bottom)/2
 *    even under 5PL asymmetry (s != 1)
 *  - Exact SE & Student-t 95% CIs for IC50/EC50, pIC50, Hill slope, Top, Bottom, and asymmetry s
 *    via `nonlinearParamUncertainty` (`src/lib/stats.ts`)
 *  - Replicate summary statistics (mean +/- SD) via `summarize` (`src/lib/stats.ts`)
 *  - Multi-compound overlay support + AICc/BIC comparison between 4PL and 5PL
 */

import { summarize } from '../../lib/stats';
import {
  BoundPair,
  computeModelCriteria,
  expParamEstimate,
  fitNonlinearLeastSquares,
  linearParamEstimate,
  ParameterEstimate,
} from './optimizer';

export type DoseResponseModelId = '4pl' | '5pl';
export type DoseDirection = 'inhibition' | 'activation';

export interface DoseResponsePoint {
  compound: string;
  /** Concentration in nM (0 allowed for vehicle control) */
  concNm: number;
  response: number;
  replicate?: string;
}

export interface DoseConcSummary {
  concNm: number;
  n: number;
  mean: number;
  sd: number;
  sem: number;
  replicates: number[];
}

export interface DoseModelFit {
  modelId: DoseResponseModelId;
  k: number;
  direction: DoseDirection;
  /** Half-maximal potency IC50 or EC50 in nM with exact SE & 95% CI */
  ic50Nm: ParameterEstimate;
  /** -log10(IC50 in M) with exact SE & 95% CI */
  pIc50: ParameterEstimate;
  /** Positive Hill slope magnitude (h > 0) with exact SE & 95% CI */
  hill: ParameterEstimate;
  bottom: ParameterEstimate;
  top: ParameterEstimate;
  /** Richards asymmetry factor s (only for 5PL; s = 1 reduces to 4PL) */
  asymmetry?: ParameterEstimate;
  sse: number;
  rmse: number;
  rSquared: number;
  aic: number;
  aicc: number;
  bic: number;
  dof: number;
}

export interface DoseCompoundResult {
  compound: string;
  direction: DoseDirection;
  points: DoseResponsePoint[];
  concSummaries: DoseConcSummary[];
  fit4pl: DoseModelFit;
  fit5pl: DoseModelFit;
  recommendedModel: DoseResponseModelId;
}

export interface DoseResponseResult {
  name: string;
  responseLabel: string;
  concUnitLabel: 'nM' | 'µM';
  selectedModel: DoseResponseModelId;
  compounds: DoseCompoundResult[];
  minPosConcNm: number;
  maxConcNm: number;
  minResp: number;
  maxResp: number;
}

/**
 * Evaluate 4PL logistic curve at concentration c (nM):
 *   direction === 'inhibition': y = Bottom + (Top - Bottom) / (1 + (c / IC50)^h)
 *   direction === 'activation': y = Bottom + (Top - Bottom) / (1 + (EC50 / c)^h)
 */
export function eval4PL(
  concNm: number,
  ic50Nm: number,
  hill: number,
  bottom: number,
  top: number,
  direction: DoseDirection = 'inhibition',
): number {
  if (concNm <= 0) return direction === 'inhibition' ? top : bottom;
  const d = direction === 'inhibition' ? 1 : -1;
  const u = Math.max(-60, Math.min(60, d * hill * (Math.log(concNm) - Math.log(Math.max(1e-12, ic50Nm)))));
  return bottom + (top - bottom) / (1 + Math.exp(u));
}

/**
 * Evaluate 5PL Richards asymmetric logistic curve parameterized directly in true XC50:
 *   y(c) = Bottom + (Top - Bottom) / (1 + (2^(1/s) - 1) * (c / XC50)^(d * h))^s
 * Guarantees y(XC50) = (Top + Bottom)/2 for all s > 0 and reduces identically to 4PL at s = 1.
 */
export function eval5PL(
  concNm: number,
  ic50Nm: number,
  hill: number,
  bottom: number,
  top: number,
  asymmetry: number,
  direction: DoseDirection = 'inhibition',
): number {
  if (concNm <= 0) return direction === 'inhibition' ? top : bottom;
  const s = Math.max(0.08, Math.min(12, asymmetry));
  const d = direction === 'inhibition' ? 1 : -1;
  const u = Math.max(-50, Math.min(50, d * hill * (Math.log(concNm) - Math.log(Math.max(1e-12, ic50Nm)))));
  const alpha = Math.pow(2, 1 / s) - 1;
  const base = 1 + alpha * Math.exp(u);
  if (!Number.isFinite(base) || base <= 0) return direction === 'inhibition' ? bottom : top;
  return bottom + (top - bottom) * Math.pow(base, -s);
}

/** Evaluate either active 4PL or 5PL fit at concentration c (nM) */
export function evalDoseFit(fit: DoseModelFit, concNm: number): number {
  if (fit.modelId === '5pl' && fit.asymmetry) {
    return eval5PL(concNm, fit.ic50Nm.value, fit.hill.value, fit.bottom.value, fit.top.value, fit.asymmetry.value, fit.direction);
  }
  return eval4PL(concNm, fit.ic50Nm.value, fit.hill.value, fit.bottom.value, fit.top.value, fit.direction);
}

function detectDirection(summaries: DoseConcSummary[]): DoseDirection {
  if (summaries.length < 2) return 'inhibition';
  const lowMean = summaries[0].mean;
  const highMean = summaries[summaries.length - 1].mean;
  return highMean <= lowMean ? 'inhibition' : 'activation';
}

function pIc50FromLnNm(lnNm: number, seLn: number, ciLn: [number, number]): ParameterEstimate {
  const ln10 = Math.LN10;
  const value = 9 - lnNm / ln10;
  if (!Number.isFinite(seLn) || !Number.isFinite(ciLn[0]) || !Number.isFinite(ciLn[1])) {
    return { value, se: NaN, ci95: [NaN, NaN] };
  }
  const se = seLn / ln10;
  return {
    value,
    se,
    ci95: [9 - ciLn[1] / ln10, 9 - ciLn[0] / ln10],
  };
}

/** Fit both 4PL and 5PL models to one compound's replicate observations */
export function fitCompoundDoseResponse(
  compound: string,
  points: DoseResponsePoint[],
): DoseCompoundResult {
  const byConc = new Map<number, number[]>();
  for (const pt of points) {
    const key = Number(pt.concNm.toPrecision(8));
    const arr = byConc.get(key) ?? [];
    arr.push(pt.response);
    byConc.set(key, arr);
  }

  const concSummaries: DoseConcSummary[] = Array.from(byConc.entries())
    .sort((a, b) => a[0] - b[0])
    .map(([concNm, reps]) => {
      const s = summarize(reps);
      return {
        concNm,
        n: s.n,
        mean: s.mean,
        sd: s.sd,
        sem: s.sem,
        replicates: reps,
      };
    });

  const direction = detectDirection(concSummaries);
  const posSummaries = concSummaries.filter((c) => c.concNm > 0);
  const allY = points.map((p) => p.response);
  const minY = Math.min(...allY);
  const maxY = Math.max(...allY);
  const spanY = Math.max(1, maxY - minY);
  const midY = 0.5 * (minY + maxY);

  // Estimate initial IC50 from concentration closest to midpoint response
  const minPosC = Math.max(1e-6, Math.min(...posSummaries.map((c) => c.concNm)));
  const maxPosC = Math.max(minPosC * 10, Math.max(...posSummaries.map((c) => c.concNm)));
  let initIc50 = Math.sqrt(minPosC * maxPosC);
  for (let i = 1; i < posSummaries.length; i++) {
    const prev = posSummaries[i - 1];
    const curr = posSummaries[i];
    if ((prev.mean - midY) * (curr.mean - midY) <= 0) {
      initIc50 = Math.sqrt(prev.concNm * curr.concNm);
      break;
    }
  }

  // ── 4PL Fit: [ln(IC50_nM), hill, bottom, top] ──────────────────────────
  const res4 = (p: number[]) =>
    points.map((pt) => pt.response - eval4PL(pt.concNm, Math.exp(p[0]), p[1], p[2], p[3], direction));

  const bounds4: BoundPair[] = [
    { min: Math.log(minPosC * 1e-3), max: Math.log(maxPosC * 1e3) },
    { min: 0.15, max: 8.0 },
    { min: minY - spanY * 0.8, max: maxY },
    { min: minY, max: maxY + spanY * 0.8 },
  ];

  const fit4 = fitNonlinearLeastSquares(
    res4,
    [
      { initial: [Math.log(initIc50), 1.0, minY, maxY], steps: [1.2, 0.4, spanY * 0.15, spanY * 0.15] },
      { initial: [Math.log(Math.sqrt(minPosC * maxPosC)), 1.5, minY, maxY], steps: [1.5, 0.5, spanY * 0.15, spanY * 0.15] },
    ],
    bounds4,
    240,
    50,
  );

  const pred4 = points.map((pt) =>
    eval4PL(pt.concNm, Math.exp(fit4.params[0]), fit4.params[1], fit4.params[2], fit4.params[3], direction),
  );
  const crit4 = computeModelCriteria(allY, pred4, 4);

  const fit4pl: DoseModelFit = {
    modelId: '4pl',
    k: 4,
    direction,
    ic50Nm: expParamEstimate(fit4.params, fit4.uncertainty, 0),
    pIc50: pIc50FromLnNm(fit4.params[0], fit4.uncertainty.se[0], fit4.uncertainty.ci95[0]),
    hill: linearParamEstimate(fit4.params, fit4.uncertainty, 1),
    bottom: linearParamEstimate(fit4.params, fit4.uncertainty, 2),
    top: linearParamEstimate(fit4.params, fit4.uncertainty, 3),
    sse: crit4.sse,
    rmse: crit4.rmse,
    rSquared: crit4.rSquared,
    aic: crit4.aic,
    aicc: crit4.aicc,
    bic: crit4.bic,
    dof: fit4.uncertainty.dof,
  };

  // ── 5PL Fit: [ln(IC50_nM), hill, bottom, top, ln(s)] ───────────────────
  const res5 = (p: number[]) =>
    points.map(
      (pt) => pt.response - eval5PL(pt.concNm, Math.exp(p[0]), p[1], p[2], p[3], Math.exp(p[4]), direction),
    );

  const bounds5: BoundPair[] = [
    ...bounds4,
    { min: Math.log(0.12), max: Math.log(8.0) },
  ];

  const fit5 = fitNonlinearLeastSquares(
    res5,
    [
      { initial: [...fit4.params, 0], steps: [0.6, 0.35, spanY * 0.1, spanY * 0.1, 0.5] },
      { initial: [...fit4.params, Math.log(0.45)], steps: [0.6, 0.35, spanY * 0.1, spanY * 0.1, 0.5] },
      { initial: [...fit4.params, Math.log(2.2)], steps: [0.6, 0.35, spanY * 0.1, spanY * 0.1, 0.5] },
    ],
    bounds5,
    240,
    50,
  );

  const pred5 = points.map((pt) =>
    eval5PL(
      pt.concNm,
      Math.exp(fit5.params[0]),
      fit5.params[1],
      fit5.params[2],
      fit5.params[3],
      Math.exp(fit5.params[4]),
      direction,
    ),
  );
  const crit5 = computeModelCriteria(allY, pred5, 5);

  const fit5pl: DoseModelFit = {
    modelId: '5pl',
    k: 5,
    direction,
    ic50Nm: expParamEstimate(fit5.params, fit5.uncertainty, 0),
    pIc50: pIc50FromLnNm(fit5.params[0], fit5.uncertainty.se[0], fit5.uncertainty.ci95[0]),
    hill: linearParamEstimate(fit5.params, fit5.uncertainty, 1),
    bottom: linearParamEstimate(fit5.params, fit5.uncertainty, 2),
    top: linearParamEstimate(fit5.params, fit5.uncertainty, 3),
    asymmetry: expParamEstimate(fit5.params, fit5.uncertainty, 4),
    sse: crit5.sse,
    rmse: crit5.rmse,
    rSquared: crit5.rSquared,
    aic: crit5.aic,
    aicc: crit5.aicc,
    bic: crit5.bic,
    dof: fit5.uncertainty.dof,
  };

  const recommendedModel: DoseResponseModelId =
    points.length >= 8 && fit5pl.aicc < fit4pl.aicc - 2 ? '5pl' : '4pl';

  return {
    compound,
    direction,
    points,
    concSummaries,
    fit4pl,
    fit5pl,
    recommendedModel,
  };
}

/** Fit an entire multi-compound dose-response dataset */
export function fitDoseResponseDataset(
  name: string,
  points: DoseResponsePoint[],
  selectedModel: DoseResponseModelId = '4pl',
  responseLabel = 'Cell Viability (%)',
): DoseResponseResult {
  if (points.length < 4) {
    throw new Error('Dose-response dataset requires at least 4 data points.');
  }

  const byCompound = new Map<string, DoseResponsePoint[]>();
  for (const pt of points) {
    const arr = byCompound.get(pt.compound) ?? [];
    arr.push(pt);
    byCompound.set(pt.compound, arr);
  }

  const compounds = Array.from(byCompound.entries())
    .filter(([, pts]) => pts.length >= 4)
    .map(([comp, pts]) => fitCompoundDoseResponse(comp, pts));

  if (compounds.length === 0) {
    throw new Error('Each compound in the dose-response file needs at least 4 observations.');
  }

  const posConcs = points.map((p) => p.concNm).filter((c) => c > 0);
  const minPosConcNm = posConcs.length > 0 ? Math.min(...posConcs) : 1;
  const maxConcNm = posConcs.length > 0 ? Math.max(...posConcs) : 1000;
  const allResps = points.map((p) => p.response);
  const minResp = Math.min(...allResps);
  const maxResp = Math.max(...allResps);
  const concUnitLabel: 'nM' | 'µM' = minPosConcNm >= 500 ? 'µM' : 'nM';

  return {
    name,
    responseLabel,
    concUnitLabel,
    selectedModel,
    compounds,
    minPosConcNm,
    maxConcNm,
    minResp,
    maxResp,
  };
}

/** Parse unit multiplier from a concentration header or token into nM */
function concUnitToNm(text: string): number {
  const s = text.toLowerCase();
  if (/\bpm\b|_pm|\(pm\)/.test(s)) return 1e-3;
  if (/\bnm\b|_nm|\(nm\)/.test(s)) return 1;
  if (/\b[uµ]m\b|_[uµ]m|\([uµ]m\)/.test(s)) return 1e3;
  if (/\bmm\b|_mm|\(mm\)/.test(s)) return 1e6;
  if (/\(m\)|_m\b|\bmolar\b/.test(s)) return 1e9;
  return 1; // default nM
}

function parseConcCell(cell: string, defaultMultToNm: number): number {
  const m = cell.trim().match(/^([-+]?[\d.]+(?:e[-+]?\d+)?)\s*(pM|nM|uM|µM|mM|M)?$/i);
  if (!m) return NaN;
  const val = parseFloat(m[1]);
  if (!Number.isFinite(val)) return NaN;
  if (!m[2]) return val * defaultMultToNm;
  const u = m[2].toLowerCase();
  if (u === 'pm') return val * 1e-3;
  if (u === 'nm') return val;
  if (u === 'um' || u === 'µm') return val * 1e3;
  if (u === 'mm') return val * 1e6;
  if (u === 'm') return val * 1e9;
  return val * defaultMultToNm;
}

/**
 * Parse dose-response CSV/TSV:
 *  - Standard long format: `compound, concentration, response[, replicate]`
 *  - Also handles wide format: `concentration, CompoundA, CompoundB, ...`
 */
export function parseDoseResponseCsv(
  text: string,
  filename: string,
  selectedModel: DoseResponseModelId = '4pl',
): DoseResponseResult {
  const lines = text
    .trim()
    .split(/\r?\n/)
    .filter((l) => l.trim() && !l.trim().startsWith('#'));
  if (lines.length < 5) {
    throw new Error('Dose-response CSV needs a header row and at least 4 data rows.');
  }

  const sep = lines[0].includes('\t') ? '\t' : ',';
  const rawHeaders = lines[0].split(sep).map((h) => h.trim().replace(/^"|"$/g, ''));
  const lower = rawHeaders.map((h) => h.toLowerCase());

  const firstRowCells = lines[1].split(sep).map((c) => c.trim().replace(/^"|"$/g, ''));
  const compIdx = lower.findIndex((h) => /compound|drug|ligand|sample|inhibitor|name|id/.test(h));
  const concIdx = lower.findIndex((h) => /conc|dose|\[.*\]|nm|um|µm|molar/.test(h));
  const respIdx = lower.findIndex((h) => /resp|viab|inhib|activ|signal|effect|percent|%|lum|od|fluo/.test(h));
  const repIdx = lower.findIndex((h) => /rep|well|trial/.test(h));

  const points: DoseResponsePoint[] = [];
  let responseLabel = 'Response (%)';

  // Confirm long format only if the candidate compound column actually contains non-numeric names
  const compColHasNames =
    compIdx >= 0 && firstRowCells[compIdx] !== undefined && Number.isNaN(Number(firstRowCells[compIdx]));
  const firstColHasNames = firstRowCells[0] !== undefined && Number.isNaN(Number(firstRowCells[0]));

  if (compColHasNames || (rawHeaders.length >= 3 && firstColHasNames)) {
    // Long format: compound, concentration, response[, replicate]
    const cCol = compIdx >= 0 ? compIdx : 0;
    const xCol = concIdx >= 0 && concIdx !== cCol ? concIdx : cCol === 0 ? 1 : 0;
    const yCol =
      respIdx >= 0 && respIdx !== cCol && respIdx !== xCol
        ? respIdx
        : [0, 1, 2].find((i) => i !== cCol && i !== xCol) ?? 2;
    const rCol = repIdx >= 0 && repIdx !== cCol && repIdx !== xCol && repIdx !== yCol ? repIdx : rawHeaders.length > 3 ? 3 : -1;

    const concMult = concUnitToNm(rawHeaders[xCol] || 'nM');
    if (rawHeaders[yCol]) responseLabel = rawHeaders[yCol];

    for (let i = 1; i < lines.length; i++) {
      const cells = lines[i].split(sep).map((c) => c.trim().replace(/^"|"$/g, ''));
      if (cells.length <= Math.max(cCol, xCol, yCol)) continue;
      const compound = cells[cCol] || 'Compound 1';
      const concNm = parseConcCell(cells[xCol], concMult);
      const response = parseFloat(cells[yCol]);
      if (!Number.isFinite(concNm) || concNm < 0 || !Number.isFinite(response)) continue;
      points.push({
        compound,
        concNm,
        response,
        replicate: rCol >= 0 ? cells[rCol] : undefined,
      });
    }
  } else {
    // Wide format: concentration, Compound1, Compound2, ...
    const xCol = concIdx >= 0 ? concIdx : 0;
    const concMult = concUnitToNm(rawHeaders[xCol] || 'nM');
    for (let i = 1; i < lines.length; i++) {
      const cells = lines[i].split(sep).map((c) => c.trim().replace(/^"|"$/g, ''));
      if (cells.length < 2) continue;
      const concNm = parseConcCell(cells[xCol], concMult);
      if (!Number.isFinite(concNm) || concNm < 0) continue;
      for (let c = 0; c < rawHeaders.length; c++) {
        if (c === xCol) continue;
        const response = parseFloat(cells[c]);
        if (!Number.isFinite(response)) continue;
        points.push({
          compound: rawHeaders[c] || `Compound ${c}`,
          concNm,
          response,
        });
      }
    }
  }

  return fitDoseResponseDataset(filename, points, selectedModel, responseLabel);
}

/** Generate realistic multi-compound kinase-inhibitor dose-response demo (3 compounds × 10 concs × 3 reps) */
export function generateDemoDoseResponse(
  selectedModel: DoseResponseModelId = '4pl',
): DoseResponseResult {
  const concsNm = [0.3, 1, 3, 10, 30, 100, 300, 1000, 3000, 10000];
  const specs: {
    name: string;
    ic50: number;
    hill: number;
    bottom: number;
    top: number;
    asym: number;
  }[] = [
    { name: 'Sotorasib (Lead)', ic50: 14.5, hill: 1.08, bottom: 4.5, top: 100.2, asym: 1.0 },
    { name: 'Adagrasib (Ref)', ic50: 72.0, hill: 0.94, bottom: 6.0, top: 99.5, asym: 1.0 },
    { name: 'Analog-17 (5PL)', ic50: 620.0, hill: 1.32, bottom: 11.0, top: 98.8, asym: 0.42 },
  ];

  // Deterministic Box-Muller Gaussian noise for realistic replicate scatter (SD ~ 2.4%)
  let seed = 88421;
  const rand = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return (seed + 0.5) / 4294967296;
  };
  const gauss = (sd: number) => {
    const u1 = Math.max(1e-7, rand());
    const u2 = rand();
    return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2) * sd;
  };

  const points: DoseResponsePoint[] = [];
  for (const sp of specs) {
    for (const c of concsNm) {
      const meanTrue =
        sp.asym === 1
          ? eval4PL(c, sp.ic50, sp.hill, sp.bottom, sp.top, 'inhibition')
          : eval5PL(c, sp.ic50, sp.hill, sp.bottom, sp.top, sp.asym, 'inhibition');
      for (let rep = 1; rep <= 3; rep++) {
        points.push({
          compound: sp.name,
          concNm: c,
          response: Number((meanTrue + gauss(2.4)).toFixed(2)),
          replicate: `R${rep}`,
        });
      }
    }
  }

  return fitDoseResponseDataset(
    'KRAS_G12C_CellTiterGlo_DoseResponse.csv',
    points,
    selectedModel,
    'Cell Viability (%)',
  );
}
