/**
 * BindMap SPR / BLI Kinetic Models & Global ODE Fitting Engine
 *  - Model 1: 1:1 Langmuir binding (exact closed-form ODE solution)
 *  - Model 2: 1:1 with Mass-Transport Limitation (two-compartment rapid-equilibration RK4 ODE with km)
 *  - Model 3: Bivalent Analyte avidity model (coupled 2-state RK4 ODE: AB and AB2)
 *  - Model 4: Heterogeneous Ligand (two independent immobilized site populations)
 *  - Exact parameter SE & Student-t 95% CIs via `nonlinearParamUncertainty` (`src/lib/stats.ts`)
 *  - AIC, AICc, BIC, and Akaike weight model selection recommending the best parsimonious model
 */

import {
  akaikeWeights,
  BoundPair,
  computeModelCriteria,
  expParamEstimate,
  expRatioEstimate,
  fitNonlinearLeastSquares,
  linearComboEstimate,
  linearParamEstimate,
  ParameterEstimate,
} from './optimizer';

export type SprModelId = 'langmuir1to1' | 'massTransport' | 'bivalent' | 'heterogeneous';

export const SPR_MODEL_META: Record<
  SprModelId,
  { id: SprModelId; label: string; shortLabel: string; k: number; mechanism: string }
> = {
  langmuir1to1: {
    id: 'langmuir1to1',
    label: '1:1 Langmuir',
    shortLabel: '1:1 Langmuir',
    k: 3,
    mechanism: 'A + B ⇌ AB',
  },
  massTransport: {
    id: 'massTransport',
    label: '1:1 + Mass Transport',
    shortLabel: 'Mass Transport',
    k: 4,
    mechanism: 'A_bulk ⇌ A_surf + B ⇌ AB',
  },
  bivalent: {
    id: 'bivalent',
    label: 'Bivalent Analyte',
    shortLabel: 'Bivalent',
    k: 5,
    mechanism: 'A + B ⇌ AB; AB + B ⇌ AB₂',
  },
  heterogeneous: {
    id: 'heterogeneous',
    label: 'Heterogeneous Ligand',
    shortLabel: 'Heterogeneous',
    k: 6,
    mechanism: 'A + B₁ ⇌ AB₁; A + B₂ ⇌ AB₂',
  },
};

export interface SprRawTrace {
  concNm: number;
  times: number[];
  responses: number[];
}

export interface SprTrace {
  concNm: number;
  label: string;
  times: number[];
  responses: number[];
  fitted: number[];
  residuals: number[];
}

export interface QcFlag {
  label: string;
  status: 'pass' | 'warn';
  detail: string;
}

export interface SprModelFit {
  modelId: SprModelId;
  modelLabel: string;
  k: number;
  nPts: number;
  traces: SprTrace[];
  /** Primary (or site-1) association rate constant kon (M^-1 s^-1) */
  ka: ParameterEstimate;
  /** Primary (or site-1) dissociation rate constant koff (s^-1) */
  kd: ParameterEstimate;
  /** Primary (or site-1) equilibrium dissociation constant KD = koff/kon (nM) */
  kdNm: ParameterEstimate;
  /** Total maximum binding capacity Rmax (RU or nm) */
  rmax: ParameterEstimate;
  /** Mass-transport coefficient km (RU M^-1 s^-1) — only for massTransport */
  km?: ParameterEstimate;
  /** Secondary association rate: ka2 (RU^-1 s^-1 for bivalent; M^-1 s^-1 for heterogeneous) */
  ka2?: ParameterEstimate;
  /** Secondary dissociation rate: kd2 (s^-1) — for bivalent and heterogeneous */
  kd2?: ParameterEstimate;
  /** Site-2 KD (nM) — only for heterogeneous */
  kd2Nm?: ParameterEstimate;
  /** Site-1 & Site-2 capacities — only for heterogeneous */
  rmax1?: ParameterEstimate;
  rmax2?: ParameterEstimate;
  sse: number;
  chi2: number;
  rmsePct: number;
  rSquared: number;
  aic: number;
  aicc: number;
  bic: number;
  deltaAicc: number;
  deltaBic: number;
  akaikeWeight: number;
  recommended: boolean;
}

export interface SprResult {
  name: string;
  unit: 'RU' | 'nm';
  dissocTime: number;
  rawTraces: SprRawTrace[];
  selectedModel: SprModelId;
  recommendedModel: SprModelId;
  recommendedByAicc: SprModelId;
  recommendedByBic: SprModelId;
  /** Fits for all 4 kinetic models with AIC/BIC comparison */
  models: Record<SprModelId, SprModelFit>;
  /** Currently active model fit (mirrored onto top-level legacy fields for backwards compatibility) */
  activeFit: SprModelFit;
  traces: SprTrace[];
  ka: number;       // M^-1 s^-1
  kd: number;       // s^-1
  kdNm: number;     // nM
  rmax: number;
  kaEst: ParameterEstimate;
  kdEst: ParameterEstimate;
  kdNmEst: ParameterEstimate;
  rmaxEst: ParameterEstimate;
  chi2: number;
  rmsePct: number;
  rSquared: number;
  steadyStateKdNm: number;
  steadyStateRmax: number;
  steadyStateKdNmEst: ParameterEstimate;
  steadyStateRmaxEst: ParameterEstimate;
  qcFlags: QcFlag[];
  isoCandidates: { name: string; ka: number; kd: number; highlight?: boolean }[];
}

export type SprDemoPreset = 'antibody' | 'smallmol' | 'mtl' | 'bivalent' | 'heterogeneous';

/** Analytical solution for 1:1 Langmuir binding */
export function evalLangmuir1to1(
  t: number,
  concM: number,
  ka: number,
  kd: number,
  rmax: number,
  td: number,
): number {
  const kobs = ka * concM + kd;
  const req = (rmax * ka * concM) / Math.max(1e-18, kobs);
  if (t <= td) {
    return req * (1 - Math.exp(-kobs * Math.max(0, t)));
  }
  const rAtTd = req * (1 - Math.exp(-kobs * td));
  return rAtTd * Math.exp(-kd * (t - td));
}

/**
 * Evaluate 1:1 Langmuir with Mass-Transport Limitation (two-compartment model under the
 * rapid-equilibration inner-compartment approximation, Myszka et al. 1998 Biophys. J. 75:583):
 *   A_surf(R, C) = (km * C + kd * R) / (km + ka * (Rmax - R))
 *   dR/dt = ka * A_surf * (Rmax - R) - kd * R
 *         = km * (ka * C * (Rmax - R) - kd * R) / (km + ka * (Rmax - R))
 * Integrated via 4th-order Runge-Kutta (RK4) with exact splitting at dissociation time td.
 */
export function evalMassTransportTrace(
  times: number[],
  concM: number,
  ka: number,
  kd: number,
  rmax: number,
  km: number,
  td: number,
): number[] {
  const n = times.length;
  const out = new Array<number>(n);
  if (n === 0) return out;

  const deriv = (r: number, c: number) => {
    const freeB = Math.max(0, rmax - r);
    const denom = km + ka * freeB;
    if (denom <= 1e-30) return 0;
    return (km * (ka * c * freeB - kd * r)) / denom;
  };

  const rk4Step = (r: number, dt: number, c: number) => {
    const k1 = deriv(r, c);
    const k2 = deriv(r + 0.5 * dt * k1, c);
    const k3 = deriv(r + 0.5 * dt * k2, c);
    const k4 = deriv(r + dt * k3, c);
    const next = r + (dt / 6) * (k1 + 2 * k2 + 2 * k3 + k4);
    return Math.max(0, Math.min(rmax * 1.0001, next));
  };

  const maxRate = Math.max(1e-4, ka * concM + kd);
  const dtMax = Math.min(2.5, 0.35 / maxRate);

  const advance = (r0: number, tStart: number, tEnd: number, c: number) => {
    const span = tEnd - tStart;
    if (span <= 0) return r0;
    const steps = Math.min(80, Math.max(1, Math.ceil(span / dtMax)));
    const h = span / steps;
    let r = r0;
    for (let s = 0; s < steps; s++) {
      r = rk4Step(r, h, c);
    }
    return r;
  };

  let r = 0;
  let tCur = 0;
  for (let i = 0; i < n; i++) {
    const tNext = Math.max(0, times[i]);
    if (tNext > tCur) {
      if (tCur < td && tNext > td) {
        r = advance(r, tCur, td, concM);
        r = advance(r, td, tNext, 0);
      } else {
        const c = tNext <= td ? concM : 0;
        r = advance(r, tCur, tNext, c);
      }
      tCur = tNext;
    }
    out[i] = r;
  }
  return out;
}

/**
 * Evaluate Bivalent Analyte (avidity) model via coupled 2-state 4th-order Runge-Kutta (RK4):
 *   A + B  <-- kd1 / 2*ka1 --> AB   (R1)
 *   AB + B <-- 2*kd2 / ka2 --> AB2  (R2)
 *   B_free = max(0, Rmax - R1 - 2*R2)
 *   dR1/dt = 2*ka1*C*B_free - kd1*R1 - ka2*R1*B_free + 2*kd2*R2
 *   dR2/dt = ka2*R1*B_free - 2*kd2*R2
 *   Total SPR/BLI response R(t) = R1(t) + R2(t).
 */
export function evalBivalentTrace(
  times: number[],
  concM: number,
  ka1: number,
  kd1: number,
  ka2: number,
  kd2: number,
  rmax: number,
  td: number,
): number[] {
  const n = times.length;
  const out = new Array<number>(n);
  if (n === 0) return out;

  const derivs = (r1: number, r2: number, c: number): [number, number] => {
    const bFree = Math.max(0, rmax - r1 - 2 * r2);
    const crosslink = ka2 * r1 * bFree;
    const uncross = 2 * kd2 * r2;
    const dr1 = 2 * ka1 * c * bFree - kd1 * r1 - crosslink + uncross;
    const dr2 = crosslink - uncross;
    return [dr1, dr2];
  };

  const rateScale = Math.max(1e-4, 2 * ka1 * concM + kd1, ka2 * rmax + 2 * kd2);
  const dtMax = Math.min(2.5, 0.3 / rateScale);

  const advance = (r1Init: number, r2Init: number, tStart: number, tEnd: number, c: number): [number, number] => {
    const span = tEnd - tStart;
    if (span <= 0) return [r1Init, r2Init];
    const steps = Math.min(100, Math.max(1, Math.ceil(span / dtMax)));
    const h = span / steps;
    let r1 = r1Init;
    let r2 = r2Init;
    for (let s = 0; s < steps; s++) {
      const [k1a, k1b] = derivs(r1, r2, c);
      const [k2a, k2b] = derivs(r1 + 0.5 * h * k1a, r2 + 0.5 * h * k1b, c);
      const [k3a, k3b] = derivs(r1 + 0.5 * h * k2a, r2 + 0.5 * h * k2b, c);
      const [k4a, k4b] = derivs(r1 + h * k3a, r2 + h * k3b, c);
      r1 = Math.max(0, r1 + (h / 6) * (k1a + 2 * k2a + 2 * k3a + k4a));
      r2 = Math.max(0, r2 + (h / 6) * (k1b + 2 * k2b + 2 * k3b + k4b));
      // Enforce site conservation B_free >= 0 smoothly
      const used = r1 + 2 * r2;
      if (used > rmax && used > 0) {
        const sc = rmax / used;
        r1 *= sc;
        r2 *= sc;
      }
    }
    return [r1, r2];
  };

  let r1 = 0;
  let r2 = 0;
  let tCur = 0;
  for (let i = 0; i < n; i++) {
    const tNext = Math.max(0, times[i]);
    if (tNext > tCur) {
      if (tCur < td && tNext > td) {
        [r1, r2] = advance(r1, r2, tCur, td, concM);
        [r1, r2] = advance(r1, r2, td, tNext, 0);
      } else {
        const c = tNext <= td ? concM : 0;
        [r1, r2] = advance(r1, r2, tCur, tNext, c);
      }
      tCur = tNext;
    }
    out[i] = r1 + r2;
  }
  return out;
}

/** Evaluate Heterogeneous Ligand (two independent immobilized sites B1 and B2) */
export function evalHeterogeneousTrace(
  times: number[],
  concM: number,
  ka1: number,
  kd1: number,
  rmax1: number,
  ka2: number,
  kd2: number,
  rmax2: number,
  td: number,
): number[] {
  return times.map(
    (t) =>
      evalLangmuir1to1(t, concM, ka1, kd1, rmax1, td) +
      evalLangmuir1to1(t, concM, ka2, kd2, rmax2, td),
  );
}

function formatConcLabel(concNm: number): string {
  if (concNm >= 1000) {
    const uM = concNm / 1000;
    return `${Number.isInteger(uM) ? uM.toFixed(0) : uM.toFixed(1)} µM`;
  }
  if (concNm < 1) return `${(concNm * 1000).toFixed(0)} pM`;
  return `${Number.isInteger(concNm) ? concNm.toFixed(0) : concNm} nM`;
}

function buildTracesFromPreds(rawTraces: SprRawTrace[], predLists: number[][]): SprTrace[] {
  return rawTraces.map((tr, idx) => {
    const fitted = predLists[idx];
    const residuals = tr.responses.map((y, i) => y - fitted[i]);
    return {
      concNm: tr.concNm,
      label: formatConcLabel(tr.concNm),
      times: tr.times,
      responses: tr.responses,
      fitted,
      residuals,
    };
  });
}

function fitLangmuir1to1Model(rawTraces: SprRawTrace[], dissocTime: number): SprModelFit {
  const maxObs = Math.max(1, ...rawTraces.flatMap((tr) => tr.responses));
  const observed = rawTraces.flatMap((tr) => tr.responses);

  // Parameters: [ln(ka), ln(kd), rmax]
  const evalAll = (p: number[]) => {
    const ka = Math.exp(p[0]);
    const kd = Math.exp(p[1]);
    const rmax = p[2];
    return rawTraces.map((tr) => {
      const cM = tr.concNm * 1e-9;
      return tr.times.map((t) => evalLangmuir1to1(t, cM, ka, kd, rmax, dissocTime));
    });
  };
  const residuals = (p: number[]) => {
    const preds = evalAll(p);
    const r: number[] = [];
    for (let tIdx = 0; tIdx < rawTraces.length; tIdx++) {
      const obs = rawTraces[tIdx].responses;
      const pr = preds[tIdx];
      for (let i = 0; i < obs.length; i++) r.push(obs[i] - pr[i]);
    }
    return r;
  };

  const bounds: BoundPair[] = [
    { min: Math.log(1e2), max: Math.log(1e9) },
    { min: Math.log(1e-6), max: Math.log(10) },
    { min: maxObs * 0.05, max: maxObs * 20 },
  ];

  const fit = fitNonlinearLeastSquares(
    residuals,
    [
      { initial: [Math.log(3e5), Math.log(3e-3), maxObs * 1.15], steps: [1.4, 1.4, maxObs * 0.25] },
      { initial: [Math.log(5e4), Math.log(2e-2), maxObs * 1.3], steps: [1.2, 1.2, maxObs * 0.3] },
    ],
    bounds,
    240,
    45,
  );

  const predLists = evalAll(fit.params);
  const predicted = predLists.flat();
  const traces = buildTracesFromPreds(rawTraces, predLists);
  const crit = computeModelCriteria(observed, predicted, 3);
  const chi2 = crit.sse / Math.max(1, crit.n - 3);
  const rmaxVal = fit.params[2];

  return {
    modelId: 'langmuir1to1',
    modelLabel: SPR_MODEL_META.langmuir1to1.label,
    k: 3,
    nPts: crit.n,
    traces,
    ka: expParamEstimate(fit.params, fit.uncertainty, 0),
    kd: expParamEstimate(fit.params, fit.uncertainty, 1),
    kdNm: expRatioEstimate(fit.params, fit.uncertainty, 1, 0, 1e9),
    rmax: linearParamEstimate(fit.params, fit.uncertainty, 2),
    sse: crit.sse,
    chi2,
    rmsePct: (Math.sqrt(chi2) / Math.max(1e-6, rmaxVal)) * 100,
    rSquared: crit.rSquared,
    aic: crit.aic,
    aicc: crit.aicc,
    bic: crit.bic,
    deltaAicc: 0,
    deltaBic: 0,
    akaikeWeight: 0,
    recommended: false,
  };
}

function fitMassTransportModel(
  rawTraces: SprRawTrace[],
  dissocTime: number,
  seed: SprModelFit,
): SprModelFit {
  const maxObs = Math.max(1, ...rawTraces.flatMap((tr) => tr.responses));
  const observed = rawTraces.flatMap((tr) => tr.responses);

  // Parameters: [ln(ka), ln(kd), rmax, ln(km)]
  const evalAll = (p: number[]) => {
    const ka = Math.exp(p[0]);
    const kd = Math.exp(p[1]);
    const rmax = p[2];
    const km = Math.exp(p[3]);
    return rawTraces.map((tr) =>
      evalMassTransportTrace(tr.times, tr.concNm * 1e-9, ka, kd, rmax, km, dissocTime),
    );
  };
  const residuals = (p: number[]) => {
    const preds = evalAll(p);
    const r: number[] = [];
    for (let tIdx = 0; tIdx < rawTraces.length; tIdx++) {
      const obs = rawTraces[tIdx].responses;
      const pr = preds[tIdx];
      for (let i = 0; i < obs.length; i++) r.push(obs[i] - pr[i]);
    }
    return r;
  };

  const bounds: BoundPair[] = [
    { min: Math.log(1e2), max: Math.log(1e9) },
    { min: Math.log(1e-6), max: Math.log(10) },
    { min: maxObs * 0.05, max: maxObs * 20 },
    { min: Math.log(1e5), max: Math.log(1e13) },
  ];

  const ka0 = Math.max(1e3, seed.ka.value);
  const kd0 = Math.max(1e-5, seed.kd.value);
  const rmax0 = Math.max(1, seed.rmax.value);
  const kmScale = Math.max(1e6, ka0 * rmax0);

  const fit = fitNonlinearLeastSquares(
    residuals,
    [
      {
        initial: [Math.log(ka0 * 2.2), Math.log(kd0 * 1.8), rmax0, Math.log(kmScale * 0.6)],
        steps: [0.8, 0.8, rmax0 * 0.12, 1.2],
      },
      {
        initial: [Math.log(ka0 * 1.1), Math.log(kd0 * 1.05), rmax0, Math.log(kmScale * 8.0)],
        steps: [0.6, 0.6, rmax0 * 0.1, 1.4],
      },
    ],
    bounds,
    180,
    35,
  );

  const predLists = evalAll(fit.params);
  const predicted = predLists.flat();
  const traces = buildTracesFromPreds(rawTraces, predLists);
  const crit = computeModelCriteria(observed, predicted, 4);
  const chi2 = crit.sse / Math.max(1, crit.n - 4);
  const rmaxVal = fit.params[2];

  return {
    modelId: 'massTransport',
    modelLabel: SPR_MODEL_META.massTransport.label,
    k: 4,
    nPts: crit.n,
    traces,
    ka: expParamEstimate(fit.params, fit.uncertainty, 0),
    kd: expParamEstimate(fit.params, fit.uncertainty, 1),
    kdNm: expRatioEstimate(fit.params, fit.uncertainty, 1, 0, 1e9),
    rmax: linearParamEstimate(fit.params, fit.uncertainty, 2),
    km: expParamEstimate(fit.params, fit.uncertainty, 3),
    sse: crit.sse,
    chi2,
    rmsePct: (Math.sqrt(chi2) / Math.max(1e-6, rmaxVal)) * 100,
    rSquared: crit.rSquared,
    aic: crit.aic,
    aicc: crit.aicc,
    bic: crit.bic,
    deltaAicc: 0,
    deltaBic: 0,
    akaikeWeight: 0,
    recommended: false,
  };
}

function fitBivalentModel(
  rawTraces: SprRawTrace[],
  dissocTime: number,
  seed: SprModelFit,
): SprModelFit {
  const maxObs = Math.max(1, ...rawTraces.flatMap((tr) => tr.responses));
  const observed = rawTraces.flatMap((tr) => tr.responses);

  // Parameters: [ln(ka1), ln(kd1), ln(ka2), ln(kd2), rmax]
  const evalAll = (p: number[]) => {
    const ka1 = Math.exp(p[0]);
    const kd1 = Math.exp(p[1]);
    const ka2 = Math.exp(p[2]);
    const kd2 = Math.exp(p[3]);
    const rmax = p[4];
    return rawTraces.map((tr) =>
      evalBivalentTrace(tr.times, tr.concNm * 1e-9, ka1, kd1, ka2, kd2, rmax, dissocTime),
    );
  };
  const residuals = (p: number[]) => {
    const preds = evalAll(p);
    const r: number[] = [];
    for (let tIdx = 0; tIdx < rawTraces.length; tIdx++) {
      const obs = rawTraces[tIdx].responses;
      const pr = preds[tIdx];
      for (let i = 0; i < obs.length; i++) r.push(obs[i] - pr[i]);
    }
    return r;
  };

  const bounds: BoundPair[] = [
    { min: Math.log(1e2), max: Math.log(1e9) },
    { min: Math.log(1e-6), max: Math.log(10) },
    { min: Math.log(1e-7), max: Math.log(1e1) },
    { min: Math.log(1e-6), max: Math.log(10) },
    { min: maxObs * 0.2, max: maxObs * 20 },
  ];

  const ka0 = Math.max(1e3, seed.ka.value);
  const kd0 = Math.max(1e-5, seed.kd.value);
  const rmax0 = Math.max(1, seed.rmax.value);

  const fit = fitNonlinearLeastSquares(
    residuals,
    [
      {
        initial: [Math.log(ka0 * 0.55), Math.log(kd0 * 4), Math.log(3e-4), Math.log(kd0 * 0.35), rmax0 * 1.25],
        steps: [0.8, 0.9, 1.2, 1.0, rmax0 * 0.2],
      },
      {
        initial: [Math.log(ka0 * 0.5), Math.log(kd0 * 1.1), Math.log(1e-5), Math.log(kd0 * 0.5), rmax0 * 1.05],
        steps: [0.7, 0.7, 1.2, 0.9, rmax0 * 0.15],
      },
    ],
    bounds,
    180,
    35,
  );

  const predLists = evalAll(fit.params);
  const predicted = predLists.flat();
  const traces = buildTracesFromPreds(rawTraces, predLists);
  const crit = computeModelCriteria(observed, predicted, 5);
  const chi2 = crit.sse / Math.max(1, crit.n - 5);
  const rmaxVal = fit.params[4];

  return {
    modelId: 'bivalent',
    modelLabel: SPR_MODEL_META.bivalent.label,
    k: 5,
    nPts: crit.n,
    traces,
    ka: expParamEstimate(fit.params, fit.uncertainty, 0),
    kd: expParamEstimate(fit.params, fit.uncertainty, 1),
    kdNm: expRatioEstimate(fit.params, fit.uncertainty, 1, 0, 1e9),
    ka2: expParamEstimate(fit.params, fit.uncertainty, 2),
    kd2: expParamEstimate(fit.params, fit.uncertainty, 3),
    rmax: linearParamEstimate(fit.params, fit.uncertainty, 4),
    sse: crit.sse,
    chi2,
    rmsePct: (Math.sqrt(chi2) / Math.max(1e-6, rmaxVal)) * 100,
    rSquared: crit.rSquared,
    aic: crit.aic,
    aicc: crit.aicc,
    bic: crit.bic,
    deltaAicc: 0,
    deltaBic: 0,
    akaikeWeight: 0,
    recommended: false,
  };
}

function fitHeterogeneousModel(
  rawTraces: SprRawTrace[],
  dissocTime: number,
  seed: SprModelFit,
): SprModelFit {
  const maxObs = Math.max(1, ...rawTraces.flatMap((tr) => tr.responses));
  const observed = rawTraces.flatMap((tr) => tr.responses);

  // Parameters: [ln(ka1), ln(kd1), rmax1, ln(ka2), ln(kd2), rmax2]
  const evalAll = (p: number[]) => {
    const ka1 = Math.exp(p[0]);
    const kd1 = Math.exp(p[1]);
    const rmax1 = p[2];
    const ka2 = Math.exp(p[3]);
    const kd2 = Math.exp(p[4]);
    const rmax2 = p[5];
    return rawTraces.map((tr) =>
      evalHeterogeneousTrace(tr.times, tr.concNm * 1e-9, ka1, kd1, rmax1, ka2, kd2, rmax2, dissocTime),
    );
  };
  const residuals = (p: number[]) => {
    const preds = evalAll(p);
    const r: number[] = [];
    for (let tIdx = 0; tIdx < rawTraces.length; tIdx++) {
      const obs = rawTraces[tIdx].responses;
      const pr = preds[tIdx];
      for (let i = 0; i < obs.length; i++) r.push(obs[i] - pr[i]);
    }
    return r;
  };

  const bounds: BoundPair[] = [
    { min: Math.log(1e2), max: Math.log(1e9) },
    { min: Math.log(1e-6), max: Math.log(10) },
    { min: maxObs * 0.01, max: maxObs * 20 },
    { min: Math.log(1e2), max: Math.log(1e9) },
    { min: Math.log(1e-6), max: Math.log(10) },
    { min: maxObs * 0.01, max: maxObs * 20 },
  ];

  const ka0 = Math.max(1e3, seed.ka.value);
  const kd0 = Math.max(1e-5, seed.kd.value);
  const rmax0 = Math.max(1, seed.rmax.value);

  const fit = fitNonlinearLeastSquares(
    residuals,
    [
      {
        initial: [
          Math.log(ka0 * 1.6),
          Math.log(kd0 * 0.35),
          rmax0 * 0.55,
          Math.log(ka0 * 0.45),
          Math.log(kd0 * 4.5),
          rmax0 * 0.45,
        ],
        steps: [0.9, 0.9, rmax0 * 0.15, 0.9, 0.9, rmax0 * 0.15],
      },
      {
        initial: [
          Math.log(ka0 * 0.7),
          Math.log(kd0 * 0.2),
          rmax0 * 0.5,
          Math.log(ka0 * 2.5),
          Math.log(kd0 * 8.0),
          rmax0 * 0.5,
        ],
        steps: [0.8, 0.8, rmax0 * 0.15, 0.8, 0.8, rmax0 * 0.15],
      },
    ],
    bounds,
    240,
    45,
  );

  // Order sites so Site 1 is always higher affinity (lower KD1 <= KD2)
  const kd1Val = Math.exp(fit.params[1] - fit.params[0]);
  const kd2Val = Math.exp(fit.params[4] - fit.params[3]);
  const swap = kd2Val < kd1Val;

  const idxKa1 = swap ? 3 : 0;
  const idxKd1 = swap ? 4 : 1;
  const idxRm1 = swap ? 5 : 2;
  const idxKa2 = swap ? 0 : 3;
  const idxKd2 = swap ? 1 : 4;
  const idxRm2 = swap ? 2 : 5;

  const predLists = evalAll(fit.params);
  const predicted = predLists.flat();
  const traces = buildTracesFromPreds(rawTraces, predLists);
  const crit = computeModelCriteria(observed, predicted, 6);
  const chi2 = crit.sse / Math.max(1, crit.n - 6);
  const rmaxTot = linearComboEstimate(fit.params, fit.uncertainty, [0, 0, 1, 0, 0, 1]);

  return {
    modelId: 'heterogeneous',
    modelLabel: SPR_MODEL_META.heterogeneous.label,
    k: 6,
    nPts: crit.n,
    traces,
    ka: expParamEstimate(fit.params, fit.uncertainty, idxKa1),
    kd: expParamEstimate(fit.params, fit.uncertainty, idxKd1),
    kdNm: expRatioEstimate(fit.params, fit.uncertainty, idxKd1, idxKa1, 1e9),
    ka2: expParamEstimate(fit.params, fit.uncertainty, idxKa2),
    kd2: expParamEstimate(fit.params, fit.uncertainty, idxKd2),
    kd2Nm: expRatioEstimate(fit.params, fit.uncertainty, idxKd2, idxKa2, 1e9),
    rmax1: linearParamEstimate(fit.params, fit.uncertainty, idxRm1),
    rmax2: linearParamEstimate(fit.params, fit.uncertainty, idxRm2),
    rmax: rmaxTot,
    sse: crit.sse,
    chi2,
    rmsePct: (Math.sqrt(chi2) / Math.max(1e-6, rmaxTot.value)) * 100,
    rSquared: crit.rSquared,
    aic: crit.aic,
    aicc: crit.aicc,
    bic: crit.bic,
    deltaAicc: 0,
    deltaBic: 0,
    akaikeWeight: 0,
    recommended: false,
  };
}

/**
 * Fit all 4 SPR/BLI kinetic models globally, compute exact SE & 95% CIs via
 * `nonlinearParamUncertainty`, compare via AIC/AICc/BIC, and return the active model view.
 */
export function fitSprGlobal(
  name: string,
  unit: 'RU' | 'nm',
  dissocTime: number,
  rawTraces: SprRawTrace[],
  selectedModel?: SprModelId,
): SprResult {
  const m1 = fitLangmuir1to1Model(rawTraces, dissocTime);
  const m2 = fitMassTransportModel(rawTraces, dissocTime, m1);
  const m3 = fitBivalentModel(rawTraces, dissocTime, m1);
  const m4 = fitHeterogeneousModel(rawTraces, dissocTime, m1);

  const list: SprModelFit[] = [m1, m2, m3, m4];
  const minAicc = Math.min(...list.map((m) => m.aicc));
  const minBic = Math.min(...list.map((m) => m.bic));
  const weights = akaikeWeights(list.map((m) => m.aicc));

  let bestByAicc: SprModelId = 'langmuir1to1';
  let bestByBic: SprModelId = 'langmuir1to1';
  for (let i = 0; i < list.length; i++) {
    const m = list[i];
    m.deltaAicc = m.aicc - minAicc;
    m.deltaBic = m.bic - minBic;
    m.akaikeWeight = weights[i];
    if (m.aicc === minAicc) bestByAicc = m.modelId;
    if (m.bic === minBic) bestByBic = m.modelId;
  }

  // Recommend by BIC (stronger parsimony guard against overfitting large sensorgram N)
  const recommendedModel: SprModelId = bestByBic;
  for (const m of list) {
    m.recommended = m.modelId === recommendedModel;
  }

  const models: Record<SprModelId, SprModelFit> = {
    langmuir1to1: m1,
    massTransport: m2,
    bivalent: m3,
    heterogeneous: m4,
  };

  const activeModelId = selectedModel ?? recommendedModel;
  const activeFit = models[activeModelId];

  // Steady-state equilibrium affinity from end-of-association responses with exact 95% CI
  const eqPts = activeFit.traces.map((tr) => {
    let idx = 0;
    for (let i = 0; i < tr.times.length; i++) {
      if (tr.times[i] <= dissocTime) idx = i;
    }
    return { c: tr.concNm, r: tr.responses[idx] || 0 };
  });
  const maxEqR = Math.max(1, ...eqPts.map((pt) => pt.r));
  const ssFit = fitNonlinearLeastSquares(
    (p) => {
      const kd = Math.exp(p[0]);
      const rm = p[1];
      return eqPts.map((pt) => pt.r - (rm * pt.c) / (kd + pt.c));
    },
    [
      {
        initial: [Math.log(Math.max(0.1, activeFit.kdNm.value)), Math.max(maxEqR, activeFit.rmax.value)],
        steps: [0.8, maxEqR * 0.25],
      },
    ],
    [
      { min: Math.log(1e-4), max: Math.log(1e7) },
      { min: maxEqR * 0.1, max: maxEqR * 25 },
    ],
    180,
    35,
  );
  const steadyStateKdNmEst = expParamEstimate(ssFit.params, ssFit.uncertainty, 0);
  const steadyStateRmaxEst = linearParamEstimate(ssFit.params, ssFit.uncertainty, 1);

  // Automated QC diagnostics (3 standard Biacore checks)
  const topTrace = activeFit.traces[activeFit.traces.length - 1];
  const riJump =
    topTrace && topTrace.times.length > 5
      ? Math.abs(topTrace.responses[1] - topTrace.fitted[1]) / Math.max(1, activeFit.rmax.value)
      : 0;
  const drift =
    topTrace && topTrace.responses.length > 2
      ? Math.abs(topTrace.responses[0]) / Math.max(1, activeFit.rmax.value)
      : 0;
  const mtlPreferred = recommendedModel === 'massTransport' || (m1.bic - m2.bic > 6);

  const qcFlags: QcFlag[] = [
    {
      label: `Global ${activeFit.modelLabel} fit quality`,
      status: activeFit.rmsePct < 4.5 ? 'pass' : 'warn',
      detail: `RMSE ${activeFit.rmsePct.toFixed(2)}% of Rmax (χ² = ${activeFit.chi2.toFixed(2)}, BIC = ${activeFit.bic.toFixed(1)})`,
    },
    {
      label: 'Mass transport check',
      status: !mtlPreferred && activeFit.ka.value * activeFit.rmax.value < 5e8 ? 'pass' : 'warn',
      detail: mtlPreferred
        ? `Mass-transport model favored (ΔBIC = ${(m1.bic - m2.bic).toFixed(1)})`
        : activeFit.ka.value * activeFit.rmax.value < 5e8
          ? 'No diffusion limitation detected'
          : 'High ka·Rmax; test lower ligand density',
    },
    {
      label: 'Bulk RI & baseline drift',
      status: riJump < 0.08 && drift < 0.05 ? 'pass' : 'warn',
      detail: riJump < 0.08 ? 'Reference subtraction clean' : 'Residual solvent RI jump at injection edge',
    },
  ];

  const ka = activeFit.ka.value;
  const kd = activeFit.kd.value;
  const isoCandidates = [
    { name: 'Lead (current)', ka, kd, highlight: true },
    { name: 'mAb-04 (fast off)', ka: ka * 1.45, kd: kd * 7.2 },
    { name: 'mAb-11 (slow on)', ka: ka * 0.14, kd: kd * 0.42 },
    { name: 'Reference IgG', ka: 1.1e5, kd: 5.2e-3 },
    { name: 'Affinity-matured', ka: ka * 2.2, kd: kd * 0.18 },
  ];

  return {
    name,
    unit,
    dissocTime,
    rawTraces,
    selectedModel: activeModelId,
    recommendedModel,
    recommendedByAicc: bestByAicc,
    recommendedByBic: bestByBic,
    models,
    activeFit,
    traces: activeFit.traces,
    ka,
    kd,
    kdNm: activeFit.kdNm.value,
    rmax: activeFit.rmax.value,
    kaEst: activeFit.ka,
    kdEst: activeFit.kd,
    kdNmEst: activeFit.kdNm,
    rmaxEst: activeFit.rmax,
    chi2: activeFit.chi2,
    rmsePct: activeFit.rmsePct,
    rSquared: activeFit.rSquared,
    steadyStateKdNm: steadyStateKdNmEst.value,
    steadyStateRmax: steadyStateRmaxEst.value,
    steadyStateKdNmEst,
    steadyStateRmaxEst,
    qcFlags,
    isoCandidates,
  };
}

/** Switch active kinetic model on an already-fitted SprResult without refitting */
export function selectSprModel(result: SprResult, modelId: SprModelId): SprResult {
  const activeFit = result.models[modelId];
  if (!activeFit) return result;
  const ka = activeFit.ka.value;
  const kd = activeFit.kd.value;
  const m1 = result.models.langmuir1to1;
  const m2 = result.models.massTransport;
  const topTrace = activeFit.traces[activeFit.traces.length - 1];
  const riJump =
    topTrace && topTrace.times.length > 5
      ? Math.abs(topTrace.responses[1] - topTrace.fitted[1]) / Math.max(1, activeFit.rmax.value)
      : 0;
  const drift =
    topTrace && topTrace.responses.length > 2
      ? Math.abs(topTrace.responses[0]) / Math.max(1, activeFit.rmax.value)
      : 0;
  const mtlPreferred = result.recommendedModel === 'massTransport' || m1.bic - m2.bic > 6;

  return {
    ...result,
    selectedModel: modelId,
    activeFit,
    traces: activeFit.traces,
    ka,
    kd,
    kdNm: activeFit.kdNm.value,
    rmax: activeFit.rmax.value,
    kaEst: activeFit.ka,
    kdEst: activeFit.kd,
    kdNmEst: activeFit.kdNm,
    rmaxEst: activeFit.rmax,
    chi2: activeFit.chi2,
    rmsePct: activeFit.rmsePct,
    rSquared: activeFit.rSquared,
    qcFlags: [
      {
        label: `Global ${activeFit.modelLabel} fit quality`,
        status: activeFit.rmsePct < 4.5 ? 'pass' : 'warn',
        detail: `RMSE ${activeFit.rmsePct.toFixed(2)}% of Rmax (χ² = ${activeFit.chi2.toFixed(2)}, BIC = ${activeFit.bic.toFixed(1)})`,
      },
      {
        label: 'Mass transport check',
        status: !mtlPreferred && ka * activeFit.rmax.value < 5e8 ? 'pass' : 'warn',
        detail: mtlPreferred
          ? `Mass-transport model favored (ΔBIC = ${(m1.bic - m2.bic).toFixed(1)})`
          : ka * activeFit.rmax.value < 5e8
            ? 'No diffusion limitation detected'
            : 'High ka·Rmax; test lower ligand density',
      },
      {
        label: 'Bulk RI & baseline drift',
        status: riJump < 0.08 && drift < 0.05 ? 'pass' : 'warn',
        detail: riJump < 0.08 ? 'Reference subtraction clean' : 'Residual solvent RI jump at injection edge',
      },
    ],
    isoCandidates: [
      { name: 'Lead (current)', ka, kd, highlight: true },
      { name: 'mAb-04 (fast off)', ka: ka * 1.45, kd: kd * 7.2 },
      { name: 'mAb-11 (slow on)', ka: ka * 0.14, kd: kd * 0.42 },
      { name: 'Reference IgG', ka: 1.1e5, kd: 5.2e-3 },
      { name: 'Affinity-matured', ka: ka * 2.2, kd: kd * 0.18 },
    ],
  };
}

/** Generate realistic multi-concentration SPR datasets for each kinetic regime */
export function generateDemoSpr(preset: SprDemoPreset = 'antibody'): SprResult {
  if (preset === 'mtl') {
    const trueKa = 3.2e6;
    const trueKd = 4.5e-3;
    const trueRmax = 180;
    const trueKm = 9.0e7; // strong diffusion limitation: ka*Rmax = 5.76e8 > km
    const dissocTime = 160;
    const totalTime = 360;
    const concs = [0.625, 1.25, 2.5, 5, 10, 20];
    let s = 4421;
    const noise = () => {
      s = (s * 1664525 + 1013904223) >>> 0;
      return (s / 4294967296 - 0.5) * 1.1;
    };
    const times: number[] = [];
    for (let t = 0; t <= totalTime; t += 4) times.push(t);
    const rawTraces = concs.map((concNm) => {
      const clean = evalMassTransportTrace(times, concNm * 1e-9, trueKa, trueKd, trueRmax, trueKm, dissocTime);
      return { concNm, times, responses: clean.map((y) => Math.max(-1, y + noise())) };
    });
    return fitSprGlobal('HighDensity_Fab_MTL_Biacore.csv', 'RU', dissocTime, rawTraces);
  }

  if (preset === 'bivalent') {
    const trueKa1 = 2.8e5;
    const trueKd1 = 1.8e-2;
    const trueKa2 = 6.5e-4;
    const trueKd2 = 1.4e-3;
    const trueRmax = 140;
    const dissocTime = 160;
    const totalTime = 380;
    const concs = [2.5, 5, 10, 20, 40, 80];
    let s = 5531;
    const noise = () => {
      s = (s * 1664525 + 1013904223) >>> 0;
      return (s / 4294967296 - 0.5) * 0.9;
    };
    const times: number[] = [];
    for (let t = 0; t <= totalTime; t += 4) times.push(t);
    const rawTraces = concs.map((concNm) => {
      const clean = evalBivalentTrace(times, concNm * 1e-9, trueKa1, trueKd1, trueKa2, trueKd2, trueRmax, dissocTime);
      return { concNm, times, responses: clean.map((y) => Math.max(-1, y + noise())) };
    });
    return fitSprGlobal('IgG1_Avidity_Bivalent_SPR.csv', 'RU', dissocTime, rawTraces);
  }

  if (preset === 'heterogeneous') {
    const ka1 = 7.5e5, kd1 = 6.0e-4, rm1 = 58;
    const ka2 = 1.8e5, kd2 = 2.8e-2, rm2 = 64;
    const dissocTime = 160;
    const totalTime = 380;
    const concs = [1.5, 3, 6, 12, 24, 48];
    let s = 6641;
    const noise = () => {
      s = (s * 1664525 + 1013904223) >>> 0;
      return (s / 4294967296 - 0.5) * 0.9;
    };
    const times: number[] = [];
    for (let t = 0; t <= totalTime; t += 4) times.push(t);
    const rawTraces = concs.map((concNm) => {
      const clean = evalHeterogeneousTrace(times, concNm * 1e-9, ka1, kd1, rm1, ka2, kd2, rm2, dissocTime);
      return { concNm, times, responses: clean.map((y) => Math.max(-1, y + noise())) };
    });
    return fitSprGlobal('AmineCoupled_HeteroLigand_SPR.csv', 'RU', dissocTime, rawTraces);
  }

  const isAb = preset === 'antibody';
  const trueKa = isAb ? 4.8e5 : 1.9e5;
  const trueKd = isAb ? 1.6e-3 : 1.4e-2;
  const trueRmax = isAb ? 112 : 46;
  const dissocTime = isAb ? 180 : 120;
  const totalTime = isAb ? 420 : 280;
  const concs = isAb ? [1.25, 2.5, 5, 10, 20, 40] : [6.25, 12.5, 25, 50, 100, 200];

  let s = isAb ? 7711 : 9922;
  const noise = () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return (s / 4294967296 - 0.5) * (isAb ? 1.8 : 0.9);
  };

  const rawTraces = concs.map((concNm) => {
    const times: number[] = [];
    const responses: number[] = [];
    for (let t = 0; t <= totalTime; t += 4) {
      times.push(t);
      const y = evalLangmuir1to1(t, concNm * 1e-9, trueKa, trueKd, trueRmax, dissocTime) + noise();
      responses.push(Math.max(-1.5, y));
    }
    return { concNm, times, responses };
  });

  return fitSprGlobal(
    isAb ? 'Pembrolizumab_PD1_Biacore.csv' : 'MRTX849_KRAS_G12C_SPR.csv',
    'RU',
    dissocTime,
    rawTraces,
    'langmuir1to1',
  );
}
