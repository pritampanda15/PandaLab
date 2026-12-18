/**
 * BiophysMap Dynamic Light Scattering (DLS) Analysis Engine
 *  - Parses autocorrelation g2(tau) - 1 CSV/TXT (or raw g2(tau), auto-detected)
 *    and precomputed intensity size-distribution tables (diameter_nm, intensity_pct)
 *  - ISO 22412:2017 cumulants analysis: weighted quadratic fit of 0.5*ln(g2(tau)-1) vs tau
 *    yielding intercept beta, mean decay rate Gamma_bar, Z-average hydrodynamic diameter d_Z
 *    via Stokes–Einstein, and Polydispersity Index PDI = mu2 / Gamma_bar^2
 *  - CONTIN-style Tikhonov second-difference regularized NNLS inversion (via Lawson–Hanson NNLS)
 *    for multi-modal intensity size distributions
 *  - Volume (I / d^3) and Number (I / d^6) conversions under the Rayleigh / small-sphere
 *    Rayleigh–Gans approximation (explicitly documented; Mie theory requires particle n, k)
 */

import { mulberry32, randn, tikhonovNnls, weightedPolyFit } from './math';

export const K_BOLTZMANN = 1.380649e-23; // J K^-1

export type DlsPresetId = 'monodisperse_mab' | 'bimodal_agg' | 'lnp_vesicle';
export type DlsDistributionMode = 'intensity' | 'volume' | 'number' | 'overlay';

export interface DlsPhysicalParams {
  tempC: number;
  /** Solvent dynamic viscosity in mPa·s (cP). Water at 25 °C = 0.890 mPa·s */
  viscosityMpaS: number;
  /** Solvent refractive index n (water at 633 nm = 1.330) */
  refractiveIndex: number;
  /** Laser vacuum wavelength in nm (e.g. 632.8 nm He–Ne or 532 nm) */
  wavelengthNm: number;
  /** Scattering angle in degrees (e.g. 173° backscatter or 90°) */
  angleDeg: number;
  /** ISO 22412 cumulants decay cutoff fraction of intercept (default 0.10 = 10%) */
  cumulantCutoff: number;
  /** Tikhonov L2 smoothness regularization weight alpha for CONTIN-style NNLS */
  regAlpha: number;
}

export interface DlsRawInput {
  name: string;
  inputMode: 'correlogram' | 'size_distribution';
  isSimulated: boolean;
  /** Lag times in microseconds (present when inputMode === 'correlogram') */
  delayUs?: number[];
  /** Measured g2(tau) - 1 (present when inputMode === 'correlogram') */
  g2Minus1?: number[];
  /** Diameter bins in nm (present when inputMode === 'size_distribution') */
  diameterNm?: number[];
  /** Intensity distribution % (present when inputMode === 'size_distribution') */
  intensityPct?: number[];
}

export interface DlsCumulantsResult {
  interceptBeta: number;
  gammaBarS: number;
  gammaBarSe: number;
  mu2S2: number;
  diffusionCoeffM2S: number;
  zAvgNm: number;
  zAvgSeNm: number;
  pdi: number;
  rSquared: number;
  cutoffTauUs: number;
  pointsUsed: number;
  /** Cumulants fitted g2(tau) - 1 (null outside valid cumulant window beyond cutoff) */
  fittedG2Minus1: (number | null)[];
}

export interface DlsPeakSummary {
  label: string;
  diameterNm: number;
  intensityPct: number;
  volumePct: number;
  numberPct: number;
  widthNm: number;
}

export interface DlsAnalysisResult {
  name: string;
  inputMode: 'correlogram' | 'size_distribution';
  isSimulated: boolean;
  /** Scattering vector magnitude q in m^-1 */
  qM: number;
  delayUs: number[];
  g2Minus1: number[];
  cumulants: DlsCumulantsResult;
  /** CONTIN-style NNLS reconstructed g2(tau) - 1 */
  nnlsFittedG2Minus1: number[];
  nnlsResiduals: number[];
  nnlsRSquared: number;
  /** Logarithmically spaced diameter grid (nm) */
  diameterNm: number[];
  intensityPct: number[];
  volumePct: number[];
  numberPct: number[];
  peaks: DlsPeakSummary[];
  /** Explicit scientific assumption note for volume/number conversion */
  conversionAssumption: string;
}

export const DLS_RAYLEIGH_GANS_NOTE =
  'Volume (∝ I / d³) and number (∝ I / d⁶) distributions are computed under the Rayleigh / small-sphere Rayleigh–Gans approximation (isotropic homogeneous spheres, form factor P(q) ≈ 1, valid for d ≪ λ/10; exact Mie conversion for larger particles requires particle refractive index and absorption).';

/** Empirical Vogel–Fulcher–Tammann dynamic viscosity of pure water in mPa·s (accurate <0.5% over 5–80 °C). */
export function waterViscosityMpaS(tempC: number): number {
  const tk = Math.max(273.2, Math.min(370, tempC + 273.15));
  return Number((0.02414 * Math.pow(10, 247.8 / (tk - 140))).toFixed(4));
}

/** Scattering vector magnitude q = (4 * pi * n / lambda) * sin(theta / 2), in m^-1. */
export function computeScatteringVector(
  refractiveIndex: number,
  wavelengthNm: number,
  angleDeg: number,
): number {
  const lamM = Math.max(1e-9, wavelengthNm * 1e-9);
  const halfRad = ((angleDeg * Math.PI) / 180) / 2;
  return ((4 * Math.PI * refractiveIndex) / lamM) * Math.sin(halfRad);
}

/** Stokes–Einstein translational diffusion coefficient D (m^2 s^-1) from diameter (nm). */
export function stokesEinsteinDiffusion(diameterNm: number, tempC: number, viscosityMpaS: number): number {
  const tk = tempC + 273.15;
  const eta = Math.max(1e-6, viscosityMpaS * 1e-3);
  const dM = Math.max(1e-12, diameterNm * 1e-9);
  return (K_BOLTZMANN * tk) / (3 * Math.PI * eta * dM);
}

/** Hydrodynamic diameter d_H (nm) from translational diffusion coefficient D (m^2 s^-1). */
export function diameterFromDiffusion(diffusionM2S: number, tempC: number, viscosityMpaS: number): number {
  const tk = tempC + 273.15;
  const eta = Math.max(1e-6, viscosityMpaS * 1e-3);
  if (!(diffusionM2S > 0)) return NaN;
  return ((K_BOLTZMANN * tk) / (3 * Math.PI * eta * diffusionM2S)) * 1e9;
}

/**
 * ISO 22412:2017 Cumulants analysis:
 * Weighted quadratic fit of 0.5 * ln(g2(tau) - 1) = c0 - Gamma_bar * tau + (mu2 / 2) * tau^2
 * with statistical weights w_i = (g2(tau_i) - 1)^2 restricted to the upper decay window.
 */
export function fitIso22412Cumulants(
  delayUs: number[],
  g2Minus1: number[],
  params: DlsPhysicalParams,
): DlsCumulantsResult {
  const q = computeScatteringVector(params.refractiveIndex, params.wavelengthNm, params.angleDeg);
  const n = Math.min(delayUs.length, g2Minus1.length);

  // Estimate initial intercept amplitude from earliest positive lags
  const earlyPos = g2Minus1.slice(0, Math.min(5, n)).filter((v) => v > 0);
  const yMax = earlyPos.length > 0 ? Math.max(...earlyPos) : Math.max(...g2Minus1, 0.5);
  const cutoffFrac = Math.max(0.02, Math.min(0.5, params.cumulantCutoff));
  const threshold = Math.max(1e-4, yMax * cutoffFrac);

  // Contiguous upper-decay region up to cutoff per ISO 22412
  const fitIdx: number[] = [];
  for (let i = 0; i < n; i++) {
    const y = g2Minus1[i];
    if (y >= threshold) {
      fitIdx.push(i);
    } else if (fitIdx.length >= 6) {
      break;
    }
  }
  // Fallback if fewer than 6 points exceeded threshold
  if (fitIdx.length < 6) {
    fitIdx.length = 0;
    for (let i = 0; i < n && fitIdx.length < Math.min(12, n); i++) {
      if (g2Minus1[i] > 1e-4) fitIdx.push(i);
    }
  }

  const tauS = fitIdx.map((i) => delayUs[i] * 1e-6);
  const lnG1 = fitIdx.map((i) => 0.5 * Math.log(g2Minus1[i]));
  const weights = fitIdx.map((i) => g2Minus1[i] * g2Minus1[i]);

  const poly = weightedPolyFit(tauS, lnG1, weights, 2);
  const [c0, c1, c2] = poly.coeffs;

  const interceptBeta = Math.max(0.05, Math.min(1.5, Math.exp(2 * c0)));
  const gammaBarS = Math.max(1e-3, -c1);
  const gammaBarSe = Number.isFinite(poly.se[1]) ? poly.se[1] : NaN;
  const mu2S2 = Math.max(0, 2 * c2);
  const pdi = Math.min(2.0, mu2S2 / (gammaBarS * gammaBarS));
  const diffusionCoeffM2S = gammaBarS / (q * q);
  const zAvgNm = diameterFromDiffusion(diffusionCoeffM2S, params.tempC, params.viscosityMpaS);
  const zAvgSeNm = Number.isFinite(gammaBarSe) ? zAvgNm * (gammaBarSe / gammaBarS) : NaN;

  const cutoffTauUs = fitIdx.length > 0 ? delayUs[fitIdx[fitIdx.length - 1]] : delayUs[0] ?? 100;

  // Evaluate cumulant curve across valid domain (up to ~1.5x cutoffTau where decay remains monotone)
  const fittedG2Minus1 = delayUs.map((tUs) => {
    const ts = tUs * 1e-6;
    const exponent = -2 * gammaBarS * ts + mu2S2 * ts * ts;
    // Stop plotting where quadratic term turns curve upward or far past cutoff
    const turnTauS = mu2S2 > 0 ? gammaBarS / mu2S2 : Infinity;
    if (tUs > cutoffTauUs * 2.5 || ts > turnTauS * 0.92) return null;
    const val = interceptBeta * Math.exp(Math.min(0.5, exponent));
    return val >= 1e-4 ? val : null;
  });

  // R^2 in original g2(tau) - 1 space across the cumulant fit window
  const obsFit = fitIdx.map((i) => g2Minus1[i]);
  const predFit = fitIdx.map((i) => {
    const ts = delayUs[i] * 1e-6;
    return interceptBeta * Math.exp(-2 * gammaBarS * ts + mu2S2 * ts * ts);
  });
  const meanObs = obsFit.reduce((a, b) => a + b, 0) / Math.max(1, obsFit.length);
  const sst = obsFit.reduce((acc, v) => acc + (v - meanObs) ** 2, 0);
  const sse = obsFit.reduce((acc, v, k) => acc + (v - predFit[k]) ** 2, 0);
  const rSquared = sst > 0 ? Math.max(0, 1 - sse / sst) : 1;

  return {
    interceptBeta,
    gammaBarS,
    gammaBarSe,
    mu2S2,
    diffusionCoeffM2S,
    zAvgNm,
    zAvgSeNm,
    pdi,
    rSquared,
    cutoffTauUs,
    pointsUsed: fitIdx.length,
    fittedG2Minus1,
  };
}

/**
 * Convert intensity size distribution I(d) to Volume (I / d^3) and Number (I / d^6)
 * under the Rayleigh / small-sphere Rayleigh–Gans approximation.
 * Suppresses sub-threshold baseline dust (< 0.15% of peak intensity) before dividing by d^6.
 */
export function convertIntensityToVolumeNumber(
  diameterNm: number[],
  intensityPct: number[],
): { volumePct: number[]; numberPct: number[] } {
  const maxI = Math.max(0, ...intensityPct);
  const floorI = maxI * 0.002;
  const rawVol = diameterNm.map((d, i) => {
    const inten = intensityPct[i];
    if (!(inten > floorI) || !(d > 0)) return 0;
    return inten / (d * d * d);
  });
  const rawNum = diameterNm.map((d, i) => {
    const inten = intensityPct[i];
    if (!(inten > floorI) || !(d > 0)) return 0;
    const d3 = d * d * d;
    return inten / (d3 * d3);
  });

  const sumV = rawVol.reduce((a, b) => a + b, 0);
  const sumN = rawNum.reduce((a, b) => a + b, 0);
  return {
    volumePct: sumV > 0 ? rawVol.map((v) => (v / sumV) * 100) : diameterNm.map(() => 0),
    numberPct: sumN > 0 ? rawNum.map((v) => (v / sumN) * 100) : diameterNm.map(() => 0),
  };
}

/** Identify resolved peaks in a discrete size distribution. */
export function detectDlsPeaks(
  diameterNm: number[],
  intensityPct: number[],
  volumePct: number[],
  numberPct: number[],
): DlsPeakSummary[] {
  const n = diameterNm.length;
  const maxI = Math.max(0, ...intensityPct);
  if (maxI <= 0) return [];
  const thresh = maxI * 0.02;

  const segments: [number, number][] = [];
  let start = -1;
  for (let i = 0; i < n; i++) {
    if (intensityPct[i] > thresh) {
      if (start === -1) start = i;
    } else if (start !== -1) {
      segments.push([start, i - 1]);
      start = -1;
    }
  }
  if (start !== -1) segments.push([start, n - 1]);

  // Split broad segments at deep internal local minima (< 35% of neighboring maxima)
  const refined: [number, number][] = [];
  for (const [s, e] of segments) {
    let curStart = s;
    for (let i = s + 1; i < e; i++) {
      if (intensityPct[i] < intensityPct[i - 1] && intensityPct[i] <= intensityPct[i + 1]) {
        const leftMax = Math.max(...intensityPct.slice(curStart, i));
        const rightMax = Math.max(...intensityPct.slice(i + 1, e + 1));
        if (intensityPct[i] < 0.35 * Math.min(leftMax, rightMax)) {
          refined.push([curStart, i]);
          curStart = i + 1;
        }
      }
    }
    refined.push([curStart, e]);
  }

  const peaks: DlsPeakSummary[] = [];
  for (const [s, e] of refined) {
    let sumI = 0;
    let sumV = 0;
    let sumN = 0;
    let sumLogD = 0;
    for (let i = s; i <= e; i++) {
      sumI += intensityPct[i];
      sumV += volumePct[i];
      sumN += numberPct[i];
      sumLogD += intensityPct[i] * Math.log(diameterNm[i]);
    }
    if (sumI < 1.0) continue;
    const meanLogD = sumLogD / sumI;
    const meanD = Math.exp(meanLogD);
    let varLogD = 0;
    for (let i = s; i <= e; i++) {
      varLogD += (intensityPct[i] / sumI) * (Math.log(diameterNm[i]) - meanLogD) ** 2;
    }
    const sdLog = Math.sqrt(varLogD);
    // Approximate linear width = d_mean * (exp(sd) - exp(-sd)) / 2
    const widthNm = meanD * Math.sinh(sdLog);

    peaks.push({
      label: '',
      diameterNm: meanD,
      intensityPct: sumI,
      volumePct: sumV,
      numberPct: sumN,
      widthNm,
    });
  }

  peaks.sort((a, b) => b.intensityPct - a.intensityPct);
  peaks.forEach((p, idx) => {
    p.label = `Peak ${idx + 1}`;
  });
  return peaks.slice(0, 4);
}

/**
 * Full DLS analysis pipeline (ISO 22412 cumulants + CONTIN-style Tikhonov NNLS + Rayleigh–Gans conversions).
 */
export function analyzeDlsData(input: DlsRawInput, params: DlsPhysicalParams): DlsAnalysisResult {
  const q = computeScatteringVector(params.refractiveIndex, params.wavelengthNm, params.angleDeg);

  if (input.inputMode === 'size_distribution' && input.diameterNm && input.intensityPct) {
    const diameterNm = input.diameterNm;
    const rawSum = input.intensityPct.reduce((a, b) => a + Math.max(0, b), 0);
    const intensityPct = rawSum > 0 ? input.intensityPct.map((v) => (Math.max(0, v) / rawSum) * 100) : diameterNm.map(() => 0);
    const { volumePct, numberPct } = convertIntensityToVolumeNumber(diameterNm, intensityPct);

    // Exact cumulants moments from intensity distribution: Gamma_j = D(d_j) * q^2
    const gammas = diameterNm.map((d) => stokesEinsteinDiffusion(d, params.tempC, params.viscosityMpaS) * q * q);
    const weights = intensityPct.map((v) => v / 100);
    const gammaBarS = gammas.reduce((acc, g, i) => acc + weights[i] * g, 0);
    const mu2S2 = gammas.reduce((acc, g, i) => acc + weights[i] * (g - gammaBarS) ** 2, 0);
    const pdi = gammaBarS > 0 ? mu2S2 / (gammaBarS * gammaBarS) : 0;
    const diffusionCoeffM2S = gammaBarS / (q * q);
    const zAvgNm = diameterFromDiffusion(diffusionCoeffM2S, params.tempC, params.viscosityMpaS);

    // Reconstruct theoretical correlogram g2(tau) - 1 = beta * (sum w_j exp(-Gamma_j tau))^2
    const beta = 0.88;
    const delayUs: number[] = [];
    for (let i = 0; i < 72; i++) {
      delayUs.push(Math.pow(10, -0.3 + (i / 71) * 5.0)); // 0.5 us to 50,000 us
    }
    const g2Minus1 = delayUs.map((tUs) => {
      const ts = tUs * 1e-6;
      let g1 = 0;
      for (let j = 0; j < gammas.length; j++) g1 += weights[j] * Math.exp(-gammas[j] * ts);
      return beta * g1 * g1;
    });
    const cumulants = fitIso22412Cumulants(delayUs, g2Minus1, params);
    // Preserve exact distribution-derived moments
    cumulants.zAvgNm = zAvgNm;
    cumulants.pdi = pdi;
    cumulants.gammaBarS = gammaBarS;
    cumulants.mu2S2 = mu2S2;
    cumulants.diffusionCoeffM2S = diffusionCoeffM2S;

    const peaks = detectDlsPeaks(diameterNm, intensityPct, volumePct, numberPct);
    return {
      name: input.name,
      inputMode: 'size_distribution',
      isSimulated: input.isSimulated,
      qM: q,
      delayUs,
      g2Minus1,
      cumulants,
      nnlsFittedG2Minus1: [...g2Minus1],
      nnlsResiduals: g2Minus1.map(() => 0),
      nnlsRSquared: 1,
      diameterNm,
      intensityPct,
      volumePct,
      numberPct,
      peaks,
      conversionAssumption: DLS_RAYLEIGH_GANS_NOTE,
    };
  }

  // Standard correlogram mode
  const delayUs = input.delayUs ?? [];
  const g2Minus1 = input.g2Minus1 ?? [];
  const cumulants = fitIso22412Cumulants(delayUs, g2Minus1, params);

  // Logarithmically spaced hydrodynamic diameter grid (0.8 nm to 2500 nm, 60 bins)
  const nBins = 60;
  const logMin = Math.log10(0.8);
  const logMax = Math.log10(2500);
  const diameterNm = Array.from({ length: nBins }, (_, j) =>
    Math.pow(10, logMin + (j / (nBins - 1)) * (logMax - logMin)),
  );
  const binGammas = diameterNm.map(
    (d) => stokesEinsteinDiffusion(d, params.tempC, params.viscosityMpaS) * q * q,
  );

  // Build field autocorrelation vector g1(tau) = sqrt(max(0, g2-1) / beta)
  const beta = cumulants.interceptBeta;
  const g1Obs = g2Minus1.map((v) => (v > 0 ? Math.sqrt(v / beta) : 0));

  // Kernel K[i][j] = exp(-Gamma_j * tau_i)
  const K: number[][] = delayUs.map((tUs) => {
    const ts = tUs * 1e-6;
    return binGammas.map((g) => Math.exp(-g * ts));
  });

  // CONTIN-style Tikhonov second-difference regularized NNLS
  const regAlpha = Math.max(1e-4, Math.min(2.0, params.regAlpha));
  const nnls = tikhonovNnls(K, g1Obs, regAlpha, 2);

  const nnlsFittedG2Minus1 = delayUs.map((_, i) => {
    let g1Hat = 0;
    for (let j = 0; j < nBins; j++) g1Hat += K[i][j] * nnls.x[j];
    return beta * g1Hat * g1Hat;
  });

  const nnlsResiduals = g2Minus1.map((y, i) => y - nnlsFittedG2Minus1[i]);
  const meanY = g2Minus1.reduce((a, b) => a + b, 0) / Math.max(1, g2Minus1.length);
  const sst = g2Minus1.reduce((acc, y) => acc + (y - meanY) ** 2, 0);
  const sse = nnlsResiduals.reduce((acc, r) => acc + r * r, 0);
  const nnlsRSquared = sst > 0 ? Math.max(0, 1 - sse / sst) : 1;

  const weightSum = nnls.x.reduce((a, b) => a + b, 0);
  const intensityPct = weightSum > 0 ? nnls.x.map((a) => (a / weightSum) * 100) : diameterNm.map(() => 0);
  const { volumePct, numberPct } = convertIntensityToVolumeNumber(diameterNm, intensityPct);
  const peaks = detectDlsPeaks(diameterNm, intensityPct, volumePct, numberPct);

  return {
    name: input.name,
    inputMode: 'correlogram',
    isSimulated: input.isSimulated,
    qM: q,
    delayUs,
    g2Minus1,
    cumulants,
    nnlsFittedG2Minus1,
    nnlsResiduals,
    nnlsRSquared,
    diameterNm,
    intensityPct,
    volumePct,
    numberPct,
    peaks,
    conversionAssumption: DLS_RAYLEIGH_GANS_NOTE,
  };
}

/**
 * Parse DLS CSV/TSV/TXT: auto-detects either autocorrelation g2(tau) (`delay_us, g2_minus_1` or `tau, g2`)
 * or precomputed size distribution (`diameter_nm, intensity_pct`).
 */
export function parseDlsCsv(text: string, filename = 'dls_data.csv'): DlsRawInput {
  const lines = text.replace(/\r\n/g, '\n').replace(/\r/g, '\n').split('\n');
  let headerCols: string[] = [];
  const rows: [number, number][] = [];

  for (const raw of lines) {
    const line = raw.trim();
    if (!line || line.startsWith('#')) continue;
    const cols = line.includes(',')
      ? line.split(',').map((s) => s.trim())
      : line.includes('\t')
        ? line.split('\t').map((s) => s.trim())
        : line.split(/\s+/);
    if (cols.length < 2) continue;
    const a = Number(cols[0]);
    const b = Number(cols[1]);
    if (!Number.isFinite(a) || !Number.isFinite(b)) {
      if (headerCols.length === 0) headerCols = cols.map((c) => c.toLowerCase());
      continue;
    }
    rows.push([a, b]);
  }

  if (rows.length < 6) {
    throw new Error('Could not parse DLS file: expected at least 6 numeric rows of (delay_us, g2_minus_1) or (diameter_nm, intensity_pct).');
  }

  rows.sort((a, b) => a[0] - b[0]);

  const h0 = headerCols[0] ?? '';
  const h1 = headerCols[1] ?? '';

  const isSizeDistByHeader =
    /diam|size|r_h|d_h|radius/.test(h0) || /intens|volume|number|pct|%/.test(h1);
  // Heuristic: autocorrelation decays from high to ~0 (or ~1), whereas size distribution starts near 0, peaks, and returns to 0
  const firstVal = rows[0][1];
  const maxVal = Math.max(...rows.map((r) => r[1]));
  const isSizeDistByShape = !/delay|tau|lag|time/.test(h0) && firstVal < maxVal * 0.25 && maxVal > 1.5;

  if (isSizeDistByHeader || isSizeDistByShape) {
    return {
      name: filename.replace(/\.[^.]+$/, ''),
      inputMode: 'size_distribution',
      isSimulated: false,
      diameterNm: rows.map((r) => Math.max(0.1, r[0])),
      intensityPct: rows.map((r) => Math.max(0, r[1])),
    };
  }

  // Time unit conversion to microseconds
  let timeToUs = 1;
  if (/\bms\b|_ms|\(ms\)/.test(h0)) timeToUs = 1000;
  else if (/\(s\)|_s$|sec/.test(h0) && !/us|µs|micro/.test(h0)) timeToUs = 1e6;

  const delayUs = rows.map((r) => Math.max(1e-3, r[0] * timeToUs));
  let g2Minus1 = rows.map((r) => r[1]);

  // Auto-detect raw g2(tau) (tail baseline near 1.0) vs g2(tau) - 1 (tail baseline near 0.0)
  const tail = g2Minus1.slice(Math.max(0, g2Minus1.length - 5));
  const tailMean = tail.reduce((a, b) => a + b, 0) / Math.max(1, tail.length);
  if (tailMean > 0.65 && tailMean < 1.35 && !h1.includes('minus') && !h1.includes('-1')) {
    g2Minus1 = g2Minus1.map((v) => v - 1);
  }

  return {
    name: filename.replace(/\.[^.]+$/, ''),
    inputMode: 'correlogram',
    isSimulated: false,
    delayUs,
    g2Minus1,
  };
}

export interface DlsDemoBundle {
  raw: DlsRawInput;
  defaultParams: DlsPhysicalParams;
  description: string;
}

/**
 * Generate realistic simulated DLS correlogram demos (clearly labelled as simulated).
 */
export function generateDemoDls(preset: DlsPresetId): DlsDemoBundle {
  const defaultParams: DlsPhysicalParams = {
    tempC: 25.0,
    viscosityMpaS: 0.890,
    refractiveIndex: 1.330,
    wavelengthNm: 632.8,
    angleDeg: 173,
    cumulantCutoff: 0.10,
    regAlpha: 0.035,
  };

  const q = computeScatteringVector(
    defaultParams.refractiveIndex,
    defaultParams.wavelengthNm,
    defaultParams.angleDeg,
  );

  const configs: Record<
    DlsPresetId,
    {
      seed: number;
      name: string;
      description: string;
      beta: number;
      /** Log-normal intensity components: { meanNm, logSigma, weight } */
      components: { meanNm: number; logSigma: number; weight: number }[];
    }
  > = {
    monodisperse_mab: {
      seed: 5101,
      name: 'Simulated Monodisperse IgG1 mAb (PBS)',
      description: 'Simulated monodisperse antibody (d_H ≈ 11.2 nm, low PDI ≈ 0.04, 173° backscatter)',
      beta: 0.86,
      components: [{ meanNm: 11.2, logSigma: 0.16, weight: 1.0 }],
    },
    bimodal_agg: {
      seed: 5102,
      name: 'Simulated Monomer + Soluble Aggregate',
      description: 'Simulated 8.5 nm protein monomer (62% I) + 95 nm soluble oligomer (38% I, <0.1% Vol)',
      beta: 0.84,
      components: [
        { meanNm: 8.5, logSigma: 0.15, weight: 0.62 },
        { meanNm: 95.0, logSigma: 0.22, weight: 0.38 },
      ],
    },
    lnp_vesicle: {
      seed: 5103,
      name: 'Simulated mRNA Lipid Nanoparticle (LNP)',
      description: 'Simulated LNP formulation (d_H ≈ 78 nm, moderate PDI ≈ 0.12, 173° backscatter)',
      beta: 0.89,
      components: [{ meanNm: 78.0, logSigma: 0.30, weight: 1.0 }],
    },
  };

  const cfg = configs[preset];
  const rng = mulberry32(cfg.seed);

  // Build fine ground-truth size distribution to integrate exact multi-exponential g1(tau)
  const fineD: number[] = [];
  const fineW: number[] = [];
  for (let k = 0; k < 180; k++) {
    const d = Math.pow(10, -0.1 + (k / 179) * 3.5);
    let w = 0;
    for (const c of cfg.components) {
      const z = (Math.log(d) - Math.log(c.meanNm)) / c.logSigma;
      w += (c.weight / (c.logSigma * Math.sqrt(2 * Math.PI))) * Math.exp(-0.5 * z * z);
    }
    fineD.push(d);
    fineW.push(w);
  }
  const wTotal = fineW.reduce((a, b) => a + b, 0);
  const normW = fineW.map((w) => w / wTotal);
  const fineGamma = fineD.map(
    (d) => stokesEinsteinDiffusion(d, defaultParams.tempC, defaultParams.viscosityMpaS) * q * q,
  );

  // Logarithmically spaced correlator channels: 0.5 us to 50,000 us (76 channels)
  const delayUs: number[] = [];
  const g2Minus1: number[] = [];
  for (let i = 0; i < 76; i++) {
    const tUs = Math.pow(10, -0.3 + (i / 75) * 5.0);
    const ts = tUs * 1e-6;
    let g1 = 0;
    for (let k = 0; k < fineD.length; k++) {
      g1 += normW[k] * Math.exp(-fineGamma[k] * ts);
    }
    const clean = cfg.beta * g1 * g1;
    // Realistic photon-counting correlator noise (~0.003–0.005 RMS)
    const noisy = clean + randn(rng) * (0.0028 + 0.0035 * Math.sqrt(Math.max(0, clean)));
    delayUs.push(Number(tUs.toFixed(3)));
    g2Minus1.push(Number(noisy.toFixed(5)));
  }

  return {
    raw: {
      name: cfg.name,
      inputMode: 'correlogram',
      isSimulated: true,
      delayUs,
      g2Minus1,
    },
    defaultParams,
    description: cfg.description,
  };
}
