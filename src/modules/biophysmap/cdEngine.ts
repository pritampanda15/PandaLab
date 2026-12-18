/**
 * BiophysMap Circular Dichroism (CD) Analysis Engine
 *  - Jasco / Chirascan / CSV / TSV parser (wavelength spectrum + optional buffer + thermal melt)
 *  - Buffer subtraction with linear wavelength interpolation
 *  - Mean Residue Ellipticity [theta]_MRW (deg cm^2 dmol^-1) from mg/mL + MRW or uM + N_res
 *  - HT dynode voltage cutoff QC & optional exclusion from deconvolution
 *  - Secondary-structure deconvolution via exact Lawson–Hanson NNLS against canonical 4-state
 *    far-UV basis spectra (Greenfield & Fasman 1969 / Brahms & Brahms 1980 / Reed & Reed 1997)
 *  - Chen, Yang & Martinez (1972) [theta]_222 alpha-helix % cross-check
 *  - Two-state Boltzmann thermal denaturation fit with exact asymptotic SE & 95% CI
 *    via PandaLab's shared nonlinearParamUncertainty (stats.ts)
 */

import { nonlinearParamUncertainty } from '../../lib/stats';
import { lawsonHansonNnls, levenbergMarquardt, linearInterpolate, mulberry32, randn } from './math';

export type CdConcUnit = 'mg_mL' | 'uM';
export type CdPresetId = 'myoglobin' | 'igg_beta' | 'lysozyme_mixed';

export interface CdRawSpectrum {
  name: string;
  sourceFormat: 'csv' | 'jasco' | 'chirascan' | 'simulated';
  wavelengthNm: number[];
  cdMdeg: number[];
  htV: number[] | null;
  metadata?: Record<string, string>;
}

export interface CdRawMelt {
  name: string;
  sourceFormat: 'csv' | 'jasco' | 'simulated';
  tempC: number[];
  signal: number[];
  /** True when the input column is already Mean Residue Ellipticity rather than raw mdeg */
  isAlreadyMre: boolean;
}

export interface CdParams {
  concValue: number;
  concUnit: CdConcUnit;
  pathLengthMm: number;
  mrwDa: number;
  nResidues: number;
  htCutoffV: number;
  excludeAboveHt: boolean;
  subtractBuffer: boolean;
}

export interface CdBasisSpec {
  wavelengthNm: number[];
  alpha: number[];
  beta: number[];
  turn: number[];
  coil: number[];
  provenance: string;
}

export interface CdSecondaryStructure {
  /** Normalized fractions summing to 100% (or 0 if total weight == 0) */
  alphaPct: number;
  betaPct: number;
  turnPct: number;
  coilPct: number;
  /** Raw non-negative Lawson–Hanson weights (sum near 1.0 confirms concentration accuracy) */
  rawWeights: { alpha: number; beta: number; turn: number; coil: number };
  weightSum: number;
  /** Mao & Wallace (1984) Normalized RMSD: sqrt(sum(r^2) / sum(y^2)) */
  nrmsd: number;
  rSquared: number;
  /** Fit wavelength range used (after HT filtering) */
  fitRangeNm: [number, number];
  pointsUsed: number;
  /** Reconstructed MRE spectrum at every sample wavelength */
  fittedMre: number[];
  /** Chen, Yang & Martinez (1972) [theta]_222 cross-check */
  theta222: number;
  chenYangHelixPct: number;
  basisProvenance: string;
}

export interface CdMeltFit {
  name: string;
  tempC: number[];
  mre222: number[];
  fittedMre222: number[];
  residuals: number[];
  smoothTempC: number[];
  smoothMre222: number[];
  yNative: number;
  yUnfolded: number;
  tmC: number;
  tmSe: number;
  tmCi95: [number, number];
  slopeK: number;
  slopeKCi95: [number, number];
  /** Apparent two-state van 't Hoff enthalpy at Tm (kcal/mol), assuming Delta Cp = 0 */
  deltaHvHKcalMol: number;
  rSquared: number;
  dof: number;
}

export interface CdAnalysisResult {
  name: string;
  isSimulated: boolean;
  sourceFormat: CdRawSpectrum['sourceFormat'];
  wavelengthNm: number[];
  rawCdMdeg: number[];
  netCdMdeg: number[];
  mre: number[];
  htV: number[] | null;
  bufferApplied: boolean;
  bufferName: string | null;
  /** Conversion multiplier such that MRE = netCdMdeg * mreFactor */
  mreFactor: number;
  /** Wavelength below which HT > htCutoffV (null if all points <= cutoff or no HT data) */
  htCutoffNm: number | null;
  htExceededCount: number;
  htCutoffV: number;
  secondary: CdSecondaryStructure;
  melt: CdMeltFit;
}

export const CD_BASIS_PROVENANCE =
  'Analytical 4-component far-UV CD basis (190–250 nm) parameterized after Greenfield & Fasman (1969), Brahms & Brahms (1980), and Reed & Reed (1997) reference polypeptide spectra (α-helix, β-sheet, β-turn, random coil). Analytical approximation — curated synchrotron datasets (SP175 / BeStSel / DichroWeb) are recommended for resolving parallel vs antiparallel β-sheet twist.';

/**
 * Evaluate canonical 4-component far-UV CD basis spectra (MRE in deg cm^2 dmol^-1) at wavelength lam (nm).
 */
export function evalCdBasisAt(lam: number): { alpha: number; beta: number; turn: number; coil: number } {
  const g = (amp: number, mu: number, sigma: number) =>
    amp * Math.exp(-0.5 * ((lam - mu) / sigma) ** 2);

  // α-helix: +192 nm (pi->pi* perp), -208 nm (pi->pi* par), -222 nm (n->pi*)
  const alpha = g(75000, 192.0, 4.7) + g(-31000, 208.0, 4.6) + g(-34500, 222.2, 6.3);

  // β-sheet: +195.5 nm, broad -217.5 nm
  const beta = g(31500, 195.5, 5.2) + g(-17200, 217.5, 7.2);

  // β-turn (Brahms & Brahms Type I/II composite): -190 nm, +206.5 nm, -226 nm
  const turn = g(-14000, 190.0, 4.8) + g(16500, 206.5, 5.6) + g(-5200, 226.0, 6.0);

  // Random coil / PPII disordered: deep -197.8 nm, characteristic weak +218.5 nm, tiny -234 nm tail
  const coil = g(-38500, 197.8, 5.6) + g(3800, 218.5, 5.8) + g(-1200, 234.0, 6.0);

  return { alpha, beta, turn, coil };
}

/** Canonical 190–250 nm basis table (1 nm step). */
export function getCanonicalCdBasis(): CdBasisSpec {
  const wavelengthNm: number[] = [];
  const alpha: number[] = [];
  const beta: number[] = [];
  const turn: number[] = [];
  const coil: number[] = [];
  for (let lam = 190; lam <= 250; lam++) {
    const b = evalCdBasisAt(lam);
    wavelengthNm.push(lam);
    alpha.push(b.alpha);
    beta.push(b.beta);
    turn.push(b.turn);
    coil.push(b.coil);
  }
  return { wavelengthNm, alpha, beta, turn, coil, provenance: CD_BASIS_PROVENANCE };
}

/**
 * Compute MRE conversion factor (deg cm^2 dmol^-1 per mdeg).
 *
 * Derivation:
 *   [theta]_MRW = (100 * theta_deg) / (c_res_M * l_cm)
 *               = theta_mdeg / (c_res_M * l_mm)
 * - If concUnit === 'mg_mL': c_res_M = conc_mg_mL / MRW_Da  =>  factor = MRW_Da / (conc_mg_mL * l_mm)
 * - If concUnit === 'uM':    c_res_M = conc_uM * 1e-6 * N_res => factor = 1e6 / (conc_uM * l_mm * N_res)
 */
export function computeMreFactor(params: Pick<CdParams, 'concValue' | 'concUnit' | 'pathLengthMm' | 'mrwDa' | 'nResidues'>): number {
  const c = Math.max(1e-9, params.concValue);
  const l = Math.max(1e-6, params.pathLengthMm);
  if (params.concUnit === 'mg_mL') {
    const mrw = Math.max(1, params.mrwDa);
    return mrw / (c * l);
  }
  const nRes = Math.max(1, params.nResidues);
  return 1e6 / (c * l * nRes);
}

/** Convert observed CD ellipticity (mdeg) to Mean Residue Ellipticity (deg cm^2 dmol^-1). */
export function mdegToMre(cdMdeg: number[], params: Pick<CdParams, 'concValue' | 'concUnit' | 'pathLengthMm' | 'mrwDa' | 'nResidues'>): number[] {
  const factor = computeMreFactor(params);
  return cdMdeg.map((v) => v * factor);
}

/**
 * Chen, Yang & Martinez (1972) empirical alpha-helix percentage from [theta]_222:
 *   [theta]_222 = -30300 * f_H - 2340  =>  f_H = -([theta]_222 + 2340) / 30300
 */
export function chenYangHelixPercent(theta222: number): number {
  if (!Number.isFinite(theta222)) return 0;
  const fH = -(theta222 + 2340) / 30300;
  return Math.max(0, Math.min(100, fH * 100));
}

/**
 * Deconvolve far-UV CD MRE spectrum via Lawson–Hanson NNLS against the 4 canonical basis spectra.
 */
export function deconvolveCdNnls(
  wavelengthNm: number[],
  mre: number[],
  htV: number[] | null,
  htCutoffV: number,
  excludeAboveHt: boolean,
): CdSecondaryStructure {
  const fitIndices: number[] = [];
  for (let i = 0; i < wavelengthNm.length; i++) {
    const lam = wavelengthNm[i];
    if (lam < 190 || lam > 250) continue;
    if (excludeAboveHt && htV && Number.isFinite(htV[i]) && htV[i] > htCutoffV) continue;
    if (Number.isFinite(mre[i])) fitIndices.push(i);
  }

  // Fallback if HT cutoff excluded almost everything: keep wavelengths with finite MRE in 190–250
  const indices =
    fitIndices.length >= 6
      ? fitIndices
      : wavelengthNm
          .map((lam, i) => ({ lam, i }))
          .filter((d) => d.lam >= 190 && d.lam <= 250 && Number.isFinite(mre[d.i]))
          .map((d) => d.i);

  const A: number[][] = [];
  const b: number[] = [];
  for (const idx of indices) {
    const basis = evalCdBasisAt(wavelengthNm[idx]);
    A.push([basis.alpha, basis.beta, basis.turn, basis.coil]);
    b.push(mre[idx]);
  }

  const sol = lawsonHansonNnls(A, b);
  const [wA, wB, wT, wC] = sol.x.length === 4 ? sol.x : [0, 0, 0, 0];
  const weightSum = wA + wB + wT + wC;

  const alphaPct = weightSum > 0 ? (wA / weightSum) * 100 : 0;
  const betaPct = weightSum > 0 ? (wB / weightSum) * 100 : 0;
  const turnPct = weightSum > 0 ? (wT / weightSum) * 100 : 0;
  const coilPct = weightSum > 0 ? (wC / weightSum) * 100 : 0;

  const fittedMre = wavelengthNm.map((lam) => {
    const basis = evalCdBasisAt(lam);
    return wA * basis.alpha + wB * basis.beta + wT * basis.turn + wC * basis.coil;
  });

  // NRMSD (Mao & Wallace 1984) and R^2 over the fitted region
  let sse = 0;
  let sumY2 = 0;
  let sumY = 0;
  for (const idx of indices) {
    const obs = mre[idx];
    const pred = fittedMre[idx];
    sse += (obs - pred) ** 2;
    sumY2 += obs * obs;
    sumY += obs;
  }
  const meanY = indices.length > 0 ? sumY / indices.length : 0;
  let sst = 0;
  for (const idx of indices) sst += (mre[idx] - meanY) ** 2;

  const nrmsd = sumY2 > 0 ? Math.sqrt(sse / sumY2) : 0;
  const rSquared = sst > 0 ? Math.max(0, 1 - sse / sst) : 1;
  const fitMin = indices.length > 0 ? wavelengthNm[indices[0]] : 190;
  const fitMax = indices.length > 0 ? wavelengthNm[indices[indices.length - 1]] : 250;

  const theta222 = linearInterpolate(wavelengthNm, mre, 222);
  const chenYangHelixPct = chenYangHelixPercent(theta222);

  return {
    alphaPct,
    betaPct,
    turnPct,
    coilPct,
    rawWeights: { alpha: wA, beta: wB, turn: wT, coil: wC },
    weightSum,
    nrmsd,
    rSquared,
    fitRangeNm: [fitMin, fitMax],
    pointsUsed: indices.length,
    fittedMre,
    theta222,
    chenYangHelixPct,
    basisProvenance: CD_BASIS_PROVENANCE,
  };
}

/** Two-state Boltzmann unfolding model: y(T) = yN + (yU - yN) / (1 + exp((Tm - T) / k)) */
export function evalBoltzmannMelt(tempC: number, params: number[]): number {
  const [yN, yU, tm, k] = params;
  const z = (tm - tempC) / Math.max(0.05, k);
  const clampedZ = Math.max(-60, Math.min(60, z));
  return yN + (yU - yN) / (1 + Math.exp(clampedZ));
}

/**
 * Fit CD thermal denaturation curve ([theta]_222 vs T) to a two-state Boltzmann sigmoid
 * using Levenberg–Marquardt and compute exact asymptotic SE & 95% CI via nonlinearParamUncertainty.
 */
export function fitCdThermalMelt(tempC: number[], mre222: number[], name: string): CdMeltFit {
  // Sort ascending by temperature
  const pairs = tempC
    .map((t, i) => ({ t, y: mre222[i] }))
    .filter((d) => Number.isFinite(d.t) && Number.isFinite(d.y))
    .sort((a, b) => a.t - b.t);

  const ts = pairs.map((d) => d.t);
  const ys = pairs.map((d) => d.y);
  const n = ts.length;

  const edgeN = Math.max(2, Math.floor(n * 0.15));
  const yN0 = ys.slice(0, edgeN).reduce((a, b) => a + b, 0) / edgeN;
  const yU0 = ys.slice(n - edgeN).reduce((a, b) => a + b, 0) / edgeN;

  // Estimate initial Tm from crossing of midpoint
  const midY = (yN0 + yU0) / 2;
  let tm0 = (ts[0] + ts[n - 1]) / 2;
  let bestDist = Infinity;
  for (let i = 0; i < n; i++) {
    const dist = Math.abs(ys[i] - midY);
    if (dist < bestDist) {
      bestDist = dist;
      tm0 = ts[i];
    }
  }
  const tSpan = Math.max(5, ts[n - 1] - ts[0]);
  const k0 = Math.max(1.5, Math.min(8, tSpan * 0.06));

  const fit = levenbergMarquardt(evalBoltzmannMelt, ts, ys, [yN0, yU0, tm0, k0], {
    lower: [-Infinity, -Infinity, ts[0] - 10, 0.3],
    upper: [Infinity, Infinity, ts[n - 1] + 10, 30],
    maxIter: 150,
    tol: 1e-10,
  });

  const [yNative, yUnfolded, tmC, slopeK] = fit.params;
  const unc = nonlinearParamUncertainty(
    (p) => ts.map((t, i) => ys[i] - evalBoltzmannMelt(t, p)),
    fit.params,
  );

  const fittedMre222 = ts.map((t) => evalBoltzmannMelt(t, fit.params));
  const residuals = ys.map((y, i) => y - fittedMre222[i]);
  const meanY = ys.reduce((a, b) => a + b, 0) / Math.max(1, n);
  const sst = ys.reduce((acc, y) => acc + (y - meanY) ** 2, 0);
  const sse = residuals.reduce((acc, r) => acc + r * r, 0);
  const rSquared = sst > 0 ? Math.max(0, 1 - sse / sst) : 1;

  // Smooth curve for publication SVG
  const smoothTempC: number[] = [];
  const smoothMre222: number[] = [];
  const steps = 80;
  for (let i = 0; i <= steps; i++) {
    const t = ts[0] + (i / steps) * (ts[n - 1] - ts[0]);
    smoothTempC.push(t);
    smoothMre222.push(evalBoltzmannMelt(t, fit.params));
  }

  // Apparent two-state van 't Hoff enthalpy at Tm: Delta H_vH = R * Tm_K^2 / k (kcal/mol)
  const R_KCAL = 1.98720425864e-3;
  const tmK = tmC + 273.15;
  const deltaHvHKcalMol = (R_KCAL * tmK * tmK) / Math.max(0.05, slopeK);

  return {
    name,
    tempC: ts,
    mre222: ys,
    fittedMre222,
    residuals,
    smoothTempC,
    smoothMre222,
    yNative,
    yUnfolded,
    tmC,
    tmSe: unc.se[2],
    tmCi95: unc.ci95[2],
    slopeK,
    slopeKCi95: unc.ci95[3],
    deltaHvHKcalMol,
    rSquared,
    dof: unc.dof,
  };
}

/**
 * Full CD analysis pipeline: buffer subtraction -> MRE conversion -> HT QC -> NNLS deconvolution -> thermal melt fit.
 */
export function analyzeCdData(
  spectrum: CdRawSpectrum,
  buffer: CdRawSpectrum | null,
  melt: CdRawMelt,
  params: CdParams,
): CdAnalysisResult {
  const bufferApplied = Boolean(params.subtractBuffer && buffer && buffer.wavelengthNm.length >= 2);
  const netCdMdeg = spectrum.wavelengthNm.map((lam, i) => {
    const sampleVal = spectrum.cdMdeg[i];
    if (!bufferApplied || !buffer) return sampleVal;
    const bufVal = linearInterpolate(buffer.wavelengthNm, buffer.cdMdeg, lam);
    return sampleVal - bufVal;
  });

  const mreFactor = computeMreFactor(params);
  const mre = netCdMdeg.map((v) => v * mreFactor);

  // HT cutoff detection (highest wavelength where HT exceeds cutoff, since HT rises toward low UV)
  let htCutoffNm: number | null = null;
  let htExceededCount = 0;
  if (spectrum.htV) {
    for (let i = 0; i < spectrum.wavelengthNm.length; i++) {
      if (spectrum.htV[i] > params.htCutoffV) {
        htExceededCount++;
        if (htCutoffNm === null || spectrum.wavelengthNm[i] > htCutoffNm) {
          htCutoffNm = spectrum.wavelengthNm[i];
        }
      }
    }
  }

  const secondary = deconvolveCdNnls(
    spectrum.wavelengthNm,
    mre,
    spectrum.htV,
    params.htCutoffV,
    params.excludeAboveHt,
  );

  const meltMre = melt.isAlreadyMre ? melt.signal : melt.signal.map((v) => v * mreFactor);
  const meltFit = fitCdThermalMelt(melt.tempC, meltMre, melt.name);

  return {
    name: spectrum.name,
    isSimulated: spectrum.sourceFormat === 'simulated',
    sourceFormat: spectrum.sourceFormat,
    wavelengthNm: spectrum.wavelengthNm,
    rawCdMdeg: spectrum.cdMdeg,
    netCdMdeg,
    mre,
    htV: spectrum.htV,
    bufferApplied,
    bufferName: bufferApplied && buffer ? buffer.name : null,
    mreFactor,
    htCutoffNm,
    htExceededCount,
    htCutoffV: params.htCutoffV,
    secondary,
    melt: meltFit,
  };
}

function splitRow(line: string): string[] {
  const trimmed = line.trim();
  if (!trimmed) return [];
  if (trimmed.includes(',')) return trimmed.split(',').map((s) => s.trim());
  if (trimmed.includes('\t')) return trimmed.split('\t').map((s) => s.trim());
  return trimmed.split(/\s+/);
}

/**
 * Parse CD wavelength spectrum from CSV, TSV, Jasco (.txt/.csv with XYDATA headers),
 * or Applied Photophysics Chirascan (single-table or two-section CircularDichroism + HV) exports.
 */
export function parseCdSpectrum(text: string, filename = 'cd_spectrum.csv'): CdRawSpectrum {
  const lines = text.replace(/\r\n/g, '\n').replace(/\r/g, '\n').split('\n');
  const lowerAll = text.toLowerCase();
  const isJasco =
    lowerAll.includes('xydata') ||
    lowerAll.includes('jasco') ||
    /^\s*(title|yunits|npoints)\b/im.test(text);
  const isChirascan =
    lowerAll.includes('chirascan') ||
    lowerAll.includes('pro-data') ||
    lowerAll.includes('circulardichroism');

  const metadata: Record<string, string> = {};

  // Handle Chirascan multi-block format (CircularDichroism block + optional HV/Voltage block)
  if (isChirascan && lowerAll.includes('circulardichroism')) {
    const cdMap = new Map<number, number>();
    const hvMap = new Map<number, number>();
    let section: 'none' | 'cd' | 'hv' = 'none';

    for (const rawLine of lines) {
      const line = rawLine.trim();
      if (!line) continue;
      const low = line.toLowerCase();
      if (low.startsWith('circulardichroism') || low.includes('circular dichroism')) {
        section = 'cd';
        continue;
      }
      if (low === 'hv' || low.startsWith('hv,') || low.startsWith('high voltage') || low.startsWith('voltage')) {
        section = 'hv';
        continue;
      }
      if (low.startsWith('absorbance') || low.startsWith('available') || low.startsWith('time')) {
        section = 'none';
        continue;
      }
      const cols = splitRow(line);
      if (cols.length >= 2) {
        const wl = Number(cols[0]);
        const val = Number(cols[1]);
        if (Number.isFinite(wl) && Number.isFinite(val) && wl >= 160 && wl <= 400) {
          if (section === 'cd') cdMap.set(wl, val);
          else if (section === 'hv') hvMap.set(wl, val);
        }
      }
    }

    if (cdMap.size >= 5) {
      const wls = Array.from(cdMap.keys()).sort((a, b) => a - b);
      const cdMdeg = wls.map((w) => cdMap.get(w)!);
      const hasHv = hvMap.size >= Math.floor(wls.length * 0.5);
      const htV = hasHv ? wls.map((w) => hvMap.get(w) ?? NaN) : null;
      return {
        name: filename.replace(/\.[^.]+$/, ''),
        sourceFormat: 'chirascan',
        wavelengthNm: wls,
        cdMdeg,
        htV,
        metadata,
      };
    }
  }

  // Standard CSV / TSV / Jasco XYDATA parser
  let inXyData = !isJasco;
  let hasSeenXyMarker = false;
  let wlCol = 0;
  let cdCol = 1;
  let htCol = -1;

  const rows: { wl: number; cd: number; ht: number | null }[] = [];

  for (const rawLine of lines) {
    const line = rawLine.trim();
    if (!line || line.startsWith('#')) continue;

    if (isJasco && !inXyData) {
      if (/^xydata\b/i.test(line)) {
        inXyData = true;
        hasSeenXyMarker = true;
        continue;
      }
      const m = line.match(/^([A-Za-z0-9 _-]+?)[\t,: ]+(.+)$/);
      if (m) metadata[m[1].trim().toUpperCase()] = m[2].trim();
      continue;
    }

    const cols = splitRow(line);
    if (cols.length < 2) continue;

    const firstNum = Number(cols[0]);
    const secondNum = Number(cols[1]);

    // Header row detection
    if (!Number.isFinite(firstNum) || !Number.isFinite(secondNum)) {
      const lows = cols.map((c) => c.toLowerCase());
      const wIdx = lows.findIndex((c) => c.includes('wave') || c === 'nm' || c === 'wl' || c.includes('lambda'));
      const cIdx = lows.findIndex((c) => c.includes('cd') || c.includes('mdeg') || c.includes('ellip') || c.includes('mre'));
      const hIdx = lows.findIndex((c) => c.includes('ht') || c.includes('hv') || c.includes('volt') || c.includes('dynode'));
      if (wIdx >= 0) wlCol = wIdx;
      if (cIdx >= 0 && cIdx !== wlCol) cdCol = cIdx;
      if (hIdx >= 0) htCol = hIdx;
      continue;
    }

    // Auto-detect 3rd numeric column as HT voltage if not already named
    if (htCol < 0 && cols.length >= 3 && Number.isFinite(Number(cols[2]))) {
      htCol = 2;
    }

    const wl = Number(cols[wlCol]);
    const cd = Number(cols[cdCol]);
    const ht = htCol >= 0 && cols[htCol] !== undefined && cols[htCol] !== '' ? Number(cols[htCol]) : null;
    if (Number.isFinite(wl) && Number.isFinite(cd)) {
      rows.push({ wl, cd, ht: ht !== null && Number.isFinite(ht) ? ht : null });
    }
  }

  // Fallback for Jasco files without explicit XYDATA line
  if (rows.length < 5 && isJasco && !hasSeenXyMarker) {
    for (const rawLine of lines) {
      const cols = splitRow(rawLine);
      if (cols.length >= 2) {
        const wl = Number(cols[0]);
        const cd = Number(cols[1]);
        const ht = cols.length >= 3 && Number.isFinite(Number(cols[2])) ? Number(cols[2]) : null;
        if (Number.isFinite(wl) && Number.isFinite(cd) && wl >= 160 && wl <= 400) {
          rows.push({ wl, cd, ht });
        }
      }
    }
  }

  if (rows.length < 5) {
    throw new Error('Could not parse CD spectrum: expected at least 5 numeric rows of (wavelength_nm, cd_mdeg[, ht_v]).');
  }

  rows.sort((a, b) => a.wl - b.wl);
  const hasHt = rows.some((r) => r.ht !== null);

  return {
    name: metadata.TITLE || filename.replace(/\.[^.]+$/, ''),
    sourceFormat: isChirascan ? 'chirascan' : isJasco ? 'jasco' : 'csv',
    wavelengthNm: rows.map((r) => r.wl),
    cdMdeg: rows.map((r) => r.cd),
    htV: hasHt ? rows.map((r) => r.ht ?? NaN) : null,
    metadata,
  };
}

/**
 * Parse CD thermal melt CSV/TXT (`temp_C, cd_mdeg` or `temp_C, mre_222`).
 */
export function parseCdMelt(text: string, filename = 'cd_melt.csv'): CdRawMelt {
  const lines = text.replace(/\r\n/g, '\n').replace(/\r/g, '\n').split('\n');
  const lowerAll = text.toLowerCase();
  const isJasco = lowerAll.includes('xydata') || lowerAll.includes('jasco');
  let inXyData = !isJasco;
  let isAlreadyMre = lowerAll.includes('mre') || lowerAll.includes('deg cm') || lowerAll.includes('dmol');

  const rows: { t: number; y: number }[] = [];
  for (const rawLine of lines) {
    const line = rawLine.trim();
    if (!line || line.startsWith('#')) continue;
    if (isJasco && !inXyData) {
      if (/^xydata\b/i.test(line)) inXyData = true;
      continue;
    }
    const cols = splitRow(line);
    if (cols.length < 2) continue;
    const t = Number(cols[0]);
    const y = Number(cols[1]);
    if (Number.isFinite(t) && Number.isFinite(y)) {
      rows.push({ t, y });
    }
  }

  if (rows.length < 6) {
    throw new Error('Could not parse CD thermal melt: expected at least 6 numeric rows of (temp_C, signal).');
  }

  rows.sort((a, b) => a.t - b.t);
  const maxAbs = Math.max(...rows.map((r) => Math.abs(r.y)));
  if (maxAbs > 500) isAlreadyMre = true;

  return {
    name: filename.replace(/\.[^.]+$/, ''),
    sourceFormat: isJasco ? 'jasco' : 'csv',
    tempC: rows.map((r) => r.t),
    signal: rows.map((r) => r.y),
    isAlreadyMre,
  };
}

/** Heuristic detector: is a dropped CD text file a thermal melt (T in 0–115 °C) rather than a far-UV spectrum (185–260 nm)? */
export function looksLikeCdMelt(text: string): boolean {
  const low = text.toLowerCase();
  if (/\b(temp|temperature|melt|denatur)\b/.test(low) && !/\bwavelength\b/.test(low)) return true;
  const lines = text.split(/\r?\n/);
  const xs: number[] = [];
  for (const l of lines) {
    const cols = splitRow(l);
    if (cols.length >= 2) {
      const x = Number(cols[0]);
      const y = Number(cols[1]);
      if (Number.isFinite(x) && Number.isFinite(y)) xs.push(x);
    }
  }
  if (xs.length >= 6) {
    const minX = Math.min(...xs);
    const maxX = Math.max(...xs);
    if (minX >= 0 && maxX <= 115) return true;
  }
  return false;
}

export interface CdDemoBundle {
  spectrum: CdRawSpectrum;
  buffer: CdRawSpectrum;
  melt: CdRawMelt;
  defaultParams: CdParams;
  description: string;
}

/**
 * Generate realistic, clearly labelled simulated CD demo datasets (spectrum + buffer + thermal melt).
 */
export function generateDemoCd(preset: CdPresetId): CdDemoBundle {
  const presets: Record<
    CdPresetId,
    {
      seed: number;
      name: string;
      description: string;
      weights: [number, number, number, number]; // alpha, beta, turn, coil
      concMgMl: number;
      mrwDa: number;
      nRes: number;
      pathMm: number;
      tmC: number;
      slopeK: number;
      unfoldedMre222: number;
    }
  > = {
    myoglobin: {
      seed: 4101,
      name: 'Simulated α-Helical Protein (Myoglobin-like)',
      description: 'Simulated 74% α-helix protein in 10 mM NaPi, 1 mm cell (HT > 600 V below 193 nm)',
      weights: [0.74, 0.04, 0.08, 0.14],
      concMgMl: 0.2,
      mrwDa: 110.8,
      nRes: 153,
      pathMm: 1.0,
      tmC: 68.4,
      slopeK: 2.6,
      unfoldedMre222: -3200,
    },
    igg_beta: {
      seed: 4102,
      name: 'Simulated β-Sheet Protein (IgG Fab-like)',
      description: 'Simulated β-sandwich Fab domain in 10 mM NaPi, 1 mm cell',
      weights: [0.10, 0.50, 0.17, 0.23],
      concMgMl: 0.25,
      mrwDa: 109.5,
      nRes: 215,
      pathMm: 1.0,
      tmC: 73.1,
      slopeK: 2.9,
      unfoldedMre222: -2800,
    },
    lysozyme_mixed: {
      seed: 4103,
      name: 'Simulated α/β Enzyme (Lysozyme-like)',
      description: 'Simulated mixed α/β globular protein in 10 mM acetate, 1 mm cell',
      weights: [0.38, 0.22, 0.16, 0.24],
      concMgMl: 0.22,
      mrwDa: 111.0,
      nRes: 129,
      pathMm: 1.0,
      tmC: 61.8,
      slopeK: 2.4,
      unfoldedMre222: -3400,
    },
  };

  const cfg = presets[preset];
  const rng = mulberry32(cfg.seed);
  const defaultParams: CdParams = {
    concValue: cfg.concMgMl,
    concUnit: 'mg_mL',
    pathLengthMm: cfg.pathMm,
    mrwDa: cfg.mrwDa,
    nResidues: cfg.nRes,
    htCutoffV: 600,
    excludeAboveHt: true,
    subtractBuffer: true,
  };
  const mreFactor = computeMreFactor(defaultParams);

  const wavelengthNm: number[] = [];
  const sampleMdeg: number[] = [];
  const bufferMdeg: number[] = [];
  const htV: number[] = [];

  for (let lam = 190; lam <= 250; lam += 1) {
    wavelengthNm.push(lam);
    const b = evalCdBasisAt(lam);
    const trueMre =
      cfg.weights[0] * b.alpha +
      cfg.weights[1] * b.beta +
      cfg.weights[2] * b.turn +
      cfg.weights[3] * b.coil;

    // Realistic gentle quartz cuvette + buffer baseline drift in mdeg
    const bufBaseline = 0.35 + 0.55 * Math.exp(-(lam - 190) / 14) + randn(rng) * 0.08;
    // Realistic PMT HT dynode voltage rising sharply below 200 nm (crosses 600 V near 193 nm)
    const ht = 215 + 485 * Math.exp(-(lam - 190) / 8.5) + randn(rng) * 3.5;
    const clampedHt = Math.max(195, Math.min(880, ht));

    // Noise increases at high HT voltage (low photon flux)
    const noiseMdeg = (0.14 + (clampedHt > 550 ? ((clampedHt - 550) / 120) ** 2 * 1.1 : 0)) * randn(rng);
    const netMdeg = trueMre / mreFactor + noiseMdeg;

    bufferMdeg.push(Number(bufBaseline.toFixed(3)));
    sampleMdeg.push(Number((netMdeg + bufBaseline).toFixed(3)));
    htV.push(Number(clampedHt.toFixed(1)));
  }

  // Simulated thermal denaturation ramp (20 -> 90 °C, 2 °C steps) at 222 nm
  const b222 = evalCdBasisAt(222);
  const nativeMre222 =
    cfg.weights[0] * b222.alpha +
    cfg.weights[1] * b222.beta +
    cfg.weights[2] * b222.turn +
    cfg.weights[3] * b222.coil;

  const tempC: number[] = [];
  const meltMdeg: number[] = [];
  for (let t = 20; t <= 90; t += 2) {
    tempC.push(t);
    const trueMreT = evalBoltzmannMelt(t, [nativeMre222, cfg.unfoldedMre222, cfg.tmC, cfg.slopeK]);
    const noiseMre = Math.abs(nativeMre222 - cfg.unfoldedMre222) * 0.018 * randn(rng);
    meltMdeg.push(Number(((trueMreT + noiseMre) / mreFactor).toFixed(3)));
  }

  return {
    spectrum: {
      name: cfg.name,
      sourceFormat: 'simulated',
      wavelengthNm,
      cdMdeg: sampleMdeg,
      htV,
    },
    buffer: {
      name: 'Simulated 10 mM Buffer Blank',
      sourceFormat: 'simulated',
      wavelengthNm: [...wavelengthNm],
      cdMdeg: bufferMdeg,
      htV: htV.map((h) => Math.max(190, h - 18)),
    },
    melt: {
      name: `${cfg.name} — 222 nm Melt`,
      sourceFormat: 'simulated',
      tempC,
      signal: meltMdeg,
      isAlreadyMre: false,
    },
    defaultParams,
    description: cfg.description,
  };
}
