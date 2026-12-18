/**
 * BiophysMap SEC-MALS (Size-Exclusion Chromatography – Multi-Angle Light Scattering) Engine
 *  - Parses elution chromatogram CSV/TSV/TXT: (volume_mL, ls_signal, ri_signal[, uv_signal])
 *  - Optional linear pre/post-elution baseline subtraction
 *  - Exact Wyatt / Zimm formalism optical constant K* = 4*pi^2 * n0^2 * (dn/dc)^2 / (lambda0^4 * N_A)
 *  - Slice-by-slice absolute molar mass M_i across elution peaks (dRI or UV Beer–Lambert concentration)
 *  - Weight-average (Mw), number-average (Mn), z-average (Mz), and dispersity (Mw / Mn) per selectable peak
 *  - Clearly states the single-angle / Rayleigh isotropic limit P(theta) = 1 (valid for Rg < lambda0 / 20)
 */

import { mulberry32, randn } from './math';

export const N_AVOGADRO = 6.02214076e23; // mol^-1

export type SecMalsPresetId = 'bsa_oligomer' | 'mab_agg' | 'heterodimer_complex';
export type SecConcSource = 'ri' | 'uv';

export interface SecPeakBound {
  id: string;
  label: string;
  startMl: number;
  endMl: number;
}

export interface SecMalsParams {
  /** Specific refractive index increment dn/dc in mL/g (0.185 for unmodified proteins) */
  dndcMlG: number;
  /** Solvent refractive index n0 (1.331 for PBS at 658 nm) */
  solventRi: number;
  /** MALS laser vacuum wavelength in nm (typically 658 nm) */
  wavelengthNm: number;
  /** LS detector calibration constant k_LS converting LS signal to excess Rayleigh ratio R (cm^-1 / signal-unit) */
  lsCalibConst: number;
  /** dRI detector calibration constant k_RI converting RI signal to Delta n (RIU / signal-unit) */
  riCalibConst: number;
  /** Concentration detector source ('ri' or 'uv') */
  concSource: SecConcSource;
  /** Optional UV 280 nm extinction coefficient E_0.1% (mL mg^-1 cm^-1 = A280 at 1 mg/mL, 1 cm) */
  uvExtinction01: number;
  /** UV flow cell optical path length in cm */
  uvPathLengthCm: number;
  /** Second virial coefficient A2 in mol mL g^-2 (0 for dilute SEC-MALS) */
  secondVirialA2: number;
  /** Apply linear endpoint baseline subtraction to LS, RI, and UV traces */
  subtractBaseline: boolean;
}

export interface SecMalsRawChromatogram {
  name: string;
  isSimulated: boolean;
  volumeMl: number[];
  lsSignal: number[];
  riSignal: number[];
  uvSignal: number[] | null;
  suggestedPeaks: SecPeakBound[];
}

export interface SecPeakResult {
  id: string;
  label: string;
  startMl: number;
  endMl: number;
  apexMl: number;
  /** Weight-average molar mass in kDa */
  mwKda: number;
  /** Number-average molar mass in kDa */
  mnKda: number;
  /** Z-average molar mass in kDa */
  mzKda: number;
  /** Dispersity Ð = Mw / Mn */
  dispersity: number;
  /** Integrated eluted protein mass in ug */
  massUg: number;
  /** Mass fraction (%) relative to total integrated mass across all defined peaks */
  massFractionPct: number;
  /** Valid concentration slices used inside peak */
  sliceCount: number;
  /** Mean slice molar mass SD across peak (kDa, diagnostic of across-peak homogeneity) */
  molarMassSdKda: number;
}

export interface SecMalsAnalysisResult {
  name: string;
  isSimulated: boolean;
  /** Optical constant K* in mol cm^2 g^-2 */
  kStar: number;
  concSourceUsed: SecConcSource;
  volumeMl: number[];
  lsNet: number[];
  riNet: number[];
  uvNet: number[] | null;
  /** Excess Rayleigh ratio R(theta) in cm^-1 */
  rayleighCm1: number[];
  /** Elution concentration c(V) in g/mL */
  concGmL: number[];
  /** Slice molar mass M(V) in kDa (null outside active peaks or below concentration threshold) */
  molarMassKda: (number | null)[];
  /** Slice molar mass restricted to user-selected peak windows for clean overlay */
  peakMolarMassKda: (number | null)[];
  peaks: SecPeakResult[];
  zimmAssumption: string;
}

export const SECMALS_ZIMM_NOTE =
  'Molar mass is computed via the Zimm equation K*c / R(θ) = 1/(M·P(θ)) + 2A₂c in the Rayleigh isotropic limit (P(θ) = 1, accurate for globular macromolecules with Rg < λ₀/20 ≈ 30 nm; multi-angle Zimm/Debye extrapolation is required to determine Rg and angular correction for larger particles).';

/** Compute optical constant K* = 4 * pi^2 * n0^2 * (dn/dc)^2 / (lambda0_cm^4 * N_A) in mol cm^2 g^-2. */
export function computeOpticalConstantKStar(
  solventRi: number,
  dndcMlG: number,
  wavelengthNm: number,
): number {
  const lamCm = Math.max(1e-6, wavelengthNm * 1e-7); // 1 nm = 1e-7 cm
  const num = 4 * Math.PI * Math.PI * solventRi * solventRi * dndcMlG * dndcMlG;
  const den = Math.pow(lamCm, 4) * N_AVOGADRO;
  return num / den;
}

/** Linear baseline subtraction anchored on first 5% and last 5% of elution trace. */
function subtractLinearBaseline(xs: number[], ys: number[]): number[] {
  const n = xs.length;
  if (n < 6) return [...ys];
  const edge = Math.max(3, Math.floor(n * 0.05));
  let xL = 0, yL = 0, xR = 0, yR = 0;
  for (let i = 0; i < edge; i++) {
    xL += xs[i];
    yL += ys[i];
    xR += xs[n - 1 - i];
    yR += ys[n - 1 - i];
  }
  xL /= edge;
  yL /= edge;
  xR /= edge;
  yR /= edge;
  const slope = xR !== xL ? (yR - yL) / (xR - xL) : 0;
  return ys.map((y, i) => y - (yL + slope * (xs[i] - xL)));
}

/** Automatically detect prominent elution peak bounds from concentration trace. */
export function autoDetectSecPeaks(volumeMl: number[], concSignal: number[]): SecPeakBound[] {
  const n = volumeMl.length;
  if (n < 10) return [];
  const net = subtractLinearBaseline(volumeMl, concSignal);
  const maxS = Math.max(...net);
  if (!(maxS > 0)) return [];

  // Smooth gently (3-point moving average) to avoid noise false-maxima
  const sm = net.map((_, i) => {
    const a = net[Math.max(0, i - 1)];
    const b = net[i];
    const c = net[Math.min(n - 1, i + 1)];
    return (a + 2 * b + c) / 4;
  });

  const apexIndices: number[] = [];
  const minPeakHeight = maxS * 0.06;
  for (let i = 2; i < n - 2; i++) {
    if (sm[i] >= minPeakHeight && sm[i] >= sm[i - 1] && sm[i] >= sm[i + 1] && sm[i] > sm[i - 2] && sm[i] > sm[i + 2]) {
      // Avoid duplicate detections within 0.35 mL
      if (apexIndices.length === 0 || volumeMl[i] - volumeMl[apexIndices[apexIndices.length - 1]] > 0.35) {
        apexIndices.push(i);
      } else if (sm[i] > sm[apexIndices[apexIndices.length - 1]]) {
        apexIndices[apexIndices.length - 1] = i;
      }
    }
  }

  // Keep up to 3 largest peaks sorted in elution order
  apexIndices.sort((a, b) => sm[b] - sm[a]);
  const chosen = apexIndices.slice(0, 3).sort((a, b) => a - b);

  return chosen.map((apex, idx) => {
    const peakH = sm[apex];
    const thresh = peakH * 0.08;
    let left = apex;
    while (left > 0 && sm[left] > thresh) {
      if (left < apex && sm[left - 1] > sm[left] * 1.05 && sm[left] < peakH * 0.5) break;
      left--;
    }
    let right = apex;
    while (right < n - 1 && sm[right] > thresh) {
      if (right > apex && sm[right + 1] > sm[right] * 1.05 && sm[right] < peakH * 0.5) break;
      right++;
    }
    return {
      id: `peak_${idx + 1}`,
      label: `Peak ${idx + 1}`,
      startMl: Number(volumeMl[left].toFixed(2)),
      endMl: Number(volumeMl[right].toFixed(2)),
    };
  });
}

/**
 * Full SEC-MALS Zimm molar-mass analysis across user-selectable peak bounds.
 */
export function analyzeSecMals(
  raw: SecMalsRawChromatogram,
  params: SecMalsParams,
  peakBounds: SecPeakBound[],
): SecMalsAnalysisResult {
  const { volumeMl } = raw;
  const n = volumeMl.length;

  const lsNet = params.subtractBaseline ? subtractLinearBaseline(volumeMl, raw.lsSignal) : [...raw.lsSignal];
  const riNet = params.subtractBaseline ? subtractLinearBaseline(volumeMl, raw.riSignal) : [...raw.riSignal];
  const uvNet = raw.uvSignal
    ? params.subtractBaseline
      ? subtractLinearBaseline(volumeMl, raw.uvSignal)
      : [...raw.uvSignal]
    : null;

  const concSourceUsed: SecConcSource = params.concSource === 'uv' && uvNet ? 'uv' : 'ri';
  const kStar = computeOpticalConstantKStar(params.solventRi, params.dndcMlG, params.wavelengthNm);

  const rayleighCm1 = lsNet.map((s) => s * params.lsCalibConst);
  const concGmL = volumeMl.map((_, i) => {
    if (concSourceUsed === 'uv' && uvNet) {
      const denom = Math.max(1e-6, params.uvExtinction01 * params.uvPathLengthCm);
      // A280 / (E_0.1% * l_cm) gives mg/mL -> * 1e-3 gives g/mL
      return (uvNet[i] / denom) * 1e-3;
    }
    const dndc = Math.max(1e-6, params.dndcMlG);
    return (riNet[i] * params.riCalibConst) / dndc;
  });

  const maxConc = Math.max(0, ...concGmL);
  const globalConcThresh = maxConc * 0.02;

  const molarMassKda: (number | null)[] = volumeMl.map((_, i) => {
    const c = concGmL[i];
    const R = rayleighCm1[i];
    if (!(c > globalConcThresh) || !(R > 0)) return null;
    const invM = (kStar * c) / R - 2 * params.secondVirialA2 * c;
    if (!(invM > 0)) return null;
    const mDa = 1 / invM;
    if (!Number.isFinite(mDa) || mDa <= 0 || mDa > 1e9) return null;
    return mDa / 1000;
  });

  // Compute slice volume increments dV_i (mL)
  const dV = volumeMl.map((v, i) => {
    if (n <= 1) return 0;
    if (i === 0) return Math.max(0, volumeMl[1] - v);
    if (i === n - 1) return Math.max(0, v - volumeMl[n - 2]);
    return Math.max(0, (volumeMl[i + 1] - volumeMl[i - 1]) / 2);
  });

  const peakMolarMassKda: (number | null)[] = new Array(n).fill(null);

  const rawPeakResults: SecPeakResult[] = peakBounds.map((pb) => {
    const lo = Math.min(pb.startMl, pb.endMl);
    const hi = Math.max(pb.startMl, pb.endMl);

    // Find peak maximum concentration inside window
    let peakMaxC = 0;
    let apexMl = (lo + hi) / 2;
    for (let i = 0; i < n; i++) {
      if (volumeMl[i] >= lo && volumeMl[i] <= hi && concGmL[i] > peakMaxC) {
        peakMaxC = concGmL[i];
        apexMl = volumeMl[i];
      }
    }
    const localThresh = Math.max(globalConcThresh * 0.5, peakMaxC * 0.05);

    let sumMass = 0;       // sum(c_i * dV_i) [g]
    let sumMassM = 0;      // sum(c_i * dV_i * M_i) [g * Da]
    let sumMassDivM = 0;   // sum(c_i * dV_i / M_i) [g / Da]
    let sumMassM2 = 0;     // sum(c_i * dV_i * M_i^2)
    let sliceCount = 0;
    const sliceMsKda: number[] = [];

    for (let i = 0; i < n; i++) {
      const v = volumeMl[i];
      if (v < lo || v > hi) continue;
      const c = concGmL[i];
      const mKda = molarMassKda[i];
      if (c > localThresh && mKda !== null && mKda > 0) {
        peakMolarMassKda[i] = mKda;
        const mDa = mKda * 1000;
        const dm = c * dV[i];
        sumMass += dm;
        sumMassM += dm * mDa;
        sumMassDivM += dm / mDa;
        sumMassM2 += dm * mDa * mDa;
        sliceCount++;
        sliceMsKda.push(mKda);
      }
    }

    const mwDa = sumMass > 0 ? sumMassM / sumMass : NaN;
    const mnDa = sumMassDivM > 0 ? sumMass / sumMassDivM : NaN;
    const mzDa = sumMassM > 0 ? sumMassM2 / sumMassM : NaN;
    const mwKda = mwDa / 1000;
    const mnKda = mnDa / 1000;
    const mzKda = mzDa / 1000;
    const dispersity = Number.isFinite(mwDa) && Number.isFinite(mnDa) && mnDa > 0 ? mwDa / mnDa : NaN;

    let molarMassSdKda = 0;
    if (sliceMsKda.length > 1) {
      const meanM = sliceMsKda.reduce((a, b) => a + b, 0) / sliceMsKda.length;
      const varM = sliceMsKda.reduce((acc, m) => acc + (m - meanM) ** 2, 0) / (sliceMsKda.length - 1);
      molarMassSdKda = Math.sqrt(varM);
    }

    return {
      id: pb.id,
      label: pb.label,
      startMl: lo,
      endMl: hi,
      apexMl,
      mwKda,
      mnKda,
      mzKda,
      dispersity,
      massUg: sumMass * 1e6,
      massFractionPct: 0,
      sliceCount,
      molarMassSdKda,
    };
  });

  const totalMassUg = rawPeakResults.reduce((acc, p) => acc + (Number.isFinite(p.massUg) ? p.massUg : 0), 0);
  const peaks = rawPeakResults.map((p) => ({
    ...p,
    massFractionPct: totalMassUg > 0 ? (p.massUg / totalMassUg) * 100 : 0,
  }));

  return {
    name: raw.name,
    isSimulated: raw.isSimulated,
    kStar,
    concSourceUsed,
    volumeMl,
    lsNet,
    riNet,
    uvNet,
    rayleighCm1,
    concGmL,
    molarMassKda,
    peakMolarMassKda,
    peaks,
    zimmAssumption: SECMALS_ZIMM_NOTE,
  };
}

/**
 * Parse SEC-MALS chromatogram CSV/TSV/TXT: (volume_mL, ls_signal, ri_signal[, uv_signal]).
 */
export function parseSecMalsCsv(text: string, filename = 'secmals.csv'): SecMalsRawChromatogram {
  const lines = text.replace(/\r\n/g, '\n').replace(/\r/g, '\n').split('\n');
  let vCol = 0;
  let lsCol = 1;
  let riCol = 2;
  let uvCol = -1;

  const rows: { v: number; ls: number; ri: number; uv: number | null }[] = [];

  for (const rawLine of lines) {
    const line = rawLine.trim();
    if (!line || line.startsWith('#')) continue;
    const cols = line.includes(',')
      ? line.split(',').map((s) => s.trim())
      : line.includes('\t')
        ? line.split('\t').map((s) => s.trim())
        : line.split(/\s+/);
    if (cols.length < 3) continue;

    const n0 = Number(cols[0]);
    const n1 = Number(cols[1]);
    const n2 = Number(cols[2]);

    if (!Number.isFinite(n0) || !Number.isFinite(n1) || !Number.isFinite(n2)) {
      const lows = cols.map((c) => c.toLowerCase());
      const vi = lows.findIndex((c) => c.includes('vol') || c.includes('ml') || c.includes('time') || c.includes('min'));
      const li = lows.findIndex((c) => /\bls\b|mals|light|rayleigh|90/.test(c));
      const ri = lows.findIndex((c) => /\bri\b|dri|refr/.test(c));
      const ui = lows.findIndex((c) => /\buv\b|280|abs/.test(c));
      if (vi >= 0) vCol = vi;
      if (li >= 0) lsCol = li;
      if (ri >= 0) riCol = ri;
      if (ui >= 0) uvCol = ui;
      continue;
    }

    if (uvCol < 0 && cols.length >= 4 && Number.isFinite(Number(cols[3]))) {
      uvCol = 3;
    }

    const v = Number(cols[vCol]);
    const ls = Number(cols[lsCol]);
    const ri = Number(cols[riCol]);
    const uv = uvCol >= 0 && cols[uvCol] !== undefined && cols[uvCol] !== '' ? Number(cols[uvCol]) : null;
    if (Number.isFinite(v) && Number.isFinite(ls) && Number.isFinite(ri)) {
      rows.push({ v, ls, ri, uv: uv !== null && Number.isFinite(uv) ? uv : null });
    }
  }

  if (rows.length < 10) {
    throw new Error('Could not parse SEC-MALS CSV: expected at least 10 rows of (volume_mL, ls_signal, ri_signal[, uv_signal]).');
  }

  rows.sort((a, b) => a.v - b.v);
  const volumeMl = rows.map((r) => r.v);
  const lsSignal = rows.map((r) => r.ls);
  const riSignal = rows.map((r) => r.ri);
  const hasUv = rows.some((r) => r.uv !== null);
  const uvSignal = hasUv ? rows.map((r) => r.uv ?? 0) : null;
  const suggestedPeaks = autoDetectSecPeaks(volumeMl, riSignal);

  return {
    name: filename.replace(/\.[^.]+$/, ''),
    isSimulated: false,
    volumeMl,
    lsSignal,
    riSignal,
    uvSignal,
    suggestedPeaks:
      suggestedPeaks.length > 0
        ? suggestedPeaks
        : [
            {
              id: 'peak_1',
              label: 'Peak 1',
              startMl: Number((volumeMl[0] + (volumeMl[volumeMl.length - 1] - volumeMl[0]) * 0.25).toFixed(2)),
              endMl: Number((volumeMl[0] + (volumeMl[volumeMl.length - 1] - volumeMl[0]) * 0.75).toFixed(2)),
            },
          ],
  };
}

export interface SecMalsDemoBundle {
  raw: SecMalsRawChromatogram;
  defaultParams: SecMalsParams;
  description: string;
}

/**
 * Generate realistic simulated SEC-MALS chromatograms (clearly labelled as simulated).
 */
export function generateDemoSecMals(preset: SecMalsPresetId): SecMalsDemoBundle {
  const presets: Record<
    SecMalsPresetId,
    {
      seed: number;
      name: string;
      description: string;
      uvExt01: number;
      vMin: number;
      vMax: number;
      species: {
        label: string;
        centerMl: number;
        sigmaMl: number;
        /** Peak apex concentration in mg/mL */
        apexMgMl: number;
        /** True molar mass in kDa */
        mwKda: number;
        /** Slight molar-mass gradient across peak (kDa/mL, 0 = strictly monodisperse, >0 = slight polydispersity) */
        slopeKdaPerMl: number;
        startMl: number;
        endMl: number;
      }[];
    }
  > = {
    bsa_oligomer: {
      seed: 6101,
      name: 'Simulated BSA Standard (Superdex 200)',
      description: 'Simulated BSA monomer (66.4 kDa, 80% mass) + dimer (132.9 kDa, 16%) + trimer (199 kDa, 4%)',
      uvExt01: 0.667,
      vMin: 9.0,
      vMax: 17.5,
      species: [
        { label: 'Trimer', centerMl: 11.25, sigmaMl: 0.22, apexMgMl: 0.032, mwKda: 199.3, slopeKdaPerMl: -14, startMl: 10.75, endMl: 11.72 },
        { label: 'Dimer', centerMl: 12.42, sigmaMl: 0.24, apexMgMl: 0.135, mwKda: 132.9, slopeKdaPerMl: -4.5, startMl: 11.90, endMl: 12.95 },
        { label: 'Monomer', centerMl: 14.15, sigmaMl: 0.27, apexMgMl: 0.62, mwKda: 66.43, slopeKdaPerMl: -1.2, startMl: 13.55, endMl: 14.78 },
      ],
    },
    mab_agg: {
      seed: 6102,
      name: 'Simulated IgG1 mAb + HMW Aggregate',
      description: 'Simulated therapeutic IgG1 monomer (148.5 kDa, 91% mass) + HMW dimer/oligomer (~315 kDa, 9%)',
      uvExt01: 1.42,
      vMin: 8.5,
      vMax: 16.5,
      species: [
        { label: 'HMW Agg.', centerMl: 10.65, sigmaMl: 0.28, apexMgMl: 0.055, mwKda: 315.0, slopeKdaPerMl: -55, startMl: 10.05, endMl: 11.30 },
        { label: 'mAb Monomer', centerMl: 12.65, sigmaMl: 0.26, apexMgMl: 0.56, mwKda: 148.5, slopeKdaPerMl: -2.0, startMl: 12.05, endMl: 13.28 },
      ],
    },
    heterodimer_complex: {
      seed: 6103,
      name: 'Simulated 1:1 Protein Complex + Free Subunit',
      description: 'Simulated 96.2 kDa heterodimer (70% mass) resolved from 41.8 kDa excess free subunit (30%)',
      uvExt01: 1.05,
      vMin: 9.5,
      vMax: 18.0,
      species: [
        { label: '1:1 Complex', centerMl: 12.80, sigmaMl: 0.25, apexMgMl: 0.44, mwKda: 96.2, slopeKdaPerMl: -2.5, startMl: 12.22, endMl: 13.40 },
        { label: 'Free Subunit', centerMl: 15.10, sigmaMl: 0.28, apexMgMl: 0.17, mwKda: 41.8, slopeKdaPerMl: -1.0, startMl: 14.48, endMl: 15.72 },
      ],
    },
  };

  const cfg = presets[preset];
  const rng = mulberry32(cfg.seed);

  const defaultParams: SecMalsParams = {
    dndcMlG: 0.185,
    solventRi: 1.331,
    wavelengthNm: 658,
    lsCalibConst: 5.0e-5,
    riCalibConst: 1.0e-4,
    concSource: 'ri',
    uvExtinction01: cfg.uvExt01,
    uvPathLengthCm: 1.0,
    secondVirialA2: 0,
    subtractBaseline: true,
  };

  const kStar = computeOpticalConstantKStar(
    defaultParams.solventRi,
    defaultParams.dndcMlG,
    defaultParams.wavelengthNm,
  );

  const nPts = 220;
  const volumeMl: number[] = [];
  const lsSignal: number[] = [];
  const riSignal: number[] = [];
  const uvSignal: number[] = [];

  for (let i = 0; i < nPts; i++) {
    const v = cfg.vMin + (i / (nPts - 1)) * (cfg.vMax - cfg.vMin);
    let totalConcGmL = 0;
    let totalRayleigh = 0;

    for (const sp of cfg.species) {
      const z = (v - sp.centerMl) / sp.sigmaMl;
      const cMgMl = sp.apexMgMl * Math.exp(-0.5 * z * z);
      const cGmL = cMgMl * 1e-3;
      const localMwDa = Math.max(5000, (sp.mwKda + sp.slopeKdaPerMl * (v - sp.centerMl)) * 1000);
      totalConcGmL += cGmL;
      totalRayleigh += kStar * cGmL * localMwDa;
    }

    // Add realistic small baseline drift + detector electronic noise
    const frac = i / (nPts - 1);
    const riBaseline = 0.012 + 0.004 * frac;
    const lsBaseline = 0.005 + 0.002 * frac;
    const uvBaseline = 0.004 + 0.001 * frac;

    const riV = (totalConcGmL * defaultParams.dndcMlG) / defaultParams.riCalibConst + riBaseline + randn(rng) * 0.0012;
    const lsV = totalRayleigh / defaultParams.lsCalibConst + lsBaseline + randn(rng) * 0.00055;
    const uvAU = totalConcGmL * 1e3 * defaultParams.uvExtinction01 * defaultParams.uvPathLengthCm + uvBaseline + randn(rng) * 0.0009;

    volumeMl.push(Number(v.toFixed(4)));
    lsSignal.push(Number(lsV.toFixed(6)));
    riSignal.push(Number(riV.toFixed(6)));
    uvSignal.push(Number(uvAU.toFixed(6)));
  }

  const suggestedPeaks: SecPeakBound[] = cfg.species.map((sp, idx) => ({
    id: `peak_${idx + 1}`,
    label: sp.label,
    startMl: sp.startMl,
    endMl: sp.endMl,
  }));

  return {
    raw: {
      name: cfg.name,
      isSimulated: true,
      volumeMl,
      lsSignal,
      riSignal,
      uvSignal,
      suggestedPeaks,
    },
    defaultParams,
    description: cfg.description,
  };
}
