/**
 * NMRMap Engine — Open-Source MestReNova (Mnova) Core
 *  - Real JCAMP-DX (.jdx/.dx) 1D & 2D NTUPLES parser (AFFN/PAC + ASDF SQZ/DIF/DUP, real metadata)
 *  - Bruker acqus/procs/proc2s parameter parser + 1r/fid (Cooley-Tukey Radix-2 FFT + GRPDLY group-delay correction)
 *    + Bruker 2rr submatrix-untiled 2D NMR parser
 *  - Canonical solvent residual referencing (Fulmer et al., Organometallics 2010, 29, 2176)
 *  - 1H, 13C{1H} decoupled (220 -> 0 ppm), and DEPT-135 phased (CH/CH3 up, CH2 down) processing
 *  - Real marching-squares multi-level 2D contour extraction (positive & negative levels) + F1/F2 projections
 *  - ACS / J. Med. Chem. / J. Org. Chem. SI experimental text generator with optional atom assignments
 */

export type NmrNucleus = '1H' | '13C';
export type NmrExperiment1D = '1H' | '13C' | 'DEPT-135';
export type NmrExperiment2D = 'COSY' | 'HSQC';

export interface SolventReference {
  id: string;
  label: string;
  h1Ppm: number;
  c13Ppm: number | null;
  aliases: string[];
}

/** Canonical NMR residual solvent shifts (Fulmer et al., Organometallics 2010, 29, 2176–2179) */
export const SOLVENT_REFERENCES: SolventReference[] = [
  { id: 'CDCl3', label: 'CDCl₃', h1Ppm: 7.26, c13Ppm: 77.16, aliases: ['cdcl3', 'chloroform-d', 'chloroform', 'chl3'] },
  { id: 'DMSO-d6', label: 'DMSO-d₆', h1Ppm: 2.50, c13Ppm: 39.52, aliases: ['dmso-d6', 'dmso', 'dmsod6', 'd6-dmso', 'dimethylsulfoxide'] },
  { id: 'D2O', label: 'D₂O', h1Ppm: 4.79, c13Ppm: null, aliases: ['d2o', 'water', 'h2o+d2o', 'deuteriumoxide'] },
  { id: 'CD3OD', label: 'CD₃OD', h1Ppm: 3.31, c13Ppm: 49.00, aliases: ['cd3od', 'meod', 'meod-d4', 'methanol-d4', 'methanol', 'd4-meoh'] },
  { id: 'Acetone-d6', label: 'Acetone-d₆', h1Ppm: 2.05, c13Ppm: 29.84, aliases: ['acetone-d6', 'acetone', 'd6-acetone'] },
  { id: 'CD3CN', label: 'CD₃CN', h1Ppm: 1.94, c13Ppm: 1.32, aliases: ['cd3cn', 'mecn', 'acetonitrile-d3', 'acetonitrile'] },
  { id: 'CD2Cl2', label: 'CD₂Cl₂', h1Ppm: 5.32, c13Ppm: 53.84, aliases: ['cd2cl2', 'dcm-d2', 'dichloromethane-d2'] },
  { id: 'C6D6', label: 'C₆D₆', h1Ppm: 7.16, c13Ppm: 128.06, aliases: ['c6d6', 'benzene-d6', 'benzene'] },
];

export function normalizeSolventName(raw: string | undefined | null): string {
  if (!raw) return 'CDCl3';
  const clean = raw.replace(/[<>]/g, '').trim();
  if (!clean) return 'CDCl3';
  const key = clean.toLowerCase().replace(/[\s_]+/g, '');
  for (const s of SOLVENT_REFERENCES) {
    if (s.id.toLowerCase() === key || s.aliases.includes(key)) return s.id;
  }
  // Partial match fallback
  for (const s of SOLVENT_REFERENCES) {
    if (s.aliases.some((a) => key.includes(a))) return s.id;
  }
  return clean;
}

export function getSolventReference(solvent: string): SolventReference | undefined {
  const norm = normalizeSolventName(solvent);
  return SOLVENT_REFERENCES.find((s) => s.id.toLowerCase() === norm.toLowerCase());
}

export interface BrukerParams {
  sfo1?: number;
  bf1?: number;
  sf?: number;
  sw?: number;
  swH?: number;
  swP?: number;
  o1?: number;
  o1p?: number;
  offset?: number;
  nuc1?: string;
  solvent?: string;
  grpdly?: number;
  bytorda?: number; // 0 = little-endian, 1 = big-endian
  bytordp?: number;
  dtypa?: number;   // 0 = int32, 2 = float64
  dtypp?: number;
  ncProc?: number;
  si?: number;
  td?: number;
  xdim?: number;
  pulprog?: string;
  decim?: number;
  dspfvs?: number;
}

export interface NmrMultiplet {
  id: string;
  centerPpm: number;
  startPpm: number;
  endPpm: number;
  pattern: 's' | 'd' | 't' | 'q' | 'dd' | 'm';
  jHz: number[];
  rawArea: number;
  protons: number;
  peakPpms: number[];
  maxIntensity: number;
  /** Signed intensity for DEPT-135 (positive = CH/CH3, negative = CH2) */
  deptPhase?: 'up' | 'down' | null;
  assignment?: string;
}

export interface CosyCrossPeak {
  ppm1: number;
  ppm2: number;
  strength: number;
  label: string;
}

export interface NmrSpectrum {
  name: string;
  smiles: string;
  solvent: string;
  freqMHz: number;
  nucleus: NmrNucleus;
  experiment?: NmrExperiment1D;
  ppm: Float32Array;       // descending ppm (e.g. 9.0 -> 0.0 or 220 -> 0)
  real: Float32Array;
  imag: Float32Array;      // imaginary channel for true phase rotation
  source: 'demo' | 'uploaded';
  simulated?: boolean;
  metadataSource?: 'demo' | 'jcamp' | 'bruker' | 'default';
  grpdlyApplied?: number;
  brukerParams?: BrukerParams;
  cosyPeaks: CosyCrossPeak[];
}

export interface ProcessNmrOptions {
  ppmOffset?: number;
  freqMHzOverride?: number;
  solventOverride?: string;
  assignments?: Record<string, string>;
}

export interface ProcessedNmr {
  ppm: Float32Array;
  intensity: Float32Array;
  multiplets: NmrMultiplet[];
  acsText: string;
  freqMHz: number;
  solvent: string;
  experiment: NmrExperiment1D;
}

export interface SolventRefResult {
  ok: boolean;
  targetPpm: number;
  observedPpm?: number;
  deltaPpm: number;
  message: string;
}

export interface Nmr2DCrossPeak {
  f2Ppm: number;
  f1Ppm: number;
  intensity: number;
  sign: 1 | -1;
  label: string;
}

export interface Nmr2DSpectrum {
  name: string;
  experiment: NmrExperiment2D;
  source: 'demo' | 'uploaded';
  simulated: boolean;
  rows: number;          // F1 indirect dimension
  cols: number;          // F2 direct dimension
  f1Ppm: Float32Array;   // length = rows, descending ppm
  f2Ppm: Float32Array;   // length = cols, descending ppm
  f1Nucleus: NmrNucleus;
  f2Nucleus: NmrNucleus;
  /** Row-major signed intensity grid [row * cols + col] */
  matrix: Float32Array;
  /** 1D F1 sky projection (length = rows) */
  f1Proj: Float32Array;
  /** 1D F2 sky projection (length = cols) */
  f2Proj: Float32Array;
  freqMHzF2: number;
  freqMHzF1: number;
  solvent: string;
  crossPeaks: Nmr2DCrossPeak[];
}

export interface ContourLevel {
  level: number;
  sign: 1 | -1;
  levelIdx: number;
  /** Connected polylines in normalized grid coordinates [colFrac in 0..1, rowFrac in 0..1] */
  polylines: [number, number][][];
}

export interface MarchingSquaresOptions {
  nLevels?: number;
  baseFraction?: number;
  levelFactor?: number;
  includeNegative?: boolean;
}

/** In-place Radix-2 Cooley-Tukey FFT for real Bruker raw FID transformation */
export function fftRadix2(re: Float32Array, im: Float32Array): void {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      [re[i], re[j]] = [re[j], re[i]];
      [im[i], im[j]] = [im[j], im[i]];
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (-2 * Math.PI) / len;
    const wlenRe = Math.cos(ang);
    const wlenIm = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let wRe = 1;
      let wIm = 0;
      for (let j = 0; j < len / 2; j++) {
        const uRe = re[i + j];
        const uIm = im[i + j];
        const vRe = re[i + j + len / 2] * wRe - im[i + j + len / 2] * wIm;
        const vIm = re[i + j + len / 2] * wIm + im[i + j + len / 2] * wRe;
        re[i + j] = uRe + vRe;
        im[i + j] = uIm + vIm;
        re[i + j + len / 2] = uRe - vRe;
        im[i + j + len / 2] = uIm - vIm;
        const nextWRe = wRe * wlenRe - wIm * wlenIm;
        wIm = wRe * wlenIm + wIm * wlenRe;
        wRe = nextWRe;
      }
    }
  }
}

/** Hilbert-like imaginary approximation when uploaded 1D file only provides real intensity */
function approximateImag(real: Float32Array): Float32Array {
  const n = real.length;
  const im = new Float32Array(n);
  for (let i = 2; i < n - 2; i++) {
    im[i] = (real[i + 1] - real[i - 1]) * 0.65 + (real[i + 2] - real[i - 2]) * 0.25;
  }
  return im;
}

/**
 * Legacy Bruker digital filter group-delay lookup (DECIM / DSPFVS) when GRPDLY <= 0.
 * Reference: Bruker TopSpin / nmrglue `bruker.remove_digital_filter`.
 */
function lookupBrukerGrpdly(decim?: number, dspfvs?: number): number {
  if (!decim || !dspfvs) return 0;
  const table10: Record<number, number> = {
    2: 44.75, 3: 33.5, 4: 66.625, 6: 59.0833, 8: 68.5625, 12: 60.375,
    16: 69.5313, 24: 61.0208, 32: 70.0156, 48: 61.3438, 64: 70.2578,
    96: 61.5052, 128: 70.3789, 192: 61.5859, 256: 70.4395, 384: 61.6263,
    512: 70.4697, 768: 61.6465, 1024: 70.4849, 1536: 61.6566, 2048: 70.4924,
  };
  const table11: Record<number, number> = {
    2: 46.0, 3: 36.5, 4: 48.0, 6: 50.1667, 8: 53.25, 12: 69.5,
    16: 72.25, 24: 70.1667, 32: 72.75, 48: 70.5, 64: 73.0,
    96: 70.6667, 128: 72.5, 192: 71.3333, 256: 72.25, 384: 71.6667,
    512: 72.125, 768: 71.8333, 1024: 72.0625, 1536: 71.9167, 2048: 72.0313,
  };
  const table12: Record<number, number> = {
    2: 46.311, 3: 36.53, 4: 47.87, 6: 50.229, 8: 53.289, 12: 69.551,
    16: 71.6, 24: 70.184, 32: 72.138, 48: 70.528, 64: 72.348,
    96: 70.7, 128: 72.524, 192: 71.333, 256: 72.25, 384: 71.667,
    512: 72.125, 768: 71.833, 1024: 72.063, 1536: 71.917, 2048: 72.031,
  };
  if (dspfvs === 10) return table10[decim] ?? 0;
  if (dspfvs === 11) return table11[decim] ?? 0;
  if (dspfvs === 12) return table12[decim] ?? 0;
  return 0;
}

/**
 * Parse Bruker JCAMP-style acquisition/processing parameter files (`acqus`, `procs`, `proc2s`).
 * Extracts SFO1, BF1, SF, SW, SW_h, SW_p, O1, O1P, OFFSET, NUC1, SOLVENT, GRPDLY,
 * BYTORDA/BYTORDP, DTYPA/DTYPP, NC_proc, SI, TD, XDIM, PULPROG, DECIM, DSPFVS.
 */
export function parseBrukerParams(text: string): BrukerParams {
  const out: BrukerParams = {};
  const lines = text.split(/\r?\n/);

  const parseNum = (v: string): number | undefined => {
    const n = parseFloat(v.trim());
    return Number.isFinite(n) ? n : undefined;
  };
  const parseStr = (v: string): string => v.replace(/[<>]/g, '').trim();

  for (const line of lines) {
    const m = line.match(/^##\$([A-Za-z0-9_]+)=\s*(.*)$/);
    if (!m) continue;
    const key = m[1].toUpperCase();
    const val = m[2].trim();

    switch (key) {
      case 'SFO1': out.sfo1 = parseNum(val); break;
      case 'BF1': out.bf1 = parseNum(val); break;
      case 'SF': out.sf = parseNum(val); break;
      case 'SW': out.sw = parseNum(val); break;
      case 'SW_H': out.swH = parseNum(val); break;
      case 'SW_P': out.swP = parseNum(val); break;
      case 'O1': out.o1 = parseNum(val); break;
      case 'O1P': out.o1p = parseNum(val); break;
      case 'OFFSET': out.offset = parseNum(val); break;
      case 'NUC1': out.nuc1 = parseStr(val); break;
      case 'SOLVENT': out.solvent = normalizeSolventName(parseStr(val)); break;
      case 'GRPDLY': out.grpdly = parseNum(val); break;
      case 'BYTORDA': out.bytorda = parseNum(val); break;
      case 'BYTORDP': out.bytordp = parseNum(val); break;
      case 'DTYPA': out.dtypa = parseNum(val); break;
      case 'DTYPP': out.dtypp = parseNum(val); break;
      case 'NC_PROC': out.ncProc = parseNum(val); break;
      case 'SI': out.si = parseNum(val); break;
      case 'TD': out.td = parseNum(val); break;
      case 'XDIM': out.xdim = parseNum(val); break;
      case 'PULPROG': out.pulprog = parseStr(val); break;
      case 'DECIM': out.decim = parseNum(val); break;
      case 'DSPFVS': out.dspfvs = parseNum(val); break;
      default: break;
    }
  }

  // Fallback to legacy DECIM/DSPFVS table if GRPDLY is absent or negative
  if ((out.grpdly === undefined || out.grpdly < 0) && out.decim && out.dspfvs) {
    const legacy = lookupBrukerGrpdly(out.decim, out.dspfvs);
    if (legacy > 0) out.grpdly = legacy;
  }
  return out;
}

function normalizeNucleus(raw: string | undefined, fallbackMaxPpm?: number): NmrNucleus {
  if (raw) {
    const clean = raw.replace(/[\^<>]/g, '').trim().toUpperCase();
    if (clean.includes('13C') || clean === 'C13' || clean === 'C') return '13C';
    if (clean.includes('1H') || clean === 'H1' || clean === 'H') return '1H';
  }
  if (fallbackMaxPpm !== undefined && fallbackMaxPpm > 30) return '13C';
  return '1H';
}

/** Generate realistic Lorentzian ¹H NMR spectrum with authentic real + dispersion channels */
export function generateDemoNmr(compound: 'ibuprofen_ester' | 'aspirin' = 'ibuprofen_ester'): NmrSpectrum {
  const N = 2048;
  const freqMHz = compound === 'ibuprofen_ester' ? 500 : 400;
  const maxPpm = compound === 'ibuprofen_ester' ? 8.5 : 8.8;
  const minPpm = 0.0;
  const ppm = new Float32Array(N);
  const real = new Float32Array(N);
  const imag = new Float32Array(N);

  for (let i = 0; i < N; i++) {
    ppm[i] = maxPpm - (i / (N - 1)) * (maxPpm - minPpm);
  }

  const addPeak = (center: number, height: number, widthPpm: number) => {
    for (let i = 0; i < N; i++) {
      const dx = (ppm[i] - center) / widthPpm;
      const denom = 1 + dx * dx;
      real[i] += height / denom;
      imag[i] += (height * dx) / denom;
    }
  };

  const addMultiplet = (center: number, pattern: 's' | 'd' | 't' | 'q' | 'dd', j1Hz: number, j2Hz: number, protons: number, lw = 0.0055) => {
    const j1 = j1Hz / freqMHz;
    const j2 = j2Hz / freqMHz;
    const baseH = protons * 18;
    if (pattern === 's') {
      addPeak(center, baseH * 1.15, lw * 1.05);
    } else if (pattern === 'd') {
      addPeak(center - j1 / 2, baseH * 0.55, lw);
      addPeak(center + j1 / 2, baseH * 0.55, lw);
    } else if (pattern === 't') {
      addPeak(center - j1, baseH * 0.3, lw);
      addPeak(center, baseH * 0.6, lw);
      addPeak(center + j1, baseH * 0.3, lw);
    } else if (pattern === 'q') {
      addPeak(center - 1.5 * j1, baseH * 0.16, lw);
      addPeak(center - 0.5 * j1, baseH * 0.48, lw);
      addPeak(center + 0.5 * j1, baseH * 0.48, lw);
      addPeak(center + 1.5 * j1, baseH * 0.16, lw);
    } else if (pattern === 'dd') {
      addPeak(center - j1 / 2 - j2 / 2, baseH * 0.3, lw);
      addPeak(center - j1 / 2 + j2 / 2, baseH * 0.3, lw);
      addPeak(center + j1 / 2 - j2 / 2, baseH * 0.3, lw);
      addPeak(center + j1 / 2 + j2 / 2, baseH * 0.3, lw);
    }
  };

  let cosyPeaks: CosyCrossPeak[] = [];
  if (compound === 'ibuprofen_ester') {
    // Ethyl 2-(4-isobutylphenyl)propanoate in CDCl3
    addMultiplet(7.21, 'd', 8.2, 0, 2); // Ar-H (ortho to propanoate)
    addMultiplet(7.09, 'd', 8.2, 0, 2); // Ar-H (ortho to isobutyl)
    addMultiplet(4.12, 'q', 7.1, 0, 2); // O-CH2-CH3
    addMultiplet(3.68, 'q', 7.2, 0, 1); // Ar-CH(CH3)-CO
    addMultiplet(2.45, 'd', 7.2, 0, 2); // Ar-CH2-CH(CH3)2
    addMultiplet(1.85, 't', 6.8, 0, 1, 0.008); // CH(CH3)2 methine
    addMultiplet(1.48, 'd', 7.2, 0, 3); // alpha-CH3
    addMultiplet(1.21, 't', 7.1, 0, 3); // O-CH2-CH3
    addMultiplet(0.90, 'd', 6.6, 0, 6); // isobutyl (CH3)2
    cosyPeaks = [
      { ppm1: 7.21, ppm2: 7.09, strength: 0.95, label: 'Ar H2–H3' },
      { ppm1: 4.12, ppm2: 1.21, strength: 0.9, label: 'Et CH₂–CH₃' },
      { ppm1: 3.68, ppm2: 1.48, strength: 0.85, label: 'α-CH–CH₃' },
      { ppm1: 2.45, ppm2: 1.85, strength: 0.78, label: 'iBu CH₂–CH' },
      { ppm1: 1.85, ppm2: 0.9, strength: 0.88, label: 'iBu CH–(CH₃)₂' },
    ];
  } else {
    // Acetylsalicylic acid (Aspirin) in DMSO-d6
    addMultiplet(7.94, 'dd', 7.8, 1.8, 1);
    addMultiplet(7.62, 't', 7.8, 0, 1);
    addMultiplet(7.37, 't', 7.6, 0, 1);
    addMultiplet(7.19, 'd', 8.0, 0, 1);
    addPeak(2.50, 9.5, 0.006); // Residual DMSO-d5 quintet (simplified singlet)
    addMultiplet(2.26, 's', 0, 0, 3); // OAc CH3
    cosyPeaks = [
      { ppm1: 7.94, ppm2: 7.37, strength: 0.85, label: 'H6–H5' },
      { ppm1: 7.62, ppm2: 7.37, strength: 0.9, label: 'H4–H5' },
      { ppm1: 7.62, ppm2: 7.19, strength: 0.88, label: 'H4–H3' },
    ];
  }

  let s = compound === 'ibuprofen_ester' ? 6060 : 8080;
  for (let i = 0; i < N; i++) {
    s = (s * 1664525 + 1013904223) >>> 0;
    const n = (s / 4294967296 - 0.5) * 0.45;
    const baseline = 0.8 * Math.sin((i / N) * Math.PI);
    real[i] += baseline + n;
    imag[i] += n * 0.5;
  }

  return {
    name: compound === 'ibuprofen_ester' ? 'Ibuprofen_EthylEster_500MHz.jdx' : 'Aspirin_400MHz_DMSO.jdx',
    smiles: compound === 'ibuprofen_ester' ? 'CCOC(=O)C(C)c1ccc(CC(C)C)cc1' : 'CC(=O)Oc1ccccc1C(=O)O',
    solvent: compound === 'ibuprofen_ester' ? 'CDCl3' : 'DMSO-d6',
    freqMHz,
    nucleus: '1H',
    experiment: '1H',
    ppm,
    real,
    imag,
    source: 'demo',
    simulated: true,
    metadataSource: 'demo',
    cosyPeaks,
  };
}

interface CarbonPeakDef {
  ppm: number;
  height: number;
  deptType: 'CH3' | 'CH2' | 'CH' | 'C';
  isSolvent?: boolean;
}

const DEMO_13C_PEAKS: Record<'ibuprofen_ester' | 'aspirin', CarbonPeakDef[]> = {
  ibuprofen_ester: [
    { ppm: 174.8, height: 48, deptType: 'C' },
    { ppm: 140.6, height: 55, deptType: 'C' },
    { ppm: 137.9, height: 58, deptType: 'C' },
    { ppm: 129.3, height: 112, deptType: 'CH' },
    { ppm: 127.2, height: 108, deptType: 'CH' },
    { ppm: 77.16, height: 64, deptType: 'C', isSolvent: true }, // CDCl3 residual
    { ppm: 60.7, height: 82, deptType: 'CH2' },
    { ppm: 45.2, height: 76, deptType: 'CH' },
    { ppm: 44.6, height: 78, deptType: 'CH2' },
    { ppm: 30.2, height: 74, deptType: 'CH' },
    { ppm: 22.4, height: 118, deptType: 'CH3' },
    { ppm: 18.6, height: 84, deptType: 'CH3' },
    { ppm: 14.2, height: 86, deptType: 'CH3' },
  ],
  aspirin: [
    { ppm: 169.3, height: 52, deptType: 'C' },
    { ppm: 165.6, height: 48, deptType: 'C' },
    { ppm: 150.3, height: 56, deptType: 'C' },
    { ppm: 133.9, height: 96, deptType: 'CH' },
    { ppm: 131.4, height: 94, deptType: 'CH' },
    { ppm: 126.1, height: 92, deptType: 'CH' },
    { ppm: 124.2, height: 54, deptType: 'C' },
    { ppm: 123.8, height: 90, deptType: 'CH' },
    { ppm: 39.52, height: 60, deptType: 'C', isSolvent: true }, // DMSO-d6 residual
    { ppm: 20.9, height: 105, deptType: 'CH3' },
  ],
};

/** Generate realistic simulated ¹³C{¹H} (220 -> 0 ppm) or DEPT-135 (CH/CH3 up, CH2 down) spectrum */
export function generateDemo13C(
  compound: 'ibuprofen_ester' | 'aspirin' = 'ibuprofen_ester',
  mode: '13C' | 'DEPT-135' = '13C',
): NmrSpectrum {
  const N = 2048;
  const freqMHz = compound === 'ibuprofen_ester' ? 126 : 101;
  const maxPpm = 220.0;
  const minPpm = 0.0;
  const ppm = new Float32Array(N);
  const real = new Float32Array(N);
  const imag = new Float32Array(N);

  for (let i = 0; i < N; i++) {
    ppm[i] = maxPpm - (i / (N - 1)) * (maxPpm - minPpm);
  }

  const addPeak = (center: number, height: number, lw = 0.16) => {
    for (let i = 0; i < N; i++) {
      const dx = (ppm[i] - center) / lw;
      const denom = 1 + dx * dx;
      real[i] += height / denom;
      imag[i] += (height * dx) / denom;
    }
  };

  for (const pk of DEMO_13C_PEAKS[compound]) {
    if (mode === 'DEPT-135') {
      if (pk.deptType === 'C' || pk.isSolvent) continue; // Quaternary & deuterated solvent absent in DEPT-135
      const signedH = pk.deptType === 'CH2' ? -pk.height : pk.height;
      addPeak(pk.ppm, signedH, 0.16);
    } else {
      addPeak(pk.ppm, pk.height, pk.isSolvent ? 0.22 : 0.16);
    }
  }

  let s = (compound === 'ibuprofen_ester' ? 3131 : 7171) + (mode === 'DEPT-135' ? 99 : 0);
  for (let i = 0; i < N; i++) {
    s = (s * 1664525 + 1013904223) >>> 0;
    const n = (s / 4294967296 - 0.5) * 1.1;
    const baseline = 0.7 * Math.sin((i / N) * Math.PI);
    real[i] += baseline + n;
    imag[i] += n * 0.4;
  }

  const label = mode === 'DEPT-135' ? 'DEPT135' : '13C';
  return {
    name:
      compound === 'ibuprofen_ester'
        ? `Ibuprofen_EthylEster_${freqMHz}MHz_${label}.jdx`
        : `Aspirin_${freqMHz}MHz_${label}_DMSO.jdx`,
    smiles: compound === 'ibuprofen_ester' ? 'CCOC(=O)C(C)c1ccc(CC(C)C)cc1' : 'CC(=O)Oc1ccccc1C(=O)O',
    solvent: compound === 'ibuprofen_ester' ? 'CDCl3' : 'DMSO-d6',
    freqMHz,
    nucleus: '13C',
    experiment: mode,
    ppm,
    real,
    imag,
    source: 'demo',
    simulated: true,
    metadataSource: 'demo',
    cosyPeaks: [],
  };
}

/** Decode a JCAMP-DX numeric line supporting standard AFFN/PAC as well as ASDF SQZ/DIF/DUP */
function decodeJcampXyDataLine(line: string): { xStart: number; yValues: number[] } {
  const hasAsdf = /[@A-Ia-i%J-Rj-rS-Zs]/.test(line.replace(/[eE][+-]?\d+/g, ''));
  if (!hasAsdf) {
    const matches = line.match(/[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?/g);
    if (!matches || matches.length < 2) return { xStart: NaN, yValues: [] };
    const nums = matches.map(Number).filter(Number.isFinite);
    return { xStart: nums[0], yValues: nums.slice(1) };
  }

  // ASDF decoder: first token is X coordinate, remaining tokens are SQZ / DIF / DUP encoded Y values
  const firstMatch = line.match(/^\s*([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)/);
  if (!firstMatch) return { xStart: NaN, yValues: [] };
  const xStart = parseFloat(firstMatch[1]);
  const rest = line.slice(firstMatch[0].length);

  const sqzPos: Record<string, string> = { '@': '0', A: '1', B: '2', C: '3', D: '4', E: '5', F: '6', G: '7', H: '8', I: '9' };
  const sqzNeg: Record<string, string> = { a: '-1', b: '-2', c: '-3', d: '-4', e: '-5', f: '-6', g: '-7', h: '-8', i: '-9' };
  const difPos: Record<string, string> = { '%': '0', J: '1', K: '2', L: '3', M: '4', N: '5', O: '6', P: '7', Q: '8', R: '9' };
  const difNeg: Record<string, string> = { j: '-1', k: '-2', l: '-3', m: '-4', n: '-5', o: '-6', p: '-7', q: '-8', r: '-9' };
  const dupMap: Record<string, number> = { S: 1, T: 2, U: 3, V: 4, W: 5, X: 6, Y: 7, Z: 8, s: 9 };

  const yValues: number[] = [];
  let lastVal = 0;
  let lastDif = 0;
  let inDifMode = false;

  const tokenRe = /([@A-Ia-i%J-Rj-rS-Zs+-]?)(\d+(?:\.\d+)?|\.\d+)?/g;
  let tm: RegExpExecArray | null;
  while ((tm = tokenRe.exec(rest)) !== null) {
    if (!tm[0]) {
      tokenRe.lastIndex++;
      continue;
    }
    const prefix = tm[1] || '';
    const digits = tm[2] || '';

    if (prefix && prefix in dupMap) {
      const count = parseInt(`${dupMap[prefix]}${digits}`, 10);
      for (let rep = 1; rep < count; rep++) {
        if (inDifMode) {
          lastVal += lastDif;
        }
        yValues.push(lastVal);
      }
      continue;
    }

    if (prefix in sqzPos || prefix in sqzNeg) {
      const lead = prefix in sqzPos ? sqzPos[prefix] : sqzNeg[prefix];
      const v = parseFloat(`${lead}${digits}`);
      if (Number.isFinite(v)) {
        lastVal = v;
        inDifMode = false;
        yValues.push(v);
      }
    } else if (prefix in difPos || prefix in difNeg) {
      const lead = prefix in difPos ? difPos[prefix] : difNeg[prefix];
      const d = parseFloat(`${lead}${digits}`);
      if (Number.isFinite(d)) {
        lastDif = d;
        lastVal += d;
        inDifMode = true;
        yValues.push(lastVal);
      }
    } else if (digits) {
      const v = parseFloat(`${prefix}${digits}`);
      if (Number.isFinite(v)) {
        lastVal = v;
        inDifMode = false;
        yValues.push(v);
      }
    }
  }
  return { xStart, yValues };
}

/**
 * Parse real JCAMP-DX (.jdx / .dx) 1D spectrum file.
 * Extracts real spectrometer metadata: .OBSERVE FREQUENCY, .SOLVENT NAME, $SOLVENT,
 * .OBSERVE NUCLEUS, XUNITS, FIRSTX/LASTX, XFACTOR/YFACTOR, and DEPT-135 hints.
 */
export function parseJcampDx(text: string, filename: string): NmrSpectrum {
  const lines = text.split(/\r?\n/);
  let title = filename;
  let freqMHz: number | undefined;
  let solventRaw: string | undefined;
  let nucleusRaw: string | undefined;
  let pulprogRaw: string | undefined;
  let xUnits = '';
  let firstX = 10;
  let lastX = 0;
  let xFactor = 1;
  let yFactor = 1;
  const rawY: number[] = [];
  const rawPairs: [number, number][] = [];
  let mode: 'none' | 'xydata' | 'xypoints' = 'none';

  for (const line of lines) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    if (trimmed.startsWith('##')) {
      const eqIdx = trimmed.indexOf('=');
      const rawKey = (eqIdx >= 0 ? trimmed.slice(2, eqIdx) : trimmed.slice(2)).trim().toUpperCase();
      const rawVal = eqIdx >= 0 ? trimmed.slice(eqIdx + 1).trim() : '';

      if (rawKey === 'TITLE') title = rawVal || filename;
      else if (rawKey === '.OBSERVE FREQUENCY' || rawKey === '$SFO1' || rawKey === '$SF') {
        const v = parseFloat(rawVal);
        if (Number.isFinite(v) && v > 0) freqMHz = v;
      } else if (rawKey === '.SOLVENT NAME' || rawKey === '$SOLVENT') {
        if (rawVal) solventRaw = rawVal;
      } else if (rawKey === '.OBSERVE NUCLEUS' || rawKey === '$NUC1') {
        if (rawVal) nucleusRaw = rawVal;
      } else if (rawKey === '$PULPROG') {
        pulprogRaw = rawVal;
      } else if (rawKey === 'XUNITS') {
        xUnits = rawVal.toUpperCase();
      } else if (rawKey === 'FIRSTX') {
        const v = parseFloat(rawVal);
        if (Number.isFinite(v)) firstX = v;
      } else if (rawKey === 'LASTX') {
        const v = parseFloat(rawVal);
        if (Number.isFinite(v)) lastX = v;
      } else if (rawKey === 'XFACTOR') {
        const v = parseFloat(rawVal);
        if (Number.isFinite(v) && v !== 0) xFactor = v;
      } else if (rawKey === 'YFACTOR') {
        const v = parseFloat(rawVal);
        if (Number.isFinite(v) && v !== 0) yFactor = v;
      } else if (rawKey === 'XYDATA') {
        mode = 'xydata';
      } else if (rawKey === 'XYPOINTS') {
        mode = 'xypoints';
      } else if (rawKey === 'END') {
        mode = 'none';
      } else {
        mode = 'none';
      }
      continue;
    }

    if (mode === 'xydata') {
      const { yValues } = decodeJcampXyDataLine(trimmed);
      for (const yv of yValues) {
        if (Number.isFinite(yv)) rawY.push(yv * yFactor);
      }
    } else if (mode === 'xypoints') {
      const pairs = trimmed.split(';');
      for (const p of pairs) {
        const [xs, ys] = p.trim().split(/[\s,]+/);
        const xv = parseFloat(xs);
        const yv = parseFloat(ys);
        if (Number.isFinite(xv) && Number.isFinite(yv)) rawPairs.push([xv * xFactor, yv * yFactor]);
      }
    }
  }

  const resolvedFreq = freqMHz ?? 500;
  const isHzUnits = xUnits.includes('HZ') && !xUnits.includes('PPM');
  const isExplicitPpm = xUnits.includes('PPM');

  let ppm: Float32Array;
  let real: Float32Array;
  if (rawPairs.length >= 10) {
    const scaledPairs: [number, number][] = rawPairs.map(([x, y]) => [
      isHzUnits || (!isExplicitPpm && Math.abs(x) > 300) ? x / resolvedFreq : x,
      y,
    ]);
    scaledPairs.sort((a, b) => b[0] - a[0]); // descending ppm
    ppm = new Float32Array(scaledPairs.map((p) => p[0]));
    real = new Float32Array(scaledPairs.map((p) => p[1]));
  } else if (rawY.length >= 10) {
    const fXRaw = firstX;
    const lXRaw = lastX;
    const treatAsHz = isHzUnits || (!isExplicitPpm && (Math.abs(fXRaw) > 300 || Math.abs(lXRaw) > 300));
    const fX = treatAsHz ? fXRaw / resolvedFreq : fXRaw;
    const lX = treatAsHz ? lXRaw / resolvedFreq : lXRaw;
    const ascending = fX < lX;
    const n = rawY.length;
    ppm = new Float32Array(n);
    real = new Float32Array(n);
    const hiPpm = ascending ? lX : fX;
    const loPpm = ascending ? fX : lX;
    for (let i = 0; i < n; i++) {
      const srcIdx = ascending ? n - 1 - i : i;
      ppm[i] = hiPpm - (i / (n - 1)) * (hiPpm - loPpm);
      real[i] = rawY[srcIdx];
    }
  } else {
    throw new Error('Could not extract XY spectrum points from JCAMP-DX file.');
  }

  const nucleus = normalizeNucleus(nucleusRaw, ppm[0]);
  const isDept =
    nucleus === '13C' &&
    (/dept/i.test(title) || /dept/i.test(pulprogRaw || '') || /dept/i.test(filename));

  return {
    name: title || filename,
    smiles: '',
    solvent: normalizeSolventName(solventRaw),
    freqMHz: Number(resolvedFreq.toFixed(2)),
    nucleus,
    experiment: isDept ? 'DEPT-135' : nucleus,
    ppm,
    real,
    imag: approximateImag(real),
    source: 'uploaded',
    simulated: false,
    metadataSource: freqMHz || solventRaw || nucleusRaw ? 'jcamp' : 'default',
    cosyPeaks: [],
  };
}

/**
 * Parse Bruker binary `1r` (processed 1D) or raw `fid` (time-domain complex -> GRPDLY correction + FFT).
 * Accepts optional merged Bruker `acqus` and `procs` parameters for authentic ppm axes,
 * spectrometer frequency, solvent, byte order, and digital-filter group-delay correction.
 */
export function parseBrukerBinary(
  buffer: ArrayBuffer,
  filename: string,
  acqus?: BrukerParams,
  procs?: BrukerParams,
): NmrSpectrum {
  const dv = new DataView(buffer);
  const isFid = /(^fid$|\.fid$)/i.test(filename);
  const meta: BrukerParams = { ...acqus, ...procs };
  const hasRealParams = Boolean(acqus || procs);

  const nucleus = normalizeNucleus(meta.nuc1);
  const solvent = normalizeSolventName(meta.solvent);
  const isDept = nucleus === '13C' && /dept/i.test(meta.pulprog || filename);

  if (isFid) {
    const littleEndian = (acqus?.bytorda ?? 0) === 0;
    const isFloat64 = acqus?.dtypa === 2;
    const bytesPerSample = isFloat64 ? 8 : 4;
    const totalComplex = Math.floor(buffer.byteLength / (bytesPerSample * 2));
    if (totalComplex < 32) throw new Error('Bruker FID binary file too small.');

    // Extract raw complex FID
    const rawRe = new Float64Array(totalComplex);
    const rawIm = new Float64Array(totalComplex);
    for (let i = 0; i < totalComplex; i++) {
      const off = i * bytesPerSample * 2;
      if (isFloat64) {
        rawRe[i] = dv.getFloat64(off, littleEndian);
        rawIm[i] = dv.getFloat64(off + 8, littleEndian);
      } else {
        rawRe[i] = dv.getInt32(off, littleEndian);
        rawIm[i] = dv.getInt32(off + 4, littleEndian);
      }
    }

    // Bruker GRPDLY digital filter group-delay correction:
    // Shift out integer pre-echo points before apodization, then apply exact fractional linear phase in frequency domain
    const grpdly = acqus?.grpdly && acqus.grpdly > 0 ? acqus.grpdly : 0;
    const dInt = Math.min(Math.floor(grpdly), Math.max(0, totalComplex - 16));
    const dFrac = grpdly > 0 ? grpdly - dInt : 0;
    const avail = totalComplex - dInt;

    let n = 1;
    while (n * 2 <= Math.min(avail, 8192)) n <<= 1;
    // Zero-fill up to at least 2048 if input is small? Keep exact power-of-2 <= avail for clean fidelity
    const re = new Float32Array(n);
    const im = new Float32Array(n);

    for (let i = 0; i < n; i++) {
      const src = i + dInt;
      const decay = Math.exp((-i / n) * 3.0);
      re[i] = (src < totalComplex ? rawRe[src] : 0) * decay;
      im[i] = (src < totalComplex ? rawIm[src] : 0) * decay;
    }

    fftRadix2(re, im);

    // Exact fractional group-delay phase removal: multiply bin k by exp(+i * 2*pi * dFrac * k_signed / n)
    if (dFrac > 1e-6) {
      const halfN = n / 2;
      for (let k = 0; k < n; k++) {
        const kSigned = k < halfN ? k : k - n;
        const theta = (2 * Math.PI * dFrac * kSigned) / n;
        const c = Math.cos(theta);
        const s = Math.sin(theta);
        const rk = re[k];
        const ik = im[k];
        re[k] = rk * c - ik * s;
        im[k] = rk * s + ik * c;
      }
    }

    // Compute authentic ppm axis from acqus (SFO1, BF1, SW, O1/O1P)
    const freqMHz = acqus?.sfo1 || acqus?.bf1 || (nucleus === '13C' ? 125.76 : 500.13);
    const bf1 = acqus?.bf1 || freqMHz;
    const swPpm =
      acqus?.sw ||
      (acqus?.swH && bf1 ? acqus.swH / bf1 : nucleus === '13C' ? 220 : 12);
    const centerPpm =
      acqus?.o1p !== undefined
        ? acqus.o1p
        : acqus?.o1 !== undefined && bf1
          ? acqus.o1 / bf1
          : nucleus === '13C'
            ? 110
            : 5;
    const maxPpm = procs?.offset !== undefined ? procs.offset : centerPpm + swPpm / 2;
    const minPpm = maxPpm - swPpm;

    // FFT shift: order from high frequency (+Nyquist -> 0 -> -Nyquist) so ppm descends left-to-right
    const half = n / 2;
    const shiftedRe = new Float32Array(n);
    const shiftedIm = new Float32Array(n);
    const ppm = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      // Bin index for descending frequency: bin (half - 1 - i) mod n -> wait:
      // Standard fftshift puts negative freqs first, then positive freqs.
      // For exp(+i * 2*pi * f0 * t) with f0 > 0, peak is at bin k = +f0*N (0..N/2-1).
      // Mapping i=0 (maxPpm) -> bin half-1 down to 0, then n-1 down to half places positive frequencies at higher ppm!
      const bin = (half - 1 - i + n) % n;
      shiftedRe[i] = re[bin];
      shiftedIm[i] = im[bin];
      ppm[i] = maxPpm - (i / (n - 1)) * (maxPpm - minPpm);
    }

    return {
      name: `${filename} (FFT${grpdly > 0 ? ', GRPDLY' : ''})`,
      smiles: '',
      solvent,
      freqMHz: Number(freqMHz.toFixed(2)),
      nucleus,
      experiment: isDept ? 'DEPT-135' : nucleus,
      ppm,
      real: shiftedRe,
      imag: shiftedIm,
      source: 'uploaded',
      simulated: false,
      metadataSource: hasRealParams ? 'bruker' : 'default',
      grpdlyApplied: grpdly > 0 ? Number(grpdly.toFixed(3)) : undefined,
      brukerParams: meta,
      cosyPeaks: [],
    };
  }

  // Bruker 1r processed spectrum
  const littleEndian = (procs?.bytordp ?? 0) === 0;
  const isFloat64 = procs?.dtypp === 2;
  const bytesPerSample = isFloat64 ? 8 : 4;
  const nPts = Math.floor(buffer.byteLength / bytesPerSample);
  if (nPts < 64) throw new Error('Bruker 1r binary file too small.');

  const ncScale = procs?.ncProc !== undefined ? Math.pow(2, procs.ncProc) : 1;
  const freqMHz = procs?.sf || acqus?.sfo1 || acqus?.bf1 || (nucleus === '13C' ? 125.76 : 500.13);
  const swPpm =
    (procs?.swP && freqMHz ? procs.swP / freqMHz : undefined) ||
    acqus?.sw ||
    (acqus?.swH && freqMHz ? acqus.swH / freqMHz : nucleus === '13C' ? 220 : 10);
  const maxPpm = procs?.offset !== undefined ? procs.offset : nucleus === '13C' ? 220 : 10;
  const minPpm = maxPpm - swPpm;

  const stride = Math.max(1, Math.floor(nPts / 4096));
  const outN = Math.floor(nPts / stride);
  const ppm = new Float32Array(outN);
  const real = new Float32Array(outN);
  for (let i = 0; i < outN; i++) {
    const off = i * stride * bytesPerSample;
    ppm[i] = maxPpm - (i / (outN - 1)) * (maxPpm - minPpm);
    real[i] = (isFloat64 ? dv.getFloat64(off, littleEndian) : dv.getInt32(off, littleEndian)) * ncScale;
  }

  return {
    name: filename,
    smiles: '',
    solvent,
    freqMHz: Number(freqMHz.toFixed(2)),
    nucleus,
    experiment: isDept ? 'DEPT-135' : nucleus,
    ppm,
    real,
    imag: approximateImag(real),
    source: 'uploaded',
    simulated: false,
    metadataSource: hasRealParams ? 'bruker' : 'default',
    brukerParams: meta,
    cosyPeaks: [],
  };
}

/** Parse CSV/TSV 1D NMR spectrum (ppm, intensity) */
export function parseNmrCsv(text: string, filename: string): NmrSpectrum {
  const lines = text.trim().split(/\r?\n/).filter(Boolean);
  const pairs: [number, number][] = [];
  for (const line of lines) {
    const [a, b] = line.split(/[,\t;\s]+/);
    const x = parseFloat(a);
    const y = parseFloat(b);
    if (Number.isFinite(x) && Number.isFinite(y)) pairs.push([x, y]);
  }
  if (pairs.length < 16) throw new Error('NMR CSV must have at least 16 numeric (ppm, intensity) rows.');
  pairs.sort((a, b) => b[0] - a[0]);
  const ppm = new Float32Array(pairs.map((p) => p[0]));
  const real = new Float32Array(pairs.map((p) => p[1]));
  const nucleus: NmrNucleus = ppm[0] > 30 ? '13C' : '1H';
  const isDept = nucleus === '13C' && /dept/i.test(filename);
  return {
    name: filename,
    smiles: '',
    solvent: 'CDCl3',
    freqMHz: nucleus === '13C' ? 126 : 500,
    nucleus,
    experiment: isDept ? 'DEPT-135' : nucleus,
    ppm,
    real,
    imag: approximateImag(real),
    source: 'uploaded',
    simulated: false,
    metadataSource: 'default',
    cosyPeaks: [],
  };
}

/**
 * 1-click chemical-shift referencing to canonical solvent residual peaks
 * (CDCl3 7.26 / 77.16, DMSO-d6 2.50 / 39.52, D2O 4.79, CD3OD 3.31 / 49.00, etc.).
 * Auto-snaps the nearest local peak within a chemical-shift window, or falls back to
 * the currently selected peak if provided.
 */
export function computeSolventReferenceOffset(
  ppm: Float32Array,
  intensity: Float32Array,
  solvent: string,
  nucleus: NmrNucleus,
  selectedPeakPpm?: number,
): SolventRefResult {
  const ref = getSolventReference(solvent);
  if (!ref) {
    return { ok: false, targetPpm: 0, deltaPpm: 0, message: `No canonical residual shift stored for solvent "${solvent}".` };
  }
  const targetPpm = nucleus === '1H' ? ref.h1Ppm : ref.c13Ppm;
  if (targetPpm === null) {
    return {
      ok: false,
      targetPpm: 0,
      deltaPpm: 0,
      message: `${ref.label} has no ¹³C residual peak (use an internal reference such as DSS/dioxane).`,
    };
  }

  const windowPpm = nucleus === '1H' ? 1.2 : 6.0;
  let bestPpm: number | null = null;
  let bestDist = Infinity;

  for (let i = 2; i < ppm.length - 2; i++) {
    const dist = Math.abs(ppm[i] - targetPpm);
    if (dist > windowPpm) continue;
    const v = intensity[i];
    if (v >= 0.03 && v >= intensity[i - 1] && v >= intensity[i + 1] && v >= intensity[i - 2] && v >= intensity[i + 2]) {
      if (dist < bestDist) {
        bestDist = dist;
        bestPpm = ppm[i];
      }
    }
  }

  if (bestPpm !== null) {
    const deltaPpm = Number((targetPpm - bestPpm).toFixed(4));
    return {
      ok: true,
      targetPpm,
      observedPpm: Number(bestPpm.toFixed(3)),
      deltaPpm,
      message: `Referenced δ ${bestPpm.toFixed(2)} → ${targetPpm.toFixed(2)} ppm (${ref.label}, Δ = ${deltaPpm >= 0 ? '+' : ''}${deltaPpm.toFixed(3)} ppm).`,
    };
  }

  if (selectedPeakPpm !== undefined && Number.isFinite(selectedPeakPpm)) {
    const deltaPpm = Number((targetPpm - selectedPeakPpm).toFixed(4));
    return {
      ok: true,
      targetPpm,
      observedPpm: Number(selectedPeakPpm.toFixed(3)),
      deltaPpm,
      message: `Referenced selected peak δ ${selectedPeakPpm.toFixed(2)} → ${targetPpm.toFixed(2)} ppm (${ref.label}).`,
    };
  }

  return {
    ok: false,
    targetPpm,
    deltaPpm: 0,
    message: `No peak detected within ±${windowPpm} ppm of ${ref.label} (${targetPpm} ppm). Select a peak to reference manually.`,
  };
}

/**
 * Process raw 1D NMR spectrum (¹H, ¹³C{¹H}, or DEPT-135):
 *  - 0th & 1st-order phase rotation (φ0, φ1)
 *  - Chemical-shift offset referencing
 *  - Rolling percentile baseline subtraction (15th percentile for 1H/13C, 50th median for signed DEPT-135)
 *  - Peak picking:
 *      - ¹H: J-coupling multiplet clustering (s, d, t, q, dd, m) & proton integration
 *      - ¹³C{¹H}: decoupled singlet peak picking (NO J-multiplet grouping)
 *      - DEPT-135: signed decoupled peak picking (positive = CH/CH3, negative = CH2)
 *  - ACS / J. Med. Chem. / J. Org. Chem. SI text formatting with optional atom assignments
 */
export function processNmrSpectrum(
  spec: NmrSpectrum,
  phase0Deg: number,
  phase1Deg: number,
  correctBaseline: boolean,
  thresholdPct: number,
  refProtonCount = 1,
  options?: ProcessNmrOptions,
): ProcessedNmr {
  const n = spec.ppm.length;
  const ppmOffset = options?.ppmOffset ?? 0;
  const freqMHz = options?.freqMHzOverride && options.freqMHzOverride > 0 ? options.freqMHzOverride : spec.freqMHz;
  const solvent = options?.solventOverride ? normalizeSolventName(options.solventOverride) : spec.solvent;
  const assignments = options?.assignments ?? {};
  const experiment: NmrExperiment1D = spec.experiment ?? spec.nucleus;
  const isDept = experiment === 'DEPT-135';
  const is13C = spec.nucleus === '13C' || isDept;

  const ppm = new Float32Array(n);
  for (let i = 0; i < n; i++) ppm[i] = spec.ppm[i] + ppmOffset;

  const intensity = new Float32Array(n);
  const rad0 = (phase0Deg * Math.PI) / 180;
  const rad1 = (phase1Deg * Math.PI) / 180;

  for (let i = 0; i < n; i++) {
    const phi = rad0 + rad1 * (i / Math.max(1, n - 1));
    intensity[i] = spec.real[i] * Math.cos(phi) - spec.imag[i] * Math.sin(phi);
  }

  // Rolling percentile baseline subtraction (median for DEPT-135 to preserve negative CH2 peaks)
  if (correctBaseline) {
    const win = Math.max(24, Math.floor(n / 28));
    const qFrac = isDept ? 0.5 : 0.15;
    const base = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      const lo = Math.max(0, i - win);
      const hi = Math.min(n - 1, i + win);
      const vals: number[] = [];
      const step = Math.max(1, Math.floor((hi - lo) / 16));
      for (let k = lo; k <= hi; k += step) vals.push(intensity[k]);
      vals.sort((a, b) => a - b);
      base[i] = vals[Math.floor(vals.length * qFrac)] ?? 0;
    }
    for (let i = 0; i < n; i++) intensity[i] -= base[i];
  }

  // Normalize: max(|I|) for signed DEPT-135, max(I) for positive 1H / 13C
  let maxVal = 1e-6;
  for (let i = 0; i < n; i++) {
    const mag = isDept ? Math.abs(intensity[i]) : intensity[i];
    if (mag > maxVal) maxVal = mag;
  }
  for (let i = 0; i < n; i++) intensity[i] = intensity[i] / maxVal;

  const thresh = thresholdPct / 100;

  // ── 13C / DEPT-135 Decoupled Peak Picking (NO J-multiplet grouping) ────────
  if (is13C) {
    const picked: { idx: number; ppm: number; val: number; phase: 'up' | 'down' }[] = [];
    const minSepPpm = 0.25;

    for (let i = 2; i < n - 2; i++) {
      const v = intensity[i];
      const isPosPeak =
        v >= thresh &&
        v >= intensity[i - 1] &&
        v >= intensity[i + 1] &&
        v >= intensity[i - 2] &&
        v >= intensity[i + 2];
      const isNegPeak =
        isDept &&
        v <= -thresh &&
        v <= intensity[i - 1] &&
        v <= intensity[i + 1] &&
        v <= intensity[i - 2] &&
        v <= intensity[i + 2];

      if (isPosPeak || isNegPeak) {
        const phase: 'up' | 'down' = isNegPeak ? 'down' : 'up';
        const prev = picked[picked.length - 1];
        if (prev && Math.abs(prev.ppm - ppm[i]) < minSepPpm && prev.phase === phase) {
          if (Math.abs(v) > Math.abs(prev.val)) {
            picked[picked.length - 1] = { idx: i, ppm: ppm[i], val: v, phase };
          }
        } else {
          picked.push({ idx: i, ppm: ppm[i], val: v, phase });
        }
      }
    }

    const multiplets: NmrMultiplet[] = picked.map((pk, idx) => {
      const id = `c-${idx}`;
      return {
        id,
        centerPpm: Number(pk.ppm.toFixed(1)),
        startPpm: pk.ppm + 0.5,
        endPpm: pk.ppm - 0.5,
        pattern: 's',
        jHz: [],
        rawArea: Math.abs(pk.val),
        protons: 0,
        peakPpms: [pk.ppm],
        maxIntensity: pk.val,
        deptPhase: isDept ? pk.phase : null,
        assignment: assignments[id],
      };
    });

    const freqStr = Number.isInteger(freqMHz) ? String(freqMHz) : freqMHz.toFixed(0);
    let acsText: string;
    if (isDept) {
      const entries = multiplets.map((m) => {
        const phaseTag = m.deptPhase === 'down' ? 'CH₂' : 'CH/CH₃';
        const assignTag = m.assignment ? `, ${m.assignment}` : '';
        return `${m.centerPpm.toFixed(1)} (${phaseTag}${assignTag})`;
      });
      acsText = `DEPT-135 NMR (${freqStr} MHz, ${solvent}) δ ${entries.join(', ')}.`;
    } else {
      const entries = multiplets.map((m) =>
        m.assignment ? `${m.centerPpm.toFixed(1)} (${m.assignment})` : m.centerPpm.toFixed(1),
      );
      acsText = `¹³C{¹H} NMR (${freqStr} MHz, ${solvent}) δ ${entries.join(', ')}.`;
    }

    return { ppm, intensity, multiplets, acsText, freqMHz, solvent, experiment };
  }

  // ── 1H Peak Picking + J-Multiplet Grouping + Integration ───────────────────
  const peaks: { idx: number; ppm: number; val: number }[] = [];
  for (let i = 2; i < n - 2; i++) {
    const v = intensity[i];
    if (v >= thresh && v >= intensity[i - 1] && v >= intensity[i + 1] && v >= intensity[i - 2] && v >= intensity[i + 2]) {
      peaks.push({ idx: i, ppm: ppm[i], val: v });
    }
  }

  // Cluster peaks within 0.065 ppm into multiplets
  const clusters: (typeof peaks)[] = [];
  for (const pk of peaks) {
    const last = clusters[clusters.length - 1];
    if (last && Math.abs(last[last.length - 1].ppm - pk.ppm) <= 0.065) {
      last.push(pk);
    } else {
      clusters.push([pk]);
    }
  }

  const rawMultiplets: NmrMultiplet[] = clusters.map((grp, idx) => {
    const startPpm = grp[0].ppm + 0.035;
    const endPpm = grp[grp.length - 1].ppm - 0.035;
    const centerPpm = grp.reduce((s, p) => s + p.ppm * p.val, 0) / grp.reduce((s, p) => s + p.val, 0);
    const maxIntensity = Math.max(...grp.map((p) => p.val));

    let area = 0;
    for (let i = 0; i < n; i++) {
      if (ppm[i] <= startPpm && ppm[i] >= endPpm) {
        area += Math.max(0, intensity[i]);
      }
    }

    let pattern: NmrMultiplet['pattern'] = 's';
    const jHz: number[] = [];
    if (grp.length === 1) {
      pattern = 's';
    } else if (grp.length === 2) {
      pattern = 'd';
      jHz.push(Number((Math.abs(grp[0].ppm - grp[1].ppm) * freqMHz).toFixed(1)));
    } else if (grp.length === 3) {
      pattern = 't';
      const jA = Math.abs(grp[0].ppm - grp[1].ppm) * freqMHz;
      const jB = Math.abs(grp[1].ppm - grp[2].ppm) * freqMHz;
      jHz.push(Number(((jA + jB) / 2).toFixed(1)));
    } else if (grp.length === 4) {
      const d1 = Math.abs(grp[0].ppm - grp[1].ppm) * freqMHz;
      const d2 = Math.abs(grp[1].ppm - grp[2].ppm) * freqMHz;
      const d3 = Math.abs(grp[2].ppm - grp[3].ppm) * freqMHz;
      if (Math.abs(d1 - d2) < 1.8 && Math.abs(d2 - d3) < 1.8) {
        pattern = 'q';
        jHz.push(Number(((d1 + d2 + d3) / 3).toFixed(1)));
      } else {
        pattern = 'dd';
        const jSmall = (d1 + d3) / 2;
        const jLarge = d1 + d2;
        jHz.push(Number(Math.max(jLarge, jSmall).toFixed(1)), Number(Math.min(jLarge, jSmall).toFixed(1)));
      }
    } else {
      pattern = 'm';
    }

    const id = `m-${idx}`;
    return {
      id,
      centerPpm: Number(centerPpm.toFixed(2)),
      startPpm,
      endPpm,
      pattern,
      jHz,
      rawArea: area,
      protons: 1,
      peakPpms: grp.map((p) => p.ppm),
      maxIntensity,
      deptPhase: null,
      assignment: assignments[id],
    };
  });

  const minArea = rawMultiplets.length
    ? Math.min(...rawMultiplets.map((m) => m.rawArea).filter((a) => a > 0))
    : 1;
  const multiplets = rawMultiplets.map((m) => ({
    ...m,
    protons: Math.max(1, Math.round((m.rawArea / Math.max(1e-6, minArea)) * refProtonCount)),
  }));

  const freqStr = Number.isInteger(freqMHz) ? String(freqMHz) : freqMHz.toFixed(0);
  const entryStrings = multiplets.map((m) => {
    const jPart = m.jHz.length ? `, J = ${m.jHz.map((j) => j.toFixed(1)).join(', ')} Hz` : '';
    const hPart = `, ${m.protons}H`;
    const assignPart = m.assignment ? `, ${m.assignment}` : '';
    return `${m.centerPpm.toFixed(2)} (${m.pattern}${jPart}${hPart}${assignPart})`;
  });
  const acsText = `¹H NMR (${freqStr} MHz, ${solvent}) δ ${entryStrings.join(', ')}.`;

  return { ppm, intensity, multiplets, acsText, freqMHz, solvent, experiment };
}

// ═══════════════════════════════════════════════════════════════════════════
// 2D NMR PROCESSING: PARSERS (CSV / JCAMP NTUPLES / BRUKER 2rr) & MARCHING SQUARES
// ═══════════════════════════════════════════════════════════════════════════

/** Compute 1D sky projections along F1 (rows) and F2 (cols), preserving sign of dominant peak */
export function compute2DProjections(
  matrix: Float32Array,
  rows: number,
  cols: number,
): { f1Proj: Float32Array; f2Proj: Float32Array } {
  const f1Proj = new Float32Array(rows);
  const f2Proj = new Float32Array(cols);
  for (let r = 0; r < rows; r++) {
    let bestRowVal = 0;
    const rowOff = r * cols;
    for (let c = 0; c < cols; c++) {
      const v = matrix[rowOff + c];
      if (Math.abs(v) > Math.abs(bestRowVal)) bestRowVal = v;
      if (Math.abs(v) > Math.abs(f2Proj[c])) f2Proj[c] = v;
    }
    f1Proj[r] = bestRowVal;
  }
  return { f1Proj, f2Proj };
}

/** Downsample a large 2D NMR matrix via max-magnitude pooling to keep marching squares interactive */
function downsample2DMatrix(
  matrix: Float32Array,
  rows: number,
  cols: number,
  f1Ppm: Float32Array,
  f2Ppm: Float32Array,
  maxDim = 128,
): { matrix: Float32Array; rows: number; cols: number; f1Ppm: Float32Array; f2Ppm: Float32Array } {
  if (rows <= maxDim && cols <= maxDim) {
    return { matrix, rows, cols, f1Ppm, f2Ppm };
  }
  const outR = Math.min(rows, maxDim);
  const outC = Math.min(cols, maxDim);
  const out = new Float32Array(outR * outC);
  const outF1 = new Float32Array(outR);
  const outF2 = new Float32Array(outC);

  for (let r = 0; r < outR; r++) {
    const r0 = Math.floor((r * rows) / outR);
    const r1 = Math.max(r0 + 1, Math.floor(((r + 1) * rows) / outR));
    outF1[r] = f1Ppm[Math.min(rows - 1, Math.floor((r0 + r1) / 2))];
    for (let c = 0; c < outC; c++) {
      const c0 = Math.floor((c * cols) / outC);
      const c1 = Math.max(c0 + 1, Math.floor(((c + 1) * cols) / outC));
      if (r === 0) outF2[c] = f2Ppm[Math.min(cols - 1, Math.floor((c0 + c1) / 2))];
      let best = 0;
      for (let rr = r0; rr < r1; rr++) {
        const off = rr * cols;
        for (let cc = c0; cc < c1; cc++) {
          const v = matrix[off + cc];
          if (Math.abs(v) > Math.abs(best)) best = v;
        }
      }
      out[r * outC + c] = best;
    }
  }
  return { matrix: out, rows: outR, cols: outC, f1Ppm: outF1, f2Ppm: outF2 };
}

/**
 * Generate a realistic simulated 2D NMR matrix (96 × 96) for COSY or multiplicity-edited HSQC.
 * Explicitly flagged `simulated: true` so the UI and Methods label it clearly.
 */
export function generateDemo2D(
  compound: 'ibuprofen_ester' | 'aspirin' = 'ibuprofen_ester',
  experiment: NmrExperiment2D = 'COSY',
): Nmr2DSpectrum {
  const rows = 96;
  const cols = 96;
  const f2Max = compound === 'ibuprofen_ester' ? 8.5 : 8.8;
  const f2Min = 0.0;
  const f1Max = experiment === 'HSQC' ? 160.0 : f2Max;
  const f1Min = 0.0;

  const f2Ppm = new Float32Array(cols);
  const f1Ppm = new Float32Array(rows);
  for (let c = 0; c < cols; c++) f2Ppm[c] = f2Max - (c / (cols - 1)) * (f2Max - f2Min);
  for (let r = 0; r < rows; r++) f1Ppm[r] = f1Max - (r / (rows - 1)) * (f1Max - f1Min);

  const matrix = new Float32Array(rows * cols);
  const add2DPeak = (pF2: number, pF1: number, amp: number, sigF2: number, sigF1: number) => {
    for (let r = 0; r < rows; r++) {
      const dy = (f1Ppm[r] - pF1) / sigF1;
      if (Math.abs(dy) > 4.5) continue;
      const ey = Math.exp(-0.5 * dy * dy);
      const off = r * cols;
      for (let c = 0; c < cols; c++) {
        const dx = (f2Ppm[c] - pF2) / sigF2;
        if (Math.abs(dx) > 4.5) continue;
        matrix[off + c] += amp * ey * Math.exp(-0.5 * dx * dx);
      }
    }
  };

  const crossPeaks: Nmr2DCrossPeak[] = [];
  const freqF2 = compound === 'ibuprofen_ester' ? 500 : 400;
  const freqF1 = experiment === 'HSQC' ? (compound === 'ibuprofen_ester' ? 126 : 101) : freqF2;

  if (experiment === 'COSY') {
    const diagShifts =
      compound === 'ibuprofen_ester'
        ? [7.21, 7.09, 4.12, 3.68, 2.45, 1.85, 1.48, 1.21, 0.90]
        : [7.94, 7.62, 7.37, 7.19, 2.26];
    for (const d of diagShifts) {
      add2DPeak(d, d, 0.95, 0.13, 0.13);
    }

    const pairs =
      compound === 'ibuprofen_ester'
        ? [
            { p1: 7.21, p2: 7.09, amp: 0.88, label: 'Ar H2–H3' },
            { p1: 4.12, p2: 1.21, amp: 0.84, label: 'Et CH₂–CH₃' },
            { p1: 3.68, p2: 1.48, amp: 0.78, label: 'α-CH–CH₃' },
            { p1: 2.45, p2: 1.85, amp: 0.72, label: 'iBu CH₂–CH' },
            { p1: 1.85, p2: 0.90, amp: 0.82, label: 'iBu CH–(CH₃)₂' },
          ]
        : [
            { p1: 7.94, p2: 7.37, amp: 0.80, label: 'H6–H5' },
            { p1: 7.62, p2: 7.37, amp: 0.86, label: 'H4–H5' },
            { p1: 7.62, p2: 7.19, amp: 0.82, label: 'H4–H3' },
          ];

    for (const cp of pairs) {
      add2DPeak(cp.p1, cp.p2, cp.amp, 0.12, 0.12);
      add2DPeak(cp.p2, cp.p1, cp.amp, 0.12, 0.12);
      crossPeaks.push({ f2Ppm: cp.p1, f1Ppm: cp.p2, intensity: cp.amp, sign: 1, label: cp.label });
    }
  } else {
    // Multiplicity-edited 1H-13C HSQC: CH / CH3 positive (+), CH2 negative (-)
    const hsqcList =
      compound === 'ibuprofen_ester'
        ? [
            { h: 7.21, c: 127.2, sign: 1 as const, amp: 0.92, label: 'Ar-CH (o)' },
            { h: 7.09, c: 129.3, sign: 1 as const, amp: 0.95, label: 'Ar-CH (m)' },
            { h: 4.12, c: 60.7, sign: -1 as const, amp: 0.88, label: 'O-CH₂ (−)' },
            { h: 3.68, c: 45.2, sign: 1 as const, amp: 0.78, label: 'α-CH' },
            { h: 2.45, c: 44.6, sign: -1 as const, amp: 0.84, label: 'iBu CH₂ (−)' },
            { h: 1.85, c: 30.2, sign: 1 as const, amp: 0.72, label: 'iBu CH' },
            { h: 1.48, c: 18.6, sign: 1 as const, amp: 0.86, label: 'α-CH₃' },
            { h: 1.21, c: 14.2, sign: 1 as const, amp: 0.88, label: 'Et CH₃' },
            { h: 0.90, c: 22.4, sign: 1 as const, amp: 0.98, label: 'iBu (CH₃)₂' },
          ]
        : [
            { h: 7.94, c: 131.4, sign: 1 as const, amp: 0.86, label: 'Ar H6–C6' },
            { h: 7.62, c: 133.9, sign: 1 as const, amp: 0.90, label: 'Ar H4–C4' },
            { h: 7.37, c: 126.1, sign: 1 as const, amp: 0.85, label: 'Ar H5–C5' },
            { h: 7.19, c: 123.8, sign: 1 as const, amp: 0.84, label: 'Ar H3–C3' },
            { h: 2.26, c: 20.9, sign: 1 as const, amp: 0.96, label: 'OAc CH₃' },
          ];

    for (const pk of hsqcList) {
      add2DPeak(pk.h, pk.c, pk.sign * pk.amp, 0.13, 2.3);
      crossPeaks.push({ f2Ppm: pk.h, f1Ppm: pk.c, intensity: pk.amp, sign: pk.sign, label: pk.label });
    }
  }

  // Subtle deterministic thermal noise floor
  let rng = (compound === 'ibuprofen_ester' ? 1717 : 5353) + (experiment === 'HSQC' ? 11 : 0);
  for (let i = 0; i < matrix.length; i++) {
    rng = (rng * 1664525 + 1013904223) >>> 0;
    matrix[i] += (rng / 4294967296 - 0.5) * 0.018;
  }

  const { f1Proj, f2Proj } = compute2DProjections(matrix, rows, cols);
  return {
    name: `${compound === 'ibuprofen_ester' ? 'Ibuprofen_EthylEster' : 'Aspirin'}_2D_${experiment} (simulated)`,
    experiment,
    source: 'demo',
    simulated: true,
    rows,
    cols,
    f1Ppm,
    f2Ppm,
    f1Nucleus: experiment === 'HSQC' ? '13C' : '1H',
    f2Nucleus: '1H',
    matrix,
    f1Proj,
    f2Proj,
    freqMHzF2: freqF2,
    freqMHzF1: freqF1,
    solvent: compound === 'ibuprofen_ester' ? 'CDCl3' : 'DMSO-d6',
    crossPeaks,
  };
}

/**
 * Parse a 2D NMR CSV matrix.
 * Supports:
 *  - Headered matrix: row 0 = [label, f2_0, f2_1, ...], subsequent rows = [f1_r, val_r0, val_r1, ...]
 *  - Headerless raw numeric matrix (rows >= 4, cols >= 4)
 */
export function parse2DNmrCsv(text: string, filename: string, experimentHint?: NmrExperiment2D): Nmr2DSpectrum {
  const lines = text.trim().split(/\r?\n/).filter((l) => l.trim().length > 0);
  if (lines.length < 4) throw new Error('2D NMR CSV must contain at least 4 rows.');

  const splitRow = (line: string) => line.split(/[,\t;]+/).map((s) => s.trim());
  const row0 = splitRow(lines[0]);
  const firstCellIsLabel = row0[0] === '' || Number.isNaN(Number(row0[0]));

  let f2Vals: number[] = [];
  let f1Vals: number[] = [];
  let dataGrid: number[][] = [];

  if (firstCellIsLabel && row0.length >= 5 && row0.slice(1).every((s) => Number.isFinite(Number(s)))) {
    f2Vals = row0.slice(1).map(Number);
    for (let i = 1; i < lines.length; i++) {
      const cells = splitRow(lines[i]);
      if (cells.length < f2Vals.length + 1) continue;
      const f1v = parseFloat(cells[0]);
      if (!Number.isFinite(f1v)) continue;
      f1Vals.push(f1v);
      dataGrid.push(cells.slice(1, f2Vals.length + 1).map((v) => parseFloat(v) || 0));
    }
  } else {
    for (const line of lines) {
      const nums = splitRow(line).map(Number);
      if (nums.length >= 4 && nums.every(Number.isFinite)) dataGrid.push(nums);
    }
    const nR = dataGrid.length;
    const nC = dataGrid[0]?.length ?? 0;
    const isHsqc = experimentHint === 'HSQC' || /hsqc|hmbc/i.test(filename);
    f2Vals = Array.from({ length: nC }, (_, c) => 10 - (c / Math.max(1, nC - 1)) * 10);
    f1Vals = Array.from({ length: nR }, (_, r) => (isHsqc ? 160 : 10) - (r / Math.max(1, nR - 1)) * (isHsqc ? 160 : 10));
  }

  const rows = dataGrid.length;
  const cols = dataGrid[0]?.length ?? 0;
  if (rows < 4 || cols < 4) throw new Error('2D NMR CSV matrix must be at least 4 × 4.');

  // Ensure descending ppm along both F1 and F2
  const flipF1 = f1Vals[0] < f1Vals[rows - 1];
  const flipF2 = f2Vals[0] < f2Vals[cols - 1];

  const f1Ppm = new Float32Array(rows);
  const f2Ppm = new Float32Array(cols);
  const matrix = new Float32Array(rows * cols);

  for (let r = 0; r < rows; r++) {
    const sr = flipF1 ? rows - 1 - r : r;
    f1Ppm[r] = f1Vals[sr];
    for (let c = 0; c < cols; c++) {
      const sc = flipF2 ? cols - 1 - c : c;
      if (r === 0) f2Ppm[c] = f2Vals[sc];
      matrix[r * cols + c] = dataGrid[sr][sc];
    }
  }

  const ds = downsample2DMatrix(matrix, rows, cols, f1Ppm, f2Ppm, 128);
  const isHsqc = experimentHint === 'HSQC' || ds.f1Ppm[0] > 30 || /hsqc|hmbc/i.test(filename);
  const { f1Proj, f2Proj } = compute2DProjections(ds.matrix, ds.rows, ds.cols);

  return {
    name: filename,
    experiment: isHsqc ? 'HSQC' : 'COSY',
    source: 'uploaded',
    simulated: false,
    rows: ds.rows,
    cols: ds.cols,
    f1Ppm: ds.f1Ppm,
    f2Ppm: ds.f2Ppm,
    f1Nucleus: isHsqc ? '13C' : '1H',
    f2Nucleus: '1H',
    matrix: ds.matrix,
    f1Proj,
    f2Proj,
    freqMHzF2: 500,
    freqMHzF1: isHsqc ? 126 : 500,
    solvent: 'CDCl3',
    crossPeaks: [],
  };
}

/** Check whether a JCAMP-DX text contains a 2D NTUPLES block */
export function isJcamp2D(text: string): boolean {
  return /^##NTUPLES=/im.test(text) && /^##PAGE=/im.test(text);
}

/**
 * Parse a 2D JCAMP-DX NTUPLES spectrum (e.g. COSY / HSQC exported from TopSpin or MestReNova).
 */
export function parseJcamp2D(text: string, filename: string): Nmr2DSpectrum {
  const lines = text.split(/\r?\n/);
  let title = filename;
  let freqF2 = 500;
  let solvent = 'CDCl3';
  let firstVals: number[] = [];
  let lastVals: number[] = [];
  let factorVals: number[] = [];
  let varDims: number[] = [];

  const pageF1: number[] = [];
  const pageRows: number[][] = [];
  let currentY: number[] | null = null;
  let inDataTable = false;

  const flushPage = () => {
    if (currentY && currentY.length > 0) {
      pageRows.push(currentY);
    }
    currentY = null;
    inDataTable = false;
  };

  for (const rawLine of lines) {
    const trimmed = rawLine.trim();
    if (!trimmed) continue;

    if (trimmed.startsWith('##')) {
      const eq = trimmed.indexOf('=');
      const key = (eq >= 0 ? trimmed.slice(2, eq) : trimmed.slice(2)).trim().toUpperCase();
      const val = eq >= 0 ? trimmed.slice(eq + 1).trim() : '';

      if (key === 'TITLE') title = val || filename;
      else if (key === '.OBSERVE FREQUENCY' || key === '$SFO1') {
        const v = parseFloat(val);
        if (Number.isFinite(v) && v > 0) freqF2 = v;
      } else if (key === '.SOLVENT NAME' || key === '$SOLVENT') {
        solvent = normalizeSolventName(val);
      } else if (key === 'FIRST') {
        firstVals = val.split(/[,;\s]+/).map(Number).filter(Number.isFinite);
      } else if (key === 'LAST') {
        lastVals = val.split(/[,;\s]+/).map(Number).filter(Number.isFinite);
      } else if (key === 'FACTOR') {
        factorVals = val.split(/[,;\s]+/).map(Number).filter(Number.isFinite);
      } else if (key === 'VARDIM') {
        varDims = val.split(/[,;\s]+/).map(Number).filter(Number.isFinite);
      } else if (key === 'PAGE') {
        flushPage();
        const pm = val.match(/=\s*([+-]?(?:\d+\.?\d*|\.\d+))/);
        pageF1.push(pm ? parseFloat(pm[1]) : pageRows.length);
        currentY = [];
      } else if (key === 'DATA TABLE') {
        inDataTable = true;
        if (!currentY) currentY = [];
      } else if (key === 'END' || key === 'END NTUPLES') {
        flushPage();
      } else {
        inDataTable = false;
      }
      continue;
    }

    if (inDataTable && currentY) {
      const { yValues } = decodeJcampXyDataLine(trimmed);
      const yFac = factorVals[2] ?? 1;
      for (const yv of yValues) currentY.push(yv * yFac);
    }
  }
  flushPage();

  const rows = pageRows.length;
  const cols = rows > 0 ? Math.min(...pageRows.map((r) => r.length)) : 0;
  if (rows < 4 || cols < 4) {
    throw new Error('Could not extract at least a 4 × 4 2D matrix from JCAMP-DX NTUPLES.');
  }

  // Axis ranges from FIRST / LAST (JCAMP NTUPLES typically orders [F1, F2, Z] or [F2, F1, Z])
  let f1Start = pageF1.length === rows ? pageF1[0] : (firstVals[0] ?? 10);
  let f1End = pageF1.length === rows ? pageF1[rows - 1] : (lastVals[0] ?? 0);
  let f2Start = firstVals[1] ?? (varDims.length ? 10 : 10);
  let f2End = lastVals[1] ?? 0;

  if (Math.abs(f2Start) > 300 || Math.abs(f2End) > 300) {
    f2Start /= freqF2;
    f2End /= freqF2;
  }

  const flipF1 = f1Start < f1End;
  const flipF2 = f2Start < f2End;
  const f1Hi = Math.max(f1Start, f1End);
  const f1Lo = Math.min(f1Start, f1End);
  const f2Hi = Math.max(f2Start, f2End);
  const f2Lo = Math.min(f2Start, f2End);

  const f1Ppm = new Float32Array(rows);
  const f2Ppm = new Float32Array(cols);
  const matrix = new Float32Array(rows * cols);

  for (let r = 0; r < rows; r++) {
    const sr = flipF1 ? rows - 1 - r : r;
    f1Ppm[r] = pageF1.length === rows ? pageF1[sr] : f1Hi - (r / (rows - 1)) * (f1Hi - f1Lo);
    for (let c = 0; c < cols; c++) {
      const sc = flipF2 ? cols - 1 - c : c;
      if (r === 0) f2Ppm[c] = f2Hi - (c / (cols - 1)) * (f2Hi - f2Lo);
      matrix[r * cols + c] = pageRows[sr][sc];
    }
  }

  const ds = downsample2DMatrix(matrix, rows, cols, f1Ppm, f2Ppm, 128);
  const isHsqc = ds.f1Ppm[0] > 30 || /hsqc|hmbc/i.test(title);
  const { f1Proj, f2Proj } = compute2DProjections(ds.matrix, ds.rows, ds.cols);

  return {
    name: title,
    experiment: isHsqc ? 'HSQC' : 'COSY',
    source: 'uploaded',
    simulated: false,
    rows: ds.rows,
    cols: ds.cols,
    f1Ppm: ds.f1Ppm,
    f2Ppm: ds.f2Ppm,
    f1Nucleus: isHsqc ? '13C' : '1H',
    f2Nucleus: '1H',
    matrix: ds.matrix,
    f1Proj,
    f2Proj,
    freqMHzF2: freqF2,
    freqMHzF1: isHsqc ? Number((freqF2 * 0.25145).toFixed(2)) : freqF2,
    solvent,
    crossPeaks: [],
  };
}

/**
 * Parse Bruker processed 2D binary (`2rr`) with `procs` (F2) and `proc2s` (F1).
 * Handles Bruker submatrix tiling (`XDIM` in F2 and F1), byte order (`BYTORDP`),
 * intensity scaling (`NC_proc`), and authentic F1/F2 ppm axes (`OFFSET`, `SW_p`, `SF`).
 */
export function parseBruker2D(
  buffer: ArrayBuffer,
  filename: string,
  procs?: BrukerParams,
  proc2s?: BrukerParams,
): Nmr2DSpectrum {
  const dv = new DataView(buffer);
  const littleEndian = (procs?.bytordp ?? proc2s?.bytordp ?? 0) === 0;
  const isFloat64 = (procs?.dtypp ?? 0) === 2;
  const bps = isFloat64 ? 8 : 4;
  const totalPts = Math.floor(buffer.byteLength / bps);
  if (totalPts < 16) throw new Error('Bruker 2rr binary file too small.');

  let cols = procs?.si && procs.si > 0 ? Math.round(procs.si) : 0;
  let rows = proc2s?.si && proc2s.si > 0 ? Math.round(proc2s.si) : 0;

  if (rows <= 0 || cols <= 0 || rows * cols > totalPts) {
    const side = Math.floor(Math.sqrt(totalPts));
    rows = side;
    cols = side;
  }

  const xdimF2 = procs?.xdim && procs.xdim > 0 && procs.xdim <= cols ? Math.round(procs.xdim) : cols;
  const xdimF1 = proc2s?.xdim && proc2s.xdim > 0 && proc2s.xdim <= rows ? Math.round(proc2s.xdim) : rows;
  const ncScale = procs?.ncProc !== undefined ? Math.pow(2, procs.ncProc) : 1;

  // Untile Bruker 2D submatrices (submatrix_F1 × submatrix_F2) into row-major (rows × cols)
  const matrix = new Float32Array(rows * cols);
  const blocksPerRow = Math.max(1, Math.floor(cols / xdimF2));
  const subSize = xdimF1 * xdimF2;

  for (let r = 0; r < rows; r++) {
    const br = Math.floor(r / xdimF1);
    const lr = r % xdimF1;
    for (let c = 0; c < cols; c++) {
      const bc = Math.floor(c / xdimF2);
      const lc = c % xdimF2;
      const srcIdx = (br * blocksPerRow + bc) * subSize + lr * xdimF2 + lc;
      if (srcIdx < totalPts) {
        const off = srcIdx * bps;
        const raw = isFloat64 ? dv.getFloat64(off, littleEndian) : dv.getInt32(off, littleEndian);
        matrix[r * cols + c] = raw * ncScale;
      }
    }
  }

  const freqF2 = procs?.sf || 500.13;
  const swF2 = procs?.swP && freqF2 ? procs.swP / freqF2 : procs?.sw || 10;
  const offF2 = procs?.offset ?? 10;

  const freqF1 = proc2s?.sf || freqF2;
  const isHsqc = freqF1 < freqF2 * 0.5 || (proc2s?.offset !== undefined && proc2s.offset > 30) || /hsqc|hmbc/i.test(filename);
  const swF1 = proc2s?.swP && freqF1 ? proc2s.swP / freqF1 : proc2s?.sw || (isHsqc ? 160 : swF2);
  const offF1 = proc2s?.offset ?? (isHsqc ? 160 : offF2);

  const f2Ppm = new Float32Array(cols);
  const f1Ppm = new Float32Array(rows);
  for (let c = 0; c < cols; c++) f2Ppm[c] = offF2 - (c / Math.max(1, cols - 1)) * swF2;
  for (let r = 0; r < rows; r++) f1Ppm[r] = offF1 - (r / Math.max(1, rows - 1)) * swF1;

  const ds = downsample2DMatrix(matrix, rows, cols, f1Ppm, f2Ppm, 128);
  const { f1Proj, f2Proj } = compute2DProjections(ds.matrix, ds.rows, ds.cols);

  return {
    name: filename,
    experiment: isHsqc ? 'HSQC' : 'COSY',
    source: 'uploaded',
    simulated: false,
    rows: ds.rows,
    cols: ds.cols,
    f1Ppm: ds.f1Ppm,
    f2Ppm: ds.f2Ppm,
    f1Nucleus: isHsqc ? '13C' : '1H',
    f2Nucleus: '1H',
    matrix: ds.matrix,
    f1Proj,
    f2Proj,
    freqMHzF2: Number(freqF2.toFixed(2)),
    freqMHzF1: Number(freqF1.toFixed(2)),
    solvent: normalizeSolventName(procs?.solvent || proc2s?.solvent),
    crossPeaks: [],
  };
}

/**
 * Exact 16-case Marching Squares contour extraction with linear edge interpolation,
 * saddle-point disambiguation (cases 5 & 10), and segment chaining into clean polylines.
 */
function extractSingleIsoLevel(
  matrix: Float32Array,
  rows: number,
  cols: number,
  iso: number,
): [number, number][][] {
  // Edges of cell (r, c):
  //   0 (top):    (c, r) -> (c+1, r)
  //   1 (right):  (c+1, r) -> (c+1, r+1)
  //   2 (bottom): (c, r+1) -> (c+1, r+1)
  //   3 (left):   (c, r) -> (c, r+1)
  // Corner bits: bit0 = top-left (v00), bit1 = top-right (v10), bit2 = bottom-right (v11), bit3 = bottom-left (v01)
  const segments: [[number, number], [number, number]][] = [];
  const invCols = 1 / Math.max(1, cols - 1);
  const invRows = 1 / Math.max(1, rows - 1);

  const interp = (a: number, b: number): number => {
    const denom = b - a;
    if (Math.abs(denom) < 1e-12) return 0.5;
    return Math.max(0, Math.min(1, (iso - a) / denom));
  };

  for (let r = 0; r < rows - 1; r++) {
    const r0 = r * cols;
    const r1 = (r + 1) * cols;
    for (let c = 0; c < cols - 1; c++) {
      const v00 = matrix[r0 + c];
      const v10 = matrix[r0 + c + 1];
      const v11 = matrix[r1 + c + 1];
      const v01 = matrix[r1 + c];

      const idx =
        (v00 >= iso ? 1 : 0) |
        (v10 >= iso ? 2 : 0) |
        (v11 >= iso ? 4 : 0) |
        (v01 >= iso ? 8 : 0);

      if (idx === 0 || idx === 15) continue;

      const edgePt = (e: number): [number, number] => {
        if (e === 0) return [(c + interp(v00, v10)) * invCols, r * invRows];
        if (e === 1) return [(c + 1) * invCols, (r + interp(v10, v11)) * invRows];
        if (e === 2) return [(c + interp(v01, v11)) * invCols, (r + 1) * invRows];
        return [c * invCols, (r + interp(v00, v01)) * invRows];
      };

      const addPair = (eA: number, eB: number) => {
        segments.push([edgePt(eA), edgePt(eB)]);
      };

      switch (idx) {
        case 1:
        case 14:
          addPair(3, 0);
          break;
        case 2:
        case 13:
          addPair(0, 1);
          break;
        case 3:
        case 12:
          addPair(3, 1);
          break;
        case 4:
        case 11:
          addPair(1, 2);
          break;
        case 6:
        case 9:
          addPair(0, 2);
          break;
        case 7:
        case 8:
          addPair(3, 2);
          break;
        case 5: {
          // Saddle: top-left & bottom-right active
          const center = (v00 + v10 + v11 + v01) * 0.25;
          if (center >= iso) {
            addPair(3, 2);
            addPair(0, 1);
          } else {
            addPair(3, 0);
            addPair(1, 2);
          }
          break;
        }
        case 10: {
          // Saddle: top-right & bottom-left active
          const center = (v00 + v10 + v11 + v01) * 0.25;
          if (center >= iso) {
            addPair(3, 0);
            addPair(1, 2);
          } else {
            addPair(0, 1);
            addPair(3, 2);
          }
          break;
        }
        default:
          break;
      }
    }
  }

  // Chain segments sharing endpoints into continuous polylines for crisp vector SVG/PDF/EPS output
  const keyOf = (p: [number, number]) => `${Math.round(p[0] * 10000)},${Math.round(p[1] * 10000)}`;
  const adj = new Map<string, number[]>();
  const addAdj = (k: string, segIdx: number) => {
    let list = adj.get(k);
    if (!list) {
      list = [];
      adj.set(k, list);
    }
    list.push(segIdx);
  };

  for (let i = 0; i < segments.length; i++) {
    addAdj(keyOf(segments[i][0]), i);
    addAdj(keyOf(segments[i][1]), i);
  }

  const used = new Uint8Array(segments.length);
  const polylines: [number, number][][] = [];

  for (let i = 0; i < segments.length; i++) {
    if (used[i]) continue;
    used[i] = 1;
    const chain: [number, number][] = [segments[i][0], segments[i][1]];

    // Extend forward
    while (true) {
      const tailKey = keyOf(chain[chain.length - 1]);
      const nextList = adj.get(tailKey);
      let extended = false;
      if (nextList) {
        for (const sIdx of nextList) {
          if (used[sIdx]) continue;
          used[sIdx] = 1;
          const [a, b] = segments[sIdx];
          chain.push(keyOf(a) === tailKey ? b : a);
          extended = true;
          break;
        }
      }
      if (!extended) break;
    }

    // Extend backward
    while (true) {
      const headKey = keyOf(chain[0]);
      const prevList = adj.get(headKey);
      let extended = false;
      if (prevList) {
        for (const sIdx of prevList) {
          if (used[sIdx]) continue;
          used[sIdx] = 1;
          const [a, b] = segments[sIdx];
          chain.unshift(keyOf(a) === headKey ? b : a);
          extended = true;
          break;
        }
      }
      if (!extended) break;
    }

    polylines.push(chain);
  }

  return polylines;
}

/**
 * Compute multi-level positive (and optional negative) marching-squares contours on a 2D NMR matrix.
 */
export function computeMarchingSquaresContours(
  matrix: Float32Array,
  rows: number,
  cols: number,
  options?: MarchingSquaresOptions,
): ContourLevel[] {
  const nLevels = options?.nLevels ?? 5;
  const baseFraction = Math.max(0.02, Math.min(0.6, options?.baseFraction ?? 0.1));
  const levelFactor = options?.levelFactor ?? 1.55;
  const includeNegative = options?.includeNegative ?? true;

  let maxAbs = 0;
  let minVal = 0;
  for (let i = 0; i < matrix.length; i++) {
    const v = matrix[i];
    if (Math.abs(v) > maxAbs) maxAbs = Math.abs(v);
    if (v < minVal) minVal = v;
  }
  if (maxAbs < 1e-12) return [];

  const levels: ContourLevel[] = [];
  for (let l = 0; l < nLevels; l++) {
    const mag = maxAbs * baseFraction * Math.pow(levelFactor, l);
    if (mag >= maxAbs * 0.98) break;
    const posPolys = extractSingleIsoLevel(matrix, rows, cols, mag);
    if (posPolys.length > 0) {
      levels.push({ level: mag, sign: 1, levelIdx: l, polylines: posPolys });
    }
    if (includeNegative && minVal <= -mag) {
      // Negate iso test by extracting +mag on negated matrix values cleanly via -mag?
      // Note: extractSingleIsoLevel tests v >= iso, which produces the exact same iso-contour
      // boundary for v = -mag!
      const negPolys = extractSingleIsoLevel(matrix, rows, cols, -mag);
      if (negPolys.length > 0) {
        levels.push({ level: -mag, sign: -1, levelIdx: l, polylines: negPolys });
      }
    }
  }
  return levels;
}
