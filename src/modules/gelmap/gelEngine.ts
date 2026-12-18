/**
 * GelMap Core Analysis Engine — Open-Source Bio-Rad Image Lab / GelAnalyzer Core
 *
 * Scientific algorithms implemented (all client-side, deterministic):
 *  1. Image decoding: PNG/JPG via Canvas + 8-bit/16-bit compressed & uncompressed TIFF via `utif2`
 *     with a pure-TypeScript baseline TIFF fallback decoder.
 *  2. Polarity handling (light-on-dark fluorescence vs dark-on-light colorimetric/inverted)
 *     and raw bit-depth saturation detection.
 *  3. Automated lane detection via baseline-corrected vertical signal projection + Gaussian smoothing
 *     + valley segmentation, with manual lane-count override and draggable lane boundaries.
 *  4. Per-lane 1D rolling-minimum/rolling-ball morphological opening (white top-hat baseline)
 *     for local background subtraction immune to linear illumination ramps.
 *  5. Topographic prominence peak finder (matching `scipy.signal.find_peaks`) with sub-pixel
 *     parabolic apex refinement, valley-partitioned integration bounds, and manual add/remove edits.
 *  6. Exact published DNA & protein ladder presets (NEB 1 kb, NEB 1 kb Plus, NEB 100 bp,
 *     Thermo GeneRuler 1 kb, Bio-Rad Precision Plus Dual Color) with monotonic DP/anchor alignment.
 *  7. Dual semi-log calibration:
 *       - Fritsch–Carlson monotone piecewise cubic Hermite spline (PCHIP) on log10(size) vs migration
 *       - Ordinary least-squares log-linear regression via `linearRegression` (`src/lib/stats.ts`)
 *     with automatic extrapolation flagging outside the calibrated ladder bounds.
 *  8. 2D background-subtracted integrated intensity (Adjusted Volume), lane relative volume %,
 *     and DNA/protein mass estimation calibrated against ladder mass standards.
 *  9. Two procedurally generated simulated demo gels (clearly flagged `isSimulatedDemo: true`):
 *       - DNA Agarose (1.0%, SYBR Safe, NEB 1 kb Plus + 5 digest/PCR lanes)
 *       - Protein SDS-PAGE (4–12% Bis-Tris, Coomassie, Bio-Rad Precision Plus Dual Color + 5 purification lanes)
 */

import * as UTIFNamespace from 'utif2';
import { LinearFit, linearRegression } from '../../lib/stats';

// ── Types ────────────────────────────────────────────────────────────────────

export type GelPolarity = 'light-on-dark' | 'dark-on-light';

export type LadderPresetId =
  | 'neb-1kb-plus'
  | 'neb-1kb'
  | 'neb-100bp'
  | 'thermo-generuler-1kb'
  | 'biorad-dual-color';

export type CalibrationModel = 'spline' | 'log-linear';

export interface LadderBandSpec {
  /** Published size in bp (DNA) or kDa (Protein) */
  size: number;
  /** Compact display label (e.g. "10 kb", "3.0", "500", "75") */
  label: string;
  /** Nominal band mass in ng at defaultLoadUg */
  massNg: number;
  /** High-intensity or dual-color reference marker band */
  isReference?: boolean;
  /** Optional prestained color hint for Dual Color standards */
  refColor?: 'pink' | 'bright';
}

export interface LadderPreset {
  id: LadderPresetId;
  name: string;
  shortName: string;
  catalog: string;
  analyte: 'DNA' | 'Protein';
  unit: 'bp' | 'kDa';
  defaultLoadUg: number;
  /** True if vendor certifies per-band ng mass; false for prestained protein standards */
  massCalibrated: boolean;
  massNote: string;
  /** Published bands sorted descending (top of gel -> bottom of gel) */
  bands: LadderBandSpec[];
}

export interface GelImage {
  id: string;
  name: string;
  width: number;
  height: number;
  bitDepth: 8 | 16;
  maxValue: number;
  /** Native luminance values in [0, maxValue], row-major (length = width * height) */
  luminance: Float32Array;
  /** Display 8-bit RGBA pixels (length = width * height * 4) */
  rgba: Uint8ClampedArray;
  defaultPolarity: GelPolarity;
  defaultLadderId: LadderPresetId;
  defaultLaneNames?: string[];
  /** Explicitly true only for built-in procedurally generated simulated demo gels */
  isSimulatedDemo: boolean;
  sourceNote: string;
  /** Pixel saturation stats collected prior to any display/analysis downsampling */
  rawSaturatedHighCount: number;
  rawSaturatedLowCount: number;
  rawTotalPixels: number;
}

export interface LaneBounds {
  index: number;
  xStart: number;
  xEnd: number;
}

export interface ManualBandEdits {
  /** Per-lane manually added migration positions (in image y pixels) */
  addedYs: Record<number, number[]>;
  /** Per-lane suppressed auto-detected peak y pixels */
  removedYs: Record<number, number[]>;
}

export interface GelAnalysisOptions {
  polarity: GelPolarity;
  ladderId: LadderPresetId;
  ladderLaneIndex: number;
  calibrationModel: CalibrationModel;
  /** Manual lane count override (null = automatic projection-based lane detection) */
  laneCountOverride: number | null;
  /** Custom user-dragged lane boundaries (null = use detected lanes) */
  customLanes: LaneBounds[] | null;
  /** Rolling-ball morphological opening radius in pixels */
  ballRadiusPx: number;
  /** Peak detection sensitivity in [0.05, 1.0] (higher = detects fainter bands) */
  sensitivity: number;
  /** Minimum peak separation in pixels */
  minPeakDistancePx: number;
  /** Ladder load mass in µg (scales published mass standards linearly) */
  ladderLoadUg: number;
  /** Optional custom lane display names */
  laneNames?: Record<number, string>;
  /** Manual per-lane band additions/removals */
  manualEdits?: ManualBandEdits;
  /** Vertical ROI fraction [top, bottom] (defaults to [0.07, 0.95]) */
  roiFrac?: [number, number];
}

export interface DetectedBand {
  id: string;
  laneIndex: number;
  bandIndex: number;
  /** Sub-pixel migration peak position (px from top) */
  yPeak: number;
  /** Integer pixel index of peak apex */
  yPeakIdx: number;
  /** Integration window [yStart, yEnd] inclusive (px) */
  yStart: number;
  yEnd: number;
  /** Normalized relative front Rf in [0, 1] across active vertical ROI */
  rf: number;
  /** Peak background-subtracted intensity (native units) */
  peakIntensity: number;
  /** Topographic prominence on smoothed corrected profile */
  prominence: number;
  /** Full-width at half-maximum (px) */
  fwhmPx: number;
  /** 2D background-subtracted integrated intensity ("Adjusted Volume") */
  volume: number;
  /** Percentage of total detected band volume in this lane (0–100) */
  laneVolumePct: number;
  /** Estimated mass in ng calibrated against ladder standard (NaN if uncalibrated) */
  estimatedMassNg: number;
  /** Size estimated by piecewise cubic semi-log spline (bp or kDa) */
  sizeSpline: number;
  /** Size estimated by log-linear OLS regression (bp or kDa) */
  sizeLogLinear: number;
  /** Active reported size according to selected calibrationModel */
  sizeActive: number;
  /** True if yPeak lies outside matched ladder migration range */
  extrapolated: boolean;
  extrapolationDirection: 'above' | 'below' | null;
  /** Matched ladder standard size if this band is in the ladder lane and assigned */
  matchedLadderSize: number | null;
  matchedLadderLabel: string | null;
  matchedLadderRef: boolean;
  /** True if any pixel inside the band integration box hits detector saturation */
  isSaturated: boolean;
  saturatedPixels: number;
  isManual: boolean;
}

export interface AnalyzedLane {
  index: number;
  name: string;
  xStart: number;
  xEnd: number;
  isLadder: boolean;
  /** Raw row-averaged signal intensity along y (length = height) */
  rawProfile: Float32Array;
  /** Rolling-ball morphological opening baseline along y (length = height) */
  baseline: Float32Array;
  /** Background-subtracted signal profile along y (length = height) */
  correctedProfile: Float32Array;
  /** Detected + curated bands sorted top-to-bottom */
  bands: DetectedBand[];
  /** Sum of adjusted volumes across all detected bands in lane */
  totalBandVolume: number;
  /** Count of saturated pixels inside this lane's vertical ROI */
  saturatedPixels: number;
}

export interface LadderMatchPoint {
  bandIndex: number;
  yPeak: number;
  rf: number;
  size: number;
  log10Size: number;
  label: string;
  expectedMassNg: number;
  volume: number;
  isReference: boolean;
  isSaturated: boolean;
  residualLog10Linear: number;
}

export interface PchipSpline {
  xs: number[];
  ys: number[];
  ds: number[];
  minX: number;
  maxX: number;
  extrapSlopeLow: number;
  extrapSlopeHigh: number;
}

export interface CalibrationResult {
  ladder: LadderPreset;
  matched: LadderMatchPoint[];
  /** OLS log10(size) = intercept + slope * yPeak (via src/lib/stats.ts linearRegression) */
  linearY: LinearFit | null;
  /** OLS log10(size) = intercept + slope * rf (via src/lib/stats.ts linearRegression) */
  linearRf: LinearFit | null;
  /** Fritsch–Carlson monotone piecewise cubic Hermite spline on (yPeak -> log10(size)) */
  splineY: PchipSpline | null;
  /** Calibration domain in y pixels [topMatchedY, bottomMatchedY] */
  validYRange: [number, number] | null;
  /** Calibration domain in Rf [topMatchedRf, bottomMatchedRf] */
  validRfRange: [number, number] | null;
  /** Mass calibration factor (ng per adjusted intensity volume unit) */
  ngPerVolume: number | null;
  /** Linearity R^2 between matched ladder band volumes and nominal ng mass */
  massCalR2: number | null;
  /** Number of ladder bands excluded from mass calibration due to saturation */
  saturatedLadderBands: number;
  /** Whether enough (>=2) ladder bands were matched to calibrate */
  isValid: boolean;
}

export interface SaturationReport {
  hasSaturation: boolean;
  /** Saturated pixels detected inside active lane regions */
  laneSaturatedPixels: number;
  laneTotalPixels: number;
  laneSaturatedPct: number;
  /** Saturated pixels detected across raw image before any resizing */
  rawSaturatedPixels: number;
  rawSaturatedPct: number;
  saturatedBandCount: number;
  bitDepth: 8 | 16;
  maxValue: number;
}

export interface GelAnalysisResult {
  image: GelImage;
  options: GelAnalysisOptions;
  yRoiStart: number;
  yRoiEnd: number;
  /** Smoothed column signal projection used for automated lane finding */
  columnProfile: Float32Array;
  lanes: AnalyzedLane[];
  calibration: CalibrationResult;
  saturation: SaturationReport;
  extrapolatedBandCount: number;
  totalSampleBands: number;
}

// ── Built-in Published Ladders ───────────────────────────────────────────────

export const LADDER_PRESETS: Record<LadderPresetId, LadderPreset> = {
  'neb-1kb-plus': {
    id: 'neb-1kb-plus',
    name: 'NEB 1 kb Plus DNA Ladder',
    shortName: 'NEB 1 kb Plus',
    catalog: 'NEB #N3200',
    analyte: 'DNA',
    unit: 'bp',
    defaultLoadUg: 1.0,
    massCalibrated: true,
    massNote: 'Published NEB #N3200 fragment masses (ng per 1.0 µg load; 3.0, 1.0, and 0.5 kb reference bands).',
    bands: [
      { size: 10000, label: '10 kb', massNg: 40 },
      { size: 8000, label: '8.0', massNg: 40 },
      { size: 6000, label: '6.0', massNg: 48 },
      { size: 5000, label: '5.0', massNg: 40 },
      { size: 4000, label: '4.0', massNg: 32 },
      { size: 3000, label: '3.0', massNg: 120, isReference: true, refColor: 'bright' },
      { size: 2000, label: '2.0', massNg: 40 },
      { size: 1500, label: '1.5', massNg: 57 },
      { size: 1200, label: '1.2', massNg: 35 },
      { size: 1000, label: '1.0', massNg: 95, isReference: true, refColor: 'bright' },
      { size: 900, label: '900', massNg: 27 },
      { size: 800, label: '800', massNg: 24 },
      { size: 700, label: '700', massNg: 21 },
      { size: 600, label: '600', massNg: 18 },
      { size: 500, label: '500', massNg: 97, isReference: true, refColor: 'bright' },
      { size: 400, label: '400', massNg: 38 },
      { size: 300, label: '300', massNg: 29 },
      { size: 200, label: '200', massNg: 25 },
      { size: 100, label: '100', massNg: 48 },
    ],
  },
  'neb-1kb': {
    id: 'neb-1kb',
    name: 'NEB 1 kb DNA Ladder',
    shortName: 'NEB 1 kb',
    catalog: 'NEB #N3232',
    analyte: 'DNA',
    unit: 'bp',
    defaultLoadUg: 0.5,
    massCalibrated: true,
    massNote: 'Published NEB #N3232 fragment masses (ng per 0.5 µg load; 3.0 kb = 125 ng reference band).',
    bands: [
      { size: 10000, label: '10 kb', massNg: 42 },
      { size: 8000, label: '8.0', massNg: 42 },
      { size: 6000, label: '6.0', massNg: 50 },
      { size: 5000, label: '5.0', massNg: 42 },
      { size: 4000, label: '4.0', massNg: 33 },
      { size: 3000, label: '3.0', massNg: 125, isReference: true, refColor: 'bright' },
      { size: 2000, label: '2.0', massNg: 48 },
      { size: 1500, label: '1.5', massNg: 36 },
      { size: 1000, label: '1.0', massNg: 42 },
      { size: 500, label: '500', massNg: 42 },
    ],
  },
  'neb-100bp': {
    id: 'neb-100bp',
    name: 'NEB 100 bp DNA Ladder',
    shortName: 'NEB 100 bp',
    catalog: 'NEB #N3231',
    analyte: 'DNA',
    unit: 'bp',
    defaultLoadUg: 0.5,
    massCalibrated: true,
    massNote: 'Published NEB #N3231 fragment masses (ng per 0.5 µg load; 1000 and 500/517 bp reference bands).',
    bands: [
      { size: 1517, label: '1517', massNg: 45 },
      { size: 1200, label: '1200', massNg: 35 },
      { size: 1000, label: '1000', massNg: 95, isReference: true, refColor: 'bright' },
      { size: 900, label: '900', massNg: 27 },
      { size: 800, label: '800', massNg: 24 },
      { size: 700, label: '700', massNg: 21 },
      { size: 600, label: '600', massNg: 18 },
      { size: 500, label: '500', massNg: 97, isReference: true, refColor: 'bright' },
      { size: 400, label: '400', massNg: 38 },
      { size: 300, label: '300', massNg: 29 },
      { size: 200, label: '200', massNg: 25 },
      { size: 100, label: '100', massNg: 48 },
    ],
  },
  'thermo-generuler-1kb': {
    id: 'thermo-generuler-1kb',
    name: 'Thermo GeneRuler 1 kb DNA Ladder',
    shortName: 'GeneRuler 1 kb',
    catalog: 'Thermo #SM0311',
    analyte: 'DNA',
    unit: 'bp',
    defaultLoadUg: 0.5,
    massCalibrated: true,
    massNote: 'Published Thermo #SM0311 fragment masses (ng per 0.5 µg load; 6.0, 3.0, and 1.0 kb reference bands).',
    bands: [
      { size: 10000, label: '10 kb', massNg: 30 },
      { size: 8000, label: '8.0', massNg: 30 },
      { size: 6000, label: '6.0', massNg: 70, isReference: true, refColor: 'bright' },
      { size: 5000, label: '5.0', massNg: 30 },
      { size: 4000, label: '4.0', massNg: 30 },
      { size: 3500, label: '3.5', massNg: 30 },
      { size: 3000, label: '3.0', massNg: 70, isReference: true, refColor: 'bright' },
      { size: 2500, label: '2.5', massNg: 25 },
      { size: 2000, label: '2.0', massNg: 25 },
      { size: 1500, label: '1.5', massNg: 25 },
      { size: 1000, label: '1.0', massNg: 60, isReference: true, refColor: 'bright' },
      { size: 750, label: '750', massNg: 25 },
      { size: 500, label: '500', massNg: 25 },
      { size: 250, label: '250', massNg: 25 },
    ],
  },
  'biorad-dual-color': {
    id: 'biorad-dual-color',
    name: 'Bio-Rad Precision Plus Dual Color',
    shortName: 'Dual Color kDa',
    catalog: 'Bio-Rad #1610374',
    analyte: 'Protein',
    unit: 'kDa',
    defaultLoadUg: 2.0,
    massCalibrated: false,
    massNote:
      'Approximate relative mass only: Bio-Rad prestained Dual Color standards do not certify exact ng per band (nominal 200 ng/band at 2.0 µg total load; run a BSA mass standard for absolute quantification).',
    bands: [
      { size: 250, label: '250', massNg: 170 },
      { size: 150, label: '150', massNg: 180 },
      { size: 100, label: '100', massNg: 190 },
      { size: 75, label: '75', massNg: 240, isReference: true, refColor: 'pink' },
      { size: 50, label: '50', massNg: 260, isReference: true, refColor: 'bright' },
      { size: 37, label: '37', massNg: 190 },
      { size: 25, label: '25', massNg: 240, isReference: true, refColor: 'pink' },
      { size: 20, label: '20', massNg: 180 },
      { size: 15, label: '15', massNg: 175 },
      { size: 10, label: '10', massNg: 175 },
    ],
  },
};

export const LADDER_LIST: LadderPreset[] = [
  LADDER_PRESETS['neb-1kb-plus'],
  LADDER_PRESETS['neb-1kb'],
  LADDER_PRESETS['neb-100bp'],
  LADDER_PRESETS['thermo-generuler-1kb'],
  LADDER_PRESETS['biorad-dual-color'],
];

// ── Deterministic PRNG ───────────────────────────────────────────────────────

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function gaussianRand(rng: () => number): number {
  const u1 = Math.max(1e-12, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

// ── Formatting Helpers ───────────────────────────────────────────────────────

export function formatBandSize(size: number, unit: 'bp' | 'kDa', compact = false): string {
  if (!Number.isFinite(size) || size <= 0) return '—';
  if (unit === 'kDa') {
    if (size >= 100) return compact ? `${Math.round(size)}` : `${size.toFixed(0)} kDa`;
    return compact ? `${size.toFixed(1)}` : `${size.toFixed(1)} kDa`;
  }
  // DNA bp / kb
  if (size >= 1000) {
    const kb = size / 1000;
    const txt = kb >= 10 ? kb.toFixed(1) : kb.toFixed(2);
    return compact ? `${txt}k` : `${txt} kb`;
  }
  return compact ? `${Math.round(size)}` : `${Math.round(size)} bp`;
}

// ── Image Decoding (TIFF via utif2 + fallback, PNG/JPG via Canvas) ───────────

interface UtifApi {
  decode: typeof UTIFNamespace.decode;
  decodeImage: typeof UTIFNamespace.decodeImage;
  toRGBA8: typeof UTIFNamespace.toRGBA8;
}

function getUtifApi(): UtifApi | null {
  const mod = UTIFNamespace as unknown as Partial<UtifApi> & { default?: Partial<UtifApi> };
  if (typeof mod.decode === 'function' && typeof mod.decodeImage === 'function' && typeof mod.toRGBA8 === 'function') {
    return mod as UtifApi;
  }
  if (
    mod.default &&
    typeof mod.default.decode === 'function' &&
    typeof mod.default.decodeImage === 'function' &&
    typeof mod.default.toRGBA8 === 'function'
  ) {
    return mod.default as UtifApi;
  }
  return null;
}

function firstTagNumber(tag: unknown, fallback: number): number {
  if (Array.isArray(tag) && typeof tag[0] === 'number' && Number.isFinite(tag[0])) return tag[0];
  if (typeof tag === 'number' && Number.isFinite(tag)) return tag;
  return fallback;
}

export function inferGelPolarity(luminance: Float32Array, maxValue: number): GelPolarity {
  const n = luminance.length;
  if (n === 0) return 'light-on-dark';
  const step = Math.max(1, Math.floor(n / 4000));
  const samples: number[] = [];
  for (let i = 0; i < n; i += step) samples.push(luminance[i]);
  samples.sort((a, b) => a - b);
  const median = samples[Math.floor(samples.length / 2)] ?? 0;
  return median < maxValue * 0.45 ? 'light-on-dark' : 'dark-on-light';
}

function buildDisplayRgbaFrom16BitGray(luminance: Float32Array, width: number, height: number): Uint8ClampedArray {
  const n = width * height;
  let hi = 255;
  for (let i = 0; i < n; i++) {
    if (luminance[i] > hi) hi = luminance[i];
  }
  // Preserve absolute scale for standard 16-bit full-range images, auto-scale 12/14-bit camera sensors cleanly
  const scaleMax = hi > 16384 ? 65535 : hi;
  const rgba = new Uint8ClampedArray(n * 4);
  for (let i = 0; i < n; i++) {
    const v = Math.max(0, Math.min(255, Math.round((luminance[i] / scaleMax) * 255)));
    rgba[i * 4] = v;
    rgba[i * 4 + 1] = v;
    rgba[i * 4 + 2] = v;
    rgba[i * 4 + 3] = 255;
  }
  return rgba;
}

/**
 * Pure-TypeScript baseline TIFF fallback decoder (uncompressed 8-bit / 16-bit grayscale & RGB, LE/BE, multi-strip).
 * Used automatically if `utif2` fails on a malformed/unusual baseline TIFF.
 */
export function decodeBaselineTiffFallback(buffer: ArrayBuffer, filename = 'gel.tif'): GelImage {
  if (buffer.byteLength < 8) throw new Error('File too small to be a valid TIFF image.');
  const dv = new DataView(buffer);
  const bom = dv.getUint16(0, false);
  if (bom !== 0x4949 && bom !== 0x4d4d) {
    throw new Error('Invalid TIFF byte-order header (expected II or MM).');
  }
  const le = bom === 0x4949;
  if (dv.getUint16(2, le) !== 42) throw new Error('Invalid TIFF magic number (expected 42).');

  const ifdOffset = dv.getUint32(4, le);
  if (ifdOffset + 2 > buffer.byteLength) throw new Error('Truncated TIFF IFD header.');
  const count = dv.getUint16(ifdOffset, le);

  let width = 0;
  let height = 0;
  let bitsPerSample = 8;
  let samplesPerPixel = 1;
  let compression = 1;
  let photometric = 1;
  let rowsPerStrip = 0;
  let stripOffsets: number[] = [];
  let stripByteCounts: number[] = [];

  const readArrayTag = (type: number, cnt: number, valOff: number): number[] => {
    const elemSize = type === 3 ? 2 : type === 4 ? 4 : 1;
    const totalBytes = cnt * elemSize;
    const srcOff = totalBytes <= 4 ? valOff : dv.getUint32(valOff, le);
    const out: number[] = [];
    for (let k = 0; k < cnt; k++) {
      const p = srcOff + k * elemSize;
      if (p + elemSize > buffer.byteLength) break;
      out.push(type === 3 ? dv.getUint16(p, le) : type === 4 ? dv.getUint32(p, le) : dv.getUint8(p));
    }
    return out;
  };

  for (let i = 0; i < count; i++) {
    const base = ifdOffset + 2 + i * 12;
    if (base + 12 > buffer.byteLength) break;
    const tag = dv.getUint16(base, le);
    const type = dv.getUint16(base + 2, le);
    const cnt = dv.getUint32(base + 4, le);
    const valOff = base + 8;
    const readScalar = () => (type === 3 ? dv.getUint16(valOff, le) : type === 4 ? dv.getUint32(valOff, le) : dv.getUint8(valOff));

    if (tag === 256) width = readScalar();
    else if (tag === 257) height = readScalar();
    else if (tag === 258) {
      const vals = readArrayTag(type, cnt, valOff);
      bitsPerSample = vals[0] ?? 8;
    } else if (tag === 259) compression = readScalar();
    else if (tag === 262) photometric = readScalar();
    else if (tag === 273) stripOffsets = readArrayTag(type, cnt, valOff);
    else if (tag === 277) samplesPerPixel = readScalar();
    else if (tag === 278) rowsPerStrip = readScalar();
    else if (tag === 279) stripByteCounts = readArrayTag(type, cnt, valOff);
  }

  if (compression !== 1) {
    throw new Error(`Fallback TIFF decoder cannot decompress method ${compression}; utif2 failed.`);
  }
  if (!width || !height || stripOffsets.length === 0) {
    throw new Error('Incomplete TIFF header metadata.');
  }
  if (!rowsPerStrip) rowsPerStrip = height;

  const is16 = bitsPerSample === 16;
  const bitDepth: 8 | 16 = is16 ? 16 : 8;
  const maxValue = is16 ? 65535 : 255;
  const bytesPerSample = is16 ? 2 : 1;
  const bytesPerRow = width * samplesPerPixel * bytesPerSample;

  const luminance = new Float32Array(width * height);
  const rgba = new Uint8ClampedArray(width * height * 4);
  let rawSaturatedHighCount = 0;
  let rawSaturatedLowCount = 0;

  // First pass for 16-bit RGB display normalization
  let maxObserved16 = 255;
  if (is16) {
    for (let s = 0; s < stripOffsets.length; s++) {
      const off = stripOffsets[s];
      const stripRows = Math.min(rowsPerStrip, height - s * rowsPerStrip);
      const limit = stripByteCounts[s] ? Math.min(off + stripByteCounts[s], buffer.byteLength) : buffer.byteLength;
      for (let r = 0; r < stripRows; r++) {
        for (let x = 0; x < width * samplesPerPixel; x += 4) {
          const p = off + r * bytesPerRow + x * 2;
          if (p + 2 <= limit) {
            const v = dv.getUint16(p, le);
            if (v > maxObserved16) maxObserved16 = v;
          }
        }
      }
    }
  }
  const scale16 = maxObserved16 > 16384 ? 65535 : maxObserved16;

  for (let s = 0; s < stripOffsets.length; s++) {
    const stripOff = stripOffsets[s];
    const startRow = s * rowsPerStrip;
    const stripRows = Math.min(rowsPerStrip, height - startRow);
    for (let r = 0; r < stripRows; r++) {
      const y = startRow + r;
      if (y >= height) break;
      const rowOff = stripOff + r * bytesPerRow;
      for (let x = 0; x < width; x++) {
        const idx = y * width + x;
        const p = rowOff + x * samplesPerPixel * bytesPerSample;
        if (p + samplesPerPixel * bytesPerSample > buffer.byteLength) continue;

        const readCh = (c: number) => (is16 ? dv.getUint16(p + c * 2, le) : dv.getUint8(p + c));

        if (samplesPerPixel >= 3) {
          const R = readCh(0);
          const G = readCh(1);
          const B = readCh(2);
          const lum = 0.2126 * R + 0.7152 * G + 0.0722 * B;
          luminance[idx] = lum;
          if (R >= maxValue || G >= maxValue || B >= maxValue) rawSaturatedHighCount++;
          if (R === 0 && G === 0 && B === 0) rawSaturatedLowCount++;
          if (is16) {
            rgba[idx * 4] = Math.min(255, Math.round((R / scale16) * 255));
            rgba[idx * 4 + 1] = Math.min(255, Math.round((G / scale16) * 255));
            rgba[idx * 4 + 2] = Math.min(255, Math.round((B / scale16) * 255));
          } else {
            rgba[idx * 4] = R;
            rgba[idx * 4 + 1] = G;
            rgba[idx * 4 + 2] = B;
          }
          rgba[idx * 4 + 3] = 255;
        } else {
          let v = readCh(0);
          if (photometric === 0) v = maxValue - v; // WhiteIsZero -> standard brightness
          luminance[idx] = v;
          if (v >= maxValue) rawSaturatedHighCount++;
          if (v <= 0) rawSaturatedLowCount++;
          const g8 = is16 ? Math.min(255, Math.round((v / scale16) * 255)) : v;
          rgba[idx * 4] = g8;
          rgba[idx * 4 + 1] = g8;
          rgba[idx * 4 + 2] = g8;
          rgba[idx * 4 + 3] = 255;
        }
      }
    }
  }

  const defaultPolarity = inferGelPolarity(luminance, maxValue);
  return {
    id: `tiff-${filename}-${width}x${height}`,
    name: filename,
    width,
    height,
    bitDepth,
    maxValue,
    luminance,
    rgba,
    defaultPolarity,
    defaultLadderId: defaultPolarity === 'light-on-dark' ? 'neb-1kb-plus' : 'biorad-dual-color',
    isSimulatedDemo: false,
    sourceNote: `TIFF ${width}×${height} px (${bitDepth}-bit, baseline fallback decoder)`,
    rawSaturatedHighCount,
    rawSaturatedLowCount,
    rawTotalPixels: width * height,
  };
}

/**
 * Decode any TIFF buffer (uncompressed, LZW, Deflate, PackBits, 8-bit or 16-bit grayscale/RGB)
 * using `utif2`, falling back to `decodeBaselineTiffFallback` on error.
 */
export function decodeTiffBuffer(buffer: ArrayBuffer, filename = 'gel.tif'): GelImage {
  const utif = getUtifApi();
  if (utif) {
    try {
      const ifds = utif.decode(buffer);
      if (ifds && ifds.length > 0) {
        // Select largest image IFD
        let best = ifds[0];
        let bestArea = 0;
        for (const ifd of ifds) {
          const iw = firstTagNumber(ifd.t256, 0);
          const ih = firstTagNumber(ifd.t257, 0);
          if (iw * ih > bestArea) {
            bestArea = iw * ih;
            best = ifd;
          }
        }
        utif.decodeImage(buffer, best);
        const width = best.width || firstTagNumber(best.t256, 0);
        const height = best.height || firstTagNumber(best.t257, 0);
        if (width > 0 && height > 0 && best.data && best.data.length > 0) {
          const bps = firstTagNumber(best.t258, 8);
          const spp = firstTagNumber(best.t277, Array.isArray(best.t258) ? best.t258.length : 1);
          const photometric = firstTagNumber(best.t262, spp >= 3 ? 2 : 1);
          const comp = firstTagNumber(best.t259, 1);
          const compLabel =
            comp === 1 ? 'uncompressed' : comp === 5 ? 'LZW' : comp === 8 || comp === 32946 ? 'Deflate' : comp === 32773 ? 'PackBits' : `comp#${comp}`;

          const area = width * height;
          // Native 16-bit path preserving full 0..65535 dynamic range and exact saturation checks
          if (bps === 16 && (photometric === 0 || photometric === 1 || photometric === 2)) {
            const data = best.data;
            const bpl = Math.ceil((spp * 16 * width) / 8);
            if (data.length >= bpl * height) {
              const luminance = new Float32Array(area);
              let rawSaturatedHighCount = 0;
              let rawSaturatedLowCount = 0;

              if (photometric === 2 && spp >= 3) {
                let maxObs = 255;
                const rArr = new Uint16Array(area);
                const gArr = new Uint16Array(area);
                const bArr = new Uint16Array(area);
                for (let y = 0; y < height; y++) {
                  const rowOff = y * bpl;
                  for (let x = 0; x < width; x++) {
                    const idx = y * width + x;
                    const o = rowOff + x * spp * 2;
                    const R = data[o] | (data[o + 1] << 8);
                    const G = data[o + 2] | (data[o + 3] << 8);
                    const B = data[o + 4] | (data[o + 5] << 8);
                    rArr[idx] = R;
                    gArr[idx] = G;
                    bArr[idx] = B;
                    if (R > maxObs) maxObs = R;
                    if (G > maxObs) maxObs = G;
                    if (B > maxObs) maxObs = B;
                    luminance[idx] = 0.2126 * R + 0.7152 * G + 0.0722 * B;
                    if (R >= 65535 || G >= 65535 || B >= 65535) rawSaturatedHighCount++;
                    if (R === 0 && G === 0 && B === 0) rawSaturatedLowCount++;
                  }
                }
                const scale16 = maxObs > 16384 ? 65535 : maxObs;
                const rgba = new Uint8ClampedArray(area * 4);
                for (let i = 0; i < area; i++) {
                  rgba[i * 4] = Math.min(255, Math.round((rArr[i] / scale16) * 255));
                  rgba[i * 4 + 1] = Math.min(255, Math.round((gArr[i] / scale16) * 255));
                  rgba[i * 4 + 2] = Math.min(255, Math.round((bArr[i] / scale16) * 255));
                  rgba[i * 4 + 3] = 255;
                }
                const defaultPolarity = inferGelPolarity(luminance, 65535);
                return downsampleGelImageIfNeeded({
                  id: `tiff-${filename}-${width}x${height}`,
                  name: filename,
                  width,
                  height,
                  bitDepth: 16,
                  maxValue: 65535,
                  luminance,
                  rgba,
                  defaultPolarity,
                  defaultLadderId: defaultPolarity === 'light-on-dark' ? 'neb-1kb-plus' : 'biorad-dual-color',
                  isSimulatedDemo: false,
                  sourceNote: `TIFF ${width}×${height} px (16-bit RGB, ${compLabel}, utif2)`,
                  rawSaturatedHighCount,
                  rawSaturatedLowCount,
                  rawTotalPixels: area,
                });
              } else {
                for (let y = 0; y < height; y++) {
                  const rowOff = y * bpl;
                  for (let x = 0; x < width; x++) {
                    const idx = y * width + x;
                    const o = rowOff + x * spp * 2;
                    let v = data[o] | (data[o + 1] << 8);
                    if (photometric === 0) v = 65535 - v;
                    luminance[idx] = v;
                    if (v >= 65535) rawSaturatedHighCount++;
                    if (v <= 0) rawSaturatedLowCount++;
                  }
                }
                const rgba = buildDisplayRgbaFrom16BitGray(luminance, width, height);
                const defaultPolarity = inferGelPolarity(luminance, 65535);
                return downsampleGelImageIfNeeded({
                  id: `tiff-${filename}-${width}x${height}`,
                  name: filename,
                  width,
                  height,
                  bitDepth: 16,
                  maxValue: 65535,
                  luminance,
                  rgba,
                  defaultPolarity,
                  defaultLadderId: defaultPolarity === 'light-on-dark' ? 'neb-1kb-plus' : 'biorad-dual-color',
                  isSimulatedDemo: false,
                  sourceNote: `TIFF ${width}×${height} px (16-bit grayscale, ${compLabel}, utif2)`,
                  rawSaturatedHighCount,
                  rawSaturatedLowCount,
                  rawTotalPixels: area,
                });
              }
            }
          }

          // Standard 8-bit / palette / compressed TIFF via UTIF.toRGBA8
          const rgbaRaw = utif.toRGBA8(best);
          const rgba = new Uint8ClampedArray(area * 4);
          rgba.set(rgbaRaw.subarray(0, area * 4));
          const luminance = new Float32Array(area);
          let rawSaturatedHighCount = 0;
          let rawSaturatedLowCount = 0;
          for (let i = 0; i < area; i++) {
            const R = rgba[i * 4];
            const G = rgba[i * 4 + 1];
            const B = rgba[i * 4 + 2];
            const lum = 0.2126 * R + 0.7152 * G + 0.0722 * B;
            luminance[i] = lum;
            if (R >= 255 || G >= 255 || B >= 255) rawSaturatedHighCount++;
            if (R === 0 && G === 0 && B === 0) rawSaturatedLowCount++;
          }
          const defaultPolarity = inferGelPolarity(luminance, 255);
          return downsampleGelImageIfNeeded({
            id: `tiff-${filename}-${width}x${height}`,
            name: filename,
            width,
            height,
            bitDepth: 8,
            maxValue: 255,
            luminance,
            rgba,
            defaultPolarity,
            defaultLadderId: defaultPolarity === 'light-on-dark' ? 'neb-1kb-plus' : 'biorad-dual-color',
            isSimulatedDemo: false,
            sourceNote: `TIFF ${width}×${height} px (${bps}-bit→8-bit, ${compLabel}, utif2)`,
            rawSaturatedHighCount,
            rawSaturatedLowCount,
            rawTotalPixels: area,
          });
        }
      }
    } catch {
      // Fall through to pure-TS baseline TIFF decoder
    }
  }
  return downsampleGelImageIfNeeded(decodeBaselineTiffFallback(buffer, filename));
}

/** Downsample very large gel photographs (> 1100 px) via box averaging while preserving raw saturation counts */
export function downsampleGelImageIfNeeded(img: GelImage, maxDim = 1100): GelImage {
  if (img.width <= maxDim && img.height <= maxDim) return img;
  const scale = maxDim / Math.max(img.width, img.height);
  const nw = Math.max(64, Math.round(img.width * scale));
  const nh = Math.max(64, Math.round(img.height * scale));
  const luminance = new Float32Array(nw * nh);
  const rgba = new Uint8ClampedArray(nw * nh * 4);

  const sx = img.width / nw;
  const sy = img.height / nh;
  for (let ny = 0; ny < nh; ny++) {
    const y0 = Math.floor(ny * sy);
    const y1 = Math.max(y0 + 1, Math.min(img.height, Math.ceil((ny + 1) * sy)));
    for (let nx = 0; nx < nw; nx++) {
      const x0 = Math.floor(nx * sx);
      const x1 = Math.max(x0 + 1, Math.min(img.width, Math.ceil((nx + 1) * sx)));
      let sumL = 0;
      let sumR = 0;
      let sumG = 0;
      let sumB = 0;
      let cnt = 0;
      for (let y = y0; y < y1; y++) {
        for (let x = x0; x < x1; x++) {
          const i = y * img.width + x;
          sumL += img.luminance[i];
          sumR += img.rgba[i * 4];
          sumG += img.rgba[i * 4 + 1];
          sumB += img.rgba[i * 4 + 2];
          cnt++;
        }
      }
      const ni = ny * nw + nx;
      luminance[ni] = sumL / cnt;
      rgba[ni * 4] = Math.round(sumR / cnt);
      rgba[ni * 4 + 1] = Math.round(sumG / cnt);
      rgba[ni * 4 + 2] = Math.round(sumB / cnt);
      rgba[ni * 4 + 3] = 255;
    }
  }
  return {
    ...img,
    width: nw,
    height: nh,
    luminance,
    rgba,
    sourceNote: `${img.sourceNote} · analyzed at ${nw}×${nh} px`,
  };
}

/** Decode PNG, JPEG, WebP (via HTML Canvas) or TIFF (via utif2 + fallback) into a GelImage */
export async function decodeGelImageFile(file: File): Promise<GelImage> {
  if (/\.(tif|tiff)$/i.test(file.name) || file.type === 'image/tiff') {
    const buf =
      typeof file.arrayBuffer === 'function'
        ? await file.arrayBuffer()
        : await new Promise<ArrayBuffer>((resolve, reject) => {
            const reader = new FileReader();
            reader.onload = () => resolve(reader.result as ArrayBuffer);
            reader.onerror = () => reject(reader.error ?? new Error('Unable to read TIFF file.'));
            reader.readAsArrayBuffer(file);
          });
    return decodeTiffBuffer(buf, file.name);
  }

  const url = URL.createObjectURL(file);
  try {
    const imgEl = await new Promise<HTMLImageElement>((resolve, reject) => {
      const el = new Image();
      el.onload = () => resolve(el);
      el.onerror = () => reject(new Error(`Unable to decode image "${file.name}". Supported formats: TIFF, PNG, JPG.`));
      el.src = url;
    });

    const maxDim = 1100;
    const scale = Math.min(1, maxDim / Math.max(imgEl.naturalWidth || imgEl.width, imgEl.naturalHeight || imgEl.height));
    const width = Math.max(32, Math.round((imgEl.naturalWidth || imgEl.width) * scale));
    const height = Math.max(32, Math.round((imgEl.naturalHeight || imgEl.height) * scale));

    const canvas = document.createElement('canvas');
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext('2d');
    if (!ctx) throw new Error('HTML5 Canvas 2D context unavailable.');
    ctx.drawImage(imgEl, 0, 0, width, height);
    const imgData = ctx.getImageData(0, 0, width, height);
    const rgba = new Uint8ClampedArray(imgData.data);
    const luminance = new Float32Array(width * height);
    let rawSaturatedHighCount = 0;
    let rawSaturatedLowCount = 0;

    for (let i = 0; i < width * height; i++) {
      const R = rgba[i * 4];
      const G = rgba[i * 4 + 1];
      const B = rgba[i * 4 + 2];
      luminance[i] = 0.2126 * R + 0.7152 * G + 0.0722 * B;
      if (R >= 255 || G >= 255 || B >= 255) rawSaturatedHighCount++;
      if (R === 0 && G === 0 && B === 0) rawSaturatedLowCount++;
    }

    const defaultPolarity = inferGelPolarity(luminance, 255);
    return {
      id: `img-${file.name}-${width}x${height}-${file.size}`,
      name: file.name,
      width,
      height,
      bitDepth: 8,
      maxValue: 255,
      luminance,
      rgba,
      defaultPolarity,
      defaultLadderId: defaultPolarity === 'light-on-dark' ? 'neb-1kb-plus' : 'biorad-dual-color',
      isSimulatedDemo: false,
      sourceNote: `${file.name} (${width}×${height} px, 8-bit RGB via canvas)`,
      rawSaturatedHighCount,
      rawSaturatedLowCount,
      rawTotalPixels: width * height,
    };
  } finally {
    URL.revokeObjectURL(url);
  }
}

/**
 * Render a GelImage into a PNG data URL for embedding inside the publication SVG.
 * Supports display polarity inversion (e.g. presenting dark-on-light print-friendly gels
 * without modifying any underlying quantification pixel values).
 */
export function renderGelToDataUrl(
  img: GelImage,
  options: { invertDisplay?: boolean; grayscaleDisplay?: boolean; highlightSaturation?: boolean; polarity?: GelPolarity } = {},
): string {
  if (typeof document === 'undefined') return '';
  const canvas = document.createElement('canvas');
  canvas.width = img.width;
  canvas.height = img.height;
  let ctx: CanvasRenderingContext2D | null = null;
  try {
    ctx = canvas.getContext('2d');
  } catch {
    return '';
  }
  if (!ctx) return '';

  const out = ctx.createImageData(img.width, img.height);
  const dst = out.data;
  const src = img.rgba;
  const { invertDisplay = false, grayscaleDisplay = false, highlightSaturation = false, polarity = img.defaultPolarity } = options;
  const n = img.width * img.height;
  const maxVal = img.maxValue;

  for (let i = 0; i < n; i++) {
    let r = src[i * 4];
    let g = src[i * 4 + 1];
    let b = src[i * 4 + 2];
    if (grayscaleDisplay) {
      const y = Math.round(0.2126 * r + 0.7152 * g + 0.0722 * b);
      r = y;
      g = y;
      b = y;
    }
    if (invertDisplay) {
      r = 255 - r;
      g = 255 - g;
      b = 255 - b;
    }
    if (highlightSaturation) {
      const lum = img.luminance[i];
      const sat = polarity === 'light-on-dark' ? lum >= maxVal - 0.5 : lum <= 0.5;
      if (sat) {
        r = 230;
        g = 75;
        b = 53;
      }
    }
    dst[i * 4] = r;
    dst[i * 4 + 1] = g;
    dst[i * 4 + 2] = b;
    dst[i * 4 + 3] = 255;
  }

  ctx.putImageData(out, 0, 0);
  return canvas.toDataURL('image/png');
}

// ── Preloaded Procedurally Generated Simulated Demo Gels ─────────────────────

/** Realistic slightly sigmoidal Ferguson/reptation migration curve mapping size -> y pixel */
function simulatedMigrationY(size: number, maxSize: number, minSize: number, yTop: number, yBot: number, curvature = 0.075): number {
  const logMax = Math.log10(maxSize);
  const logMin = Math.log10(minSize);
  const t = (logMax - Math.log10(size)) / (logMax - logMin);
  // Smooth monotonic S-curve mimicking real gel pore reptation (stays strictly increasing for |curvature| <= 0.12)
  const tCurved = t + curvature * Math.sin(Math.PI * Math.max(-0.2, Math.min(1.2, t))) * (0.5 - t);
  return yTop + tCurved * (yBot - yTop);
}

/**
 * Procedurally generated SIMULATED DEMO 1:
 * 1.0% Agarose DNA Gel (SYBR Safe fluorescence, light-on-dark, 16-bit)
 * Lane 1: NEB 1 kb Plus DNA Ladder (all 19 published bands, 1.0 µg load)
 * Lanes 2–6: Restriction digest & PCR cloning verification samples
 */
export function createDemoDnaAgaroseGel(): GelImage {
  const width = 560;
  const height = 520;
  const maxValue = 65535;
  const rng = mulberry32(20261217);
  const luminance = new Float32Array(width * height);
  const rgba = new Uint8ClampedArray(width * height * 4);

  const ladder = LADDER_PRESETS['neb-1kb-plus'];
  const yTop = 60;
  const yBot = 468;
  const maxSize = 10000;
  const minSize = 100;
  const mapY = (bp: number) => simulatedMigrationY(bp, maxSize, minSize, yTop, yBot, 0.065);

  const laneCenters = [66, 152, 238, 324, 410, 496];
  const laneHalfW = 28;
  const laneNames = ['NEB 1kb+', 'pET28a', 'EcoRI/XhoI', 'PCR Target', 'Clone #1', 'Clone #2'];

  // Background UV transilluminator field (gentle vertical gradient + edge vignette + noise)
  for (let y = 0; y < height; y++) {
    const yf = y / height;
    // Slight bright haze near dye front at bottom and faint well shadow near top
    const verticalBg = 3400 + 1800 * Math.pow(yf, 1.8) + 950 * Math.exp(-Math.pow((yf - 0.94) / 0.08, 2));
    for (let x = 0; x < width; x++) {
      const xf = (x - width / 2) / (width / 2);
      const vignette = 1 - 0.12 * xf * xf;
      const noise = gaussianRand(rng) * 185;
      luminance[y * width + x] = Math.max(800, verticalBg * vignette + noise);
    }
  }

  // Subtle comb well pockets at top of each lane (above active ROI)
  for (const cx of laneCenters) {
    for (let y = 12; y <= 24; y++) {
      for (let x = Math.round(cx - laneHalfW * 0.95); x <= Math.round(cx + laneHalfW * 0.95); x++) {
        if (x < 0 || x >= width) continue;
        const dx = Math.abs(x - cx) / (laneHalfW * 0.95);
        const dy = Math.abs(y - 18) / 5.5;
        const rim = Math.exp(-Math.pow(dx, 8)) * Math.exp(-dy * dy);
        // Dark pocket interior with faint bright DNA-retention lip
        const idx = y * width + x;
        luminance[idx] = Math.max(500, luminance[idx] - 1400 * rim + (y >= 21 ? 2200 * Math.exp(-Math.pow(dx, 4)) : 0));
      }
    }
  }

  // Helper to paint a realistic super-Gaussian horizontal + Gaussian vertical DNA band
  const paintBand = (cx: number, bp: number, massNg: number, smearTail = 0) => {
    const y0 = mapY(bp);
    // Smaller DNA fragments diffuse slightly wider vertically
    const frac = Math.max(0, Math.min(1, (y0 - yTop) / (yBot - yTop)));
    const sigmaY = 1.65 + frac * 0.78;
    // Convert published massNg to integrated volume proportional to massNg (so mass calibration recovers exact ng!)
    // Amplitude = targetIntegral / (sqrt(2*pi) * sigmaY)
    const integralPerNg = 1650;
    const amp = Math.min(48000, (massNg * integralPerNg) / (Math.sqrt(2 * Math.PI) * sigmaY));
    const hw = laneHalfW * 0.86;
    const yMin = Math.max(28, Math.floor(y0 - sigmaY * 5.5));
    const yMax = Math.min(height - 3, Math.ceil(y0 + sigmaY * 5.5 + smearTail));
    const xMin = Math.max(0, Math.floor(cx - hw - 5));
    const xMax = Math.min(width - 1, Math.ceil(cx + hw + 5));

    for (let y = yMin; y <= yMax; y++) {
      for (let x = xMin; x <= xMax; x++) {
        const dx = (x - cx) / hw;
        const horiz = Math.exp(-Math.pow(Math.abs(dx), 6));
        if (horiz < 1e-4) continue;
        // Subtle characteristic agarose band meniscus curvature
        const smile = 0.85 * dx * dx;
        const dy = y - (y0 + smile);
        const vert = Math.exp(-0.5 * (dy / sigmaY) ** 2);
        const tail = smearTail > 0 && dy > 0 ? 0.08 * Math.exp(-dy / smearTail) : 0;
        const idx = y * width + x;
        luminance[idx] = Math.min(maxValue - 2000, luminance[idx] + amp * horiz * (vert + tail));
      }
    }
  };

  // Lane 1: NEB 1 kb Plus DNA Ladder (all 19 bands with published NEB mass distribution)
  for (const b of ladder.bands) {
    paintBand(laneCenters[0], b.size, b.massNg);
  }

  // Lane 2: Linearized pET28a vector (EcoRI single cut: 5369 bp, 145 ng)
  paintBand(laneCenters[1], 5369, 145, 5);

  // Lane 3: Double digest EcoRI / XhoI (5280 bp backbone 125 ng + 1420 bp insert 72 ng)
  paintBand(laneCenters[2], 5280, 125);
  paintBand(laneCenters[2], 1420, 72);

  // Lane 4: PCR Target amplicon (1450 bp, 140 ng) + faint primer dimer (78 bp, 28 ng — below 100 bp ladder bound!)
  paintBand(laneCenters[3], 1450, 140);
  paintBand(laneCenters[3], 78, 28);

  // Lane 5: Positive Clone #1 digest (5280 bp 118 ng + 1420 bp 86 ng)
  paintBand(laneCenters[4], 5280, 118);
  paintBand(laneCenters[4], 1420, 86);

  // Lane 6: Diagnostic Clone #2 triple digest (5280 bp 110 ng + 860 bp 64 ng + 560 bp 52 ng)
  paintBand(laneCenters[5], 5280, 110);
  paintBand(laneCenters[5], 860, 64);
  paintBand(laneCenters[5], 560, 52);

  // Subtle SYBR Safe blue-white fluorescence rendering in display RGBA
  for (let i = 0; i < width * height; i++) {
    const norm = Math.max(0, Math.min(1, luminance[i] / maxValue));
    const disp = Math.pow(norm, 0.88);
    const v = Math.round(disp * 255);
    rgba[i * 4] = Math.min(255, Math.round(v * 0.94));
    rgba[i * 4 + 1] = Math.min(255, Math.round(v * 1.0));
    rgba[i * 4 + 2] = Math.min(255, Math.round(v * 0.98));
    rgba[i * 4 + 3] = 255;
  }

  return {
    id: 'demo-dna-agarose',
    name: 'DNA_Agarose_NEB1kbPlus_SimulatedDemo.tif',
    width,
    height,
    bitDepth: 16,
    maxValue,
    luminance,
    rgba,
    defaultPolarity: 'light-on-dark',
    defaultLadderId: 'neb-1kb-plus',
    defaultLaneNames: laneNames,
    isSimulatedDemo: true,
    sourceNote: 'Simulated demo · 1.0% agarose SYBR Safe DNA gel (NEB 1 kb Plus + 5 digest/PCR lanes, 16-bit)',
    rawSaturatedHighCount: 0,
    rawSaturatedLowCount: 0,
    rawTotalPixels: width * height,
  };
}

/**
 * Procedurally generated SIMULATED DEMO 2:
 * 4–12% Bis-Tris Protein SDS-PAGE Gel (Coomassie G-250, dark-on-light, 16-bit)
 * Lane 1: Bio-Rad Precision Plus Dual Color Standards (10 bands, 250–10 kDa; pink 75 & 25 kDa)
 * Lanes 2–6: Recombinant 48 kDa target protein IMAC + SEC purification workflow
 */
export function createDemoProteinSdsPageGel(): GelImage {
  const width = 560;
  const height = 460;
  const maxValue = 65535;
  const rng = mulberry32(20261218);
  const luminance = new Float32Array(width * height);
  const pinkMask = new Float32Array(width * height);
  const rgba = new Uint8ClampedArray(width * height * 4);

  const ladder = LADDER_PRESETS['biorad-dual-color'];
  const yTop = 54;
  const yBot = 414;
  const maxKda = 250;
  const minKda = 10;
  const mapY = (kda: number) => simulatedMigrationY(kda, maxKda, minKda, yTop, yBot, 0.08);

  const laneCenters = [66, 152, 238, 324, 410, 496];
  const laneHalfW = 28;
  const laneNames = ['Dual Color', 'Lysate', 'Flow-Thru', 'Wash', 'IMAC Elut.', 'SEC Pure'];

  // Destained Coomassie light gel background (~56,000–59,500 out of 65,535)
  for (let y = 0; y < height; y++) {
    const yf = y / height;
    const bg = 59200 - 2100 * Math.pow(yf, 1.6) - 1100 * Math.exp(-Math.pow((yf - 0.96) / 0.05, 2));
    for (let x = 0; x < width; x++) {
      const xf = (x - width / 2) / (width / 2);
      const shade = 1 - 0.03 * xf * xf;
      const noise = gaussianRand(rng) * 210;
      luminance[y * width + x] = Math.min(maxValue - 1500, Math.max(40000, bg * shade + noise));
    }
  }

  // Faint stacking-resolving interface line near y = 26
  for (let y = 23; y <= 29; y++) {
    for (let x = 16; x < width - 16; x++) {
      const dy = (y - 26) / 1.8;
      luminance[y * width + x] -= 2100 * Math.exp(-0.5 * dy * dy);
    }
  }

  // Paint dark stained protein band (subtracts from bright background)
  const paintProteinBand = (cx: number, kda: number, relMassNg: number, widthMult = 1.0, isPink = false) => {
    const y0 = mapY(kda);
    const frac = Math.max(0, Math.min(1, (y0 - yTop) / (yBot - yTop)));
    const sigmaY = (2.1 + frac * 0.85) * widthMult;
    const integralPerNg = 1050;
    const drop = Math.min(46000, (relMassNg * integralPerNg) / (Math.sqrt(2 * Math.PI) * sigmaY));
    const hw = laneHalfW * 0.88;
    const yMin = Math.max(30, Math.floor(y0 - sigmaY * 5.0));
    const yMax = Math.min(height - 4, Math.ceil(y0 + sigmaY * 5.0));
    const xMin = Math.max(0, Math.floor(cx - hw - 5));
    const xMax = Math.min(width - 1, Math.ceil(cx + hw + 5));

    for (let y = yMin; y <= yMax; y++) {
      for (let x = xMin; x <= xMax; x++) {
        const dx = (x - cx) / hw;
        const horiz = Math.exp(-Math.pow(Math.abs(dx), 6));
        if (horiz < 1e-4) continue;
        const smile = 0.7 * dx * dx;
        const dy = y - (y0 + smile);
        const vert = Math.exp(-0.5 * (dy / sigmaY) ** 2);
        const signal = drop * horiz * vert;
        const idx = y * width + x;
        luminance[idx] = Math.max(4500, luminance[idx] - signal);
        if (isPink) pinkMask[idx] = Math.max(pinkMask[idx], horiz * vert);
      }
    }
  };

  // Faint lysate smear in lanes 2 & 3
  for (const cx of [laneCenters[1], laneCenters[2]]) {
    const smearStrength = cx === laneCenters[1] ? 3200 : 2100;
    for (let y = 45; y < height - 25; y++) {
      for (let x = Math.round(cx - laneHalfW * 0.85); x <= Math.round(cx + laneHalfW * 0.85); x++) {
        const dx = (x - cx) / (laneHalfW * 0.85);
        const horiz = Math.exp(-Math.pow(Math.abs(dx), 6));
        luminance[y * width + x] -= smearStrength * horiz * (0.65 + 0.35 * Math.sin(y * 0.14));
      }
    }
  }

  // Lane 1: Bio-Rad Precision Plus Dual Color (10 bands; 75 & 25 kDa pink)
  for (const b of ladder.bands) {
    paintProteinBand(laneCenters[0], b.size, b.massNg, 1.0, b.refColor === 'pink');
  }

  // Lane 2: Whole-cell lysate (115, 72, 48 [target], 34, 21 kDa)
  paintProteinBand(laneCenters[1], 115, 165, 1.05);
  paintProteinBand(laneCenters[1], 72, 230, 1.1);
  paintProteinBand(laneCenters[1], 48, 340, 1.15);
  paintProteinBand(laneCenters[1], 34, 195, 1.05);
  paintProteinBand(laneCenters[1], 21, 160, 1.0);

  // Lane 3: Ni-NTA Flow-Through (host bands retained, 48 kDa depleted)
  paintProteinBand(laneCenters[2], 115, 155, 1.05);
  paintProteinBand(laneCenters[2], 72, 215, 1.05);
  paintProteinBand(laneCenters[2], 34, 180, 1.05);
  paintProteinBand(laneCenters[2], 21, 145, 1.0);

  // Lane 4: 20 mM Imidazole Wash (trace host proteins + slight target bleed)
  paintProteinBand(laneCenters[3], 72, 85, 1.0);
  paintProteinBand(laneCenters[3], 48, 60, 1.0);
  paintProteinBand(laneCenters[3], 34, 72, 1.0);

  // Lane 5: IMAC Elution 1 (dominant 48 kDa target ~87% + minor 96 kDa dimer ~13%)
  paintProteinBand(laneCenters[4], 96, 62, 1.0);
  paintProteinBand(laneCenters[4], 48, 410, 1.15);

  // Lane 6: SEC Purified Target (single crisp 48 kDa band)
  paintProteinBand(laneCenters[5], 48, 365, 1.08);

  // Render Coomassie blue-tinted display RGBA (with authentic pink 75 & 25 kDa Bio-Rad bands!)
  for (let i = 0; i < width * height; i++) {
    const norm = Math.max(0, Math.min(1, luminance[i] / maxValue));
    const stain = Math.max(0, 1 - norm); // 0 = bright gel, ~0.9 = dark band
    const pink = pinkMask[i];
    if (pink > 0.05) {
      // Pink-magenta prestained Bio-Rad Dual Color marker band
      const r = Math.round(244 - stain * 95);
      const g = Math.round(246 - stain * 220);
      const b = Math.round(250 - stain * 140);
      rgba[i * 4] = Math.max(0, Math.min(255, r));
      rgba[i * 4 + 1] = Math.max(0, Math.min(255, g));
      rgba[i * 4 + 2] = Math.max(0, Math.min(255, b));
    } else {
      // Classic Coomassie G-250 deep blue bands on translucent pale blue-white gel
      const r = Math.round(244 - stain * 228);
      const g = Math.round(247 - stain * 204);
      const b = Math.round(252 - stain * 145);
      rgba[i * 4] = Math.max(0, Math.min(255, r));
      rgba[i * 4 + 1] = Math.max(0, Math.min(255, g));
      rgba[i * 4 + 2] = Math.max(0, Math.min(255, b));
    }
    rgba[i * 4 + 3] = 255;
  }

  return {
    id: 'demo-protein-sdspage',
    name: 'Protein_SDSPAGE_DualColor_SimulatedDemo.tif',
    width,
    height,
    bitDepth: 16,
    maxValue,
    luminance,
    rgba,
    defaultPolarity: 'dark-on-light',
    defaultLadderId: 'biorad-dual-color',
    defaultLaneNames: laneNames,
    isSimulatedDemo: true,
    sourceNote: 'Simulated demo · 4–12% Bis-Tris Coomassie SDS-PAGE (Bio-Rad Dual Color + 5 purification lanes, 16-bit)',
    rawSaturatedHighCount: 0,
    rawSaturatedLowCount: 0,
    rawTotalPixels: width * height,
  };
}

// ── Signal Extraction & 1D Signal Processing ─────────────────────────────────

/** Convert raw luminance into positive band-signal intensity plane according to polarity */
export function extractSignalPlane(img: GelImage, polarity: GelPolarity): Float32Array {
  const n = img.luminance.length;
  const signal = new Float32Array(n);
  const maxVal = img.maxValue;
  if (polarity === 'light-on-dark') {
    for (let i = 0; i < n; i++) signal[i] = img.luminance[i];
  } else {
    for (let i = 0; i < n; i++) signal[i] = Math.max(0, maxVal - img.luminance[i]);
  }
  return signal;
}

/** Gaussian 1D smoothing with reflective boundary clamping */
export function gaussianSmooth1D(arr: Float32Array, sigma: number): Float32Array {
  const n = arr.length;
  if (n === 0 || sigma <= 0.25) return new Float32Array(arr);
  const radius = Math.max(1, Math.ceil(sigma * 3));
  const kernel = new Float64Array(radius * 2 + 1);
  let sum = 0;
  for (let k = -radius; k <= radius; k++) {
    const w = Math.exp(-0.5 * (k / sigma) ** 2);
    kernel[k + radius] = w;
    sum += w;
  }
  for (let i = 0; i < kernel.length; i++) kernel[i] /= sum;

  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    let acc = 0;
    for (let k = -radius; k <= radius; k++) {
      const idx = Math.max(0, Math.min(n - 1, i + k));
      acc += arr[idx] * kernel[k + radius];
    }
    out[i] = acc;
  }
  return out;
}

/**
 * 1D Morphological Rolling-Minimum / Rolling-Ball Opening Baseline (White Top-Hat)
 *
 * Step 1 (Erosion):  e[y] = min_{|k| <= r} profile[y + k]
 * Step 2 (Dilation): d[y] = max_{|k| <= r} e[y + k]
 * Step 3: Light Gaussian smoothing (sigma = r/3) clamped to <= profile[y]
 *
 * Scale-invariant across 8-bit and 16-bit data; removes linear illumination ramps with
 * zero residual while preserving sharp bands narrower than 2*r + 1 pixels.
 */
export function rollingBallBaseline1D(profile: Float32Array, radiusPx: number): Float32Array {
  const n = profile.length;
  if (n === 0) return new Float32Array(0);
  const r = Math.max(2, Math.min(Math.floor(n / 3), Math.round(radiusPx)));

  const eroded = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const lo = Math.max(0, i - r);
    const hi = Math.min(n - 1, i + r);
    let m = profile[lo];
    for (let j = lo + 1; j <= hi; j++) {
      if (profile[j] < m) m = profile[j];
    }
    eroded[i] = m;
  }

  const opened = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const lo = Math.max(0, i - r);
    const hi = Math.min(n - 1, i + r);
    let m = eroded[lo];
    for (let j = lo + 1; j <= hi; j++) {
      if (eroded[j] > m) m = eroded[j];
    }
    opened[i] = m;
  }

  const smooth = gaussianSmooth1D(opened, Math.max(1, r * 0.3));
  for (let i = 0; i < n; i++) {
    if (smooth[i] > profile[i]) smooth[i] = profile[i];
  }
  return smooth;
}

// ── Automated Lane Detection ─────────────────────────────────────────────────

/**
 * Compute background-invariant column signal projection across [yRoiStart, yRoiEnd].
 * For each column x, subtracts the column's 20th-percentile floor and averages the top 8%
 * strongest positive pixels along y. Using the top-tail excess makes lane detection immune to:
 *  (a) horizontal illumination gradients / edge vignetting, and
 *  (b) dense multi-band lysate/ladder lanes overwhelming sparse 1-band or faint wash lanes.
 */
export function computeColumnProfile(
  signal: Float32Array,
  width: number,
  height: number,
  yRoiStart: number,
  yRoiEnd: number,
): Float32Array {
  const y0 = Math.max(0, Math.min(height - 1, Math.round(yRoiStart)));
  const y1 = Math.max(y0 + 1, Math.min(height - 1, Math.round(yRoiEnd)));
  const rowCount = y1 - y0 + 1;
  const rawCol = new Float32Array(width);
  const colScratch = new Float32Array(rowCount);
  const topCount = Math.max(4, Math.round(rowCount * 0.08));

  for (let x = 0; x < width; x++) {
    for (let y = y0; y <= y1; y++) {
      colScratch[y - y0] = signal[y * width + x];
    }
    colScratch.sort();
    const floor = colScratch[Math.floor(rowCount * 0.2)];
    let energy = 0;
    for (let k = rowCount - topCount; k < rowCount; k++) {
      const d = colScratch[k] - floor;
      if (d > 0) energy += d;
    }
    rawCol[x] = energy / topCount;
  }

  return gaussianSmooth1D(rawCol, Math.max(2, width * 0.011));
}

/**
 * Automated lane segmentation from smoothed column projection,
 * with optional manual lane-count override.
 */
export function detectLanes(
  signal: Float32Array,
  width: number,
  height: number,
  yRoiStart: number,
  yRoiEnd: number,
  laneCountOverride: number | null = null,
): { lanes: LaneBounds[]; columnProfile: Float32Array } {
  const col = computeColumnProfile(signal, width, height, yRoiStart, yRoiEnd);
  let maxVal = 0;
  for (let x = 0; x < width; x++) if (col[x] > maxVal) maxVal = col[x];

  // Manual lane count override: find active span and place N evenly-guided lanes snapped to local valleys
  if (laneCountOverride !== null && laneCountOverride >= 1) {
    const N = Math.max(1, Math.min(24, Math.round(laneCountOverride)));
    const thresh = maxVal * 0.14;
    let activeLeft = Math.round(width * 0.03);
    let activeRight = Math.round(width * 0.97);
    if (maxVal > 0) {
      for (let x = 0; x < width; x++) {
        if (col[x] >= thresh) {
          activeLeft = Math.max(2, x - Math.round(width * 0.015));
          break;
        }
      }
      for (let x = width - 1; x >= 0; x--) {
        if (col[x] >= thresh) {
          activeRight = Math.min(width - 2, x + Math.round(width * 0.015));
          break;
        }
      }
      if (activeRight - activeLeft < width * 0.25) {
        activeLeft = Math.round(width * 0.04);
        activeRight = Math.round(width * 0.96);
      }
    }
    const span = activeRight - activeLeft;
    const step = span / N;
    const dividers: number[] = [activeLeft];
    for (let i = 1; i < N; i++) {
      const nominal = activeLeft + i * step;
      const searchR = Math.max(2, Math.floor(step * 0.22));
      const lo = Math.max(dividers[i - 1] + 6, Math.round(nominal - searchR));
      const hi = Math.min(activeRight - 6, Math.round(nominal + searchR));
      let bestX = Math.round(nominal);
      let bestV = col[bestX] ?? Infinity;
      for (let x = lo; x <= hi; x++) {
        if (col[x] < bestV) {
          bestV = col[x];
          bestX = x;
        }
      }
      dividers.push(bestX);
    }
    dividers.push(activeRight);

    const padPx = Math.max(1, Math.min(4, Math.floor(step * 0.06)));
    const lanes: LaneBounds[] = [];
    for (let i = 0; i < N; i++) {
      const xs = Math.min(dividers[i + 1] - 4, dividers[i] + (i === 0 ? 0 : padPx));
      const xe = Math.max(xs + 4, dividers[i + 1] - (i === N - 1 ? 0 : padPx));
      lanes.push({ index: i, xStart: xs, xEnd: xe });
    }
    return { lanes, columnProfile: col };
  }

  // Automatic lane center peak finding on smoothed column projection
  const marginX = Math.max(4, Math.round(width * 0.02));
  const minDist = Math.max(14, Math.round(width / 22));
  const sortedCol = Float32Array.from(col).sort();
  const colFloor = sortedCol[Math.floor(width * 0.15)] ?? 0;
  const dynRange = Math.max(0, maxVal - colFloor);
  const candidates: { x: number; v: number; prom: number }[] = [];

  for (let x = marginX; x < width - marginX; x++) {
    if (col[x] >= col[x - 1] && col[x] > col[x + 1] && col[x] >= colFloor + dynRange * 0.075) {
      let leftMin = col[x];
      for (let l = x - 1; l >= 0; l--) {
        if (col[l] < leftMin) leftMin = col[l];
        if (col[l] > col[x]) break;
      }
      let rightMin = col[x];
      for (let r = x + 1; r < width; r++) {
        if (col[r] < rightMin) rightMin = col[r];
        if (col[r] > col[x]) break;
      }
      const prom = col[x] - Math.max(leftMin, rightMin);
      if (prom >= dynRange * 0.055) {
        candidates.push({ x, v: col[x], prom });
      }
    }
  }

  // Greedy non-maximum suppression by peak height
  candidates.sort((a, b) => b.v - a.v);
  const centers: number[] = [];
  for (const c of candidates) {
    if (centers.every((cx) => Math.abs(cx - c.x) >= minDist)) {
      centers.push(c.x);
    }
  }
  centers.sort((a, b) => a - b);

  if (centers.length === 0) {
    // Fallback: 6 uniform lanes across gel
    return detectLanes(signal, width, height, yRoiStart, yRoiEnd, 6);
  }

  if (centers.length === 1) {
    const hw = Math.min(Math.round(width * 0.35), Math.max(16, Math.round(width * 0.18)));
    return {
      lanes: [{ index: 0, xStart: Math.max(2, centers[0] - hw), xEnd: Math.min(width - 2, centers[0] + hw) }],
      columnProfile: col,
    };
  }

  // Median inter-lane pitch for clean outer boundary widths
  const gaps: number[] = [];
  for (let i = 1; i < centers.length; i++) gaps.push(centers[i] - centers[i - 1]);
  gaps.sort((a, b) => a - b);
  const medGap = gaps[Math.floor(gaps.length / 2)];

  // Locate inter-lane valley minima between adjacent centers
  const valleys: number[] = [];
  for (let i = 0; i < centers.length - 1; i++) {
    const lo = centers[i];
    const hi = centers[i + 1];
    let vx = Math.round((lo + hi) / 2);
    let vv = col[vx];
    for (let x = lo + 2; x <= hi - 2; x++) {
      if (col[x] < vv) {
        vv = col[x];
        vx = x;
      }
    }
    valleys.push(vx);
  }

  const inset = Math.max(1, Math.min(5, Math.round(medGap * 0.08)));
  const lanes: LaneBounds[] = centers.map((cx, i) => {
    const rawLeft = i === 0 ? Math.max(2, Math.round(cx - medGap * 0.44)) : valleys[i - 1] + inset;
    const rawRight = i === centers.length - 1 ? Math.min(width - 2, Math.round(cx + medGap * 0.44)) : valleys[i] - inset;
    const xStart = Math.max(1, Math.min(width - 6, rawLeft));
    const xEnd = Math.max(xStart + 4, Math.min(width - 1, rawRight));
    return { index: i, xStart, xEnd };
  });

  return { lanes, columnProfile: col };
}

// ── Per-Lane Profile & Peak Detection ────────────────────────────────────────

/** Extract trimmed-mean row profile across lane width [xStart, xEnd] (inner 80% suppresses lane-edge smiling) */
export function extractLaneProfile(
  signal: Float32Array,
  width: number,
  height: number,
  xStart: number,
  xEnd: number,
): Float32Array {
  const x0 = Math.max(0, Math.min(width - 1, Math.round(xStart)));
  const x1 = Math.max(x0, Math.min(width - 1, Math.round(xEnd)));
  const span = x1 - x0 + 1;
  const trim = span >= 10 ? Math.floor(span * 0.1) : 0;
  const ix0 = x0 + trim;
  const ix1 = Math.max(ix0, x1 - trim);
  const count = ix1 - ix0 + 1;

  const profile = new Float32Array(height);
  for (let y = 0; y < height; y++) {
    let sum = 0;
    const rowOff = y * width;
    for (let x = ix0; x <= ix1; x++) sum += signal[rowOff + x];
    profile[y] = sum / count;
  }
  return profile;
}

/** Estimate robust baseline noise sigma via MAD of first differences */
function estimateProfileNoise(arr: Float32Array, y0: number, y1: number): number {
  const diffs: number[] = [];
  for (let y = Math.max(1, y0); y <= Math.min(arr.length - 1, y1); y++) {
    diffs.push(Math.abs(arr[y] - arr[y - 1]));
  }
  if (diffs.length < 4) return 0;
  diffs.sort((a, b) => a - b);
  const mad = diffs[Math.floor(diffs.length / 2)];
  return mad / (0.6745 * Math.SQRT2);
}

interface RawPeakCandidate {
  yIdx: number;
  yPeak: number;
  peakHeight: number;
  prominence: number;
  fwhmPx: number;
  yStart: number;
  yEnd: number;
  isManual: boolean;
}

/**
 * Detect bands in a single background-subtracted lane profile using topographic prominence
 * (matching scipy.signal.find_peaks), sub-pixel parabolic interpolation, valley-partitioned
 * integration windows, and manual add/remove edits.
 */
export function detectLanePeaks(
  correctedProfile: Float32Array,
  yRoiStart: number,
  yRoiEnd: number,
  sensitivity: number,
  minDistancePx: number,
  manualAddedYs: number[] = [],
  manualRemovedYs: number[] = [],
): RawPeakCandidate[] {
  const h = correctedProfile.length;
  const y0 = Math.max(1, Math.min(h - 2, Math.round(yRoiStart)));
  const y1 = Math.max(y0 + 1, Math.min(h - 2, Math.round(yRoiEnd)));

  const smooth = gaussianSmooth1D(correctedProfile, 1.15);
  let laneMax = 0;
  for (let y = y0; y <= y1; y++) {
    if (smooth[y] > laneMax) laneMax = smooth[y];
  }

  const noise = estimateProfileNoise(correctedProfile, y0, y1);
  const s = Math.max(0.05, Math.min(1.0, sensitivity));
  // Calibrated curve: at s=0.70, relProm ~4.3% (detects faint 18 ng ladder bands, rejects noise)
  const relProm = 0.008 + Math.pow(1 - s, 1.6) * 0.24;
  const minProm = Math.max(noise * (2.6 + (1 - s) * 5.2), laneMax * relProm);
  const minHeight = Math.max(noise * (3.0 + (1 - s) * 5.5), laneMax * relProm * 0.85);

  const localMax: { yIdx: number; height: number; prom: number }[] = [];
  let y = y0;
  while (y <= y1) {
    if (smooth[y] > smooth[y - 1]) {
      // Handle flat plateaus cleanly (e.g. saturated peaks)
      let plateauEnd = y;
      while (plateauEnd < y1 && smooth[plateauEnd + 1] === smooth[y]) {
        plateauEnd++;
      }
      if (smooth[plateauEnd] > smooth[plateauEnd + 1]) {
        const apex = Math.round((y + plateauEnd) / 2);
        const pk = smooth[apex];
        if (pk >= minHeight && laneMax > 0) {
          let leftMin = pk;
          for (let l = apex - 1; l >= y0; l--) {
            if (smooth[l] < leftMin) leftMin = smooth[l];
            if (smooth[l] > pk) break;
          }
          let rightMin = pk;
          for (let r = apex + 1; r <= y1; r++) {
            if (smooth[r] < rightMin) rightMin = smooth[r];
            if (smooth[r] > pk) break;
          }
          const prom = pk - Math.max(leftMin, rightMin);
          if (prom >= minProm) {
            localMax.push({ yIdx: apex, height: pk, prom });
          }
        }
      }
      y = plateauEnd + 1;
    } else {
      y++;
    }
  }

  // Non-maximum suppression enforcing minDistancePx (keeps stronger peak first)
  localMax.sort((a, b) => b.height - a.height);
  const minSep = Math.max(3, Math.round(minDistancePx));
  const kept: { yIdx: number; height: number; prom: number; isManual: boolean }[] = [];
  for (const p of localMax) {
    if (kept.every((k) => Math.abs(k.yIdx - p.yIdx) >= minSep)) {
      kept.push({ ...p, isManual: false });
    }
  }

  // Apply manual removals (suppress auto peak within ±5 px)
  const filtered = kept.filter((p) => !manualRemovedYs.some((ry) => Math.abs(ry - p.yIdx) <= 5));

  // Apply manual additions (gently snap within ±3 px to nearest local maximum if present)
  for (const addY of manualAddedYs) {
    const rawIdx = Math.max(y0, Math.min(y1, Math.round(addY)));
    let bestIdx = rawIdx;
    let bestV = smooth[rawIdx];
    for (let dy = -3; dy <= 3; dy++) {
      const yy = rawIdx + dy;
      if (yy >= y0 && yy <= y1 && smooth[yy] > bestV) {
        bestV = smooth[yy];
        bestIdx = yy;
      }
    }
    if (filtered.every((p) => Math.abs(p.yIdx - bestIdx) >= 3)) {
      filtered.push({
        yIdx: bestIdx,
        height: smooth[bestIdx],
        prom: Math.max(smooth[bestIdx] * 0.5, 1),
        isManual: true,
      });
    }
  }

  filtered.sort((a, b) => a.yIdx - b.yIdx);

  // Compute sub-pixel peak apex, valley-partitioned integration boundaries, and FWHM
  const maxHalfW = Math.max(8, Math.round(h * 0.045));
  return filtered.map((p, idx) => {
    const yi = p.yIdx;
    const ym1 = smooth[Math.max(0, yi - 1)];
    const y0v = smooth[yi];
    const yp1 = smooth[Math.min(h - 1, yi + 1)];
    const denom = ym1 - 2 * y0v + yp1;
    let delta = 0;
    if (Math.abs(denom) > 1e-9) {
      delta = Math.max(-0.5, Math.min(0.5, (0.5 * (ym1 - yp1)) / denom));
    }
    const yPeak = yi + delta;

    // Left valley bound
    const prevPeakY = idx > 0 ? filtered[idx - 1].yIdx : y0;
    let leftValley = Math.max(y0, yi - maxHalfW);
    if (idx > 0) {
      let minV = Infinity;
      let minY = Math.round((prevPeakY + yi) / 2);
      for (let yy = prevPeakY + 1; yy < yi; yy++) {
        if (smooth[yy] < minV) {
          minV = smooth[yy];
          minY = yy;
        }
      }
      leftValley = Math.max(leftValley, minY);
    }
    let yStart = yi;
    const stopThr = Math.max(noise * 0.6, y0v * 0.05);
    while (yStart > leftValley && smooth[yStart - 1] > stopThr && smooth[yStart - 1] <= smooth[yStart] + noise * 0.5) {
      yStart--;
    }
    yStart = Math.max(leftValley, Math.min(yi - 1, yStart));

    // Right valley bound
    const nextPeakY = idx < filtered.length - 1 ? filtered[idx + 1].yIdx : y1;
    let rightValley = Math.min(y1, yi + maxHalfW);
    if (idx < filtered.length - 1) {
      let minV = Infinity;
      let minY = Math.round((yi + nextPeakY) / 2);
      for (let yy = yi + 1; yy < nextPeakY; yy++) {
        if (smooth[yy] < minV) {
          minV = smooth[yy];
          minY = yy;
        }
      }
      rightValley = Math.min(rightValley, minY);
    }
    let yEnd = yi;
    while (yEnd < rightValley && smooth[yEnd + 1] > stopThr && smooth[yEnd + 1] <= smooth[yEnd] + noise * 0.5) {
      yEnd++;
    }
    yEnd = Math.min(rightValley, Math.max(yi + 1, yEnd));

    // FWHM at half peak height
    const halfH = y0v * 0.5;
    let leftHalf = yi;
    while (leftHalf > yStart && smooth[leftHalf] > halfH) leftHalf--;
    let rightHalf = yi;
    while (rightHalf < yEnd && smooth[rightHalf] > halfH) rightHalf++;
    const fwhmPx = Math.max(1, rightHalf - leftHalf);

    return {
      yIdx: yi,
      yPeak,
      peakHeight: correctedProfile[yi],
      prominence: p.prom,
      fwhmPx,
      yStart,
      yEnd,
      isManual: p.isManual,
    };
  });
}

// ── Piecewise Cubic Semi-Log Spline (Fritsch–Carlson Monotone PCHIP) ─────────

/**
 * Fit a Fritsch–Carlson monotone piecewise cubic Hermite interpolating spline (PCHIP)
 * matching `scipy.interpolate.PchipInterpolator` and MATLAB `pchip`.
 * Guarantees C1 continuity and strict monotonicity (zero overshoot between uneven ladder knots).
 */
export function fitPchipSpline(xsIn: number[], ysIn: number[], fallbackSlope?: number): PchipSpline | null {
  const n = Math.min(xsIn.length, ysIn.length);
  if (n < 2) return null;

  // Sort strictly ascending by x and deduplicate identical x
  const pairs = xsIn
    .slice(0, n)
    .map((x, i) => ({ x, y: ysIn[i] }))
    .filter((p) => Number.isFinite(p.x) && Number.isFinite(p.y))
    .sort((a, b) => a.x - b.x);

  const xs: number[] = [];
  const ys: number[] = [];
  for (const p of pairs) {
    if (xs.length === 0 || p.x - xs[xs.length - 1] > 1e-6) {
      xs.push(p.x);
      ys.push(p.y);
    }
  }
  const m = xs.length;
  if (m < 2) return null;

  const h = new Array<number>(m - 1);
  const delta = new Array<number>(m - 1);
  for (let i = 0; i < m - 1; i++) {
    h[i] = xs[i + 1] - xs[i];
    delta[i] = (ys[i + 1] - ys[i]) / h[i];
  }

  const ds = new Array<number>(m).fill(0);
  if (m === 2) {
    ds[0] = delta[0];
    ds[1] = delta[0];
  } else {
    // Interior Fritsch–Carlson weighted harmonic mean slopes
    for (let i = 1; i < m - 1; i++) {
      if (delta[i - 1] * delta[i] <= 0) {
        ds[i] = 0;
      } else {
        const w1 = 2 * h[i] + h[i - 1];
        const w2 = h[i] + 2 * h[i - 1];
        ds[i] = (w1 + w2) / (w1 / delta[i - 1] + w2 / delta[i]);
      }
    }

    // Shape-preserving non-centered 3-point endpoint slopes (SciPy PchipInterpolator)
    const endpointSlope = (h0: number, h1: number, d0: number, d1: number): number => {
      let d = ((2 * h0 + h1) * d0 - h0 * d1) / (h0 + h1);
      if (Math.sign(d) !== Math.sign(d0)) {
        d = 0;
      } else if (Math.sign(d0) !== Math.sign(d1) && Math.abs(d) > Math.abs(3 * d0)) {
        d = 3 * d0;
      }
      return d;
    };
    ds[0] = endpointSlope(h[0], h[1], delta[0], delta[1]);
    ds[m - 1] = endpointSlope(h[m - 2], h[m - 3], delta[m - 2], delta[m - 3]);
  }

  const defaultS = fallbackSlope !== undefined && Number.isFinite(fallbackSlope) ? fallbackSlope : (ys[m - 1] - ys[0]) / (xs[m - 1] - xs[0]);
  const extrapSlopeLow = Math.abs(ds[0]) > 1e-9 ? ds[0] : defaultS;
  const extrapSlopeHigh = Math.abs(ds[m - 1]) > 1e-9 ? ds[m - 1] : defaultS;

  return {
    xs,
    ys,
    ds,
    minX: xs[0],
    maxX: xs[m - 1],
    extrapSlopeLow,
    extrapSlopeHigh,
  };
}

/** Evaluate PCHIP spline at x (with C1 linear extrapolation outside [minX, maxX]) */
export function evalPchipSpline(spline: PchipSpline, x: number): number {
  const { xs, ys, ds, minX, maxX, extrapSlopeLow, extrapSlopeHigh } = spline;
  const m = xs.length;
  if (x <= minX) return ys[0] + extrapSlopeLow * (x - minX);
  if (x >= maxX) return ys[m - 1] + extrapSlopeHigh * (x - maxX);

  // Binary search interval xs[i] <= x <= xs[i+1]
  let lo = 0;
  let hi = m - 2;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (xs[mid] <= x) lo = mid;
    else hi = mid - 1;
  }
  const i = lo;
  const h = xs[i + 1] - xs[i];
  const t = (x - xs[i]) / h;
  const t2 = t * t;
  const t3 = t2 * t;
  const h00 = 2 * t3 - 3 * t2 + 1;
  const h10 = t3 - 2 * t2 + t;
  const h01 = -2 * t3 + 3 * t2;
  const h11 = t3 - t2;
  return h00 * ys[i] + h10 * h * ds[i] + h01 * ys[i + 1] + h11 * h * ds[i + 1];
}

// ── Ladder Matching & Calibration ────────────────────────────────────────────

/**
 * Align detected ladder peaks (sorted top-to-bottom by y) with published ladder standards
 * (sorted descending by size). Handles exact counts (1-to-1), missed faint/off-gel bands,
 * and extra spurious peaks via monotonic semi-log anchor alignment.
 */
export function matchLadderBands(
  peaks: { yPeak: number; volume: number; isSaturated: boolean }[],
  ladder: LadderPreset,
): { peakIdx: number; specIdx: number }[] {
  const m = peaks.length;
  const k = ladder.bands.length;
  if (m === 0 || k === 0) return [];
  if (m === 1) return [{ peakIdx: 0, specIdx: 0 }];

  // Exact count -> direct ordered 1-to-1 pairing
  if (m === k) {
    return peaks.map((_, i) => ({ peakIdx: i, specIdx: i }));
  }

  const logSpecs = ladder.bands.map((b) => Math.log10(b.size));
  const maxPairs = Math.min(m, k);
  let bestPairs: { peakIdx: number; specIdx: number }[] = [];
  let bestScore = -Infinity;

  // Candidate top & bottom anchors allow skipping missing high/low ladder bands or spurious top/bottom artifacts
  const maxTopPeak = Math.min(m - 2, Math.max(0, m - k) + 2);
  const maxTopSpec = Math.min(k - 2, Math.max(0, k - m) + 2);
  const minBotPeak = Math.max(1, m - 1 - (Math.max(0, m - k) + 2));
  const minBotSpec = Math.max(1, k - 1 - (Math.max(0, k - m) + 2));

  for (let p0 = 0; p0 <= maxTopPeak; p0++) {
    for (let s0 = 0; s0 <= maxTopSpec; s0++) {
      for (let p1 = m - 1; p1 >= Math.max(p0 + 1, minBotPeak); p1--) {
        for (let s1 = k - 1; s1 >= Math.max(s0 + 1, minBotSpec); s1--) {
          const dy = peaks[p1].yPeak - peaks[p0].yPeak;
          if (dy <= 1) continue;
          const dLog = logSpecs[s1] - logSpecs[s0];
          const slope = dLog / dy;
          const intercept = logSpecs[s0] - slope * peaks[p0].yPeak;

          // Monotonic assignment between [p0..p1] and [s0..s1]
          const pairs: { peakIdx: number; specIdx: number }[] = [];
          if (m < k) {
            // Fewer detected peaks than ladder specs: assign each peak in [p0..p1] to nearest unused spec monotonically
            let nextS = s0;
            for (let pi = p0; pi <= p1; pi++) {
              const remPeaks = p1 - pi;
              const maxAllowedS = s1 - remPeaks;
              if (nextS > maxAllowedS) break;
              const predLog = intercept + slope * peaks[pi].yPeak;
              let bestS = nextS;
              let bestErr = Infinity;
              for (let si = nextS; si <= maxAllowedS; si++) {
                const err = Math.abs(logSpecs[si] - predLog);
                if (err < bestErr) {
                  bestErr = err;
                  bestS = si;
                }
              }
              pairs.push({ peakIdx: pi, specIdx: bestS });
              nextS = bestS + 1;
            }
          } else {
            // More detected peaks than ladder specs: assign each spec in [s0..s1] to nearest unused peak monotonically
            let nextP = p0;
            for (let si = s0; si <= s1; si++) {
              const remSpecs = s1 - si;
              const maxAllowedP = p1 - remSpecs;
              if (nextP > maxAllowedP) break;
              const predY = (logSpecs[si] - intercept) / slope;
              let bestP = nextP;
              let bestErr = Infinity;
              for (let pi = nextP; pi <= maxAllowedP; pi++) {
                const err = Math.abs(peaks[pi].yPeak - predY);
                if (err < bestErr) {
                  bestErr = err;
                  bestP = pi;
                }
              }
              pairs.push({ peakIdx: bestP, specIdx: si });
              nextP = bestP + 1;
            }
          }

          if (pairs.length < 2) continue;
          const xs = pairs.map((pr) => peaks[pr.peakIdx].yPeak);
          const ys = pairs.map((pr) => logSpecs[pr.specIdx]);
          const fit = linearRegression(xs, ys);
          if (!Number.isFinite(fit.r2) || fit.slope >= 0) continue;

          // Score balances match coverage, log-linearity (R^2 & residual SD), and preferring prominent bands
          const coverage = pairs.length / maxPairs;
          const avgVol = pairs.reduce((a, pr) => a + peaks[pr.peakIdx].volume, 0) / pairs.length;
          const maxVol = Math.max(1, ...peaks.map((p) => p.volume));
          const score = coverage * 3.5 + fit.r2 * 4.0 - fit.residualSd * 12.0 + (avgVol / maxVol) * 0.4;

          if (score > bestScore) {
            bestScore = score;
            bestPairs = pairs;
          }
        }
      }
    }
  }

  if (bestPairs.length >= 2) return bestPairs;

  // Deterministic fallback: match first min(m, k) bands in order
  return Array.from({ length: maxPairs }, (_, i) => ({ peakIdx: i, specIdx: i }));
}

/** Fit dual semi-log calibration (PCHIP spline + OLS log-linear regression via stats.ts) & mass factor */
export function fitLadderCalibration(
  ladderLane: AnalyzedLane | undefined,
  ladder: LadderPreset,
  ladderLoadUg: number,
  yRoiStart: number,
  yRoiEnd: number,
): CalibrationResult {
  const empty: CalibrationResult = {
    ladder,
    matched: [],
    linearY: null,
    linearRf: null,
    splineY: null,
    validYRange: null,
    validRfRange: null,
    ngPerVolume: null,
    massCalR2: null,
    saturatedLadderBands: 0,
    isValid: false,
  };
  if (!ladderLane || ladderLane.bands.length < 2) return empty;

  const assignments = matchLadderBands(ladderLane.bands, ladder);
  if (assignments.length < 2) return empty;

  const loadScale = ladderLoadUg > 0 && ladder.defaultLoadUg > 0 ? ladderLoadUg / ladder.defaultLoadUg : 1;
  const roiSpan = Math.max(1, yRoiEnd - yRoiStart);

  const yVals: number[] = [];
  const rfVals: number[] = [];
  const logVals: number[] = [];

  for (const a of assignments) {
    const b = ladderLane.bands[a.peakIdx];
    const spec = ladder.bands[a.specIdx];
    yVals.push(b.yPeak);
    rfVals.push((b.yPeak - yRoiStart) / roiSpan);
    logVals.push(Math.log10(spec.size));
  }

  const linearY = linearRegression(yVals, logVals);
  const linearRf = linearRegression(rfVals, logVals);
  const splineY = fitPchipSpline(yVals, logVals, linearY.slope);

  const matched: LadderMatchPoint[] = assignments.map((a, idx) => {
    const b = ladderLane.bands[a.peakIdx];
    const spec = ladder.bands[a.specIdx];
    const log10Size = logVals[idx];
    const predLog = linearY.intercept + linearY.slope * b.yPeak;
    return {
      bandIndex: a.peakIdx,
      yPeak: b.yPeak,
      rf: rfVals[idx],
      size: spec.size,
      log10Size,
      label: spec.label,
      expectedMassNg: spec.massNg * loadScale,
      volume: b.volume,
      isReference: Boolean(spec.isReference),
      isSaturated: b.isSaturated,
      residualLog10Linear: log10Size - predLog,
    };
  });

  // Mass calibration (zero-intercept OLS slope ng/volume over non-saturated matched ladder bands)
  const saturatedLadderBands = matched.filter((m) => m.isSaturated).length;
  const validMassPts = matched.filter((m) => !m.isSaturated && m.volume > 0 && m.expectedMassNg > 0);
  const massPts = validMassPts.length > 0 ? validMassPts : matched.filter((m) => m.volume > 0 && m.expectedMassNg > 0);

  let ngPerVolume: number | null = null;
  let massCalR2: number | null = null;
  if (massPts.length > 0) {
    let sumVM = 0;
    let sumVV = 0;
    for (const p of massPts) {
      sumVM += p.volume * p.expectedMassNg;
      sumVV += p.volume * p.volume;
    }
    if (sumVV > 0) {
      ngPerVolume = sumVM / sumVV;
      if (massPts.length >= 2) {
        const fitMass = linearRegression(
          massPts.map((p) => p.volume),
          massPts.map((p) => p.expectedMassNg),
        );
        massCalR2 = Number.isFinite(fitMass.r2) ? fitMass.r2 : null;
      }
    }
  }

  const minY = Math.min(...yVals);
  const maxY = Math.max(...yVals);
  const minRf = Math.min(...rfVals);
  const maxRf = Math.max(...rfVals);

  return {
    ladder,
    matched,
    linearY,
    linearRf,
    splineY,
    validYRange: [minY, maxY],
    validRfRange: [minRf, maxRf],
    ngPerVolume,
    massCalR2,
    saturatedLadderBands,
    isValid: Boolean(splineY && linearY),
  };
}

/** Estimate size (bp or kDa) from a migration y position under both spline and log-linear models */
export function estimateBandSize(
  yPeak: number,
  calibration: CalibrationResult,
): {
  sizeSpline: number;
  sizeLogLinear: number;
  extrapolated: boolean;
  extrapolationDirection: 'above' | 'below' | null;
} {
  if (!calibration.isValid || !calibration.splineY || !calibration.linearY || !calibration.validYRange) {
    return { sizeSpline: NaN, sizeLogLinear: NaN, extrapolated: false, extrapolationDirection: null };
  }
  const [yMin, yMax] = calibration.validYRange;
  let extrapolated = false;
  let extrapolationDirection: 'above' | 'below' | null = null;
  if (yPeak < yMin - 0.5) {
    extrapolated = true;
    extrapolationDirection = 'above'; // larger than highest ladder band
  } else if (yPeak > yMax + 0.5) {
    extrapolated = true;
    extrapolationDirection = 'below'; // smaller than lowest ladder band
  }

  const logSpline = evalPchipSpline(calibration.splineY, yPeak);
  const logLinear = calibration.linearY.intercept + calibration.linearY.slope * yPeak;
  const clampLog = (v: number) => Math.max(-2, Math.min(7, v));

  return {
    sizeSpline: Math.pow(10, clampLog(logSpline)),
    sizeLogLinear: Math.pow(10, clampLog(logLinear)),
    extrapolated,
    extrapolationDirection,
  };
}

// ── Full Gel Analysis Pipeline ───────────────────────────────────────────────

export function defaultGelOptions(img: GelImage): GelAnalysisOptions {
  const ladder = LADDER_PRESETS[img.defaultLadderId];
  return {
    polarity: img.defaultPolarity,
    ladderId: img.defaultLadderId,
    ladderLaneIndex: 0,
    calibrationModel: 'spline',
    laneCountOverride: null,
    customLanes: null,
    ballRadiusPx: Math.max(12, Math.min(48, Math.round(img.height * 0.045))),
    sensitivity: 0.7,
    minPeakDistancePx: Math.max(4, Math.round(img.height * 0.011)),
    ladderLoadUg: ladder.defaultLoadUg,
    laneNames: undefined,
    manualEdits: { addedYs: {}, removedYs: {} },
    roiFrac: [0.065, 0.96],
  };
}

/** Run complete gel densitometry, lane/band detection, calibration, quantification & saturation QC */
export function analyzeGel(img: GelImage, options: GelAnalysisOptions): GelAnalysisResult {
  const { width, height, maxValue } = img;
  const [roiTopFrac, roiBotFrac] = options.roiFrac ?? [0.065, 0.96];
  const yRoiStart = Math.max(2, Math.round(height * roiTopFrac));
  const yRoiEnd = Math.min(height - 3, Math.round(height * roiBotFrac));
  const roiSpan = Math.max(1, yRoiEnd - yRoiStart);

  const signal = extractSignalPlane(img, options.polarity);
  const auto = detectLanes(signal, width, height, yRoiStart, yRoiEnd, options.laneCountOverride);
  const activeBounds: LaneBounds[] =
    options.customLanes && options.customLanes.length > 0
      ? options.customLanes.map((l, idx) => ({
          index: idx,
          xStart: Math.max(0, Math.min(width - 4, Math.round(l.xStart))),
          xEnd: Math.max(Math.min(width - 1, Math.round(l.xEnd)), Math.min(width - 1, Math.round(l.xStart) + 4)),
        }))
      : auto.lanes;

  const ladderIdx = Math.max(0, Math.min(activeBounds.length - 1, options.ladderLaneIndex));
  const ladder = LADDER_PRESETS[options.ladderId] ?? LADDER_PRESETS['neb-1kb-plus'];

  const satThreshold = maxValue - 0.5;
  let laneSaturatedPixels = 0;
  let laneTotalPixels = 0;

  // Step 1: Per-lane profile, rolling-ball background subtraction, peak finding, and 2D volume integration
  const lanes: AnalyzedLane[] = activeBounds.map((lb, idx) => {
    const rawProfile = extractLaneProfile(signal, width, height, lb.xStart, lb.xEnd);
    const baseline = rollingBallBaseline1D(rawProfile, options.ballRadiusPx);
    const correctedProfile = new Float32Array(height);
    for (let y = 0; y < height; y++) {
      correctedProfile[y] = Math.max(0, rawProfile[y] - baseline[y]);
    }

    // Count saturated pixels inside this lane's vertical ROI
    let thisLaneSat = 0;
    for (let y = yRoiStart; y <= yRoiEnd; y++) {
      const rowOff = y * width;
      for (let x = lb.xStart; x <= lb.xEnd; x++) {
        laneTotalPixels++;
        if (signal[rowOff + x] >= satThreshold) {
          thisLaneSat++;
          laneSaturatedPixels++;
        }
      }
    }

    const addedYs = options.manualEdits?.addedYs[idx] ?? [];
    const removedYs = options.manualEdits?.removedYs[idx] ?? [];
    const peaks = detectLanePeaks(
      correctedProfile,
      yRoiStart,
      yRoiEnd,
      options.sensitivity,
      options.minPeakDistancePx,
      addedYs,
      removedYs,
    );

    const laneBands: DetectedBand[] = peaks.map((pk, bIdx) => {
      // Exact 2D background-subtracted volume (Adjusted Volume) across [yStart..yEnd] x [xStart..xEnd]
      let volume = 0;
      let bandSat = 0;
      for (let y = pk.yStart; y <= pk.yEnd; y++) {
        const bg = baseline[y];
        const rowOff = y * width;
        for (let x = lb.xStart; x <= lb.xEnd; x++) {
          const sv = signal[rowOff + x];
          if (sv > bg) volume += sv - bg;
          if (sv >= satThreshold) bandSat++;
        }
      }
      const rf = Math.max(0, Math.min(1, (pk.yPeak - yRoiStart) / roiSpan));
      return {
        id: `L${idx}_B${bIdx}`,
        laneIndex: idx,
        bandIndex: bIdx,
        yPeak: pk.yPeak,
        yPeakIdx: pk.yIdx,
        yStart: pk.yStart,
        yEnd: pk.yEnd,
        rf,
        peakIntensity: pk.peakHeight,
        prominence: pk.prominence,
        fwhmPx: pk.fwhmPx,
        volume,
        laneVolumePct: 0,
        estimatedMassNg: NaN,
        sizeSpline: NaN,
        sizeLogLinear: NaN,
        sizeActive: NaN,
        extrapolated: false,
        extrapolationDirection: null,
        matchedLadderSize: null,
        matchedLadderLabel: null,
        matchedLadderRef: false,
        isSaturated: bandSat > 0,
        saturatedPixels: bandSat,
        isManual: pk.isManual,
      };
    });

    const totalBandVolume = laneBands.reduce((acc, b) => acc + b.volume, 0);
    for (const b of laneBands) {
      b.laneVolumePct = totalBandVolume > 0 ? (b.volume / totalBandVolume) * 100 : 0;
    }

    const defaultName =
      options.laneNames?.[idx] ??
      img.defaultLaneNames?.[idx] ??
      (idx === ladderIdx ? ladder.shortName : `Lane ${idx + 1}`);

    return {
      index: idx,
      name: defaultName,
      xStart: lb.xStart,
      xEnd: lb.xEnd,
      isLadder: idx === ladderIdx,
      rawProfile,
      baseline,
      correctedProfile,
      bands: laneBands,
      totalBandVolume,
      saturatedPixels: thisLaneSat,
    };
  });

  // Step 2: Fit ladder calibration (PCHIP semi-log spline + OLS log-linear via stats.ts + mass standard)
  const ladderLane = lanes[ladderIdx];
  const calibration = fitLadderCalibration(ladderLane, ladder, options.ladderLoadUg, yRoiStart, yRoiEnd);

  // Mark matched ladder bands
  const matchedByBandIdx = new Map<number, LadderMatchPoint>();
  for (const m of calibration.matched) matchedByBandIdx.set(m.bandIndex, m);

  // Step 3: Populate size estimates, extrapolation flags, and mass quantification on all bands
  let saturatedBandCount = 0;
  let extrapolatedBandCount = 0;
  let totalSampleBands = 0;

  for (const lane of lanes) {
    for (const b of lane.bands) {
      if (b.isSaturated) saturatedBandCount++;
      const est = estimateBandSize(b.yPeak, calibration);
      b.sizeSpline = est.sizeSpline;
      b.sizeLogLinear = est.sizeLogLinear;
      b.sizeActive = options.calibrationModel === 'spline' ? est.sizeSpline : est.sizeLogLinear;
      b.extrapolated = lane.isLadder ? false : est.extrapolated;
      b.extrapolationDirection = lane.isLadder ? null : est.extrapolationDirection;

      if (lane.isLadder) {
        const m = matchedByBandIdx.get(b.bandIndex);
        if (m) {
          b.matchedLadderSize = m.size;
          b.matchedLadderLabel = m.label;
          b.matchedLadderRef = m.isReference;
        }
      } else {
        totalSampleBands++;
        if (b.extrapolated) extrapolatedBandCount++;
      }

      if (calibration.ngPerVolume !== null) {
        b.estimatedMassNg = b.volume * calibration.ngPerVolume;
      }
    }
  }

  const rawSat = options.polarity === 'light-on-dark' ? img.rawSaturatedHighCount : img.rawSaturatedLowCount;
  const saturation: SaturationReport = {
    hasSaturation: laneSaturatedPixels > 0 || saturatedBandCount > 0,
    laneSaturatedPixels,
    laneTotalPixels,
    laneSaturatedPct: laneTotalPixels > 0 ? (laneSaturatedPixels / laneTotalPixels) * 100 : 0,
    rawSaturatedPixels: rawSat,
    rawSaturatedPct: img.rawTotalPixels > 0 ? (rawSat / img.rawTotalPixels) * 100 : 0,
    saturatedBandCount,
    bitDepth: img.bitDepth,
    maxValue: img.maxValue,
  };

  return {
    image: img,
    options,
    yRoiStart,
    yRoiEnd,
    columnProfile: auto.columnProfile,
    lanes,
    calibration,
    saturation,
    extrapolatedBandCount,
    totalSampleBands,
  };
}
