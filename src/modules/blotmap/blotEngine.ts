/**
 * BlotMap Western Blot & Multiplex Fluorescence Densitometry Engine
 *  - Automatic lane detection from smoothed column intensity profiles (+ user lane-count override)
 *  - Automatic per-lane band detection from smoothed row intensity profiles (tracks gel smiling)
 *  - Rolling-ball background subtraction (Sternberg 1983 spherical morphological opening, configurable radius)
 *    alongside local-edge border background subtraction
 *  - Pixel saturation detector (8-bit max 255 / 16-bit max 65535 + dark-on-light band floor 0)
 *  - Arbitrary lane count & per-lane editable group labels with exact statistics from `src/lib/stats.ts`:
 *    Welch's t-test (2 groups) or one-way ANOVA + Holm-adjusted pairwise Welch tests (>2 groups)
 *  - Two-channel fluorescent multiplex blot mode (700 nm Total Protein / loading vs 800 nm Target)
 */
import {
  AnovaResult,
  formatP,
  holmCorrection,
  oneWayAnova,
  summarize,
  Summary,
  TTestResult,
  welchTTest,
} from '../../lib/stats';

export type BlotAssayMode = 'chemi' | 'multiplex';
export type BlotPolarity = 'dark-on-light' | 'bright-on-dark';
export type BackgroundMethod = 'rolling-ball' | 'local-edge';
export type MultiplexNormMode = 'total-protein' | 'band';

export interface LaneRoi {
  /** 1-indexed lane number */
  lane: number;
  /** Inclusive left pixel x */
  x0: number;
  /** Exclusive right pixel x */
  x1: number;
  /** Detected or assigned lane center x */
  centerX: number;
  /** Editable per-lane sample label */
  label: string;
  /** Editable per-lane experimental group name (2 or more groups supported) */
  group: string;
}

export interface BandRoi {
  /** 0-indexed lane array index */
  laneIndex: number;
  /** Top pixel y */
  y0: number;
  /** Bottom pixel y (inclusive) */
  y1: number;
  /** Center pixel y */
  yCenter: number;
}

export interface DetectedBandPeak {
  yCenter: number;
  y0: number;
  y1: number;
  peakIntensity: number;
  prominence: number;
}

export interface SaturationReport {
  bitDepth: 8 | 16;
  maxValue: number;
  /** Pixels at exact bit-depth ceiling (255 or 65535) across the entire membrane */
  saturatedAtMaxTotal: number;
  /** Saturated pixels inside measured target / loading band ROIs (maxValue, or 0 for dark-on-light) */
  saturatedInBands: number;
  /** Fraction of band ROI pixels that are saturated */
  saturatedFractionInBands: number;
  /** 1-indexed lanes with saturated pixels inside their band ROIs */
  saturatedLanes: number[];
  hasSaturation: boolean;
  /** Subsampled coordinates of saturated pixels for optional visual highlighting */
  saturatedCoords: { x: number; y: number }[];
}

export interface BlotGroupSummary {
  group: string;
  n: number;
  mean: number;
  sd: number;
  sem: number;
  ci95: [number, number];
  values: number[];
  summary: Summary;
}

export interface PairwiseComparison {
  groupA: string;
  groupB: string;
  t: number;
  df: number;
  pRaw: number;
  pAdj: number;
  pAdjText: string;
  meanDiff: number;
  ci95: [number, number];
}

export interface BlotStatsReport {
  kind: 'welch-2group' | 'anova-holm' | 'insufficient';
  controlGroup: string;
  groups: BlotGroupSummary[];
  welch?: TTestResult;
  anova?: AnovaResult;
  pairwise: PairwiseComparison[];
  /** Omnibus or two-group exact P-value */
  pValue: number;
  /** Formatted exact journal P string via `formatP` */
  pText: string;
}

export interface BlotLaneQuant {
  lane: number;
  label: string;
  group: string;
  x0: number;
  x1: number;
  targetY0: number;
  targetY1: number;
  houseY0: number;
  houseY1: number;
  targetIod: number;
  housekeepingIod: number;
  normalized: number;
  foldChange: number;
  saturatedPixels: number;
}

export interface BlotAnalysis {
  name: string;
  assayMode: BlotAssayMode;
  polarity: BlotPolarity;
  backgroundMethod: BackgroundMethod;
  rollingBallRadius: number;
  multiplexNormMode?: MultiplexNormMode;
  bitDepth: 8 | 16;
  width: number;
  height: number;
  fullMembraneUrl: string;
  croppedTargetUrl: string;
  croppedHousekeepingUrl: string;
  /** Detected MW ladder x position (if present on left) */
  ladderX: number | null;
  laneRois: LaneRoi[];
  targetBands: BandRoi[];
  houseBands: BandRoi[];
  /** Consensus band center fractions (0..1) */
  targetBandYFrac: number;
  houseBandYFrac: number;
  /** Normalized 1D column intensity profile (length = width) */
  columnProfile: number[];
  lanes: BlotLaneQuant[];
  saturation: SaturationReport;
  stats: BlotStatsReport;
  // Backwards-compatible summary fields (group 0 vs group 1)
  ctrlMean: number;
  ctrlSd: number;
  treatMean: number;
  treatSd: number;
  pValue: number;
}

export interface BlotSourceInput {
  name: string;
  width: number;
  height: number;
  /** 8-bit display RGBA */
  rgba: Uint8ClampedArray;
  /** Optional native raw channel(s): [gray] for chemi, or [ch700, ch800] for multiplex */
  rawGray?: Float32Array;
  raw700?: Float32Array;
  raw800?: Float32Array;
  bitDepth?: 8 | 16;
  maxVal?: number;
  assayMode?: BlotAssayMode;
  channelLabels?: [string, string];
}

export interface BlotAnalyzeOptions {
  assayMode?: BlotAssayMode;
  polarity?: BlotPolarity | 'auto';
  backgroundMethod?: BackgroundMethod;
  rollingBallRadius?: number;
  multiplexNormMode?: MultiplexNormMode;
  /** Override lane count (null/undefined = auto-detect from column profile) */
  laneCountOverride?: number | null;
  excludeLeftLadder?: boolean;
  /** Explicit user-edited lane ROIs (overrides automatic lane detection) */
  customLanes?: LaneRoi[] | null;
  /** Explicit user-edited target band ROIs per lane */
  customTargetBands?: BandRoi[] | null;
  /** Explicit user-edited loading/housekeeping band ROIs per lane */
  customHouseBands?: BandRoi[] | null;
  /** Optional consensus Y fractions (used when auto-detecting or initializing) */
  targetBandYFrac?: number | null;
  houseBandYFrac?: number | null;
  /** Per-lane group/label overrides indexed by lane index */
  laneMetadata?: { label: string; group: string }[];
  controlGroup?: string;
  bitDepth?: 8 | 16;
  maxVal?: number;
  rawGray?: Float32Array;
  raw700?: Float32Array;
  raw800?: Float32Array;
}

// ── Safe browser canvas PNG serializer (silent in jsdom/Node) ────────────────
export function rgbaToDataUrlSafe(width: number, height: number, rgba: Uint8ClampedArray): string {
  if (typeof document === 'undefined') return '';
  if (typeof navigator !== 'undefined' && /jsdom/i.test(navigator.userAgent)) return '';
  try {
    const c = document.createElement('canvas');
    c.width = width;
    c.height = height;
    const ctx = c.getContext('2d');
    if (!ctx) return '';
    const img = ctx.createImageData(width, height);
    img.data.set(rgba);
    ctx.putImageData(img, 0, 0);
    return c.toDataURL('image/png');
  } catch {
    return '';
  }
}

function cropRgbaToUrl(
  srcW: number,
  srcH: number,
  rgba: Uint8ClampedArray,
  x0: number,
  y0: number,
  w: number,
  h: number,
): string {
  const cx0 = Math.max(0, Math.min(srcW - 1, Math.round(x0)));
  const cy0 = Math.max(0, Math.min(srcH - 1, Math.round(y0)));
  const cw = Math.max(1, Math.min(srcW - cx0, Math.round(w)));
  const ch = Math.max(1, Math.min(srcH - cy0, Math.round(h)));
  const out = new Uint8ClampedArray(cw * ch * 4);
  for (let y = 0; y < ch; y++) {
    for (let x = 0; x < cw; x++) {
      const si = ((cy0 + y) * srcW + (cx0 + x)) * 4;
      const di = (y * cw + x) * 4;
      out[di] = rgba[si];
      out[di + 1] = rgba[si + 1];
      out[di + 2] = rgba[si + 2];
      out[di + 3] = 255;
    }
  }
  return rgbaToDataUrlSafe(cw, ch, out);
}

// ── 1D Gaussian smoothing helper ─────────────────────────────────────────────
export function smoothProfile1D(profile: Float32Array | number[], sigma: number): Float32Array {
  const n = profile.length;
  const out = new Float32Array(n);
  if (n === 0) return out;
  if (sigma <= 0.25) {
    for (let i = 0; i < n; i++) out[i] = profile[i];
    return out;
  }
  const radius = Math.max(1, Math.ceil(sigma * 3));
  const kernel = new Float32Array(radius * 2 + 1);
  let kSum = 0;
  for (let k = -radius; k <= radius; k++) {
    const v = Math.exp(-(k * k) / (2 * sigma * sigma));
    kernel[k + radius] = v;
    kSum += v;
  }
  for (let i = 0; i < kernel.length; i++) kernel[i] /= kSum;

  for (let i = 0; i < n; i++) {
    let acc = 0;
    for (let k = -radius; k <= radius; k++) {
      const idx = Math.max(0, Math.min(n - 1, i + k));
      acc += profile[idx] * kernel[k + radius];
    }
    out[i] = acc;
  }
  return out;
}

/** Extract single-channel grayscale array from RGBA if native raw array is not provided. */
export function rgbaToGrayFloat(rgba: Uint8ClampedArray, width: number, height: number): Float32Array {
  const n = width * height;
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const o = i * 4;
    out[i] = (rgba[o] + rgba[o + 1] + rgba[o + 2]) / 3;
  }
  return out;
}

/** Infer whether bands are dark-on-light (chemiluminescent scan) or bright-on-dark (fluorescent scan). */
export function inferBlotPolarity(gray: Float32Array, maxVal: number): BlotPolarity {
  const step = Math.max(1, Math.floor(gray.length / 2048));
  const sample: number[] = [];
  for (let i = 0; i < gray.length; i += step) sample.push(gray[i]);
  sample.sort((a, b) => a - b);
  const median = sample[Math.floor(sample.length / 2)] ?? 0;
  return median > maxVal * 0.5 ? 'dark-on-light' : 'bright-on-dark';
}

/** Convert raw membrane intensity to positive band signal (higher = stronger protein band). */
export function toPositiveSignal(gray: Float32Array, polarity: BlotPolarity, maxVal: number): Float32Array {
  const out = new Float32Array(gray.length);
  if (polarity === 'dark-on-light') {
    for (let i = 0; i < gray.length; i++) out[i] = Math.max(0, maxVal - gray[i]);
  } else {
    for (let i = 0; i < gray.length; i++) out[i] = Math.max(0, gray[i]);
  }
  return out;
}

/**
 * Rolling-Ball Background Subtraction (Sternberg 1983, IEEE Computer 16(1):22–34).
 * Computes the 2D grayscale morphological opening (erosion followed by dilation) with a spherical
 * structuring element of radius `radius` pixels rolling underneath the positive signal surface.
 * Uses ImageJ's exact block-min downsampling + curvature-preserving vertical scaling + bilinear
 * upsampling for large radii (R > 10) so it runs in a few milliseconds on scientific blots.
 */
export function rollingBallBackground(
  signal: Float32Array,
  width: number,
  height: number,
  radius: number,
  maxVal = 255,
): { background: Float32Array; subtracted: Float32Array } {
  const R = Math.max(2, Math.min(200, Math.round(radius)));
  const n = width * height;
  const scale = 255 / Math.max(1, maxVal);

  const shrink = R <= 10 ? 1 : R <= 25 ? 2 : R <= 60 ? 4 : 8;
  const rEff = Math.max(2, Math.round(R / shrink));
  const sw = Math.max(1, Math.ceil(width / shrink));
  const sh = Math.max(1, Math.ceil(height / shrink));

  // Step 1: Downsample by block minimum (preserves lower envelope for erosion)
  const small = new Float32Array(sw * sh);
  if (shrink === 1) {
    for (let i = 0; i < n; i++) small[i] = signal[i] * scale;
  } else {
    for (let sy = 0; sy < sh; sy++) {
      const y0 = sy * shrink;
      const y1 = Math.min(height, y0 + shrink);
      for (let sx = 0; sx < sw; sx++) {
        const x0 = sx * shrink;
        const x1 = Math.min(width, x0 + shrink);
        let mn = Infinity;
        for (let y = y0; y < y1; y++) {
          const row = y * width;
          for (let x = x0; x < x1; x++) {
            const v = signal[row + x] * scale;
            if (v < mn) mn = v;
          }
        }
        small[sy * sw + sx] = mn;
      }
    }
  }

  // Build exact spherical structuring element disk: z(dx, dy) = shrink * sqrt(rEff^2 - dx^2 - dy^2)
  const diskDx: number[] = [];
  const diskDy: number[] = [];
  const diskH: number[] = [];
  const r2 = rEff * rEff;
  for (let dy = -rEff; dy <= rEff; dy++) {
    for (let dx = -rEff; dx <= rEff; dx++) {
      const d2 = dx * dx + dy * dy;
      if (d2 <= r2) {
        diskDx.push(dx);
        diskDy.push(dy);
        diskH.push(shrink * Math.sqrt(r2 - d2));
      }
    }
  }
  const m = diskDx.length;

  // Step 2: Grayscale Erosion (highest valid ball center under surface)
  const eroded = new Float32Array(sw * sh);
  for (let y = 0; y < sh; y++) {
    for (let x = 0; x < sw; x++) {
      let mn = Infinity;
      for (let k = 0; k < m; k++) {
        const nx = Math.max(0, Math.min(sw - 1, x + diskDx[k]));
        const ny = Math.max(0, Math.min(sh - 1, y + diskDy[k]));
        const v = small[ny * sw + nx] - diskH[k];
        if (v < mn) mn = v;
      }
      eroded[y * sw + x] = mn;
    }
  }

  // Step 3: Grayscale Dilation (upper envelope of all valid balls)
  const bgSmall = new Float32Array(sw * sh);
  for (let y = 0; y < sh; y++) {
    for (let x = 0; x < sw; x++) {
      let mx = -Infinity;
      for (let k = 0; k < m; k++) {
        const nx = Math.max(0, Math.min(sw - 1, x + diskDx[k]));
        const ny = Math.max(0, Math.min(sh - 1, y + diskDy[k]));
        const v = eroded[ny * sw + nx] + diskH[k];
        if (v > mx) mx = v;
      }
      bgSmall[y * sw + x] = mx;
    }
  }

  // Step 4: Bilinear upsample back to full resolution and convert back to native units
  const background = new Float32Array(n);
  const subtracted = new Float32Array(n);
  const invScale = 1 / scale;

  if (shrink === 1) {
    for (let i = 0; i < n; i++) {
      const bg = Math.max(0, Math.min(maxVal, bgSmall[i] * invScale));
      background[i] = bg;
      subtracted[i] = Math.max(0, signal[i] - bg);
    }
  } else {
    for (let y = 0; y < height; y++) {
      const fy = (y + 0.5) / shrink - 0.5;
      const y0 = Math.max(0, Math.min(sh - 1, Math.floor(fy)));
      const y1 = Math.max(0, Math.min(sh - 1, y0 + 1));
      const wy = Math.max(0, Math.min(1, fy - y0));
      const row = y * width;
      for (let x = 0; x < width; x++) {
        const fx = (x + 0.5) / shrink - 0.5;
        const x0 = Math.max(0, Math.min(sw - 1, Math.floor(fx)));
        const x1 = Math.max(0, Math.min(sw - 1, x0 + 1));
        const wx = Math.max(0, Math.min(1, fx - x0));

        const v00 = bgSmall[y0 * sw + x0];
        const v10 = bgSmall[y0 * sw + x1];
        const v01 = bgSmall[y1 * sw + x0];
        const v11 = bgSmall[y1 * sw + x1];
        const interp = (v00 * (1 - wx) + v10 * wx) * (1 - wy) + (v01 * (1 - wx) + v11 * wx) * wy;
        const bg = Math.max(0, Math.min(maxVal, interp * invScale));
        const idx = row + x;
        background[idx] = bg;
        subtracted[idx] = Math.max(0, signal[idx] - bg);
      }
    }
  }

  return { background, subtracted };
}

interface Peak1D {
  pos: number;
  height: number;
  fwhm: number;
}

function findPeaks1D(profile: Float32Array, minDistance: number, minProminenceFrac = 0.12): Peak1D[] {
  const n = profile.length;
  if (n < 5) return [];

  let minV = Infinity;
  let maxV = -Infinity;
  for (let i = 0; i < n; i++) {
    if (profile[i] < minV) minV = profile[i];
    if (profile[i] > maxV) maxV = profile[i];
  }
  const span = maxV - minV;
  if (span <= 1e-6) return [];

  // Baseline = 15th percentile
  const sorted = Array.from(profile).sort((a, b) => a - b);
  const baseline = sorted[Math.floor(n * 0.15)] ?? minV;
  const thresh = baseline + Math.max(1e-4, (maxV - baseline) * minProminenceFrac);

  const candidates: Peak1D[] = [];
  for (let i = 1; i < n - 1; i++) {
    if (profile[i] >= profile[i - 1] && profile[i] > profile[i + 1] && profile[i] >= thresh) {
      // Measure FWHM around peak
      const halfLevel = baseline + (profile[i] - baseline) * 0.5;
      let left = i;
      while (left > 0 && profile[left] > halfLevel) left--;
      let right = i;
      while (right < n - 1 && profile[right] > halfLevel) right++;
      candidates.push({ pos: i, height: profile[i], fwhm: Math.max(2, right - left) });
    }
  }

  // Greedy non-maximum suppression by peak height
  candidates.sort((a, b) => b.height - a.height);
  const kept: Peak1D[] = [];
  for (const c of candidates) {
    if (kept.every((k) => Math.abs(k.pos - c.pos) >= minDistance)) {
      kept.push(c);
    }
  }
  kept.sort((a, b) => a.pos - b.pos);
  return kept;
}

function medianOf(arr: number[]): number {
  if (!arr.length) return 0;
  const s = [...arr].sort((a, b) => a - b);
  const mid = Math.floor(s.length / 2);
  return s.length % 2 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
}

/**
 * Automatic Western blot lane detection from the smoothed vertical-projection column profile.
 * Detects and optionally excludes a narrow left-side MW ladder lane, and supports a user
 * `laneCountOverride` that snaps lane centers to local column intensity peaks.
 */
export function detectBlotLanes(
  signal: Float32Array,
  width: number,
  height: number,
  options?: {
    laneCountOverride?: number | null;
    excludeLeftLadder?: boolean;
    laneMetadata?: { label: string; group: string }[];
  },
): { lanes: LaneRoi[]; ladderX: number | null; columnProfile: number[] } {
  const yStart = Math.floor(height * 0.06);
  const yEnd = Math.ceil(height * 0.94);
  const rawProfile = new Float32Array(width);
  const rowSpan = Math.max(1, yEnd - yStart);
  for (let x = 0; x < width; x++) {
    let sum = 0;
    for (let y = yStart; y < yEnd; y++) {
      sum += signal[y * width + x];
    }
    rawProfile[x] = sum / rowSpan;
  }

  const sigma = Math.max(1.8, width / 110);
  const smoothed = smoothProfile1D(rawProfile, sigma);
  const minDist = Math.max(10, Math.round(width / 22));
  let peaks = findPeaks1D(smoothed, minDist, 0.14);

  let ladderX: number | null = null;
  const excludeLadder = options?.excludeLeftLadder ?? true;

  if (excludeLadder && peaks.length >= 3) {
    const restFwhm = medianOf(peaks.slice(1).map((p) => p.fwhm));
    const restGaps: number[] = [];
    for (let i = 1; i < peaks.length - 1; i++) restGaps.push(peaks[i + 1].pos - peaks[i].pos);
    const medGap = restGaps.length ? medianOf(restGaps) : width / peaks.length;
    const firstGap = peaks[1].pos - peaks[0].pos;
    const isFarLeft = peaks[0].pos < width * 0.16;
    const isNarrowerOrOffset = peaks[0].fwhm < restFwhm * 0.86 || firstGap > medGap * 1.12;
    if (isFarLeft && isNarrowerOrOffset) {
      ladderX = peaks[0].pos;
      peaks = peaks.slice(1);
    }
  }

  const requestedCount =
    options?.laneCountOverride && options.laneCountOverride >= 1
      ? Math.min(24, Math.round(options.laneCountOverride))
      : null;

  let centers: number[] = [];
  let halfW = Math.max(6, Math.round(width / 18));

  if (requestedCount === null && peaks.length >= 2) {
    centers = peaks.map((p) => p.pos);
    const gaps: number[] = [];
    for (let i = 0; i < centers.length - 1; i++) gaps.push(centers[i + 1] - centers[i]);
    const medGap = medianOf(gaps);
    halfW = Math.max(5, Math.min(Math.round(medGap * 0.39), Math.round(width / (centers.length * 2.1))));
  } else {
    const count = requestedCount ?? Math.max(2, peaks.length || 6);
    // Determine active gel horizontal span
    let spanLeft: number;
    let spanRight: number;
    if (peaks.length >= 2) {
      const gaps: number[] = [];
      for (let i = 0; i < peaks.length - 1; i++) gaps.push(peaks[i + 1].pos - peaks[i].pos);
      const medGap = medianOf(gaps);
      spanLeft = Math.max(0, peaks[0].pos - medGap * 0.5);
      spanRight = Math.min(width, peaks[peaks.length - 1].pos + medGap * 0.5);
    } else {
      spanLeft = ladderX !== null ? Math.min(width * 0.25, ladderX + Math.max(18, width * 0.08)) : Math.round(width * 0.08);
      spanRight = Math.round(width * 0.96);
    }

    if (peaks.length === count) {
      centers = peaks.map((p) => p.pos);
      const gaps: number[] = [];
      for (let i = 0; i < centers.length - 1; i++) gaps.push(centers[i + 1] - centers[i]);
      const medGap = gaps.length ? medianOf(gaps) : (spanRight - spanLeft) / count;
      halfW = Math.max(5, Math.round(medGap * 0.39));
    } else {
      const slotW = (spanRight - spanLeft) / count;
      halfW = Math.max(4, Math.round(slotW * 0.36));
      for (let i = 0; i < count; i++) {
        const nominal = Math.round(spanLeft + (i + 0.5) * slotW);
        // Gently snap to local peak within ±22% of slot width
        const searchR = Math.max(2, Math.round(slotW * 0.22));
        let bestX = nominal;
        let bestV = smoothed[Math.max(0, Math.min(width - 1, nominal))] ?? 0;
        for (let x = Math.max(2, nominal - searchR); x <= Math.min(width - 3, nominal + searchR); x++) {
          if (smoothed[x] > bestV && smoothed[x] >= smoothed[x - 1] && smoothed[x] >= smoothed[x + 1]) {
            bestV = smoothed[x];
            bestX = x;
          }
        }
        centers.push(bestX);
      }
    }
  }

  const laneCount = centers.length;
  const halfSplit = Math.ceil(laneCount / 2);
  const lanes: LaneRoi[] = centers.map((cx, idx) => {
    const prevBound = idx > 0 ? Math.floor((centers[idx - 1] + cx) / 2) : 0;
    const nextBound = idx < laneCount - 1 ? Math.ceil((cx + centers[idx + 1]) / 2) : width;
    const x0 = Math.max(prevBound, Math.max(0, cx - halfW));
    const x1 = Math.min(nextBound, Math.min(width, cx + halfW));
    const meta = options?.laneMetadata?.[idx];
    const isCtrl = idx < halfSplit;
    return {
      lane: idx + 1,
      x0,
      x1: Math.max(x0 + 4, x1),
      centerX: cx,
      label: meta?.label ?? (isCtrl ? `Veh ${idx + 1}` : `Inh ${idx - halfSplit + 1}`),
      group: meta?.group ?? (isCtrl ? 'Vehicle' : 'Inhibitor'),
    };
  });

  // Normalize column profile 0..1 for visualization
  let maxP = 1e-6;
  for (let x = 0; x < width; x++) if (smoothed[x] > maxP) maxP = smoothed[x];
  const columnProfile = Array.from(smoothed, (v) => v / maxP);

  return { lanes, ladderX, columnProfile };
}

/**
 * Automatic per-lane band detection from smoothed row intensity profiles.
 * Identifies all prominent bands per lane and selects consensus Target and Loading Control
 * band ROIs, tracking gentle vertical shifts (gel "smiling") per lane.
 */
export function detectBlotBands(
  targetSignal: Float32Array,
  houseSignal: Float32Array,
  width: number,
  height: number,
  lanes: LaneRoi[],
  options?: {
    targetYHintFrac?: number | null;
    houseYHintFrac?: number | null;
    sameChannel?: boolean;
  },
): {
  perLaneDetected: DetectedBandPeak[][];
  targetBands: BandRoi[];
  houseBands: BandRoi[];
  targetBandYFrac: number;
  houseBandYFrac: number;
} {
  const sigma = Math.max(1.2, height / 110);
  const minPeakGapY = Math.max(12, Math.round(height * 0.14));
  const defaultHalfH = Math.max(7, Math.round(height * 0.075));

  const buildRowProfile = (sig: Float32Array, x0: number, x1: number): Float32Array => {
    const prof = new Float32Array(height);
    const w = Math.max(1, x1 - x0);
    for (let y = 0; y < height; y++) {
      let sum = 0;
      const row = y * width;
      for (let x = x0; x < x1; x++) sum += sig[row + x];
      prof[y] = sum / w;
    }
    return smoothProfile1D(prof, sigma);
  };

  const laneTargetProfiles = lanes.map((l) => buildRowProfile(targetSignal, l.x0, l.x1));
  const sameChannel = options?.sameChannel ?? targetSignal === houseSignal;
  const laneHouseProfiles = sameChannel ? laneTargetProfiles : lanes.map((l) => buildRowProfile(houseSignal, l.x0, l.x1));

  // Consensus vertical profiles across all sample lanes
  const consTarget = new Float32Array(height);
  const consHouse = new Float32Array(height);
  for (let y = 0; y < height; y++) {
    let sT = 0;
    let sH = 0;
    for (let i = 0; i < lanes.length; i++) {
      sT += laneTargetProfiles[i][y];
      sH += laneHouseProfiles[i][y];
    }
    consTarget[y] = sT / Math.max(1, lanes.length);
    consHouse[y] = sH / Math.max(1, lanes.length);
  }

  // Detect all prominent bands per lane on target signal
  const perLaneDetected: DetectedBandPeak[][] = laneTargetProfiles.map((prof) => {
    const peaks = findPeaks1D(prof, minPeakGapY, 0.12);
    return peaks.map((p) => {
      const hh = Math.max(6, Math.min(Math.round(height * 0.11), Math.round(p.fwhm * 0.9)));
      return {
        yCenter: p.pos,
        y0: Math.max(0, p.pos - hh),
        y1: Math.min(height - 1, p.pos + hh),
        peakIntensity: p.height,
        prominence: p.height,
      };
    });
  });

  // Determine consensus Target Y and Housekeeping Y
  let consTargetY: number;
  let consHouseY: number;
  let targetHalfH = defaultHalfH;
  let houseHalfH = defaultHalfH;

  if (sameChannel) {
    const consPeaks = findPeaks1D(consTarget, minPeakGapY, 0.12);
    // Keep top 2 peaks by height, then order top-to-bottom (higher MW = Target, lower MW = Housekeeping)
    const top2 = [...consPeaks].sort((a, b) => b.height - a.height).slice(0, 2).sort((a, b) => a.pos - b.pos);
    if (options?.targetYHintFrac != null) {
      consTargetY = Math.round(options.targetYHintFrac * height);
    } else if (top2.length >= 1) {
      consTargetY = top2[0].pos;
      targetHalfH = Math.max(7, Math.min(Math.round(height * 0.1), Math.round(top2[0].fwhm * 0.95)));
    } else {
      consTargetY = Math.round(height * 0.34);
    }

    if (options?.houseYHintFrac != null) {
      consHouseY = Math.round(options.houseYHintFrac * height);
    } else if (top2.length >= 2) {
      consHouseY = top2[1].pos;
      houseHalfH = Math.max(7, Math.min(Math.round(height * 0.1), Math.round(top2[1].fwhm * 0.95)));
    } else {
      consHouseY = Math.round(height * 0.69);
    }
  } else {
    const tPeaks = findPeaks1D(consTarget, minPeakGapY, 0.12);
    const hPeaks = findPeaks1D(consHouse, minPeakGapY, 0.12);
    const bestT = [...tPeaks].sort((a, b) => b.height - a.height)[0];
    const bestH = [...hPeaks].sort((a, b) => b.height - a.height)[0];

    consTargetY = options?.targetYHintFrac != null ? Math.round(options.targetYHintFrac * height) : bestT?.pos ?? Math.round(height * 0.34);
    consHouseY = options?.houseYHintFrac != null ? Math.round(options.houseYHintFrac * height) : bestH?.pos ?? Math.round(height * 0.69);
    if (bestT) targetHalfH = Math.max(7, Math.min(Math.round(height * 0.1), Math.round(bestT.fwhm * 0.95)));
    if (bestH) houseHalfH = Math.max(7, Math.min(Math.round(height * 0.1), Math.round(bestH.fwhm * 0.95)));
  }

  // Refine per-lane band centers within a local ±6% search window to follow gel smiling
  const refineLaneBand = (prof: Float32Array, consY: number, halfH: number, laneIndex: number): BandRoi => {
    const searchWin = Math.max(4, Math.round(height * 0.055));
    const lo = Math.max(2, consY - searchWin);
    const hi = Math.min(height - 3, consY + searchWin);
    let bestY = consY;
    let bestVal = prof[consY] ?? 0;
    let maxProf = 0;
    for (let y = 0; y < height; y++) if (prof[y] > maxProf) maxProf = prof[y];

    for (let y = lo; y <= hi; y++) {
      if (prof[y] > bestVal && prof[y] >= prof[y - 1] && prof[y] >= prof[y + 1]) {
        bestVal = prof[y];
        bestY = y;
      }
    }
    // Only snap if the local peak is meaningful (>15% of lane max), otherwise stay at consensus Y
    const finalY = maxProf > 1e-4 && bestVal >= maxProf * 0.15 ? bestY : consY;
    return {
      laneIndex,
      yCenter: finalY,
      y0: Math.max(0, finalY - halfH),
      y1: Math.min(height - 1, finalY + halfH),
    };
  };

  const targetBands = lanes.map((_, idx) => refineLaneBand(laneTargetProfiles[idx], consTargetY, targetHalfH, idx));
  const houseBands = lanes.map((_, idx) => refineLaneBand(laneHouseProfiles[idx], consHouseY, houseHalfH, idx));

  return {
    perLaneDetected,
    targetBands,
    houseBands,
    targetBandYFrac: consTargetY / Math.max(1, height),
    houseBandYFrac: consHouseY / Math.max(1, height),
  };
}

/**
 * Detect saturated pixels (at bit-depth max 255 for 8-bit or 65535 for 16-bit, plus
 * floor-clipped 0 pixels inside dark-on-light chemiluminescent bands).
 */
export function detectSaturation(
  rawChannels: Float32Array[],
  width: number,
  height: number,
  bitDepth: 8 | 16,
  polarity: BlotPolarity,
  lanes: LaneRoi[],
  targetBands: BandRoi[],
  houseBands: BandRoi[],
): SaturationReport {
  const maxValue = bitDepth === 16 ? 65535 : 255;
  const maxThresh = maxValue - 0.5;
  const n = width * height;

  let saturatedAtMaxTotal = 0;
  const saturatedCoords: { x: number; y: number }[] = [];

  for (let i = 0; i < n; i++) {
    let hitMax = false;
    for (let c = 0; c < rawChannels.length; c++) {
      if (rawChannels[c][i] >= maxThresh) {
        hitMax = true;
        break;
      }
    }
    if (hitMax) {
      saturatedAtMaxTotal++;
      if (saturatedCoords.length < 400) {
        saturatedCoords.push({ x: i % width, y: Math.floor(i / width) });
      }
    }
  }

  // Check specifically inside measured target & loading band ROIs
  let saturatedInBands = 0;
  let totalBandPx = 0;
  const saturatedLaneSet = new Set<number>();

  const inspectBox = (laneNum: number, x0: number, x1: number, y0: number, y1: number) => {
    const cx0 = Math.max(0, Math.min(width - 1, Math.round(x0)));
    const cx1 = Math.max(cx0 + 1, Math.min(width, Math.round(x1)));
    const cy0 = Math.max(0, Math.min(height - 1, Math.round(y0)));
    const cy1 = Math.max(cy0, Math.min(height - 1, Math.round(y1)));
    for (let y = cy0; y <= cy1; y++) {
      const row = y * width;
      for (let x = cx0; x < cx1; x++) {
        totalBandPx++;
        const idx = row + x;
        let sat = false;
        for (let c = 0; c < rawChannels.length; c++) {
          const v = rawChannels[c][idx];
          if (v >= maxThresh || (polarity === 'dark-on-light' && v <= 0.5)) {
            sat = true;
            break;
          }
        }
        if (sat) {
          saturatedInBands++;
          saturatedLaneSet.add(laneNum);
          if (saturatedCoords.length < 400) {
            saturatedCoords.push({ x, y });
          }
        }
      }
    }
  };

  for (let i = 0; i < lanes.length; i++) {
    const l = lanes[i];
    const tb = targetBands[i];
    const hb = houseBands[i];
    if (tb) inspectBox(l.lane, l.x0, l.x1, tb.y0, tb.y1);
    if (hb) inspectBox(l.lane, l.x0, l.x1, hb.y0, hb.y1);
  }

  return {
    bitDepth,
    maxValue,
    saturatedAtMaxTotal,
    saturatedInBands,
    saturatedFractionInBands: totalBandPx > 0 ? saturatedInBands / totalBandPx : 0,
    saturatedLanes: Array.from(saturatedLaneSet).sort((a, b) => a - b),
    hasSaturation: saturatedInBands > 0 || saturatedAtMaxTotal > 0,
    saturatedCoords,
  };
}

/** Compute exact group summaries and statistical tests via `src/lib/stats.ts`. */
export function computeBlotStatistics(
  lanes: { group: string; foldChange: number }[],
  controlGroup: string,
): BlotStatsReport {
  // Preserve group order of first appearance
  const groupOrder: string[] = [];
  const grouped = new Map<string, number[]>();
  for (const l of lanes) {
    const g = l.group.trim() || 'Group 1';
    if (!grouped.has(g)) {
      grouped.set(g, []);
      groupOrder.push(g);
    }
    grouped.get(g)!.push(l.foldChange);
  }

  const groups: BlotGroupSummary[] = groupOrder.map((group) => {
    const values = grouped.get(group)!;
    const s = summarize(values);
    return {
      group,
      n: s.n,
      mean: s.mean,
      sd: s.sd,
      sem: s.sem,
      ci95: s.ci95,
      values,
      summary: s,
    };
  });

  const safeWelch = (a: number[], b: number[]): TTestResult => {
    const sa = summarize(a);
    const sb = summarize(b);
    if (sa.n < 2 || sb.n < 2 || (sa.variance === 0 && sb.variance === 0)) {
      const diff = sa.mean - sb.mean;
      return {
        test: 'Welch',
        t: diff === 0 ? 0 : Math.sign(diff) * Infinity,
        df: Math.max(1, sa.n + sb.n - 2),
        p: diff === 0 ? 1 : 0,
        meanDiff: diff,
        ci95: [diff, diff],
        cohensD: diff === 0 ? 0 : NaN,
      };
    }
    return welchTTest(a, b);
  };

  if (groups.length === 2 && groups[0].n >= 2 && groups[1].n >= 2) {
    const welch = safeWelch(groups[0].values, groups[1].values);
    return {
      kind: 'welch-2group',
      controlGroup,
      groups,
      welch,
      pairwise: [
        {
          groupA: groups[0].group,
          groupB: groups[1].group,
          t: welch.t,
          df: welch.df,
          pRaw: welch.p,
          pAdj: welch.p,
          pAdjText: formatP(welch.p),
          meanDiff: welch.meanDiff,
          ci95: welch.ci95,
        },
      ],
      pValue: welch.p,
      pText: formatP(welch.p),
    };
  }

  const validForAnova = groups.filter((g) => g.n >= 2);
  if (validForAnova.length >= 3) {
    const anova = oneWayAnova(validForAnova.map((g) => g.values));
    const pairs: { a: BlotGroupSummary; b: BlotGroupSummary; res: TTestResult }[] = [];
    for (let i = 0; i < validForAnova.length; i++) {
      for (let j = i + 1; j < validForAnova.length; j++) {
        pairs.push({
          a: validForAnova[i],
          b: validForAnova[j],
          res: safeWelch(validForAnova[i].values, validForAnova[j].values),
        });
      }
    }
    const rawPs = pairs.map((p) => (Number.isFinite(p.res.p) ? p.res.p : 1));
    const adjPs = holmCorrection(rawPs);
    const pairwise: PairwiseComparison[] = pairs.map((p, idx) => ({
      groupA: p.a.group,
      groupB: p.b.group,
      t: p.res.t,
      df: p.res.df,
      pRaw: p.res.p,
      pAdj: adjPs[idx],
      pAdjText: formatP(adjPs[idx]),
      meanDiff: p.res.meanDiff,
      ci95: p.res.ci95,
    }));

    return {
      kind: 'anova-holm',
      controlGroup,
      groups,
      anova,
      pairwise,
      pValue: anova.p,
      pText: formatP(anova.p),
    };
  }

  return {
    kind: 'insufficient',
    controlGroup,
    groups,
    pairwise: [],
    pValue: NaN,
    pText: 'P = n/a',
  };
}

/** Generate realistic 6-lane full-membrane chemiluminescent Western Blot (p-AKT vs β-Actin). */
export function createDemoBlotRgba(): { width: number; height: number; rgba: Uint8ClampedArray } {
  const width = 360;
  const height = 220;
  const rgba = new Uint8ClampedArray(width * height * 4);
  let s = 202612;
  const rng = () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };

  // Subtle off-white PVDF membrane background with slight edge gradient + grain (no saturated 255/0 pixels)
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const bg = 240 - Math.abs(y - height / 2) * 0.05 + (rng() - 0.5) * 8;
      const v = Math.max(2, Math.min(252, Math.round(bg)));
      const i = (y * width + x) * 4;
      rgba[i] = v;
      rgba[i + 1] = v;
      rgba[i + 2] = v;
      rgba[i + 3] = 255;
    }
  }

  const drawBand = (cx: number, cy: number, rx: number, ry: number, darkness: number) => {
    for (let y = Math.max(0, Math.floor(cy - ry * 3)); y < Math.min(height, Math.ceil(cy + ry * 3)); y++) {
      for (let x = Math.max(0, Math.floor(cx - rx * 2.5)); x < Math.min(width, Math.ceil(cx + rx * 2.5)); x++) {
        const dx = (x - cx) / rx;
        const dy = (y - cy) / ry;
        const w = Math.exp(-Math.pow(dx * dx, 1.8) * 0.9 - dy * dy * 1.4);
        const i = (y * width + x) * 4;
        const next = Math.max(12, Math.round(rgba[i] - w * darkness));
        rgba[i] = next;
        rgba[i + 1] = next;
        rgba[i + 2] = next;
      }
    }
  };

  // MW Ladder in Lane 0 (x = 34): 75 kDa, 60 kDa, 50 kDa, 37 kDa
  [44, 72, 108, 158].forEach((y, idx) => drawBand(34, y, 10, 3.0, idx === 1 ? 150 : 120));

  // 6 experimental lanes (3 Vehicle, 3 Drug-Treated)
  const laneXs = [88, 134, 180, 226, 272, 318];
  const pAktDark = [192, 178, 204, 62, 54, 48];
  const actinDark = [196, 188, 201, 194, 198, 186];

  laneXs.forEach((lx, idx) => {
    const smile = Math.sin((idx / 5) * Math.PI) * 2.2;
    drawBand(lx, 74 + smile, 16, 5.2, pAktDark[idx]);
    drawBand(lx, 152 + smile, 17, 5.5, actinDark[idx]);
  });

  return { width, height, rgba };
}

/**
 * Generate a realistic 9-lane (3 groups × n = 3) two-channel fluorescent multiplex blot
 * (800 nm Target p-AKT + 700 nm Total Protein stain, bright-on-dark 16-bit native dynamic range).
 */
export function createDemoMultiplexBlot(): BlotSourceInput & {
  defaultLaneMetadata: { label: string; group: string }[];
} {
  const width = 420;
  const height = 220;
  const n = width * height;
  const raw700 = new Float32Array(n); // 700 nm Total Protein (Magenta)
  const raw800 = new Float32Array(n); // 800 nm Target p-AKT (Cyan)
  let s = 778899;
  const rng = () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };

  // Realistic uneven low-intensity fluorescent membrane background (16-bit, ~800-2200 ADU)
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const idx = y * width + x;
      const grad = 900 + (x / width) * 650 + (y / height) * 500;
      raw700[idx] = Math.round(grad + rng() * 350);
      raw800[idx] = Math.round(grad * 0.75 + rng() * 280);
    }
  }

  const addBand = (buf: Float32Array, cx: number, cy: number, rx: number, ry: number, amp: number) => {
    for (let y = Math.max(0, Math.floor(cy - ry * 3)); y < Math.min(height, Math.ceil(cy + ry * 3)); y++) {
      for (let x = Math.max(0, Math.floor(cx - rx * 2.4)); x < Math.min(width, Math.ceil(cx + rx * 2.4)); x++) {
        const dx = (x - cx) / rx;
        const dy = (y - cy) / ry;
        const w = Math.exp(-Math.pow(dx * dx, 1.8) * 0.9 - dy * dy * 1.4);
        const idx = y * width + x;
        buf[idx] = Math.min(64000, buf[idx] + w * amp);
      }
    }
  };

  // MW Ladder in Lane 0 (x = 28) visible in 700 nm channel
  [36, 70, 108, 152, 188].forEach((y, idx) => addBand(raw700, 28, y, 8, 2.8, idx === 1 ? 36000 : 28000));

  // 9 experimental lanes across 3 groups: Vehicle (3), 1 µM (3), 10 µM (3)
  const laneXs = [74, 112, 150, 188, 226, 264, 302, 340, 378];
  const loadingScale = [1.02, 0.95, 1.04, 0.98, 1.06, 0.94, 1.01, 0.97, 1.03];
  const targetSignal = [44000, 41500, 46200, 24500, 27000, 22400, 9200, 7800, 10400];

  laneXs.forEach((lx, idx) => {
    const smile = Math.sin((idx / 8) * Math.PI) * 2.5;
    // 800 nm Target band at y ~ 72 (60 kDa)
    addBand(raw800, lx, 72 + smile, 13, 5.0, targetSignal[idx] * loadingScale[idx]);

    // 700 nm Total Protein lane smear + multiple endogenous housekeeping bands across full lane
    const tpRows = [34, 54, 76, 98, 122, 150, 174, 192];
    const tpAmps = [14000, 19000, 15000, 22000, 18000, 34000, 21000, 13000];
    tpRows.forEach((ry, k) => {
      addBand(raw700, lx, ry + smile, 13.5, k === 5 ? 5.2 : 4.2, tpAmps[k] * loadingScale[idx]);
    });
  });

  const rgba = renderMultiplexRgba(raw700, raw800, width, height, 65535);
  const defaultLaneMetadata = [
    { label: 'Veh 1', group: 'Vehicle' },
    { label: 'Veh 2', group: 'Vehicle' },
    { label: 'Veh 3', group: 'Vehicle' },
    { label: '1µM 1', group: '1 µM' },
    { label: '1µM 2', group: '1 µM' },
    { label: '1µM 3', group: '1 µM' },
    { label: '10µM 1', group: '10 µM' },
    { label: '10µM 2', group: '10 µM' },
    { label: '10µM 3', group: '10 µM' },
  ];

  return {
    name: 'Odyssey_700nm_TotalProt_800nm_pAKT_16bit.ome.tif',
    width,
    height,
    rgba,
    raw700,
    raw800,
    bitDepth: 16,
    maxVal: 65535,
    assayMode: 'multiplex',
    channelLabels: ['700 nm Total Protein', '800 nm p-AKT'],
    defaultLaneMetadata,
  };
}

/** Render a colorblind-safe 700 nm (Magenta) + 800 nm (Cyan) composite RGBA image. */
export function renderMultiplexRgba(
  ch700: Float32Array,
  ch800: Float32Array,
  width: number,
  height: number,
  maxVal = 65535,
): Uint8ClampedArray {
  const n = width * height;
  let hi7 = 1;
  let hi8 = 1;
  for (let i = 0; i < n; i++) {
    if (ch700[i] > hi7) hi7 = ch700[i];
    if (ch800[i] > hi8) hi8 = ch800[i];
  }
  const scale7 = 255 / Math.min(maxVal, Math.max(1, hi7 * 1.05));
  const scale8 = 255 / Math.min(maxVal, Math.max(1, hi8 * 1.05));

  const rgba = new Uint8ClampedArray(n * 4);
  for (let i = 0; i < n; i++) {
    const v7 = Math.min(255, Math.round(ch700[i] * scale7)); // 700 nm -> Magenta
    const v8 = Math.min(255, Math.round(ch800[i] * scale8)); // 800 nm -> Cyan
    const r = Math.min(255, v7 + Math.round(v8 * 0.1));
    const g = Math.min(255, Math.round(v7 * 0.22) + Math.round(v8 * 0.88));
    const b = Math.min(255, Math.round(v7 * 0.78) + v8);
    const o = i * 4;
    rgba[o] = r;
    rgba[o + 1] = g;
    rgba[o + 2] = b;
    rgba[o + 3] = 255;
  }
  return rgba;
}

/** Render a single fluorescent channel into a pseudo-color RGBA (cyan for 800 nm, magenta for 700 nm). */
function renderSingleChannelBlotRgba(
  ch: Float32Array,
  width: number,
  height: number,
  lut: 'cyan' | 'magenta',
  maxVal = 65535,
): Uint8ClampedArray {
  const n = width * height;
  let hi = 1;
  for (let i = 0; i < n; i++) if (ch[i] > hi) hi = ch[i];
  const scale = 255 / Math.min(maxVal, Math.max(1, hi * 1.05));
  const rgba = new Uint8ClampedArray(n * 4);
  for (let i = 0; i < n; i++) {
    const v = Math.min(255, Math.round(ch[i] * scale));
    const o = i * 4;
    if (lut === 'cyan') {
      rgba[o] = Math.round(v * 0.12);
      rgba[o + 1] = Math.round(v * 0.88);
      rgba[o + 2] = v;
    } else {
      rgba[o] = v;
      rgba[o + 1] = Math.round(v * 0.22);
      rgba[o + 2] = Math.round(v * 0.78);
    }
    rgba[o + 3] = 255;
  }
  return rgba;
}

/**
 * Quantify Western blot densitometry (single-channel chemiluminescent OR two-channel 700/800 nm multiplex).
 * Backwards-compatible signature: the 5th–7th positional arguments accept legacy `(targetBandYFrac, houseBandYFrac, laneCount)`
 * OR an options object `BlotAnalyzeOptions`.
 */
export function analyzeBlotMembrane(
  name: string,
  width: number,
  height: number,
  rgba: Uint8ClampedArray,
  targetBandYFracOrOpts: number | BlotAnalyzeOptions = {},
  legacyHouseBandYFrac?: number,
  legacyLaneCount?: number,
): BlotAnalysis {
  const opts: BlotAnalyzeOptions =
    typeof targetBandYFracOrOpts === 'number'
      ? {
          targetBandYFrac: targetBandYFracOrOpts,
          houseBandYFrac: legacyHouseBandYFrac,
          laneCountOverride: legacyLaneCount ?? null,
        }
      : targetBandYFracOrOpts;

  const assayMode: BlotAssayMode = opts.assayMode ?? (opts.raw700 && opts.raw800 ? 'multiplex' : 'chemi');
  const bitDepth: 8 | 16 = opts.bitDepth ?? 8;
  const maxVal = opts.maxVal ?? (bitDepth === 16 ? 65535 : 255);
  const backgroundMethod: BackgroundMethod = opts.backgroundMethod ?? 'rolling-ball';
  const rollingBallRadius = Math.max(4, Math.min(120, Math.round(opts.rollingBallRadius ?? 32)));
  const multiplexNormMode: MultiplexNormMode = opts.multiplexNormMode ?? 'total-protein';

  // Extract raw channels
  let rawTarget: Float32Array;
  let rawHouse: Float32Array;
  let polarity: BlotPolarity;

  if (assayMode === 'multiplex') {
    if (opts.raw700 && opts.raw800) {
      rawHouse = opts.raw700;
      rawTarget = opts.raw800;
    } else {
      // Split RGB upload: R -> 700 nm, G -> 800 nm
      const n = width * height;
      rawHouse = new Float32Array(n);
      rawTarget = new Float32Array(n);
      for (let i = 0; i < n; i++) {
        rawHouse[i] = rgba[i * 4];
        rawTarget[i] = rgba[i * 4 + 1];
      }
    }
    polarity = opts.polarity && opts.polarity !== 'auto' ? opts.polarity : 'bright-on-dark';
  } else {
    rawTarget = opts.rawGray ?? rgbaToGrayFloat(rgba, width, height);
    rawHouse = rawTarget;
    polarity = opts.polarity && opts.polarity !== 'auto' ? opts.polarity : inferBlotPolarity(rawTarget, maxVal);
  }

  // Positive signal surfaces (higher = stronger protein)
  const posTarget = toPositiveSignal(rawTarget, polarity, maxVal);
  const posHouse = rawHouse === rawTarget ? posTarget : toPositiveSignal(rawHouse, polarity, maxVal);

  // Background subtraction
  let cleanTarget: Float32Array;
  let cleanHouse: Float32Array;

  if (backgroundMethod === 'rolling-ball') {
    cleanTarget = rollingBallBackground(posTarget, width, height, rollingBallRadius, maxVal).subtracted;
    cleanHouse =
      posHouse === posTarget
        ? cleanTarget
        : rollingBallBackground(posHouse, width, height, rollingBallRadius, maxVal).subtracted;
  } else {
    cleanTarget = posTarget;
    cleanHouse = posHouse;
  }

  // Combined signal for automatic lane detection (in multiplex, 700 nm total protein gives rock-solid lanes)
  const laneDetectSig = new Float32Array(width * height);
  if (assayMode === 'multiplex') {
    for (let i = 0; i < laneDetectSig.length; i++) laneDetectSig[i] = cleanHouse[i] * 0.7 + cleanTarget[i] * 0.3;
  } else {
    laneDetectSig.set(cleanTarget);
  }

  const autoLanes = detectBlotLanes(laneDetectSig, width, height, {
    laneCountOverride: opts.laneCountOverride,
    excludeLeftLadder: opts.excludeLeftLadder ?? true,
    laneMetadata: opts.laneMetadata,
  });

  const laneRois: LaneRoi[] =
    opts.customLanes && opts.customLanes.length > 0
      ? opts.customLanes.map((l, idx) => ({
          ...l,
          lane: idx + 1,
          x0: Math.max(0, Math.min(width - 4, Math.round(l.x0))),
          x1: Math.max(Math.round(l.x0) + 4, Math.min(width, Math.round(l.x1))),
          centerX: Math.round((l.x0 + l.x1) / 2),
        }))
      : autoLanes.lanes;

  // Automatic band detection (or user custom band ROIs)
  const autoBands = detectBlotBands(cleanTarget, cleanHouse, width, height, laneRois, {
    targetYHintFrac: opts.targetBandYFrac,
    houseYHintFrac: opts.houseBandYFrac,
    sameChannel: assayMode === 'chemi',
  });

  const targetBands: BandRoi[] =
    opts.customTargetBands && opts.customTargetBands.length === laneRois.length
      ? opts.customTargetBands
      : autoBands.targetBands;

  let houseBands: BandRoi[];
  if (assayMode === 'multiplex' && multiplexNormMode === 'total-protein' && !opts.customHouseBands) {
    const tpY0 = Math.round(height * 0.12);
    const tpY1 = Math.round(height * 0.90);
    houseBands = laneRois.map((_, idx) => ({
      laneIndex: idx,
      y0: tpY0,
      y1: tpY1,
      yCenter: Math.round((tpY0 + tpY1) / 2),
    }));
  } else if (opts.customHouseBands && opts.customHouseBands.length === laneRois.length) {
    houseBands = opts.customHouseBands;
  } else {
    houseBands = autoBands.houseBands;
  }

  // Integrate optical density per lane & band
  const measureIod = (sig: Float32Array, x0: number, x1: number, y0: number, y1: number): number => {
    const cx0 = Math.max(0, Math.min(width - 1, Math.round(x0)));
    const cx1 = Math.max(cx0 + 1, Math.min(width, Math.round(x1)));
    const cy0 = Math.max(0, Math.min(height - 1, Math.round(y0)));
    const cy1 = Math.max(cy0, Math.min(height - 1, Math.round(y1)));

    if (backgroundMethod === 'rolling-ball') {
      let sum = 0;
      for (let y = cy0; y <= cy1; y++) {
        const row = y * width;
        for (let x = cx0; x < cx1; x++) sum += sig[row + x];
      }
      return Math.max(1, sum);
    }

    // Local-edge background subtraction: estimate local membrane baseline from top & bottom box borders
    let bgSum = 0;
    let bgCnt = 0;
    for (let x = cx0; x < cx1; x++) {
      bgSum += sig[cy0 * width + x] + sig[cy1 * width + x];
      bgCnt += 2;
    }
    const localBg = bgCnt > 0 ? bgSum / bgCnt : 0;
    let iod = 0;
    for (let y = cy0; y <= cy1; y++) {
      const row = y * width;
      for (let x = cx0; x < cx1; x++) {
        iod += Math.max(0, sig[row + x] - localBg);
      }
    }
    return Math.max(1, iod);
  };

  // Detect pixel saturation
  const rawChannels = rawHouse === rawTarget ? [rawTarget] : [rawTarget, rawHouse];
  const saturation = detectSaturation(rawChannels, width, height, bitDepth, polarity, laneRois, targetBands, houseBands);

  const countLaneSat = (x0: number, x1: number, tb: BandRoi, hb: BandRoi): number => {
    const maxThresh = maxVal - 0.5;
    let cnt = 0;
    const boxes = [tb, hb];
    for (const b of boxes) {
      for (let y = Math.max(0, b.y0); y <= Math.min(height - 1, b.y1); y++) {
        const row = y * width;
        for (let x = Math.max(0, x0); x < Math.min(width, x1); x++) {
          for (let c = 0; c < rawChannels.length; c++) {
            const v = rawChannels[c][row + x];
            if (v >= maxThresh || (polarity === 'dark-on-light' && v <= 0.5)) {
              cnt++;
              break;
            }
          }
        }
      }
    }
    return cnt;
  };

  const rawLanes = laneRois.map((l, idx) => {
    const tb = targetBands[idx];
    const hb = houseBands[idx];
    const targetIod = measureIod(cleanTarget, l.x0, l.x1, tb.y0, tb.y1);
    const housekeepingIod = measureIod(cleanHouse, l.x0, l.x1, hb.y0, hb.y1);
    return {
      lane: l.lane,
      label: l.label,
      group: l.group,
      x0: l.x0,
      x1: l.x1,
      targetY0: tb.y0,
      targetY1: tb.y1,
      houseY0: hb.y0,
      houseY1: hb.y1,
      targetIod,
      housekeepingIod,
      normalized: targetIod / Math.max(1e-6, housekeepingIod),
      foldChange: 1,
      saturatedPixels: countLaneSat(l.x0, l.x1, tb, hb),
    };
  });

  // Control group normalization
  const controlGroup =
    opts.controlGroup && rawLanes.some((l) => l.group === opts.controlGroup)
      ? opts.controlGroup
      : rawLanes[0]?.group ?? 'Vehicle';

  const ctrlVals = rawLanes.filter((l) => l.group === controlGroup).map((l) => l.normalized);
  const ctrlBase = ctrlVals.length > 0 ? ctrlVals.reduce((a, b) => a + b, 0) / ctrlVals.length : 1;

  const lanes: BlotLaneQuant[] = rawLanes.map((l) => ({
    ...l,
    foldChange: l.normalized / Math.max(1e-6, ctrlBase),
  }));

  // Exact statistics via src/lib/stats.ts
  const stats = computeBlotStatistics(lanes, controlGroup);
  const g0 = stats.groups[0];
  const g1 = stats.groups[1];

  // Crop strip coordinates spanning active lanes
  const cropX0 = Math.max(0, Math.min(...laneRois.map((l) => l.x0)) - 6);
  const cropX1 = Math.min(width, Math.max(...laneRois.map((l) => l.x1)) + 6);
  const cropW = Math.max(8, cropX1 - cropX0);

  const tMinY = Math.max(0, Math.min(...targetBands.map((b) => b.y0)) - 2);
  const tMaxY = Math.min(height - 1, Math.max(...targetBands.map((b) => b.y1)) + 2);
  const hMinY = Math.max(0, Math.min(...houseBands.map((b) => b.y0)) - 2);
  const hMaxY = Math.min(height - 1, Math.max(...houseBands.map((b) => b.y1)) + 2);

  let fullRgba = rgba;
  let targetStripRgba = rgba;
  let houseStripRgba = rgba;
  if (assayMode === 'multiplex') {
    fullRgba = renderMultiplexRgba(rawHouse, rawTarget, width, height, maxVal);
    targetStripRgba = renderSingleChannelBlotRgba(rawTarget, width, height, 'cyan', maxVal);
    houseStripRgba = renderSingleChannelBlotRgba(rawHouse, width, height, 'magenta', maxVal);
  }

  return {
    name,
    assayMode,
    polarity,
    backgroundMethod,
    rollingBallRadius,
    multiplexNormMode: assayMode === 'multiplex' ? multiplexNormMode : undefined,
    bitDepth,
    width,
    height,
    fullMembraneUrl: rgbaToDataUrlSafe(width, height, fullRgba),
    croppedTargetUrl: cropRgbaToUrl(width, height, targetStripRgba, cropX0, tMinY, cropW, tMaxY - tMinY + 1),
    croppedHousekeepingUrl: cropRgbaToUrl(width, height, houseStripRgba, cropX0, hMinY, cropW, hMaxY - hMinY + 1),
    ladderX: autoLanes.ladderX,
    laneRois,
    targetBands,
    houseBands,
    targetBandYFrac:
      targetBands.reduce((s, b) => s + b.yCenter, 0) / Math.max(1, targetBands.length) / Math.max(1, height),
    houseBandYFrac:
      houseBands.reduce((s, b) => s + b.yCenter, 0) / Math.max(1, houseBands.length) / Math.max(1, height),
    columnProfile: autoLanes.columnProfile,
    lanes,
    saturation,
    stats,
    ctrlMean: g0?.mean ?? 1,
    ctrlSd: g0?.sd ?? 0,
    treatMean: g1?.mean ?? 0,
    treatSd: g1?.sd ?? 0,
    pValue: stats.pValue,
  };
}
