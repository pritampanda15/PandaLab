/**
 * FluoroMap Multichannel Fluorescence Microscopy Engine
 *  - Multi-page Z-stack projection: Maximum Intensity (MIP), Mean Intensity, or single Z-slice
 *  - Per-channel min/max linear display stretch & power-law gamma LUT (visual display only;
 *    all quantification uses raw linear unstretched intensities per Nature / JCB guidelines)
 *  - Cell / nucleus segmentation on chosen channel: separable 2D Gaussian blur -> Otsu threshold
 *    -> exact Meijster/Felzenszwalb 2D Euclidean Distance Transform + marker-controlled Meyer
 *    watershed (or 8-connected components) -> minimum-area filter -> outlines & per-cell metrics
 *  - Exact Pearson's r and Manders' M1/M2 with Costes (2004) automatic orthogonal-regression
 *    thresholding or Otsu thresholding, optionally restricted strictly to segmented cells
 */
import { rgbaToDataUrlSafe } from './blotEngine';

export type ZProjectionMode = 'mip' | 'mean' | 'slice';
export type ColocThresholdMethod = 'costes' | 'otsu' | 'manual';
export type SegChannelChoice = 0 | 1 | 2 | 'merged';

export interface ChannelDisplaySettings {
  /** Lower display bound in normalized [0, 1] range */
  min: number;
  /** Upper display bound in normalized [0, 1] range */
  max: number;
  /** Gamma power law (y = u^gamma; 1.0 = linear, <1 brightens midtones, >1 darkens) */
  gamma: number;
  visible: boolean;
}

export const DEFAULT_CHANNEL_DISPLAY: [ChannelDisplaySettings, ChannelDisplaySettings, ChannelDisplaySettings] = [
  { min: 0.02, max: 0.95, gamma: 1.0, visible: true },
  { min: 0.02, max: 0.95, gamma: 1.0, visible: true },
  { min: 0.02, max: 0.95, gamma: 1.0, visible: true },
];

export interface FluoroStack {
  name: string;
  width: number;
  height: number;
  sizeZ: number;
  sizeC: number;
  bitDepth: 8 | 16;
  maxVal: number;
  channelNames: [string, string, string];
  physicalSizeXUm?: number;
  physicalSizeYUm?: number;
  physicalSizeZUm?: number;
  /** channels[c][z] is Float32Array(width * height) of native intensities */
  channels: Float32Array[][];
  metadataSource: 'ome-xml' | 'imagej' | 'tiff-tags' | 'demo' | 'none';
}

export interface SegmentationOptions {
  enabled: boolean;
  channel: SegChannelChoice;
  blurSigma: number;
  thresholdScale: number;
  useWatershed: boolean;
  minAreaUm2: number;
  showOutlines: boolean;
}

export const DEFAULT_SEGMENTATION_OPTIONS: SegmentationOptions = {
  enabled: true,
  channel: 2, // DAPI nuclei by default
  blurSigma: 1.6,
  thresholdScale: 1.0,
  useWatershed: true,
  minAreaUm2: 12,
  showOutlines: true,
};

export interface SegmentedCell {
  id: number;
  areaPx: number;
  areaUm2: number;
  perimeterPx: number;
  circularity: number;
  centroidX: number;
  centroidY: number;
  meanCh1: number;
  meanCh2: number;
  meanCh3: number;
}

export interface SegmentationResult {
  enabled: boolean;
  channel: SegChannelChoice;
  otsuThreshold: number;
  appliedThreshold: number;
  cellCount: number;
  cells: SegmentedCell[];
  /** Label map: 0 = background, 1..cellCount = cell ID */
  labels: Int32Array;
  /** 1 on 4-connected boundary pixels of surviving segmented cells */
  outlineMask: Uint8Array;
}

export interface ColocalizationResult {
  method: ColocThresholdMethod;
  withinCellsOnly: boolean;
  pixelCount: number;
  pearsonR: number;
  mandersM1: number;
  mandersM2: number;
  threshold1: number;
  threshold2: number;
  costesSlope?: number;
  costesIntercept?: number;
  costesConverged?: boolean;
  scatterPts: { x: number; y: number }[];
}

export interface FluoroAnalysisOptions {
  zMode?: ZProjectionMode;
  zSlice?: number;
  umPerPx?: number;
  channelDisplay?: [ChannelDisplaySettings, ChannelDisplaySettings, ChannelDisplaySettings];
  segmentation?: SegmentationOptions;
  colocMethod?: ColocThresholdMethod;
  withinCellsOnly?: boolean;
  manualThreshold?: number;
  /** Legacy uniform gain multiplier */
  gain?: number;
}

export interface FluoroAnalysis {
  name: string;
  width: number;
  height: number;
  sizeZ: number;
  sizeC: number;
  zMode: ZProjectionMode;
  zSlice: number;
  bitDepth: 8 | 16;
  maxVal: number;
  umPerPx: number;
  channelNames: [string, string, string];
  metadataSource: FluoroStack['metadataSource'];
  ch1Url: string;
  ch2Url: string;
  ch3Url: string;
  mergeUrl: string;
  pearsonR: number;
  mandersM1: number;
  mandersM2: number;
  scatterPts: { x: number; y: number }[];
  coloc: ColocalizationResult;
  segmentation: SegmentationResult;
  saturatedCounts: [number, number, number];
}

// ── 2D Separable Gaussian Blur ───────────────────────────────────────────────
export function gaussianBlur2D(data: Float32Array, width: number, height: number, sigma: number): Float32Array {
  const n = width * height;
  if (sigma <= 0.2) return new Float32Array(data);

  const radius = Math.max(1, Math.min(25, Math.ceil(sigma * 3)));
  const kernel = new Float32Array(radius * 2 + 1);
  let kSum = 0;
  for (let k = -radius; k <= radius; k++) {
    const v = Math.exp(-(k * k) / (2 * sigma * sigma));
    kernel[k + radius] = v;
    kSum += v;
  }
  for (let i = 0; i < kernel.length; i++) kernel[i] /= kSum;

  const temp = new Float32Array(n);
  // Horizontal pass
  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      let acc = 0;
      for (let k = -radius; k <= radius; k++) {
        const nx = Math.max(0, Math.min(width - 1, x + k));
        acc += data[row + nx] * kernel[k + radius];
      }
      temp[row + x] = acc;
    }
  }

  // Vertical pass
  const out = new Float32Array(n);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      let acc = 0;
      for (let k = -radius; k <= radius; k++) {
        const ny = Math.max(0, Math.min(height - 1, y + k));
        acc += temp[ny * width + x] * kernel[k + radius];
      }
      out[y * width + x] = acc;
    }
  }
  return out;
}

// ── Otsu's Global Automatic Threshold (Otsu 1979, IEEE Trans. SMC 9(1):62–66) ─
export function otsuThreshold(data: Float32Array, mask?: Int32Array | Uint8Array): number {
  let minV = Infinity;
  let maxV = -Infinity;
  let count = 0;
  for (let i = 0; i < data.length; i++) {
    if (mask && mask[i] <= 0) continue;
    const v = data[i];
    if (v < minV) minV = v;
    if (v > maxV) maxV = v;
    count++;
  }
  if (count === 0 || maxV - minV < 1e-6) return minV === Infinity ? 0 : minV;

  const bins = 256;
  const hist = new Float64Array(bins);
  const invSpan = (bins - 1) / (maxV - minV);
  for (let i = 0; i < data.length; i++) {
    if (mask && mask[i] <= 0) continue;
    const b = Math.max(0, Math.min(bins - 1, Math.round((data[i] - minV) * invSpan)));
    hist[b]++;
  }

  let totalMean = 0;
  for (let b = 0; b < bins; b++) totalMean += b * (hist[b] / count);

  let w0 = 0;
  let sum0 = 0;
  let bestVar = -1;
  let bestBin = 0;

  for (let b = 0; b < bins - 1; b++) {
    const p = hist[b] / count;
    w0 += p;
    if (w0 <= 1e-12) continue;
    const w1 = 1 - w0;
    if (w1 <= 1e-12) break;
    sum0 += b * p;
    const m0 = sum0 / w0;
    const m1 = (totalMean - sum0) / w1;
    const betweenVar = w0 * w1 * (m0 - m1) * (m0 - m1);
    if (betweenVar > bestVar) {
      bestVar = betweenVar;
      bestBin = b;
    }
  }

  return minV + ((bestBin + 0.5) / (bins - 1)) * (maxV - minV);
}

// ── Exact O(W*H) 2D Euclidean Distance Transform (Felzenszwalb & Huttenlocher 2012) ─
function edt1D(f: Float32Array, len: number, d: Float32Array, v: Int32Array, z: Float32Array) {
  let k = 0;
  v[0] = 0;
  z[0] = -Infinity;
  z[1] = Infinity;
  for (let q = 1; q < len; q++) {
    let s = ((f[q] + q * q) - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
    while (k > 0 && s <= z[k]) {
      k--;
      s = ((f[q] + q * q) - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
    }
    k++;
    v[k] = q;
    z[k] = s;
    z[k + 1] = Infinity;
  }
  k = 0;
  for (let q = 0; q < len; q++) {
    while (z[k + 1] < q) k++;
    const dx = q - v[k];
    d[q] = dx * dx + f[v[k]];
  }
}

export function euclideanDistanceTransform2D(fgMask: Uint8Array, width: number, height: number): Float32Array {
  const n = width * height;
  const INF = 1e12;
  const g = new Float32Array(n);
  const maxDim = Math.max(width, height);
  const fBuf = new Float32Array(maxDim);
  const dBuf = new Float32Array(maxDim);
  const vBuf = new Int32Array(maxDim);
  const zBuf = new Float32Array(maxDim + 1);

  // Column pass
  for (let x = 0; x < width; x++) {
    for (let y = 0; y < height; y++) {
      fBuf[y] = fgMask[y * width + x] ? INF : 0;
    }
    edt1D(fBuf, height, dBuf, vBuf, zBuf);
    for (let y = 0; y < height; y++) g[y * width + x] = dBuf[y];
  }

  // Row pass
  const out = new Float32Array(n);
  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) fBuf[x] = g[row + x];
    edt1D(fBuf, width, dBuf, vBuf, zBuf);
    for (let x = 0; x < width; x++) out[row + x] = fgMask[row + x] ? Math.sqrt(dBuf[x]) : 0;
  }
  return out;
}

// ── 8-Connected Components Labeling (Two-pass Union-Find) ────────────────────
export function connectedComponents2D(fgMask: Uint8Array, width: number, height: number): { labels: Int32Array; count: number } {
  const n = width * height;
  const labels = new Int32Array(n);
  const parent: number[] = [0];

  const find = (a: number): number => {
    let r = a;
    while (parent[r] !== r) r = parent[r];
    let cur = a;
    while (parent[cur] !== r) {
      const nxt = parent[cur];
      parent[cur] = r;
      cur = nxt;
    }
    return r;
  };

  const union = (a: number, b: number) => {
    const ra = find(a);
    const rb = find(b);
    if (ra !== rb) {
      if (ra < rb) parent[rb] = ra;
      else parent[ra] = rb;
    }
  };

  let nextId = 1;
  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const idx = row + x;
      if (!fgMask[idx]) continue;
      const nbrs: number[] = [];
      if (x > 0 && labels[idx - 1] > 0) nbrs.push(labels[idx - 1]);
      if (y > 0) {
        if (x > 0 && labels[idx - width - 1] > 0) nbrs.push(labels[idx - width - 1]);
        if (labels[idx - width] > 0) nbrs.push(labels[idx - width]);
        if (x < width - 1 && labels[idx - width + 1] > 0) nbrs.push(labels[idx - width + 1]);
      }
      if (nbrs.length === 0) {
        labels[idx] = nextId;
        parent.push(nextId);
        nextId++;
      } else {
        let minL = nbrs[0];
        for (let k = 1; k < nbrs.length; k++) if (nbrs[k] < minL) minL = nbrs[k];
        labels[idx] = minL;
        for (let k = 0; k < nbrs.length; k++) union(minL, nbrs[k]);
      }
    }
  }

  const remap = new Int32Array(nextId);
  let count = 0;
  for (let i = 0; i < n; i++) {
    if (labels[i] > 0) {
      const r = find(labels[i]);
      if (remap[r] === 0) remap[r] = ++count;
      labels[i] = remap[r];
    }
  }
  return { labels, count };
}

/**
 * Marker-controlled Meyer watershed on smoothed Euclidean Distance Transform (-EDT)
 * to separate touching nuclei/cells. Uses a 256-level bucketed priority queue (O(W*H)).
 */
export function watershedSplit(
  fgMask: Uint8Array,
  width: number,
  height: number,
  minPeakDist = 8,
): { labels: Int32Array; count: number } {
  const n = width * height;
  const edt = euclideanDistanceTransform2D(fgMask, width, height);
  const smoothEdt = gaussianBlur2D(edt, width, height, 1.4);

  let maxEdt = 0;
  for (let i = 0; i < n; i++) if (smoothEdt[i] > maxEdt) maxEdt = smoothEdt[i];
  if (maxEdt < 1.5) return connectedComponents2D(fgMask, width, height);

  // Detect local maxima of smoothed EDT as watershed markers
  const peaks: { x: number; y: number; val: number }[] = [];
  const minPeakVal = Math.max(2.0, minPeakDist * 0.25);
  for (let y = 1; y < height - 1; y++) {
    const row = y * width;
    for (let x = 1; x < width - 1; x++) {
      const idx = row + x;
      if (!fgMask[idx]) continue;
      const v = smoothEdt[idx];
      if (v < minPeakVal) continue;
      let isMax = true;
      for (let dy = -1; dy <= 1 && isMax; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          if (dx === 0 && dy === 0) continue;
          if (smoothEdt[(y + dy) * width + (x + dx)] > v) {
            isMax = false;
            break;
          }
        }
      }
      if (isMax) peaks.push({ x, y, val: v });
    }
  }

  // Non-maximum suppression enforcing minimum inter-seed distance
  peaks.sort((a, b) => b.val - a.val);
  const seeds: { x: number; y: number; val: number }[] = [];
  const minD2 = minPeakDist * minPeakDist;
  for (const p of peaks) {
    if (seeds.every((s) => (s.x - p.x) * (s.x - p.x) + (s.y - p.y) * (s.y - p.y) >= minD2)) {
      seeds.push(p);
    }
  }

  if (seeds.length === 0) return connectedComponents2D(fgMask, width, height);

  // Bucketed priority queue (level 255 = highest EDT, flooded first)
  const LEVELS = 256;
  const buckets: number[][] = Array.from({ length: LEVELS }, () => []);
  const labels = new Int32Array(n);
  const inQueue = new Uint8Array(n);

  const toLevel = (val: number) => Math.max(0, Math.min(LEVELS - 1, Math.round((val / maxEdt) * (LEVELS - 1))));

  seeds.forEach((s, idx) => {
    const id = idx + 1;
    const pIdx = s.y * width + s.x;
    labels[pIdx] = id;
    inQueue[pIdx] = 1;
    buckets[toLevel(smoothEdt[pIdx])].push(pIdx);
  });

  const dirs = [-1, 1, -width, width];
  for (let lvl = LEVELS - 1; lvl >= 0; lvl--) {
    const q = buckets[lvl];
    let head = 0;
    while (head < q.length) {
      const cur = q[head++];
      const curLabel = labels[cur];
      const cx = cur % width;
      const cy = Math.floor(cur / width);

      for (let d = 0; d < 4; d++) {
        if (d === 0 && cx === 0) continue;
        if (d === 1 && cx === width - 1) continue;
        if (d === 2 && cy === 0) continue;
        if (d === 3 && cy === height - 1) continue;
        const nb = cur + dirs[d];
        if (!fgMask[nb] || inQueue[nb]) continue;
        labels[nb] = curLabel;
        inQueue[nb] = 1;
        const nLvl = Math.min(lvl, toLevel(smoothEdt[nb]));
        buckets[nLvl].push(nb);
      }
    }
  }

  // Label any small foreground islands that lacked an EDT seed via connected components
  let maxId = seeds.length;
  const unseeded = new Uint8Array(n);
  let hasUnseeded = false;
  for (let i = 0; i < n; i++) {
    if (fgMask[i] && labels[i] === 0) {
      unseeded[i] = 1;
      hasUnseeded = true;
    }
  }
  if (hasUnseeded) {
    const extra = connectedComponents2D(unseeded, width, height);
    for (let i = 0; i < n; i++) {
      if (extra.labels[i] > 0) labels[i] = maxId + extra.labels[i];
    }
    maxId += extra.count;
  }

  return { labels, count: maxId };
}

/**
 * Full Cell / Nucleus Segmentation Pipeline:
 *  Gaussian blur -> Otsu threshold -> Watershed / Connected Components -> Min-area filter -> Outlines & Per-Cell Table.
 */
export function segmentCells(
  ch1: Float32Array,
  ch2: Float32Array,
  ch3: Float32Array,
  width: number,
  height: number,
  umPerPx: number,
  options: SegmentationOptions,
): SegmentationResult {
  const n = width * height;
  if (!options.enabled) {
    return {
      enabled: false,
      channel: options.channel,
      otsuThreshold: 0,
      appliedThreshold: 0,
      cellCount: 0,
      cells: [],
      labels: new Int32Array(n),
      outlineMask: new Uint8Array(n),
    };
  }

  // Select source channel for segmentation
  let src: Float32Array;
  if (options.channel === 0) src = ch1;
  else if (options.channel === 1) src = ch2;
  else if (options.channel === 2) src = ch3;
  else {
    // 'merged': combined normalized cell body signal
    src = new Float32Array(n);
    const normMax = (a: Float32Array) => {
      let m = 1;
      for (let i = 0; i < a.length; i++) if (a[i] > m) m = a[i];
      return m;
    };
    const m1 = normMax(ch1);
    const m2 = normMax(ch2);
    const m3 = normMax(ch3);
    for (let i = 0; i < n; i++) {
      src[i] = ch1[i] / m1 + ch2[i] / m2 + ch3[i] / m3;
    }
  }

  const blurred = gaussianBlur2D(src, width, height, Math.max(0.3, options.blurSigma));
  const otsu = otsuThreshold(blurred);
  const appliedThreshold = otsu * Math.max(0.3, Math.min(2.5, options.thresholdScale));

  const fgMask = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    if (blurred[i] >= appliedThreshold && appliedThreshold > 1e-6) fgMask[i] = 1;
  }

  const pxAreaUm2 = Math.max(1e-6, umPerPx * umPerPx);
  const minAreaPx = Math.max(4, Math.round(options.minAreaUm2 / pxAreaUm2));
  const minPeakDist = Math.max(5, Math.round(Math.sqrt(minAreaPx / Math.PI) * 0.9));

  const rawSeg = options.useWatershed
    ? watershedSplit(fgMask, width, height, minPeakDist)
    : connectedComponents2D(fgMask, width, height);

  // Accumulate per-label area and filter by minAreaPx
  const areas = new Int32Array(rawSeg.count + 1);
  for (let i = 0; i < n; i++) {
    const l = rawSeg.labels[i];
    if (l > 0) areas[l]++;
  }

  const remap = new Int32Array(rawSeg.count + 1);
  let cellCount = 0;
  for (let l = 1; l <= rawSeg.count; l++) {
    if (areas[l] >= minAreaPx) {
      remap[l] = ++cellCount;
    }
  }

  const labels = new Int32Array(n);
  const sumX = new Float64Array(cellCount + 1);
  const sumY = new Float64Array(cellCount + 1);
  const sumC1 = new Float64Array(cellCount + 1);
  const sumC2 = new Float64Array(cellCount + 1);
  const sumC3 = new Float64Array(cellCount + 1);
  const finalArea = new Int32Array(cellCount + 1);
  const perim = new Int32Array(cellCount + 1);

  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const idx = row + x;
      const newL = remap[rawSeg.labels[idx]];
      if (newL > 0) {
        labels[idx] = newL;
        finalArea[newL]++;
        sumX[newL] += x;
        sumY[newL] += y;
        sumC1[newL] += ch1[idx];
        sumC2[newL] += ch2[idx];
        sumC3[newL] += ch3[idx];
      }
    }
  }

  // Compute crisp 4-connected outline mask & perimeter
  const outlineMask = new Uint8Array(n);
  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const idx = row + x;
      const l = labels[idx];
      if (l === 0) continue;
      const isEdge =
        x === 0 ||
        x === width - 1 ||
        y === 0 ||
        y === height - 1 ||
        labels[idx - 1] !== l ||
        labels[idx + 1] !== l ||
        labels[idx - width] !== l ||
        labels[idx + width] !== l;
      if (isEdge) {
        outlineMask[idx] = 1;
        perim[l]++;
      }
    }
  }

  const cells: SegmentedCell[] = [];
  for (let id = 1; id <= cellCount; id++) {
    const a = finalArea[id];
    const p = Math.max(1, perim[id]);
    cells.push({
      id,
      areaPx: a,
      areaUm2: a * pxAreaUm2,
      perimeterPx: p,
      circularity: Math.min(1, (4 * Math.PI * a) / (p * p)),
      centroidX: sumX[id] / a,
      centroidY: sumY[id] / a,
      meanCh1: sumC1[id] / a,
      meanCh2: sumC2[id] / a,
      meanCh3: sumC3[id] / a,
    });
  }

  // Sort cells top-to-bottom, left-to-right for deterministic reproducible numbering
  cells.sort((a, b) => Math.floor(a.centroidY / 20) - Math.floor(b.centroidY / 20) || a.centroidX - b.centroidX);
  cells.forEach((c, idx) => {
    c.id = idx + 1;
  });

  return {
    enabled: true,
    channel: options.channel,
    otsuThreshold: otsu,
    appliedThreshold,
    cellCount,
    cells,
    labels,
    outlineMask,
  };
}

// ── Costes (2004) Automatic Thresholds & Exact Pearson / Manders Colocalization ─
function pearsonFromArrays(xs: Float32Array, ys: Float32Array, indices: Int32Array, len: number): number {
  if (len < 3) return 0;
  let sx = 0;
  let sy = 0;
  for (let k = 0; k < len; k++) {
    const i = indices[k];
    sx += xs[i];
    sy += ys[i];
  }
  const mx = sx / len;
  const my = sy / len;
  let cov = 0;
  let vx = 0;
  let vy = 0;
  for (let k = 0; k < len; k++) {
    const i = indices[k];
    const dx = xs[i] - mx;
    const dy = ys[i] - my;
    cov += dx * dy;
    vx += dx * dx;
    vy += dy * dy;
  }
  return vx > 1e-12 && vy > 1e-12 ? cov / Math.sqrt(vx * vy) : 0;
}

/**
 * Costes et al. (2004, Biophys. J. 86:3993–4003) automatic colocalization threshold estimator.
 * Fits the major-axis orthogonal regression y = a*x + b over active pixels and steps T1 down
 * from max(x) until pixels below threshold (x < T1 || y < a*T1 + b) reach Pearson r <= 0.
 */
export function computeCostesThresholds(
  ch1: Float32Array,
  ch2: Float32Array,
  mask?: Int32Array | Uint8Array,
): { t1: number; t2: number; slope: number; intercept: number; converged: boolean } {
  const n = ch1.length;
  const active: number[] = [];
  let sx = 0;
  let sy = 0;
  let minX = Infinity;
  let maxX = -Infinity;

  for (let i = 0; i < n; i++) {
    if (mask && mask[i] <= 0) continue;
    const x = ch1[i];
    const y = ch2[i];
    active.push(i);
    sx += x;
    sy += y;
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
  }

  const m = active.length;
  if (m < 10 || maxX - minX < 1e-6) {
    return { t1: otsuThreshold(ch1, mask), t2: otsuThreshold(ch2, mask), slope: 1, intercept: 0, converged: false };
  }

  const mx = sx / m;
  const my = sy / m;
  let sxx = 0;
  let syy = 0;
  let sxy = 0;
  for (let k = 0; k < m; k++) {
    const i = active[k];
    const dx = ch1[i] - mx;
    const dy = ch2[i] - my;
    sxx += dx * dx;
    syy += dy * dy;
    sxy += dx * dy;
  }

  if (sxy <= 1e-9) {
    return { t1: otsuThreshold(ch1, mask), t2: otsuThreshold(ch2, mask), slope: 0, intercept: my, converged: false };
  }

  // Orthogonal (major-axis) linear regression slope & intercept
  const slope = (syy - sxx + Math.sqrt((syy - sxx) * (syy - sxx) + 4 * sxy * sxy)) / (2 * sxy);
  const intercept = my - slope * mx;
  if (!(slope > 0) || !Number.isFinite(slope)) {
    return { t1: otsuThreshold(ch1, mask), t2: otsuThreshold(ch2, mask), slope: 1, intercept: 0, converged: false };
  }

  const belowPearson = (t1: number): { r: number; count: number } => {
    const t2 = slope * t1 + intercept;
    let cnt = 0;
    let bx = 0;
    let by = 0;
    for (let k = 0; k < m; k++) {
      const i = active[k];
      if (ch1[i] < t1 || ch2[i] < t2) {
        bx += ch1[i];
        by += ch2[i];
        cnt++;
      }
    }
    if (cnt < 5) return { r: 0, count: cnt };
    const mbx = bx / cnt;
    const mby = by / cnt;
    let c = 0;
    let vx = 0;
    let vy = 0;
    for (let k = 0; k < m; k++) {
      const i = active[k];
      if (ch1[i] < t1 || ch2[i] < t2) {
        const dx = ch1[i] - mbx;
        const dy = ch2[i] - mby;
        c += dx * dy;
        vx += dx * dx;
        vy += dy * dy;
      }
    }
    return { r: vx > 1e-12 && vy > 1e-12 ? c / Math.sqrt(vx * vy) : 0, count: cnt };
  };

  // Coarse descending scan from maxX to minX to locate first sign-change where r_below <= 0
  const steps = 64;
  let hiT = maxX;
  let loT = minX;
  let foundCrossing = false;
  let prevT = maxX;
  for (let s = 1; s <= steps; s++) {
    const t1 = maxX - ((maxX - minX) * s) / steps;
    const { r, count } = belowPearson(t1);
    if (count < 5) break;
    if (r <= 0) {
      hiT = prevT;
      loT = t1;
      foundCrossing = true;
      break;
    }
    prevT = t1;
  }

  if (!foundCrossing) {
    return { t1: otsuThreshold(ch1, mask), t2: otsuThreshold(ch2, mask), slope, intercept, converged: false };
  }

  // Refine crossing via bisection
  for (let iter = 0; iter < 12; iter++) {
    const mid = (loT + hiT) / 2;
    const { r } = belowPearson(mid);
    if (r <= 0) loT = mid;
    else hiT = mid;
  }

  const finalT1 = Math.max(minX, (loT + hiT) / 2);
  const finalT2 = Math.max(0, slope * finalT1 + intercept);
  return { t1: finalT1, t2: finalT2, slope, intercept, converged: true };
}

/** Compute exact Pearson r and Costes / Otsu / manual Manders M1 & M2 (whole image or within segmented cells). */
export function computeColocalization(
  ch1: Float32Array,
  ch2: Float32Array,
  maxVal: number,
  options: {
    method: ColocThresholdMethod;
    withinCellsOnly: boolean;
    cellLabels?: Int32Array;
    manualThreshold?: number;
  },
): ColocalizationResult {
  const n = ch1.length;
  const useMask = Boolean(options.withinCellsOnly && options.cellLabels);
  let activeCount = 0;
  if (useMask && options.cellLabels) {
    for (let i = 0; i < n; i++) if (options.cellLabels[i] > 0) activeCount++;
  }
  const effectiveMask = useMask && activeCount >= 5 ? options.cellLabels : undefined;

  const activeIndices = new Int32Array(effectiveMask ? activeCount : n);
  let ptr = 0;
  for (let i = 0; i < n; i++) {
    if (!effectiveMask || effectiveMask[i] > 0) activeIndices[ptr++] = i;
  }

  const pearsonR = pearsonFromArrays(ch1, ch2, activeIndices, ptr);

  let threshold1: number;
  let threshold2: number;
  let costesSlope: number | undefined;
  let costesIntercept: number | undefined;
  let costesConverged: boolean | undefined;

  if (options.method === 'costes') {
    const c = computeCostesThresholds(ch1, ch2, effectiveMask);
    threshold1 = c.t1;
    threshold2 = c.t2;
    costesSlope = c.slope;
    costesIntercept = c.intercept;
    costesConverged = c.converged;
  } else if (options.method === 'otsu') {
    threshold1 = otsuThreshold(ch1, effectiveMask);
    threshold2 = otsuThreshold(ch2, effectiveMask);
  } else {
    const t = options.manualThreshold ?? 35 * (maxVal / 255);
    threshold1 = t;
    threshold2 = t;
  }

  let m1Num = 0;
  let m1Den = 0;
  let m2Num = 0;
  let m2Den = 0;

  for (let k = 0; k < ptr; k++) {
    const i = activeIndices[k];
    const v1 = ch1[i];
    const v2 = ch2[i];
    if (v1 > threshold1) {
      m1Den += v1;
      if (v2 > threshold2) m1Num += v1;
    }
    if (v2 > threshold2) {
      m2Den += v2;
      if (v1 > threshold1) m2Num += v2;
    }
  }

  const mandersM1 = m1Den > 0 ? m1Num / m1Den : 0;
  const mandersM2 = m2Den > 0 ? m2Num / m2Den : 0;

  // Subsampled cytofluorogram scatter points (normalized 0..1 of observed max or maxVal)
  let obsMax1 = 1;
  let obsMax2 = 1;
  for (let k = 0; k < ptr; k++) {
    const i = activeIndices[k];
    if (ch1[i] > obsMax1) obsMax1 = ch1[i];
    if (ch2[i] > obsMax2) obsMax2 = ch2[i];
  }
  const denom1 = maxVal > 255 ? Math.max(obsMax1, 1) : 255;
  const denom2 = maxVal > 255 ? Math.max(obsMax2, 1) : 255;

  const scatterPts: { x: number; y: number }[] = [];
  const step = Math.max(1, Math.floor(ptr / 650));
  const noiseFloor = maxVal * 0.03;
  for (let k = 0; k < ptr; k += step) {
    const i = activeIndices[k];
    if (ch1[i] > noiseFloor || ch2[i] > noiseFloor || effectiveMask) {
      scatterPts.push({
        x: Math.min(1, ch1[i] / denom1),
        y: Math.min(1, ch2[i] / denom2),
      });
    }
  }

  return {
    method: options.method,
    withinCellsOnly: Boolean(effectiveMask),
    pixelCount: ptr,
    pearsonR,
    mandersM1,
    mandersM2,
    threshold1,
    threshold2,
    costesSlope,
    costesIntercept,
    costesConverged,
    scatterPts,
  };
}

// ── Z-Stack Projection ───────────────────────────────────────────────────────
export function projectZStack(
  stack: FluoroStack,
  zMode: ZProjectionMode = 'mip',
  zSlice = 0,
): [Float32Array, Float32Array, Float32Array] {
  const n = stack.width * stack.height;
  const clampSlice = Math.max(0, Math.min(stack.sizeZ - 1, Math.round(zSlice)));

  const projectChannel = (cIdx: number): Float32Array => {
    const zPlanes = stack.channels[cIdx];
    if (!zPlanes || zPlanes.length === 0) return new Float32Array(n);
    if (zPlanes.length === 1 || zMode === 'slice') {
      return new Float32Array(zPlanes[Math.min(clampSlice, zPlanes.length - 1)]);
    }
    const out = new Float32Array(n);
    if (zMode === 'mip') {
      out.set(zPlanes[0]);
      for (let z = 1; z < zPlanes.length; z++) {
        const plane = zPlanes[z];
        for (let i = 0; i < n; i++) {
          if (plane[i] > out[i]) out[i] = plane[i];
        }
      }
      return out;
    }
    // Mean Intensity Projection
    const invZ = 1 / zPlanes.length;
    for (let z = 0; z < zPlanes.length; z++) {
      const plane = zPlanes[z];
      for (let i = 0; i < n; i++) out[i] += plane[i];
    }
    for (let i = 0; i < n; i++) out[i] *= invZ;
    return out;
  };

  return [projectChannel(0), projectChannel(1), projectChannel(2)];
}

/** Apply linear min/max display stretch + power-law gamma to a single raw channel -> 0..255 display uint8. */
export function applyChannelDisplayLut(
  raw: Float32Array,
  maxVal: number,
  settings: ChannelDisplaySettings,
): Uint8Array {
  const n = raw.length;
  const out = new Uint8Array(n);
  if (!settings.visible) return out;

  const lo = Math.max(0, Math.min(0.99, settings.min)) * maxVal;
  const hi = Math.max(lo + maxVal * 0.01, Math.min(1.0, settings.max) * maxVal);
  const invSpan = 1 / (hi - lo);
  const gamma = Math.max(0.2, Math.min(3.0, settings.gamma || 1.0));
  const linear = Math.abs(gamma - 1.0) < 1e-3;

  for (let i = 0; i < n; i++) {
    const u = Math.max(0, Math.min(1, (raw[i] - lo) * invSpan));
    const y = linear ? u : Math.pow(u, gamma);
    out[i] = Math.min(255, Math.round(y * 255));
  }
  return out;
}

/** Generate realistic 3-channel synthetic cellular fluorescence image (legacy single-slice helper for tests). */
export function createDemoFluoroRgba(): { width: number; height: number; rgba: Uint8ClampedArray } {
  const width = 220;
  const height = 220;
  const rgba = new Uint8ClampedArray(width * height * 4);
  let s = 90011;
  const rng = () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };

  const nuclei = [
    { x: 64, y: 74, rx: 28, ry: 22 },
    { x: 152, y: 86, rx: 26, ry: 24 },
    { x: 108, y: 158, rx: 30, ry: 23 },
  ];

  const puncta: { x: number; y: number; r: number; c1: number; c2: number }[] = [];
  for (let k = 0; k < 46; k++) {
    const n = nuclei[k % nuclei.length];
    const ang = rng() * Math.PI * 2;
    const dist = 26 + rng() * 26;
    const colocalized = k < 32;
    puncta.push({
      x: n.x + Math.cos(ang) * dist,
      y: n.y + Math.sin(ang) * dist,
      r: 2.8 + rng() * 2.8,
      c1: colocalized ? 210 + rng() * 45 : k % 2 === 0 ? 190 : 15,
      c2: colocalized ? 195 + rng() * 55 : k % 2 === 1 ? 185 : 20,
    });
  }

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      let c1 = rng() * 10;
      let c2 = rng() * 10;
      let c3 = rng() * 8;

      for (const n of nuclei) {
        const d2 = ((x - n.x) / n.rx) ** 2 + ((y - n.y) / n.ry) ** 2;
        if (d2 < 1.3) c3 += Math.exp(-d2 * 1.9) * 215;
      }
      for (const p of puncta) {
        const d2 = ((x - p.x) ** 2 + (y - p.y) ** 2) / (p.r * p.r);
        if (d2 < 4.5) {
          const g = Math.exp(-d2);
          c1 += g * p.c1;
          c2 += g * p.c2;
        }
      }

      const i = (y * width + x) * 4;
      rgba[i] = Math.min(255, Math.round(c1));
      rgba[i + 1] = Math.min(255, Math.round(c2));
      rgba[i + 2] = Math.min(255, Math.round(c3));
      rgba[i + 3] = 255;
    }
  }
  return { width, height, rgba };
}

/**
 * Generate a realistic 5-slice 3-channel confocal Z-stack (HeLa LAMP1 / mTOR / DAPI)
 * with optical sectioning across Z (puncta & nuclei focused at distinct focal planes,
 * including two closely adjacent nuclei to demonstrate watershed splitting).
 */
export function createDemoFluoroStack(): FluoroStack {
  const width = 220;
  const height = 220;
  const sizeZ = 5;
  const n = width * height;
  let s = 90210;
  const rng = () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };

  // 4 cells (two gently touching nuclei at top-left/top-center to showcase watershed!)
  const cells = [
    { x: 56, y: 68, rx: 22, ry: 19, z0: 2.0 },
    { x: 96, y: 74, rx: 21, ry: 18, z0: 2.2 },
    { x: 164, y: 84, rx: 24, ry: 21, z0: 1.8 },
    { x: 114, y: 158, rx: 27, ry: 22, z0: 2.6 },
  ];

  // Lysosomal puncta positioned in the perinuclear cytoplasm across different Z focal planes
  const puncta: { x: number; y: number; z0: number; r: number; c1: number; c2: number }[] = [];
  for (let k = 0; k < 56; k++) {
    const cell = cells[k % cells.length];
    const ang = rng() * Math.PI * 2;
    const dist = 12 + rng() * 28;
    const colocalized = k < 38;
    const z0 = 0.6 + rng() * 3.8;
    puncta.push({
      x: cell.x + Math.cos(ang) * dist,
      y: cell.y + Math.sin(ang) * dist,
      z0,
      r: 2.6 + rng() * 2.4,
      c1: colocalized ? 195 + rng() * 52 : k % 2 === 0 ? 180 : 12,
      c2: colocalized ? 185 + rng() * 58 : k % 2 === 1 ? 175 : 15,
    });
  }

  const ch1Z: Float32Array[] = [];
  const ch2Z: Float32Array[] = [];
  const ch3Z: Float32Array[] = [];

  for (let z = 0; z < sizeZ; z++) {
    const c1Plane = new Float32Array(n);
    const c2Plane = new Float32Array(n);
    const c3Plane = new Float32Array(n);

    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        let v1 = rng() * 8;
        let v2 = rng() * 8;
        let v3 = rng() * 6;

        for (const cell of cells) {
          const dz = z - cell.z0;
          const zAtten = Math.exp(-(dz * dz) / 3.2);
          const d2Nuc = ((x - cell.x) / cell.rx) ** 2 + ((y - cell.y) / cell.ry) ** 2;
          if (d2Nuc < 1.35) {
            v3 += Math.exp(-d2Nuc * 2.0) * 218 * zAtten;
          }
          // Subtle cell-body cytoplasmic baseline so "All channels" cell-body segmentation cleanly captures whole cells
          const d2Cyto = ((x - cell.x) / (cell.rx * 1.85)) ** 2 + ((y - cell.y) / (cell.ry * 1.85)) ** 2;
          if (d2Cyto < 1.4) {
            const cyto = Math.exp(-d2Cyto * 1.8) * 28 * zAtten;
            v1 += cyto;
            v2 += cyto * 0.9;
          }
        }

        for (const p of puncta) {
          const dz = z - p.z0;
          if (Math.abs(dz) > 2.4) continue;
          const zAtten = Math.exp(-(dz * dz) / 1.15);
          const rBlur = p.r * (1 + Math.abs(dz) * 0.25);
          const d2 = ((x - p.x) ** 2 + (y - p.y) ** 2) / (rBlur * rBlur);
          if (d2 < 4.5) {
            const g = Math.exp(-d2) * zAtten;
            v1 += g * p.c1;
            v2 += g * p.c2;
          }
        }

        const idx = y * width + x;
        c1Plane[idx] = Math.min(254, v1);
        c2Plane[idx] = Math.min(254, v2);
        c3Plane[idx] = Math.min(254, v3);
      }
    }

    ch1Z.push(c1Plane);
    ch2Z.push(c2Plane);
    ch3Z.push(c3Plane);
  }

  return {
    name: 'HeLa_LAMP1_mTOR_DAPI_63x_z5.ome.tif',
    width,
    height,
    sizeZ,
    sizeC: 3,
    bitDepth: 8,
    maxVal: 255,
    channelNames: ['LAMP1', 'mTOR', 'DAPI'],
    physicalSizeXUm: 0.22,
    physicalSizeYUm: 0.22,
    physicalSizeZUm: 0.5,
    channels: [ch1Z, ch2Z, ch3Z],
    metadataSource: 'demo',
  };
}

/** Convert a simple single-slice RGBA image into a `FluoroStack`. */
export function rgbaToFluoroStack(
  name: string,
  width: number,
  height: number,
  rgba: Uint8ClampedArray,
  umPerPx = 0.22,
): FluoroStack {
  const n = width * height;
  const c1 = new Float32Array(n);
  const c2 = new Float32Array(n);
  const c3 = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    c1[i] = rgba[i * 4];
    c2[i] = rgba[i * 4 + 1];
    c3[i] = rgba[i * 4 + 2];
  }
  return {
    name,
    width,
    height,
    sizeZ: 1,
    sizeC: 3,
    bitDepth: 8,
    maxVal: 255,
    channelNames: ['Ch1', 'Ch2', 'Ch3'],
    physicalSizeXUm: umPerPx,
    physicalSizeYUm: umPerPx,
    channels: [[c1], [c2], [c3]],
    metadataSource: 'none',
  };
}

/**
 * Full FluoroMap analysis pipeline on a `FluoroStack`:
 *  1. Z-stack projection (MIP / Mean / Slice)
 *  2. Cell / nucleus segmentation on chosen channel (Gaussian -> Otsu -> Watershed -> Min-area)
 *  3. Exact Pearson r & Costes/Otsu Manders M1/M2 (whole image or inside segmented cells) on RAW intensities
 *  4. Per-channel min/max & gamma colorblind-safe LUT rendering with optional cell outline overlay
 */
export function analyzeFluoroStack(stack: FluoroStack, options: FluoroAnalysisOptions = {}): FluoroAnalysis {
  const zMode: ZProjectionMode = options.zMode ?? 'mip';
  const zSlice = Math.max(0, Math.min(stack.sizeZ - 1, Math.round(options.zSlice ?? Math.floor(stack.sizeZ / 2))));
  const umPerPx = options.umPerPx ?? stack.physicalSizeXUm ?? 0.22;
  const maxVal = stack.maxVal || (stack.bitDepth === 16 ? 65535 : 255);

  const [raw1, raw2, raw3] = projectZStack(stack, zMode, zSlice);
  const n = stack.width * stack.height;

  // Saturation check on projected raw channels
  const satThresh = maxVal - 0.5;
  const saturatedCounts: [number, number, number] = [0, 0, 0];
  for (let i = 0; i < n; i++) {
    if (raw1[i] >= satThresh) saturatedCounts[0]++;
    if (raw2[i] >= satThresh) saturatedCounts[1]++;
    if (raw3[i] >= satThresh) saturatedCounts[2]++;
  }

  // Cell / nucleus segmentation on raw linear intensities
  const segOpts: SegmentationOptions = options.segmentation ?? DEFAULT_SEGMENTATION_OPTIONS;
  const segmentation = segmentCells(raw1, raw2, raw3, stack.width, stack.height, umPerPx, segOpts);

  // Colocalization on raw linear intensities
  const colocMethod: ColocThresholdMethod = options.colocMethod ?? 'costes';
  const withinCellsOnly = Boolean(options.withinCellsOnly && segmentation.enabled && segmentation.cellCount > 0);
  const coloc = computeColocalization(raw1, raw2, maxVal, {
    method: colocMethod,
    withinCellsOnly,
    cellLabels: segmentation.labels,
    manualThreshold: options.manualThreshold,
  });

  // Display LUT rendering (per-channel min/max & gamma)
  const displaySettings: [ChannelDisplaySettings, ChannelDisplaySettings, ChannelDisplaySettings] =
    options.channelDisplay ??
    (options.gain && options.gain !== 1.0
      ? [
          { min: 0, max: Math.min(1, 1 / Math.max(0.2, options.gain)), gamma: 1.0, visible: true },
          { min: 0, max: Math.min(1, 1 / Math.max(0.2, options.gain)), gamma: 1.0, visible: true },
          { min: 0, max: Math.min(1, 1 / Math.max(0.2, options.gain)), gamma: 1.0, visible: true },
        ]
      : DEFAULT_CHANNEL_DISPLAY);

  const d1 = applyChannelDisplayLut(raw1, maxVal, displaySettings[0]);
  const d2 = applyChannelDisplayLut(raw2, maxVal, displaySettings[1]);
  const d3 = applyChannelDisplayLut(raw3, maxVal, displaySettings[2]);

  const ch1Buf = new Uint8ClampedArray(n * 4);
  const ch2Buf = new Uint8ClampedArray(n * 4);
  const ch3Buf = new Uint8ClampedArray(n * 4);
  const mergeBuf = new Uint8ClampedArray(n * 4);

  const drawOutlines = segmentation.enabled && segOpts.showOutlines && segmentation.cellCount > 0;
  const outline = segmentation.outlineMask;

  for (let i = 0; i < n; i++) {
    const r = d1[i];
    const g = d2[i];
    const b = d3[i];
    const o = i * 4;

    // Colorblind-safe Cyan LUT
    ch1Buf[o] = Math.round(r * 0.12);
    ch1Buf[o + 1] = Math.round(r * 0.85);
    ch1Buf[o + 2] = r;
    ch1Buf[o + 3] = 255;

    // Colorblind-safe Magenta LUT
    ch2Buf[o] = g;
    ch2Buf[o + 1] = Math.round(g * 0.22);
    ch2Buf[o + 2] = Math.round(g * 0.78);
    ch2Buf[o + 3] = 255;

    // DAPI cool gray-blue LUT
    ch3Buf[o] = Math.round(b * 0.65);
    ch3Buf[o + 1] = Math.round(b * 0.76);
    ch3Buf[o + 2] = b;
    ch3Buf[o + 3] = 255;

    // Colorblind-safe Merge (Cyan + Magenta -> crisp White on colocalization)
    mergeBuf[o] = Math.min(255, ch1Buf[o] + ch2Buf[o] + Math.round(b * 0.25));
    mergeBuf[o + 1] = Math.min(255, ch1Buf[o + 1] + ch2Buf[o + 1] + Math.round(b * 0.3));
    mergeBuf[o + 2] = Math.min(255, ch1Buf[o + 2] + ch2Buf[o + 2] + Math.round(b * 0.45));
    mergeBuf[o + 3] = 255;

    // Overlay crisp yellow-gold segmentation outline on Merge and segmented source channel
    if (drawOutlines && outline[i]) {
      mergeBuf[o] = 255;
      mergeBuf[o + 1] = 214;
      mergeBuf[o + 2] = 64;
      if (segOpts.channel === 0) {
        ch1Buf[o] = 255;
        ch1Buf[o + 1] = 214;
        ch1Buf[o + 2] = 64;
      } else if (segOpts.channel === 1) {
        ch2Buf[o] = 255;
        ch2Buf[o + 1] = 214;
        ch2Buf[o + 2] = 64;
      } else if (segOpts.channel === 2) {
        ch3Buf[o] = 255;
        ch3Buf[o + 1] = 214;
        ch3Buf[o + 2] = 64;
      }
    }
  }

  return {
    name: stack.name,
    width: stack.width,
    height: stack.height,
    sizeZ: stack.sizeZ,
    sizeC: stack.sizeC,
    zMode,
    zSlice,
    bitDepth: stack.bitDepth,
    maxVal,
    umPerPx,
    channelNames: stack.channelNames,
    metadataSource: stack.metadataSource,
    ch1Url: rgbaToDataUrlSafe(stack.width, stack.height, ch1Buf),
    ch2Url: rgbaToDataUrlSafe(stack.width, stack.height, ch2Buf),
    ch3Url: rgbaToDataUrlSafe(stack.width, stack.height, ch3Buf),
    mergeUrl: rgbaToDataUrlSafe(stack.width, stack.height, mergeBuf),
    pearsonR: coloc.pearsonR,
    mandersM1: coloc.mandersM1,
    mandersM2: coloc.mandersM2,
    scatterPts: coloc.scatterPts,
    coloc,
    segmentation,
    saturatedCounts,
  };
}

/**
 * Backwards-compatible wrapper for legacy RGBA-based `analyzeFluorescence(name, w, h, rgba, gain, threshold)`.
 */
export function analyzeFluorescence(
  name: string,
  width: number,
  height: number,
  rgba: Uint8ClampedArray,
  gain = 1.0,
  threshold = 35,
): FluoroAnalysis {
  const stack = rgbaToFluoroStack(name, width, height, rgba, 0.22);
  return analyzeFluoroStack(stack, {
    zMode: 'mip',
    gain,
    colocMethod: 'manual',
    manualThreshold: threshold,
    segmentation: { ...DEFAULT_SEGMENTATION_OPTIONS, enabled: false },
  });
}
