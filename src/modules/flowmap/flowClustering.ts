/**
 * Real FlowSOM-Style Clustering (Kohonen SOM + Ward Hierarchical Metaclustering)
 * & Real UMAP Dimensionality Reduction (umap-js)
 *
 * Designed as pure TypeScript functions executed inside `flowWorker.ts` (Web Worker)
 * and directly unit-tested in `src/__tests__/flowmap.test.ts`.
 */

import { UMAP } from 'umap-js';
import { FcsDataset, mulberry32 } from './fcsParser';

export interface FlowClusterSummary {
  id: number; // 0 .. k-1
  label: string; // e.g. MC1 (CD4+ ...)
  count: number;
  fraction: number; // 0..1
  /** Median asinh(FI / cofactor) per marker */
  medianAsinh: number[];
  /** Median raw FI per marker */
  medianRaw: number[];
  /** Normalized [0..1] marker expression relative to global 1st-99th percentile */
  scaledMedian: number[];
  /** Median UMAP normalized [0..1] centroid for direct label placement */
  umapCx: number;
  umapCy: number;
}

export interface SomResult {
  gridX: number;
  gridY: number;
  codes: number[][];
  bmu: Uint16Array;
  quantizationError: number;
}

export interface FlowSomResult {
  som: SomResult;
  metaclusters: Uint8Array; // length N, values 0..k-1
  k: number;
  markerNames: string[];
  clusters: FlowClusterSummary[];
  minAsinh: number;
  maxAsinh: number;
}

export interface UmapResult {
  nEvents: number;
  nEpochs: number;
  nNeighbors: number;
  minDist: number;
  normX: Float32Array;
  normY: Float32Array;
  xMin: number;
  xMax: number;
  yMin: number;
  yMax: number;
}

export interface FlowDimRedResult {
  nEvents: number;
  totalGatedEvents: number;
  markerNames: string[];
  cofactor: number;
  somGrid: [number, number];
  k: number;
  quantizationError: number;
  metaclusters: Uint8Array;
  clusters: FlowClusterSummary[];
  minAsinh: number;
  maxAsinh: number;
  umap: UmapResult;
}

export interface ExtractedFeatureMatrix {
  nEvents: number;
  nDims: number;
  totalGatedEvents: number;
  markerNames: string[];
  channelIndices: number[];
  /** Row-major flat asinh-transformed (or scaled scatter fallback) features: length nEvents * nDims */
  asinhFlat: Float32Array;
  /** Row-major flat raw FI features: length nEvents * nDims */
  rawFlat: Float32Array;
  /** Original dataset event indices of the subsample */
  sampledEventIndices: Uint32Array;
}

function medianOf(arr: number[]): number {
  if (arr.length === 0) return 0;
  const s = [...arr].sort((a, b) => a - b);
  const mid = Math.floor(s.length / 2);
  return s.length % 2 === 1 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
}

/**
 * Deterministically subsample up to `maxEvents` (capped at 3,000) gated events
 * and build the asinh(raw / cofactor) feature matrix across fluorescence channels.
 */
export function extractClusteringFeatures(
  dataset: FcsDataset,
  eventIndices: number[],
  maxEvents = 3000,
  seed = 42,
  channelIndicesOverride?: number[],
): ExtractedFeatureMatrix {
  const fluorIndices =
    channelIndicesOverride && channelIndicesOverride.length >= 2
      ? channelIndicesOverride
      : dataset.channels.filter((c) => !c.isScatter).map((c) => c.index);

  // Fallback to all channels if fewer than 2 fluorescence channels exist
  const channelIndices =
    fluorIndices.length >= 2 ? fluorIndices : dataset.channels.map((c) => c.index);

  const markerNames = channelIndices.map((idx) => {
    const ch = dataset.channels[idx];
    return ch.stainName || ch.shortName;
  });

  const totalGatedEvents = eventIndices.length;
  const cap = Math.max(1, Math.min(3000, Math.floor(maxEvents)));
  const nEvents = Math.min(totalGatedEvents, cap);
  const nDims = channelIndices.length;

  // Deterministic partial Fisher-Yates subsample
  const sampledEventIndices = new Uint32Array(nEvents);
  if (nEvents >= totalGatedEvents) {
    for (let i = 0; i < nEvents; i++) sampledEventIndices[i] = eventIndices[i];
  } else {
    const rng = mulberry32(seed);
    const pool = new Uint32Array(eventIndices);
    for (let i = 0; i < nEvents; i++) {
      const j = i + Math.floor(rng() * (totalGatedEvents - i));
      const tmp = pool[i];
      pool[i] = pool[j];
      pool[j] = tmp;
      sampledEventIndices[i] = pool[i];
    }
  }

  const asinhFlat = new Float32Array(nEvents * nDims);
  const rawFlat = new Float32Array(nEvents * nDims);
  const safeC = Math.max(1, dataset.cofactor);

  for (let d = 0; d < nDims; d++) {
    const ch = dataset.channels[channelIndices[d]];
    const raw = ch.raw;
    const norm = ch.norm;
    for (let i = 0; i < nEvents; i++) {
      const ev = sampledEventIndices[i];
      const r = raw[ev];
      rawFlat[i * nDims + d] = r;
      // Use asinh(x / cofactor) for fluorescence; scaled [0..5] for scatter fallback
      asinhFlat[i * nDims + d] = ch.isScatter ? norm[ev] * 5.0 : Math.asinh(r / safeC);
    }
  }

  return {
    nEvents,
    nDims,
    totalGatedEvents,
    markerNames,
    channelIndices,
    asinhFlat,
    rawFlat,
    sampledEventIndices,
  };
}

/** Unpack a row-major flat Float32Array into number[][] for SOM / UMAP algorithms */
export function unpackMatrix(flat: Float32Array, nRows: number, nCols: number): number[][] {
  const out: number[][] = new Array(nRows);
  for (let i = 0; i < nRows; i++) {
    const row = new Array<number>(nCols);
    const base = i * nCols;
    for (let j = 0; j < nCols; j++) row[j] = flat[base + j];
    out[i] = row;
  }
  return out;
}

/**
 * Train a 2D Kohonen Self-Organizing Map (default 8x8 = 64 nodes),
 * mirroring Stage 1 of FlowSOM (Van Gassen et al., Cytometry Part A, 2015).
 */
export function trainSomGrid(
  data: number[][],
  gridX = 8,
  gridY = 8,
  rlen = 10,
  seed = 42,
): SomResult {
  const N = data.length;
  const D = N > 0 ? data[0].length : 0;
  const M = gridX * gridY;
  if (N === 0 || D === 0) {
    return { gridX, gridY, codes: [], bmu: new Uint16Array(0), quantizationError: 0 };
  }

  const rng = mulberry32(seed);

  // Precompute 2D grid coordinates for all M nodes
  const gx = new Float64Array(M);
  const gy = new Float64Array(M);
  for (let m = 0; m < M; m++) {
    gx[m] = m % gridX;
    gy[m] = Math.floor(m / gridX);
  }

  // Deterministic initialization from randomly chosen input observations
  const codes: number[][] = new Array(M);
  for (let m = 0; m < M; m++) {
    const pick = Math.floor(rng() * N);
    const src = data[pick];
    codes[m] = src.map((v) => v + (rng() - 0.5) * 1e-3);
  }

  const totalSteps = Math.max(1, rlen * N);
  const alphaStart = 0.05;
  const alphaEnd = 0.01;
  const radiusStart = Math.max(gridX, gridY) * 0.5;
  const radiusEnd = 0.5;

  const order = new Uint32Array(N);
  for (let i = 0; i < N; i++) order[i] = i;

  let step = 0;
  for (let epoch = 0; epoch < rlen; epoch++) {
    // Shuffle presentation order each pass
    for (let i = N - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      const tmp = order[i];
      order[i] = order[j];
      order[j] = tmp;
    }

    for (let k = 0; k < N; k++) {
      const x = data[order[k]];
      const frac = step / totalSteps;
      const alpha = alphaStart + (alphaEnd - alphaStart) * frac;
      const sigma = radiusStart + (radiusEnd - radiusStart) * frac;
      const twoSigma2 = 2 * sigma * sigma;
      const maxGridDist2 = (3 * sigma) * (3 * sigma);

      // Find Best Matching Unit (BMU)
      let bestM = 0;
      let bestDist2 = Infinity;
      for (let m = 0; m < M; m++) {
        const w = codes[m];
        let d2 = 0;
        for (let d = 0; d < D; d++) {
          const diff = x[d] - w[d];
          d2 += diff * diff;
        }
        if (d2 < bestDist2) {
          bestDist2 = d2;
          bestM = m;
        }
      }

      const bx = gx[bestM];
      const by = gy[bestM];
      for (let m = 0; m < M; m++) {
        const dx = gx[m] - bx;
        const dy = gy[m] - by;
        const gd2 = dx * dx + dy * dy;
        if (gd2 > maxGridDist2) continue;
        const influence = alpha * Math.exp(-gd2 / twoSigma2);
        const w = codes[m];
        for (let d = 0; d < D; d++) {
          w[d] += influence * (x[d] - w[d]);
        }
      }
      step++;
    }
  }

  // Final BMU assignment & mean quantization error
  const bmu = new Uint16Array(N);
  let totalDist = 0;
  for (let i = 0; i < N; i++) {
    const x = data[i];
    let bestM = 0;
    let bestDist2 = Infinity;
    for (let m = 0; m < M; m++) {
      const w = codes[m];
      let d2 = 0;
      for (let d = 0; d < D; d++) {
        const diff = x[d] - w[d];
        d2 += diff * diff;
      }
      if (d2 < bestDist2) {
        bestDist2 = d2;
        bestM = m;
      }
    }
    bmu[i] = bestM;
    totalDist += Math.sqrt(bestDist2);
  }

  return {
    gridX,
    gridY,
    codes,
    bmu,
    quantizationError: totalDist / N,
  };
}

/**
 * Exact Agglomerative Hierarchical Clustering using Ward's Minimum-Variance Linkage (ward.D2).
 * Merges clusters minimizing ΔSSE = (n_A * n_B) / (n_A + n_B) * ||μ_A - μ_B||^2
 * until exactly `targetK` metaclusters remain.
 */
export function wardHierarchicalCluster(vectors: number[][], targetK: number): Uint8Array {
  const n = vectors.length;
  if (n === 0) return new Uint8Array(0);
  const k = Math.max(1, Math.min(targetK, n));
  const D = vectors[0].length;

  interface Cluster {
    members: number[];
    centroid: number[];
    size: number;
    active: boolean;
  }

  const clusters: Cluster[] = vectors.map((v, i) => ({
    members: [i],
    centroid: [...v],
    size: 1,
    active: true,
  }));

  let activeCount = n;
  while (activeCount > k) {
    let bestA = -1;
    let bestB = -1;
    let bestDelta = Infinity;

    for (let a = 0; a < n; a++) {
      if (!clusters[a].active) continue;
      const ca = clusters[a];
      for (let b = a + 1; b < n; b++) {
        if (!clusters[b].active) continue;
        const cb = clusters[b];
        let d2 = 0;
        for (let d = 0; d < D; d++) {
          const diff = ca.centroid[d] - cb.centroid[d];
          d2 += diff * diff;
        }
        const delta = ((ca.size * cb.size) / (ca.size + cb.size)) * d2;
        if (delta < bestDelta) {
          bestDelta = delta;
          bestA = a;
          bestB = b;
        }
      }
    }

    if (bestA < 0 || bestB < 0) break;

    const ca = clusters[bestA];
    const cb = clusters[bestB];
    const newSize = ca.size + cb.size;
    for (let d = 0; d < D; d++) {
      ca.centroid[d] = (ca.centroid[d] * ca.size + cb.centroid[d] * cb.size) / newSize;
    }
    ca.members.push(...cb.members);
    ca.size = newSize;
    cb.active = false;
    activeCount--;
  }

  const labels = new Uint8Array(n);
  let cid = 0;
  for (let i = 0; i < n; i++) {
    if (!clusters[i].active) continue;
    for (const m of clusters[i].members) {
      labels[m] = cid;
    }
    cid++;
  }
  return labels;
}

/** Generate a concise biological phenotype label for a metacluster from its high-expressing markers */
function inferClusterTag(clusterIndex: number, markerNames: string[], scaledMedian: number[]): string {
  const highMarkers = markerNames
    .map((m, idx) => ({ name: m.split(/[-_ ]/)[0].slice(0, 6), val: scaledMedian[idx] }))
    .filter((x) => x.val >= 0.6)
    .sort((a, b) => b.val - a.val)
    .slice(0, 2)
    .map((x) => `${x.name}⁺`);
  return highMarkers.length > 0 ? `MC${clusterIndex + 1} (${highMarkers.join(' ')})` : `MC${clusterIndex + 1} (Low)`;
}

/**
 * Full FlowSOM-style clustering pipeline:
 *  1) Train 8x8 Kohonen SOM on asinh-transformed fluorescence markers
 *  2) Ward's hierarchical metaclustering of occupied SOM nodes into k metaclusters
 *  3) Compute per-metacluster marker medians (asinh & raw FI) and scaled heatmap values
 */
export function runFlowSom(
  asinhData: number[][],
  rawData: number[][],
  markerNames: string[],
  options?: { gridX?: number; gridY?: number; k?: number; rlen?: number; seed?: number },
): FlowSomResult {
  const gridX = options?.gridX ?? 8;
  const gridY = options?.gridY ?? 8;
  const rlen = options?.rlen ?? 10;
  const seed = options?.seed ?? 42;
  const requestedK = Math.max(2, Math.min(12, options?.k ?? 5));

  const N = asinhData.length;
  const D = markerNames.length;
  const som = trainSomGrid(asinhData, gridX, gridY, rlen, seed);

  if (N === 0 || D === 0) {
    return {
      som,
      metaclusters: new Uint8Array(0),
      k: 0,
      markerNames,
      clusters: [],
      minAsinh: 0,
      maxAsinh: 1,
    };
  }

  // Identify occupied SOM nodes so every requested metacluster contains real events
  const M = gridX * gridY;
  const nodeEventCounts = new Uint32Array(M);
  for (let i = 0; i < N; i++) nodeEventCounts[som.bmu[i]]++;

  const occupiedNodeIds: number[] = [];
  const occupiedCodes: number[][] = [];
  for (let m = 0; m < M; m++) {
    if (nodeEventCounts[m] > 0) {
      occupiedNodeIds.push(m);
      occupiedCodes.push(som.codes[m]);
    }
  }

  const effectiveK = Math.max(1, Math.min(requestedK, occupiedNodeIds.length));
  const occupiedLabels = wardHierarchicalCluster(occupiedCodes, effectiveK);

  const nodeToMeta = new Uint8Array(M);
  for (let idx = 0; idx < occupiedNodeIds.length; idx++) {
    nodeToMeta[occupiedNodeIds[idx]] = occupiedLabels[idx];
  }

  const rawMeta = new Uint8Array(N);
  const counts = new Array<number>(effectiveK).fill(0);
  for (let i = 0; i < N; i++) {
    const mc = nodeToMeta[som.bmu[i]];
    rawMeta[i] = mc;
    counts[mc]++;
  }

  // Deterministically sort metaclusters by descending event count for stable numbering
  const order = Array.from({ length: effectiveK }, (_, i) => i).sort((a, b) => counts[b] - counts[a]);
  const remap = new Uint8Array(effectiveK);
  order.forEach((oldId, newId) => {
    remap[oldId] = newId;
  });

  const metaclusters = new Uint8Array(N);
  const memberBuckets: number[][] = Array.from({ length: effectiveK }, () => []);
  for (let i = 0; i < N; i++) {
    const mapped = remap[rawMeta[i]];
    metaclusters[i] = mapped;
    memberBuckets[mapped].push(i);
  }

  // Compute cluster-by-marker medians (asinh and raw FI)
  let minAsinh = Infinity;
  let maxAsinh = -Infinity;
  const medianAsinhMatrix: number[][] = [];
  const medianRawMatrix: number[][] = [];

  for (let c = 0; c < effectiveK; c++) {
    const members = memberBuckets[c];
    const medA = new Array<number>(D).fill(0);
    const medR = new Array<number>(D).fill(0);
    for (let d = 0; d < D; d++) {
      const aVals: number[] = [];
      const rVals: number[] = [];
      for (let kIdx = 0; kIdx < members.length; kIdx++) {
        const ev = members[kIdx];
        aVals.push(asinhData[ev][d]);
        rVals.push(rawData[ev][d]);
      }
      medA[d] = medianOf(aVals);
      medR[d] = Math.round(medianOf(rVals));
      if (medA[d] < minAsinh) minAsinh = medA[d];
      if (medA[d] > maxAsinh) maxAsinh = medA[d];
    }
    medianAsinhMatrix.push(medA);
    medianRawMatrix.push(medR);
  }

  if (!Number.isFinite(minAsinh) || !Number.isFinite(maxAsinh) || maxAsinh <= minAsinh) {
    minAsinh = 0;
    maxAsinh = 1;
  }

  const span = Math.max(1e-6, maxAsinh - minAsinh);
  const clusters: FlowClusterSummary[] = [];
  for (let c = 0; c < effectiveK; c++) {
    const scaled = medianAsinhMatrix[c].map((v) => Math.max(0, Math.min(1, (v - minAsinh) / span)));
    clusters.push({
      id: c,
      label: inferClusterTag(c, markerNames, scaled),
      count: memberBuckets[c].length,
      fraction: memberBuckets[c].length / N,
      medianAsinh: medianAsinhMatrix[c],
      medianRaw: medianRawMatrix[c],
      scaledMedian: scaled,
      umapCx: 0.5,
      umapCy: 0.5,
    });
  }

  return {
    som,
    metaclusters,
    k: effectiveK,
    markerNames,
    clusters,
    minAsinh,
    maxAsinh,
  };
}

/**
 * Run real UMAP dimensionality reduction via `umap-js` with seeded PRNG and epoch progress callbacks.
 */
export function runUmapEmbedding(
  asinhData: number[][],
  options?: {
    nNeighbors?: number;
    minDist?: number;
    nEpochs?: number;
    seed?: number;
    onProgress?: (epoch: number, totalEpochs: number) => void;
  },
): UmapResult {
  const N = asinhData.length;
  const requestedNeighbors = options?.nNeighbors ?? 15;
  const minDist = options?.minDist ?? 0.25;
  const requestedEpochs = options?.nEpochs ?? 180;
  const seed = options?.seed ?? 42;

  if (N < 5) {
    const normX = new Float32Array(N).fill(0.5);
    const normY = new Float32Array(N).fill(0.5);
    return {
      nEvents: N,
      nEpochs: 0,
      nNeighbors: 2,
      minDist,
      normX,
      normY,
      xMin: -1,
      xMax: 1,
      yMin: -1,
      yMax: 1,
    };
  }

  const nNeighbors = Math.max(2, Math.min(requestedNeighbors, N - 1));
  const rng = mulberry32(seed);
  const umap = new UMAP({
    nComponents: 2,
    nNeighbors,
    minDist,
    nEpochs: requestedEpochs,
    random: rng,
  });

  const totalEpochs = umap.initializeFit(asinhData);
  const reportInterval = Math.max(1, Math.floor(totalEpochs / 16));
  for (let e = 0; e < totalEpochs; e++) {
    const cur = umap.step();
    if (options?.onProgress && (cur % reportInterval === 0 || cur >= totalEpochs)) {
      options.onProgress(cur, totalEpochs);
    }
  }

  const emb = umap.getEmbedding();
  let xMin = Infinity;
  let xMax = -Infinity;
  let yMin = Infinity;
  let yMax = -Infinity;
  for (let i = 0; i < N; i++) {
    const x = emb[i][0];
    const y = emb[i][1];
    if (Number.isFinite(x)) {
      if (x < xMin) xMin = x;
      if (x > xMax) xMax = x;
    }
    if (Number.isFinite(y)) {
      if (y < yMin) yMin = y;
      if (y > yMax) yMax = y;
    }
  }
  if (!Number.isFinite(xMin) || xMax <= xMin) {
    xMin = -1;
    xMax = 1;
  }
  if (!Number.isFinite(yMin) || yMax <= yMin) {
    yMin = -1;
    yMax = 1;
  }

  const xPad = (xMax - xMin) * 0.05;
  const yPad = (yMax - yMin) * 0.05;
  const x0 = xMin - xPad;
  const xSpan = Math.max(1e-6, xMax - xMin + 2 * xPad);
  const y0 = yMin - yPad;
  const ySpan = Math.max(1e-6, yMax - yMin + 2 * yPad);

  const normX = new Float32Array(N);
  const normY = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    normX[i] = Math.max(0.02, Math.min(0.98, (emb[i][0] - x0) / xSpan));
    normY[i] = Math.max(0.02, Math.min(0.98, (emb[i][1] - y0) / ySpan));
  }

  return {
    nEvents: N,
    nEpochs: totalEpochs,
    nNeighbors,
    minDist,
    normX,
    normY,
    xMin,
    xMax,
    yMin,
    yMax,
  };
}

/**
 * Combined FlowSOM + UMAP pipeline called inside the Web Worker and unit tests.
 */
export function runFlowDimRedPipeline(params: {
  asinhFlat: Float32Array;
  rawFlat: Float32Array;
  nEvents: number;
  nDims: number;
  totalGatedEvents: number;
  markerNames: string[];
  cofactor: number;
  gridX?: number;
  gridY?: number;
  k?: number;
  rlen?: number;
  nNeighbors?: number;
  minDist?: number;
  nEpochs?: number;
  seed?: number;
  onProgress?: (phase: 'FlowSOM' | 'UMAP', percent: number, detail: string) => void;
}): FlowDimRedResult {
  const gridX = params.gridX ?? 8;
  const gridY = params.gridY ?? 8;
  const k = params.k ?? 5;
  const rlen = params.rlen ?? 10;
  const seed = params.seed ?? 42;

  const asinhData = unpackMatrix(params.asinhFlat, params.nEvents, params.nDims);
  const rawData = unpackMatrix(params.rawFlat, params.nEvents, params.nDims);

  params.onProgress?.('FlowSOM', 8, `Training ${gridX}×${gridY} SOM grid on ${params.nEvents.toLocaleString()} events…`);
  const somRes = runFlowSom(asinhData, rawData, params.markerNames, {
    gridX,
    gridY,
    k,
    rlen,
    seed,
  });

  params.onProgress?.('UMAP', 25, `Building k-NN graph (k = ${params.nNeighbors ?? 15})…`);
  const umapRes = runUmapEmbedding(asinhData, {
    nNeighbors: params.nNeighbors ?? 15,
    minDist: params.minDist ?? 0.25,
    nEpochs: params.nEpochs ?? 180,
    seed,
    onProgress: (ep, total) => {
      const pct = Math.min(98, 25 + Math.round((ep / Math.max(1, total)) * 73));
      params.onProgress?.('UMAP', pct, `Optimizing UMAP layout (epoch ${ep}/${total})…`);
    },
  });

  // Compute median UMAP coordinates per metacluster for robust direct labeling
  const xBuckets: number[][] = Array.from({ length: somRes.k }, () => []);
  const yBuckets: number[][] = Array.from({ length: somRes.k }, () => []);
  for (let i = 0; i < params.nEvents; i++) {
    const mc = somRes.metaclusters[i];
    if (mc < somRes.k) {
      xBuckets[mc].push(umapRes.normX[i]);
      yBuckets[mc].push(umapRes.normY[i]);
    }
  }

  const clusters = somRes.clusters.map((cl, idx) => ({
    ...cl,
    umapCx: xBuckets[idx].length > 0 ? medianOf(xBuckets[idx]) : 0.5,
    umapCy: yBuckets[idx].length > 0 ? medianOf(yBuckets[idx]) : 0.5,
  }));

  params.onProgress?.('UMAP', 100, 'Complete');

  return {
    nEvents: params.nEvents,
    totalGatedEvents: params.totalGatedEvents,
    markerNames: params.markerNames,
    cofactor: params.cofactor,
    somGrid: [gridX, gridY],
    k: somRes.k,
    quantizationError: somRes.som.quantizationError,
    metaclusters: somRes.metaclusters,
    clusters,
    minAsinh: somRes.minAsinh,
    maxAsinh: somRes.maxAsinh,
    umap: umapRes,
  };
}
