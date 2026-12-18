/**
 * Real Client-Side FCS 2.0 / 3.0 / 3.1 Binary Parser, CSV Parser & Live Compensation Engine
 * Supports:
 *  - Binary HEADER + TEXT keywords ($TOT, $PAR, $DATATYPE F/D/I, $BYTEORD, $PnN, $PnS, $PnR, $SPILLOVER)
 *  - Retained uncompensated arrays + editable spillover matrix with Gauss-Jordan inversion (C = U * S^-1)
 *  - Biexponential asinh(x / cofactor) transformation with exact physical tick mapping
 *  - 24,000-event deterministic PBMC / Tumor TIL / αPD-1 synthetic cohorts with realistic spillover
 *  - High-speed 2D raster plates (density, 5% zebra contour, scatter, and UMAP point cloud)
 */

export interface FcsChannel {
  index: number;
  shortName: string; // e.g., FSC-A, BV421-A
  stainName: string; // e.g., CD4-BV421
  displayLabel: string;
  isScatter: boolean;
  raw: Float32Array; // Currently active (compensated if enabled, else uncompensated)
  uncompRaw: Float32Array; // Original uncompensated fluorescence / scatter values
  norm: Float32Array; // [0..1] normalized in display space (linear for scatter, asinh for fluorescence)
  minVal: number; // Display-space lower bound (linear for scatter, asinh units for fluorescence)
  maxVal: number; // Display-space upper bound (linear for scatter, asinh units for fluorescence)
  rangeMax?: number; // $PnR acquisition range when present
}

export interface FcsDataset {
  id: string;
  name: string;
  source: 'demo' | 'uploaded';
  version: string;
  eventCount: number;
  channels: FcsChannel[];
  cofactor: number;
  compensated: boolean;
  hasSpillover: boolean;
  /** Short names of channels participating in the spillover matrix */
  spilloverChannels: string[];
  /** Original spillover matrix from $SPILLOVER (or identity if none in file) */
  spilloverMatrix: number[][];
  /** Currently active (possibly user-edited) spillover matrix */
  activeSpilloverMatrix: number[][];
  /** Non-null if the active spillover matrix is singular / non-invertible */
  compensationError?: string | null;
  clusterIds?: Uint8Array;
  cohortKey?: 'healthy' | 'tumor' | 'treated' | 'custom';
}

export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function randn(rng: () => number): number {
  let u = 0;
  let v = 0;
  while (u === 0) u = rng();
  while (v === 0) v = rng();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

export function createIdentityMatrix(n: number): number[][] {
  return Array.from({ length: n }, (_, r) => Array.from({ length: n }, (_, c) => (r === c ? 1 : 0)));
}

export function cloneMatrix(M: number[][]): number[][] {
  return M.map((row) => [...row]);
}

/** Invert an NxN matrix via Gauss-Jordan elimination with partial pivoting */
export function invertMatrix(M: number[][]): number[][] | null {
  const n = M.length;
  if (n === 0) return [];
  const aug = M.map((row, i) => [
    ...row,
    ...Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)),
  ]);
  for (let i = 0; i < n; i++) {
    let pivotRow = i;
    for (let r = i + 1; r < n; r++) {
      if (Math.abs(aug[r][i]) > Math.abs(aug[pivotRow][i])) pivotRow = r;
    }
    if (!Number.isFinite(aug[pivotRow][i]) || Math.abs(aug[pivotRow][i]) < 1e-12) return null;
    [aug[i], aug[pivotRow]] = [aug[pivotRow], aug[i]];
    const piv = aug[i][i];
    for (let c = 0; c < 2 * n; c++) aug[i][c] /= piv;
    for (let r = 0; r < n; r++) {
      if (r === i) continue;
      const f = aug[r][i];
      for (let c = 0; c < 2 * n; c++) aug[r][c] -= f * aug[i][c];
    }
  }
  return aug.map((row) => row.slice(n));
}

export function normalizeChannelValues(
  raw: Float32Array,
  isScatter: boolean,
  cofactor: number,
  fixedBounds?: { minVal: number; maxVal: number },
): { norm: Float32Array; minVal: number; maxVal: number } {
  const n = raw.length;
  const norm = new Float32Array(n);
  if (n === 0) return { norm, minVal: 0, maxVal: 1 };

  const safeCofactor = Math.max(1, cofactor);
  const transformed = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    transformed[i] = isScatter ? raw[i] : Math.asinh(raw[i] / safeCofactor);
  }

  let pLow: number;
  let pHigh: number;
  if (fixedBounds && fixedBounds.maxVal > fixedBounds.minVal) {
    pLow = fixedBounds.minVal;
    pHigh = fixedBounds.maxVal;
  } else {
    // Robust 0.5% - 99.6% bounds to prevent single outlier spikes from squashing clouds
    const sampleStep = Math.max(1, Math.floor(n / 4000));
    const sampled: number[] = [];
    for (let i = 0; i < n; i += sampleStep) sampled.push(transformed[i]);
    sampled.sort((a, b) => a - b);
    pLow = isScatter
      ? Math.max(0, sampled[Math.floor(sampled.length * 0.005)])
      : sampled[Math.floor(sampled.length * 0.005)];
    pHigh = sampled[Math.min(sampled.length - 1, Math.floor(sampled.length * 0.996))];
    if (pHigh - pLow < 1e-6) {
      pHigh = pLow + (isScatter ? 1000 : 2);
    }
  }

  const span = Math.max(1e-6, pHigh - pLow);
  for (let i = 0; i < n; i++) {
    norm[i] = Math.max(0, Math.min(1, (transformed[i] - pLow) / span));
  }
  return { norm, minVal: pLow, maxVal: pHigh };
}

/** Convert a raw physical channel value (scatter or fluorescence FI) to normalized [0..1] display coordinates */
export function rawToNormalized(rawVal: number, channel: Pick<FcsChannel, 'isScatter' | 'minVal' | 'maxVal'>, cofactor: number): number {
  const t = channel.isScatter ? rawVal : Math.asinh(rawVal / Math.max(1, cofactor));
  const span = Math.max(1e-6, channel.maxVal - channel.minVal);
  return (t - channel.minVal) / span;
}

/** Convert a normalized [0..1] display coordinate back to raw physical units (scatter or FI) */
export function normalizedToRaw(normVal: number, channel: Pick<FcsChannel, 'isScatter' | 'minVal' | 'maxVal'>, cofactor: number): number {
  const t = channel.minVal + normVal * (channel.maxVal - channel.minVal);
  return channel.isScatter ? t : Math.max(1, cofactor) * Math.sinh(t);
}

/** Compute scientifically accurate axis tick positions in [0..1] display space for a channel */
export function getChannelAxisTicks(channel: Pick<FcsChannel, 'isScatter' | 'minVal' | 'maxVal'>, cofactor: number): [number, string][] {
  const span = Math.max(1e-6, channel.maxVal - channel.minVal);
  if (channel.isScatter) {
    const hi = channel.maxVal;
    const fmt = (v: number) => (v === 0 ? '0' : v >= 1000 ? `${Math.round(v / 1000)}k` : `${Math.round(v)}`);
    return [
      [0, fmt(channel.minVal)],
      [0.5, fmt(channel.minVal + span * 0.5)],
      [1, fmt(hi)],
    ];
  }
  const candidates: [number, string][] = [
    [0, '0'],
    [1e3, '10³'],
    [1e4, '10⁴'],
    [1e5, '10⁵'],
  ];
  const out: [number, string][] = [];
  for (const [val, lbl] of candidates) {
    const f = (Math.asinh(val / Math.max(1, cofactor)) - channel.minVal) / span;
    if (f >= 0.02 && f <= 0.98) {
      out.push([f, lbl]);
    }
  }
  if (out.length < 2) {
    return [
      [0.08, channel.minVal.toFixed(1)],
      [0.5, ((channel.minVal + channel.maxVal) / 2).toFixed(1)],
      [0.92, channel.maxVal.toFixed(1)],
    ];
  }
  return out;
}

/** Resolve a channel reference by shortName, stainName, displayLabel (case-insensitive), or index fallback */
export function resolveChannel(dataset: FcsDataset, ref: string | number, fallbackIndex = 0): FcsChannel {
  const chs = dataset.channels;
  if (typeof ref === 'number') {
    return chs[Math.max(0, Math.min(chs.length - 1, ref))] || chs[0];
  }
  const q = ref.trim().toLowerCase();
  if (q) {
    const exactShort = chs.find((c) => c.shortName.toLowerCase() === q);
    if (exactShort) return exactShort;
    const exactStain = chs.find((c) => c.stainName.toLowerCase() === q);
    if (exactStain) return exactStain;
    const exactDisp = chs.find((c) => c.displayLabel.toLowerCase() === q);
    if (exactDisp) return exactDisp;
    const partial = chs.find(
      (c) =>
        c.shortName.toLowerCase().includes(q) ||
        c.stainName.toLowerCase().includes(q) ||
        c.displayLabel.toLowerCase().includes(q),
    );
    if (partial) return partial;
  }
  return chs[Math.max(0, Math.min(chs.length - 1, fallbackIndex))] || chs[0];
}

/**
 * Recompute fluorescence compensation live from uncompensated raw signals:
 * Given spillover matrix S (S[r][c] = fraction of fluorochrome r spilling into detector c),
 * measured signal U = C * S  =>  compensated C = U * S^-1.
 */
export function applyCompensation(
  dataset: FcsDataset,
  spilloverMatrix: number[][],
  enabled: boolean,
  cofactor = dataset.cofactor,
): FcsDataset {
  const m = dataset.spilloverChannels.length;
  const colIdx = dataset.spilloverChannels.map((cn) =>
    dataset.channels.findIndex((ch) => ch.shortName.toUpperCase() === cn.toUpperCase()),
  );
  const validCols = m > 0 && spilloverMatrix.length === m && colIdx.every((i) => i >= 0);

  let inv: number[][] | null = null;
  let compensationError: string | null = null;
  if (enabled && validCols) {
    inv = invertMatrix(spilloverMatrix);
    if (!inv) {
      compensationError = 'Spillover matrix is singular (non-invertible); keeping uncompensated values.';
    }
  }

  const N = dataset.eventCount;
  const nextRaw = dataset.channels.map((ch) => new Float32Array(ch.uncompRaw));

  if (enabled && inv && validCols) {
    const tmp = new Float64Array(m);
    for (let ev = 0; ev < N; ev++) {
      for (let r = 0; r < m; r++) {
        let acc = 0;
        for (let c = 0; c < m; c++) {
          acc += dataset.channels[colIdx[c]].uncompRaw[ev] * inv[c][r];
        }
        tmp[r] = acc;
      }
      for (let r = 0; r < m; r++) {
        nextRaw[colIdx[r]][ev] = tmp[r];
      }
    }
  }

  const nextChannels: FcsChannel[] = dataset.channels.map((ch, idx) => {
    const { norm, minVal, maxVal } = normalizeChannelValues(nextRaw[idx], ch.isScatter, cofactor);
    return {
      ...ch,
      raw: nextRaw[idx],
      norm,
      minVal,
      maxVal,
    };
  });

  return {
    ...dataset,
    channels: nextChannels,
    cofactor,
    compensated: Boolean(enabled && inv && validCols),
    activeSpilloverMatrix: cloneMatrix(spilloverMatrix),
    compensationError,
  };
}

/** Re-normalize a dataset when the asinh cofactor changes while preserving compensation */
export function retransformDataset(dataset: FcsDataset, cofactor: number): FcsDataset {
  if (dataset.cofactor === cofactor) return dataset;
  const nextChannels = dataset.channels.map((ch) => {
    const { norm, minVal, maxVal } = normalizeChannelValues(ch.raw, ch.isScatter, cofactor);
    return { ...ch, norm, minVal, maxVal };
  });
  return {
    ...dataset,
    cofactor,
    channels: nextChannels,
  };
}

/**
 * Parse a real binary FCS 2.0 / 3.0 / 3.1 ArrayBuffer
 */
export function parseFcsBuffer(buffer: ArrayBuffer, filename: string, cofactor = 150, applyComp = true): FcsDataset {
  const bytes = new Uint8Array(buffer);
  const ascii = (start: number, end: number) =>
    new TextDecoder('latin1').decode(bytes.subarray(start, end));

  const version = ascii(0, 6).trim();
  if (!version.startsWith('FCS')) {
    throw new Error(`File "${filename}" does not begin with a valid FCS header (found "${version}").`);
  }

  const textStart = parseInt(ascii(10, 18).trim(), 10);
  const textEnd = parseInt(ascii(18, 26).trim(), 10);
  let dataStart = parseInt(ascii(26, 34).trim(), 10);
  let dataEnd = parseInt(ascii(34, 42).trim(), 10);

  if (Number.isNaN(textStart) || Number.isNaN(textEnd) || textEnd <= textStart) {
    throw new Error('Invalid FCS TEXT segment offsets.');
  }

  const delim = String.fromCharCode(bytes[textStart]);
  const textBody = ascii(textStart + 1, textEnd + 1);
  // Handle escaped delimiters per FCS 3.1 spec (double delimiter)
  const parts: string[] = [];
  let cur = '';
  for (let i = 0; i < textBody.length; i++) {
    if (textBody[i] === delim) {
      if (textBody[i + 1] === delim) {
        cur += delim;
        i++;
      } else {
        parts.push(cur);
        cur = '';
      }
    } else {
      cur += textBody[i];
    }
  }
  if (cur) parts.push(cur);

  const kw: Record<string, string> = {};
  for (let i = 0; i + 1 < parts.length; i += 2) {
    kw[parts[i].trim().toUpperCase()] = parts[i + 1].trim();
  }

  if (dataStart === 0 && kw['$BEGINDATA']) dataStart = parseInt(kw['$BEGINDATA'], 10);
  if (dataEnd === 0 && kw['$ENDDATA']) dataEnd = parseInt(kw['$ENDDATA'], 10);

  const nPar = parseInt(kw['$PAR'] || '0', 10);
  const nTot = parseInt(kw['$TOT'] || '0', 10);
  const dataType = (kw['$DATATYPE'] || 'F').toUpperCase();
  const byteOrd = kw['$BYTEORD'] || '1,2,3,4';
  const littleEndian = byteOrd.startsWith('1');

  if (nPar <= 0 || nTot <= 0) {
    throw new Error(`Invalid FCS metadata ($PAR=${nPar}, $TOT=${nTot}).`);
  }

  const maxEvents = Math.min(nTot, 120000);
  const uncompArrays = Array.from({ length: nPar }, () => new Float32Array(maxEvents));
  const dv = new DataView(buffer);
  const bitWidths = Array.from({ length: nPar }, (_, p) => parseInt(kw[`$P${p + 1}B`] || '32', 10));
  const rangeMaxes = Array.from({ length: nPar }, (_, p) => {
    const r = parseFloat(kw[`$P${p + 1}R`] || '');
    return Number.isFinite(r) && r > 0 ? r : undefined;
  });

  let offset = dataStart;
  const stride = Math.max(1, Math.floor(nTot / maxEvents));
  const bytesPerEvent = bitWidths.reduce((s, b) => s + Math.ceil(b / 8), 0);

  for (let ev = 0; ev < maxEvents; ev++) {
    offset = dataStart + ev * stride * bytesPerEvent;
    if (offset + bytesPerEvent > buffer.byteLength) break;
    for (let p = 0; p < nPar; p++) {
      const bits = bitWidths[p];
      let val = 0;
      if (dataType === 'F') {
        val = dv.getFloat32(offset, littleEndian);
        offset += 4;
      } else if (dataType === 'D') {
        val = dv.getFloat64(offset, littleEndian);
        offset += 8;
      } else {
        if (bits <= 8) {
          val = dv.getUint8(offset);
          offset += 1;
        } else if (bits <= 16) {
          val = dv.getUint16(offset, littleEndian);
          offset += 2;
        } else {
          val = dv.getUint32(offset, littleEndian);
          offset += 4;
        }
      }
      uncompArrays[p][ev] = Number.isFinite(val) ? val : 0;
    }
  }

  const shortNames = Array.from({ length: nPar }, (_, p) => kw[`$P${p + 1}N`] || `CH${p + 1}`);
  const stainNames = Array.from({ length: nPar }, (_, p) => kw[`$P${p + 1}S`] || '');
  const rawArrays = uncompArrays.map((arr) => new Float32Array(arr));

  // Parse $SPILLOVER / $SPILL if present; else build identity matrix on fluorescence channels
  const spillStr = kw['$SPILLOVER'] || kw['$SPILL'] || kw['SPILL'];
  let hasSpillover = false;
  let compensated = false;
  let spilloverChannels: string[] = shortNames.filter((sn) => !/fsc|ssc|time/i.test(sn));
  let spilloverMatrix: number[][] = createIdentityMatrix(spilloverChannels.length);
  let compensationError: string | null = null;

  if (spillStr) {
    const tokens = spillStr.split(',').map((t) => t.trim());
    const m = parseInt(tokens[0], 10);
    if (m > 0 && tokens.length >= 1 + m + m * m) {
      const compNames = tokens.slice(1, 1 + m);
      const colIdx = compNames.map((cn) => shortNames.findIndex((sn) => sn.toUpperCase() === cn.toUpperCase()));
      if (colIdx.every((idx) => idx >= 0)) {
        const mat: number[][] = [];
        for (let r = 0; r < m; r++) {
          mat.push(tokens.slice(1 + m + r * m, 1 + m + (r + 1) * m).map(Number));
        }
        hasSpillover = true;
        spilloverChannels = compNames;
        spilloverMatrix = mat;

        if (applyComp) {
          const inv = invertMatrix(mat);
          if (inv) {
            const tmp = new Float64Array(m);
            for (let ev = 0; ev < maxEvents; ev++) {
              for (let r = 0; r < m; r++) {
                let acc = 0;
                for (let c = 0; c < m; c++) acc += uncompArrays[colIdx[c]][ev] * inv[c][r];
                tmp[r] = acc;
              }
              for (let r = 0; r < m; r++) rawArrays[colIdx[r]][ev] = tmp[r];
            }
            compensated = true;
          } else {
            compensationError = '$SPILLOVER matrix in FCS header is singular.';
          }
        }
      }
    }
  }

  const channels: FcsChannel[] = shortNames.map((sn, p) => {
    const st = stainNames[p];
    const isScatter = /fsc|ssc|time/i.test(sn);
    const { norm, minVal, maxVal } = normalizeChannelValues(rawArrays[p], isScatter, cofactor);
    return {
      index: p,
      shortName: sn,
      stainName: st,
      displayLabel: st && st.toLowerCase() !== sn.toLowerCase() ? `${st} (${sn})` : st || sn,
      isScatter,
      raw: rawArrays[p],
      uncompRaw: uncompArrays[p],
      norm,
      minVal,
      maxVal,
      rangeMax: rangeMaxes[p],
    };
  });

  const clusterIds = computeQuickClusters(channels, maxEvents);

  return {
    id: `fcs_${filename}_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
    name: filename,
    source: 'uploaded',
    version,
    eventCount: maxEvents,
    channels,
    cofactor,
    compensated,
    hasSpillover,
    spilloverChannels,
    spilloverMatrix: cloneMatrix(spilloverMatrix),
    activeSpilloverMatrix: cloneMatrix(spilloverMatrix),
    compensationError,
    clusterIds,
    cohortKey: 'custom',
  };
}

/** Parse CSV/TSV cytometry table */
export function parseCytometryCsv(text: string, filename: string, cofactor = 150): FcsDataset {
  const lines = text.trim().split(/\r?\n/).filter(Boolean);
  if (lines.length < 3) throw new Error('Cytometry CSV must contain a header row and numeric event rows.');
  const sep = lines[0].includes('\t') ? '\t' : ',';
  const headers = lines[0].split(sep).map((h) => h.trim().replace(/^"|"$/g, ''));
  const maxEvents = Math.min(lines.length - 1, 80000);
  const rawCols = headers.map(() => new Float32Array(maxEvents));
  let validRows = 0;

  for (let i = 1; i <= maxEvents; i++) {
    const cells = lines[i].split(sep);
    if (cells.length < headers.length) continue;
    for (let c = 0; c < headers.length; c++) {
      const v = parseFloat(cells[c]);
      rawCols[c][validRows] = Number.isFinite(v) ? v : 0;
    }
    validRows++;
  }

  const channels: FcsChannel[] = headers.map((h, idx) => {
    const trimmed = rawCols[idx].slice(0, validRows);
    const uncomp = new Float32Array(trimmed);
    const isScatter = /fsc|ssc|time/i.test(h);
    const { norm, minVal, maxVal } = normalizeChannelValues(trimmed, isScatter, cofactor);
    return {
      index: idx,
      shortName: h,
      stainName: '',
      displayLabel: h,
      isScatter,
      raw: trimmed,
      uncompRaw: uncomp,
      norm,
      minVal,
      maxVal,
    };
  });

  const spilloverChannels = channels.filter((c) => !c.isScatter).map((c) => c.shortName);
  const spilloverMatrix = createIdentityMatrix(spilloverChannels.length);

  return {
    id: `csv_${filename}_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
    name: filename,
    source: 'uploaded',
    version: 'CSV Table',
    eventCount: validRows,
    channels,
    cofactor,
    compensated: false,
    hasSpillover: false,
    spilloverChannels,
    spilloverMatrix: cloneMatrix(spilloverMatrix),
    activeSpilloverMatrix: cloneMatrix(spilloverMatrix),
    compensationError: null,
    clusterIds: computeQuickClusters(channels, validRows),
    cohortKey: 'custom',
  };
}

function computeQuickClusters(channels: FcsChannel[], n: number): Uint8Array {
  const cls = new Uint8Array(n);
  const fluor = channels.filter((c) => !c.isScatter);
  if (fluor.length < 2) {
    cls.fill(1);
    return cls;
  }
  const a = fluor[0].norm;
  const b = fluor[1].norm;
  const c = fluor[2]?.norm;
  for (let i = 0; i < n; i++) {
    if (a[i] > 0.5 && b[i] <= 0.5) cls[i] = 1;
    else if (b[i] > 0.5 && c && c[i] > 0.52) cls[i] = 3;
    else if (b[i] > 0.5) cls[i] = 2;
    else cls[i] = 4;
  }
  return cls;
}

/** Realistic 4-color fluorescence spillover matrix for demo cohorts [BV421-A, APC-A, PE-A, BV711-A] */
export const DEMO_SPILLOVER_CHANNELS = ['BV421-A', 'APC-A', 'PE-A', 'BV711-A'];
export const DEMO_SPILLOVER_MATRIX: number[][] = [
  [1.0, 0.004, 0.012, 0.048],
  [0.002, 1.0, 0.008, 0.024],
  [0.011, 0.006, 1.0, 0.036],
  [0.005, 0.015, 0.009, 1.0],
];

/**
 * Generate the 3 canonical 24,000-event 7-color PBMC / TIL cohorts.
 * Generates clean compensated fluorescence signals AND synthesizes uncompensated detector
 * readings via U = C * S_demo so live compensation matrix editing visibly alters spillover.
 */
export function generateDemoCohort(kind: 'healthy' | 'tumor' | 'treated', seed: number, cofactor = 150): FcsDataset {
  const rng = mulberry32(seed);
  const N = 24000;
  const fscA = new Float32Array(N);
  const sscA = new Float32Array(N);
  const fscH = new Float32Array(N);
  const cd4 = new Float32Array(N);
  const cd8 = new Float32Array(N);
  const pd1 = new Float32Array(N);
  const tim3 = new Float32Array(N);
  const cls = new Uint8Array(N);

  const fscARaw = new Float32Array(N);
  const sscARaw = new Float32Array(N);
  const fscHRaw = new Float32Array(N);
  const cd4Raw = new Float32Array(N);
  const cd8Raw = new Float32Array(N);
  const pd1Raw = new Float32Array(N);
  const tim3Raw = new Float32Array(N);

  const exhFrac = kind === 'healthy' ? 0.06 : kind === 'tumor' ? 0.48 : 0.16;
  const pd1MidFrac = kind === 'healthy' ? 0.12 : kind === 'tumor' ? 0.24 : 0.34;
  const baseCofactor = 150;
  const toFI = (u: number) => baseCofactor * Math.sinh((u - 0.18) * 6.4);

  for (let i = 0; i < N; i++) {
    const r = rng();
    if (r < 0.14) {
      fscA[i] = 0.09 + Math.abs(randn(rng) * 0.05);
      sscA[i] = 0.08 + Math.abs(randn(rng) * 0.06);
      fscH[i] = fscA[i] + randn(rng) * 0.04;
      cls[i] = 0;
    } else if (r < 0.32) {
      fscA[i] = 0.56 + randn(rng) * 0.075;
      sscA[i] = 0.42 + randn(rng) * 0.08;
      fscH[i] = fscA[i] * 0.96 + randn(rng) * 0.03;
      cls[i] = 0;
    } else if (r < 0.52) {
      fscA[i] = 0.62 + randn(rng) * 0.09;
      sscA[i] = 0.74 + randn(rng) * 0.09;
      fscH[i] = fscA[i] * 0.94 + randn(rng) * 0.03;
      cls[i] = 0;
    } else {
      fscA[i] = 0.34 + randn(rng) * 0.055;
      sscA[i] = 0.19 + randn(rng) * 0.045;
      const isDoublet = rng() < 0.065;
      fscH[i] = isDoublet
        ? fscA[i] * 0.72 + randn(rng) * 0.04
        : fscA[i] * 0.98 + randn(rng) * 0.022;

      const sub = rng();
      if (sub < 0.42) {
        cd4[i] = 0.76 + randn(rng) * 0.075;
        cd8[i] = 0.18 + randn(rng) * 0.065;
        pd1[i] = 0.24 + randn(rng) * 0.1;
        tim3[i] = 0.19 + randn(rng) * 0.07;
        cls[i] = 1;
      } else if (sub < 0.76) {
        cd4[i] = 0.18 + randn(rng) * 0.065;
        cd8[i] = 0.78 + randn(rng) * 0.075;
        const eRoll = rng();
        if (eRoll < exhFrac) {
          pd1[i] = 0.77 + randn(rng) * 0.085;
          tim3[i] = 0.74 + randn(rng) * 0.09;
          cls[i] = 3;
        } else if (eRoll < exhFrac + pd1MidFrac) {
          pd1[i] = 0.68 + randn(rng) * 0.085;
          tim3[i] = 0.22 + randn(rng) * 0.075;
          cls[i] = 2;
        } else {
          pd1[i] = 0.2 + randn(rng) * 0.075;
          tim3[i] = 0.19 + randn(rng) * 0.07;
          cls[i] = 2;
        }
      } else {
        cd4[i] = 0.18 + randn(rng) * 0.068;
        cd8[i] = 0.19 + randn(rng) * 0.068;
        pd1[i] = 0.18 + randn(rng) * 0.06;
        tim3[i] = 0.22 + randn(rng) * 0.08;
        cls[i] = 4;
      }
    }

    fscARaw[i] = Math.max(0, fscA[i] * 250000);
    sscARaw[i] = Math.max(0, sscA[i] * 250000);
    fscHRaw[i] = Math.max(0, fscH[i] * 250000);
    cd4Raw[i] = toFI(cd4[i]);
    cd8Raw[i] = toFI(cd8[i]);
    pd1Raw[i] = toFI(pd1[i]);
    tim3Raw[i] = toFI(tim3[i]);
  }

  // Synthesize uncompensated detector readings U = C * S_demo
  const S = DEMO_SPILLOVER_MATRIX;
  const cd4Uncomp = new Float32Array(N);
  const cd8Uncomp = new Float32Array(N);
  const pd1Uncomp = new Float32Array(N);
  const tim3Uncomp = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    const c0 = cd4Raw[i];
    const c1 = cd8Raw[i];
    const c2 = pd1Raw[i];
    const c3 = tim3Raw[i];
    cd4Uncomp[i] = c0 * S[0][0] + c1 * S[1][0] + c2 * S[2][0] + c3 * S[3][0];
    cd8Uncomp[i] = c0 * S[0][1] + c1 * S[1][1] + c2 * S[2][1] + c3 * S[3][1];
    pd1Uncomp[i] = c0 * S[0][2] + c1 * S[1][2] + c2 * S[2][2] + c3 * S[3][2];
    tim3Uncomp[i] = c0 * S[0][3] + c1 * S[1][3] + c2 * S[2][3] + c3 * S[3][3];
  }

  const labelMap: Record<'healthy' | 'tumor' | 'treated', string> = {
    healthy: 'Healthy_PBMC_7Color.fcs',
    tumor: 'Tumor_TIL_Exhausted.fcs',
    treated: 'Tumor_TIL_AntiPD1.fcs',
  };

  // Consistent asinh bounds matching cofactor = 150 scaling while dynamically reacting to cofactor changes
  const flBounds = {
    minVal: Math.asinh(toFI(0) / Math.max(1, cofactor)),
    maxVal: Math.asinh(toFI(1) / Math.max(1, cofactor)),
  };
  const scBounds = { minVal: 0, maxVal: 250000 };

  const makeCh = (
    index: number,
    shortName: string,
    stainName: string,
    isScatter: boolean,
    raw: Float32Array,
    uncompRaw: Float32Array,
  ): FcsChannel => {
    const { norm, minVal, maxVal } = normalizeChannelValues(raw, isScatter, cofactor, isScatter ? scBounds : flBounds);
    return {
      index,
      shortName,
      stainName,
      displayLabel: stainName || shortName,
      isScatter,
      raw,
      uncompRaw,
      norm,
      minVal,
      maxVal,
      rangeMax: 262144,
    };
  };

  return {
    id: `demo_${kind}`,
    name: labelMap[kind],
    source: 'demo',
    version: 'FCS 3.1',
    eventCount: N,
    cofactor,
    compensated: true,
    hasSpillover: true,
    spilloverChannels: [...DEMO_SPILLOVER_CHANNELS],
    spilloverMatrix: cloneMatrix(DEMO_SPILLOVER_MATRIX),
    activeSpilloverMatrix: cloneMatrix(DEMO_SPILLOVER_MATRIX),
    compensationError: null,
    clusterIds: cls,
    cohortKey: kind,
    channels: [
      makeCh(0, 'FSC-A', 'FSC-A', true, fscARaw, new Float32Array(fscARaw)),
      makeCh(1, 'SSC-A', 'SSC-A', true, sscARaw, new Float32Array(sscARaw)),
      makeCh(2, 'FSC-H', 'FSC-H', true, fscHRaw, new Float32Array(fscHRaw)),
      makeCh(3, 'BV421-A', 'CD4-BV421', false, cd4Raw, cd4Uncomp),
      makeCh(4, 'APC-A', 'CD8-APC', false, cd8Raw, cd8Uncomp),
      makeCh(5, 'PE-A', 'PD-1-PE', false, pd1Raw, pd1Uncomp),
      makeCh(6, 'BV711-A', 'TIM-3-BV711', false, tim3Raw, tim3Uncomp),
    ],
  };
}

/**
 * Render a 2D binned density / 5% zebra contour / scatter raster data URL
 * so dense 24,000+ event clouds embed crisply inside a pure vector SVG while keeping
 * axes, ticks, gate polygons, labels, and panel badges 100% editable vector objects.
 */
export function renderBiaxialRasterDataUrl(
  xs: Float32Array,
  ys: Float32Array,
  indices: number[],
  style: 'density' | 'contour' | 'dots',
  grayscale = false,
): string {
  if (typeof document === 'undefined') return '';
  const G = 128;
  const canvas = document.createElement('canvas');
  canvas.width = G;
  canvas.height = G;
  const ctx = canvas.getContext('2d');
  if (!ctx) return '';

  if (style === 'dots') {
    ctx.clearRect(0, 0, G, G);
    ctx.fillStyle = grayscale ? 'rgba(40,40,40,0.42)' : 'rgba(60,84,136,0.42)';
    const step = Math.max(1, Math.floor(indices.length / 3200));
    for (let k = 0; k < indices.length; k += step) {
      const i = indices[k];
      const x = xs[i];
      const y = ys[i];
      if (x < 0 || x > 1 || y < 0 || y > 1) continue;
      ctx.fillRect(x * (G - 1), (1 - y) * (G - 1), 1.4, 1.4);
    }
    return canvas.toDataURL('image/png');
  }

  const grid = new Float32Array(G * G);
  for (let k = 0; k < indices.length; k++) {
    const i = indices[k];
    const gx = Math.floor(xs[i] * (G - 1));
    const gy = Math.floor((1 - ys[i]) * (G - 1));
    if (gx >= 0 && gx < G && gy >= 0 && gy < G) {
      grid[gy * G + gx] += 1;
    }
  }

  // Two-pass Gaussian-like 3x3 smoothing for clean contours
  const sm = new Float32Array(G * G);
  let mx = 0;
  for (let y = 1; y < G - 1; y++) {
    for (let x = 1; x < G - 1; x++) {
      const v =
        (grid[(y - 1) * G + x - 1] +
          2 * grid[(y - 1) * G + x] +
          grid[(y - 1) * G + x + 1] +
          2 * grid[y * G + x - 1] +
          4 * grid[y * G + x] +
          2 * grid[y * G + x + 1] +
          grid[(y + 1) * G + x - 1] +
          2 * grid[(y + 1) * G + x] +
          grid[(y + 1) * G + x + 1]) /
        16;
      sm[y * G + x] = v;
      if (v > mx) mx = v;
    }
  }

  if (mx <= 0) return canvas.toDataURL('image/png');

  const img = ctx.createImageData(G, G);
  const logMx = Math.log1p(mx);
  // Perceptually uniform Nature-compatible sequential density scale
  const stops = grayscale
    ? [
        [225, 225, 225],
        [170, 170, 170],
        [115, 115, 115],
        [65, 65, 65],
        [22, 22, 22],
      ]
    : [
        [218, 236, 246],
        [77, 187, 213],
        [0, 160, 135],
        [243, 155, 127],
        [230, 75, 53],
      ];

  for (let k = 0; k < G * G; k++) {
    const norm = Math.log1p(sm[k]) / logMx;
    if (norm <= 0.03) continue;
    if (style === 'density') {
      const s = Math.min(1, norm) * (stops.length - 1);
      const a = Math.floor(s);
      const b = Math.min(stops.length - 1, a + 1);
      const f = s - a;
      img.data[k * 4] = Math.round(stops[a][0] + (stops[b][0] - stops[a][0]) * f);
      img.data[k * 4 + 1] = Math.round(stops[a][1] + (stops[b][1] - stops[a][1]) * f);
      img.data[k * 4 + 2] = Math.round(stops[a][2] + (stops[b][2] - stops[a][2]) * f);
      img.data[k * 4 + 3] = Math.round(110 + Math.min(1, norm) * 145);
    } else {
      // Publication 5% zebra contour bands
      if (norm > 0.16) {
        const band = Math.floor(norm * 8);
        const isEdge = Math.abs(norm * 8 - Math.round(norm * 8)) < 0.16;
        const base = grayscale ? [34, 34, 34] : [60, 84, 136];
        img.data[k * 4] = base[0];
        img.data[k * 4 + 1] = base[1];
        img.data[k * 4 + 2] = base[2];
        img.data[k * 4 + 3] = isEdge ? 225 : band % 2 === 0 ? 28 : 78;
      }
    }
  }
  ctx.putImageData(img, 0, 0);
  return canvas.toDataURL('image/png');
}

/**
 * Rasterize a dense UMAP embedding (up to 3,000+ events) to a high-DPI transparent PNG data URL
 * so the SVG remains crisp and fast while axes, ticks, and cluster labels remain 100% vector.
 */
export function renderUmapRasterDataUrl(
  normX: Float32Array | number[],
  normY: Float32Array | number[],
  clusterIds: Uint8Array | number[],
  palette: string[],
  widthPx = 340,
  heightPx = 300,
): string {
  if (typeof document === 'undefined' || normX.length === 0) return '';
  const canvas = document.createElement('canvas');
  canvas.width = widthPx;
  canvas.height = heightPx;
  const ctx = canvas.getContext('2d');
  if (!ctx) return '';

  ctx.clearRect(0, 0, widthPx, heightPx);
  const n = normX.length;
  const r = n > 2000 ? 1.85 : n > 1000 ? 2.15 : 2.55;
  ctx.globalAlpha = 0.72;

  for (let i = 0; i < n; i++) {
    const cid = clusterIds[i] ?? 0;
    const col = palette[cid % Math.max(1, palette.length)] || '#4DBBD5';
    const px = normX[i] * widthPx;
    const py = (1 - normY[i]) * heightPx;
    ctx.fillStyle = col;
    ctx.beginPath();
    ctx.arc(px, py, r, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.globalAlpha = 1;
  return canvas.toDataURL('image/png');
}

/** Compute smoothed normalized [0..1] density histogram for a channel & event subset */
export function computeHistogram(normValues: Float32Array, indices: number[], bins = 48): number[] {
  const h = new Array<number>(bins).fill(0);
  if (indices.length === 0) return h;
  for (let k = 0; k < indices.length; k++) {
    const v = normValues[indices[k]];
    const b = Math.min(bins - 1, Math.max(0, Math.floor(v * bins)));
    h[b] += 1;
  }
  // Light 3-tap kernel smoothing to eliminate discretization jaggedness
  const sm = new Array<number>(bins).fill(0);
  let mx = 0;
  for (let b = 0; b < bins; b++) {
    const prev = b > 0 ? h[b - 1] : h[b];
    const next = b < bins - 1 ? h[b + 1] : h[b];
    sm[b] = 0.22 * prev + 0.56 * h[b] + 0.22 * next;
    if (sm[b] > mx) mx = sm[b];
  }
  return mx > 0 ? sm.map((v) => v / mx) : sm;
}

export function computeMedian(arr: Float32Array, indices: number[]): number {
  if (indices.length === 0) return 0;
  const step = Math.max(1, Math.floor(indices.length / 4000));
  const vals: number[] = [];
  for (let i = 0; i < indices.length; i += step) vals.push(arr[indices[i]]);
  vals.sort((a, b) => a - b);
  return Math.round(vals[Math.floor(vals.length / 2)]);
}

/** Exact float median (without rounding to integer) for asinh-scale heatmaps */
export function computeMedianFloat(arr: Float32Array, indices: number[]): number {
  if (indices.length === 0) return 0;
  const step = Math.max(1, Math.floor(indices.length / 4000));
  const vals: number[] = [];
  for (let i = 0; i < indices.length; i += step) vals.push(arr[indices[i]]);
  vals.sort((a, b) => a - b);
  const mid = Math.floor(vals.length / 2);
  return vals.length % 2 === 1 ? vals[mid] : (vals[mid - 1] + vals[mid]) / 2;
}
