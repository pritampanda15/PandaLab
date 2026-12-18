/**
 * NMRMap LC-MS Engine
 *  - Real HUPO-PSI .mzML parser using fast-xml-parser + base64 + pako zlib inflate (32/64-bit IEEE-754)
 *  - CSV parser for chromatograms (time, intensity), mass spectra (mz, intensity), and long-form LC-MS (rt, mz, intensity)
 *  - TIC / BPC computation and Extracted-Ion Chromatogram (XIC) for target m/z ± Da tolerance
 *  - Automated monoisotopic ESI adduct matching ([M+H]+, [M+Na]+, [M-H]-, etc.) with signed ppm mass error
 *  - Simulated demo LC-MS runs for Ibuprofen Ethyl Ester and Aspirin (clearly flagged as simulated)
 */

import { XMLParser } from 'fast-xml-parser';
import { inflate } from 'pako';
import { computeEsiAdducts, ExpectedAdduct, MASS_PROTON, MASS_SODIUM_ION, MASS_POTASSIUM_ION } from './chemEngine';

export interface MsScan {
  index: number;
  id: string;
  rtMin: number;
  msLevel: number;
  polarity: 'positive' | 'negative' | 'unknown';
  tic: number;
  basePeakMz: number;
  basePeakIntensity: number;
  mz: Float64Array;
  intensity: Float64Array;
}

export interface LcMsDataset {
  name: string;
  source: 'demo' | 'uploaded';
  simulated: boolean;
  chromatogramOnly: boolean;
  polarity: 'positive' | 'negative' | 'mixed';
  scans: MsScan[];
  rtMin: Float64Array;
  tic: Float64Array;
  bpc: Float64Array;
  defaultTargetMz: number;
  defaultSelectedScanIdx: number;
}

export interface XicResult {
  targetMz: number;
  toleranceDa: number;
  rtMin: Float64Array;
  intensity: Float64Array;
  maxIntensity: number;
  apexRtMin: number;
  apexScanIdx: number;
  area: number;
}

export interface AdductMatch {
  adduct: ExpectedAdduct;
  observedMz: number | null;
  observedIntensity: number;
  relIntensityPct: number;
  ppmError: number | null;
  matched: boolean;
}

const BASE64_CHARS = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';
const BASE64_LUT = new Int16Array(128).fill(-1);
for (let i = 0; i < BASE64_CHARS.length; i++) BASE64_LUT[BASE64_CHARS.charCodeAt(i)] = i;

/** Universal base64 -> Uint8Array decoder (pure JS, works in browser, Workers, and Node/Vitest) */
export function decodeBase64ToBytes(b64: string): Uint8Array {
  const clean = b64.replace(/\s+/g, '');
  if (!clean) return new Uint8Array(0);
  if (typeof atob === 'function') {
    const bin = atob(clean);
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  }
  let padLen = 0;
  if (clean.endsWith('==')) padLen = 2;
  else if (clean.endsWith('=')) padLen = 1;
  const outLen = Math.max(0, Math.floor((clean.length * 3) / 4) - padLen);
  const out = new Uint8Array(outLen);
  let o = 0;
  for (let i = 0; i < clean.length; i += 4) {
    const c0 = BASE64_LUT[clean.charCodeAt(i)] ?? 0;
    const c1 = BASE64_LUT[clean.charCodeAt(i + 1)] ?? 0;
    const c2 = i + 2 < clean.length && clean[i + 2] !== '=' ? (BASE64_LUT[clean.charCodeAt(i + 2)] ?? 0) : 0;
    const c3 = i + 3 < clean.length && clean[i + 3] !== '=' ? (BASE64_LUT[clean.charCodeAt(i + 3)] ?? 0) : 0;
    const triple = (c0 << 18) | (c1 << 12) | (c2 << 6) | c3;
    if (o < outLen) out[o++] = (triple >> 16) & 255;
    if (o < outLen) out[o++] = (triple >> 8) & 255;
    if (o < outLen) out[o++] = triple & 255;
  }
  return out;
}

/** Decode an mzML binaryDataArray payload (optional zlib + 32/64-bit little-endian IEEE-754 float) */
export function decodeMzMlBinaryArray(
  base64Payload: string,
  bitDepth: 32 | 64,
  zlibCompressed: boolean,
): Float64Array {
  let bytes = decodeBase64ToBytes(base64Payload);
  if (bytes.length === 0) return new Float64Array(0);
  if (zlibCompressed) {
    bytes = inflate(bytes);
  }
  const stride = bitDepth === 64 ? 8 : 4;
  const count = Math.floor(bytes.byteLength / stride);
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const out = new Float64Array(count);
  if (bitDepth === 64) {
    for (let i = 0; i < count; i++) out[i] = dv.getFloat64(i * 8, true);
  } else {
    for (let i = 0; i < count; i++) out[i] = dv.getFloat32(i * 4, true);
  }
  return out;
}

interface CvParamNode {
  '@_accession'?: string;
  '@_name'?: string;
  '@_value'?: string | number;
  '@_unitAccession'?: string;
  '@_unitName'?: string;
}

function asArray<T>(v: T | T[] | undefined | null): T[] {
  if (v === undefined || v === null) return [];
  return Array.isArray(v) ? v : [v];
}

function findCv(params: CvParamNode[], accession: string): CvParamNode | undefined {
  return params.find((p) => p['@_accession'] === accession);
}

/**
 * Parse a real HUPO-PSI `.mzML` file (both `<mzML>` and `<indexedmzML>` wrappers).
 * Supports 32-bit (`MS:1000521`) and 64-bit (`MS:1000523`) IEEE-754 arrays with
 * zlib (`MS:1000574`) or uncompressed (`MS:1000576`) encodings.
 */
export function parseMzML(xmlText: string, filename: string): LcMsDataset {
  const parser = new XMLParser({
    ignoreAttributes: false,
    attributeNamePrefix: '@_',
    parseAttributeValue: false,
    parseTagValue: false,
    trimValues: true,
    isArray: (tagName) =>
      tagName === 'spectrum' ||
      tagName === 'cvParam' ||
      tagName === 'scan' ||
      tagName === 'binaryDataArray' ||
      tagName === 'chromatogram',
  });

  const doc = parser.parse(xmlText) as Record<string, unknown>;
  const root =
    (doc.indexedmzML as Record<string, unknown> | undefined)?.mzML ??
    (doc.mzML as Record<string, unknown> | undefined);

  if (!root || typeof root !== 'object') {
    throw new Error('Invalid mzML file: missing <mzML> root element.');
  }

  const run = (root as Record<string, unknown>).run as Record<string, unknown> | undefined;
  if (!run) {
    throw new Error('Invalid mzML file: missing <run> element.');
  }

  const specList = run.spectrumList as Record<string, unknown> | undefined;
  const rawSpectra = asArray(specList?.spectrum as Record<string, unknown>[] | undefined);

  const scans: MsScan[] = [];
  let posCount = 0;
  let negCount = 0;

  for (let sIdx = 0; sIdx < rawSpectra.length; sIdx++) {
    const sp = rawSpectra[sIdx];
    const spCvs = asArray(sp.cvParam as CvParamNode[] | undefined);
    const msLevelCv = findCv(spCvs, 'MS:1000511');
    const msLevel = msLevelCv ? parseInt(String(msLevelCv['@_value'] ?? '1'), 10) || 1 : 1;

    let polarity: MsScan['polarity'] = 'unknown';
    if (findCv(spCvs, 'MS:1000130')) {
      polarity = 'positive';
      posCount++;
    } else if (findCv(spCvs, 'MS:1000129')) {
      polarity = 'negative';
      negCount++;
    }

    // Retention time from scanList -> scan -> cvParam (MS:1000016)
    const scanList = sp.scanList as Record<string, unknown> | undefined;
    const scanNodes = asArray(scanList?.scan as Record<string, unknown>[] | undefined);
    let rtMin = sIdx * 0.1;
    if (scanNodes.length > 0) {
      const scanCvs = asArray(scanNodes[0].cvParam as CvParamNode[] | undefined);
      const rtCv = findCv(scanCvs, 'MS:1000016');
      if (rtCv && rtCv['@_value'] !== undefined) {
        const val = parseFloat(String(rtCv['@_value']));
        if (Number.isFinite(val)) {
          const unitAcc = rtCv['@_unitAccession'] || '';
          const unitName = (rtCv['@_unitName'] || '').toLowerCase();
          const isSeconds = unitAcc === 'UO:0000010' || unitName === 'second' || unitName === 'seconds';
          rtMin = isSeconds ? val / 60 : val;
        }
      }
    }

    // Binary arrays: m/z (MS:1000514) and intensity (MS:1000515)
    const bdaList = sp.binaryDataArrayList as Record<string, unknown> | undefined;
    const bdas = asArray(bdaList?.binaryDataArray as Record<string, unknown>[] | undefined);

    let mzArr: Float64Array = new Float64Array(0);
    let intArr: Float64Array = new Float64Array(0);

    for (const bda of bdas) {
      const cvs = asArray(bda.cvParam as CvParamNode[] | undefined);
      const isMz = Boolean(findCv(cvs, 'MS:1000514'));
      const isInt = Boolean(findCv(cvs, 'MS:1000515'));
      if (!isMz && !isInt) continue;

      const bitDepth: 32 | 64 = findCv(cvs, 'MS:1000523') ? 64 : 32;
      const zlibCompressed = Boolean(findCv(cvs, 'MS:1000574'));
      const rawBin = typeof bda.binary === 'string' ? bda.binary : '';
      const decoded = decodeMzMlBinaryArray(rawBin, bitDepth, zlibCompressed);
      if (isMz) mzArr = decoded;
      else if (isInt) intArr = decoded;
    }

    const nPts = Math.min(mzArr.length, intArr.length);
    if (mzArr.length !== nPts) mzArr = mzArr.subarray(0, nPts);
    if (intArr.length !== nPts) intArr = intArr.subarray(0, nPts);

    // TIC & Base Peak from cvParam or computed directly from arrays
    const ticCv = findCv(spCvs, 'MS:1000285');
    const bpMzCv = findCv(spCvs, 'MS:1000504');
    const bpIntCv = findCv(spCvs, 'MS:1000505');

    let tic = ticCv ? parseFloat(String(ticCv['@_value'])) : NaN;
    let basePeakMz = bpMzCv ? parseFloat(String(bpMzCv['@_value'])) : NaN;
    let basePeakIntensity = bpIntCv ? parseFloat(String(bpIntCv['@_value'])) : NaN;

    if (!Number.isFinite(tic) || !Number.isFinite(basePeakMz) || !Number.isFinite(basePeakIntensity)) {
      let sum = 0;
      let maxI = 0;
      let maxMz = 0;
      for (let k = 0; k < nPts; k++) {
        const iv = intArr[k];
        if (iv > 0) sum += iv;
        if (iv > maxI) {
          maxI = iv;
          maxMz = mzArr[k];
        }
      }
      if (!Number.isFinite(tic)) tic = sum;
      if (!Number.isFinite(basePeakIntensity)) basePeakIntensity = maxI;
      if (!Number.isFinite(basePeakMz)) basePeakMz = maxMz;
    }

    scans.push({
      index: sIdx,
      id: String(sp['@_id'] ?? `scan=${sIdx + 1}`),
      rtMin,
      msLevel,
      polarity,
      tic,
      basePeakMz,
      basePeakIntensity,
      mz: mzArr,
      intensity: intArr,
    });
  }

  // Fallback: mzML file containing only <chromatogramList> without <spectrumList>
  if (scans.length === 0) {
    const chromList = run.chromatogramList as Record<string, unknown> | undefined;
    const chroms = asArray(chromList?.chromatogram as Record<string, unknown>[] | undefined);
    if (chroms.length > 0) {
      const ch = chroms[0];
      const bdaList = ch.binaryDataArrayList as Record<string, unknown> | undefined;
      const bdas = asArray(bdaList?.binaryDataArray as Record<string, unknown>[] | undefined);
      let timeArr: Float64Array = new Float64Array(0);
      let intArr: Float64Array = new Float64Array(0);
      for (const bda of bdas) {
        const cvs = asArray(bda.cvParam as CvParamNode[] | undefined);
        const isTime = Boolean(findCv(cvs, 'MS:1000595'));
        const isInt = Boolean(findCv(cvs, 'MS:1000515'));
        const bitDepth: 32 | 64 = findCv(cvs, 'MS:1000523') ? 64 : 32;
        const zlibCompressed = Boolean(findCv(cvs, 'MS:1000574'));
        const decoded = decodeMzMlBinaryArray(typeof bda.binary === 'string' ? bda.binary : '', bitDepth, zlibCompressed);
        if (isTime) timeArr = decoded;
        else if (isInt) intArr = decoded;
      }
      const n = Math.min(timeArr.length, intArr.length);
      if (n >= 2) {
        const chromScans: MsScan[] = [];
        for (let i = 0; i < n; i++) {
          chromScans.push({
            index: i,
            id: `chrom=${i}`,
            rtMin: timeArr[i],
            msLevel: 1,
            polarity: 'unknown',
            tic: intArr[i],
            basePeakMz: 0,
            basePeakIntensity: intArr[i],
            mz: new Float64Array(0),
            intensity: new Float64Array(0),
          });
        }
        return finalizeLcMsDataset(filename, chromScans, 'uploaded', false, true, 'positive');
      }
    }
    throw new Error('mzML file contained no readable MS spectra or chromatograms.');
  }

  // Prefer MS1 scans for chromatogram timeline if mixed MS1/MS2
  const ms1Scans = scans.filter((s) => s.msLevel === 1);
  const chosenScans = ms1Scans.length > 0 ? ms1Scans : scans;
  chosenScans.sort((a, b) => a.rtMin - b.rtMin);

  const polarity: LcMsDataset['polarity'] =
    posCount > 0 && negCount > 0 ? 'mixed' : negCount > 0 ? 'negative' : 'positive';

  return finalizeLcMsDataset(filename, chosenScans, 'uploaded', false, false, polarity);
}

/**
 * Parse LC-MS CSV / TSV files:
 *  - 3-column (rt, mz, intensity): full multi-scan LC-MS dataset
 *  - 2-column (mz, intensity): single-scan mass spectrum
 *  - 2-column (time/rt, intensity[, bpc]): chromatogram-only dataset
 */
export function parseLcMsCsv(text: string, filename: string): LcMsDataset {
  const lines = text.trim().split(/\r?\n/).filter((l) => l.trim().length > 0);
  if (lines.length < 2) {
    throw new Error('LC-MS CSV must contain at least 2 rows.');
  }

  const firstTokens = lines[0].split(/[,\t;]+/).map((s) => s.trim().toLowerCase());
  const hasHeader = firstTokens.some((t) => /[a-z]/.test(t));
  const dataLines = hasHeader ? lines.slice(1) : lines;

  const isThreeColHeader =
    hasHeader &&
    firstTokens.length >= 3 &&
    /rt|time|min/.test(firstTokens[0]) &&
    /m\/?z|mass/.test(firstTokens[1]);

  const isMsHeader =
    hasHeader &&
    !isThreeColHeader &&
    /m\/?z|mass|dalton/.test(firstTokens[0]);

  const isChromHeader =
    hasHeader &&
    !isThreeColHeader &&
    /rt|time|min|sec|tic|bpc/.test(firstTokens[0]);

  const parsedRows: number[][] = [];
  for (const line of dataLines) {
    const nums = line
      .split(/[,\t;]+/)
      .map((s) => parseFloat(s.trim()))
      .filter((v) => Number.isFinite(v));
    if (nums.length >= 2) parsedRows.push(nums);
  }

  if (parsedRows.length < 2) {
    throw new Error('LC-MS CSV has fewer than 2 valid numeric rows.');
  }

  // Case 1: Long-form 3-column (rt, mz, intensity)
  if (isThreeColHeader) {
    const byRt = new Map<number, { mz: number[]; int: number[] }>();
    for (const r of parsedRows) {
      const rtKey = Number(r[0].toFixed(4));
      let bucket = byRt.get(rtKey);
      if (!bucket) {
        bucket = { mz: [], int: [] };
        byRt.set(rtKey, bucket);
      }
      bucket.mz.push(r[1]);
      bucket.int.push(r[2]);
    }
    const rts = Array.from(byRt.keys()).sort((a, b) => a - b);
    const scans: MsScan[] = rts.map((rt, idx) => {
      const b = byRt.get(rt)!;
      const mz = new Float64Array(b.mz);
      const intensity = new Float64Array(b.int);
      let tic = 0;
      let maxI = 0;
      let maxMz = 0;
      for (let i = 0; i < mz.length; i++) {
        tic += Math.max(0, intensity[i]);
        if (intensity[i] > maxI) {
          maxI = intensity[i];
          maxMz = mz[i];
        }
      }
      return {
        index: idx,
        id: `rt=${rt}`,
        rtMin: rt,
        msLevel: 1,
        polarity: 'positive',
        tic,
        basePeakMz: maxMz,
        basePeakIntensity: maxI,
        mz,
        intensity,
      };
    });
    return finalizeLcMsDataset(filename, scans, 'uploaded', false, false, 'positive');
  }

  // Heuristic if no header: if max X > 60 and X is not strictly dense 0..N time steps, treat as m/z spectrum
  const maxX = Math.max(...parsedRows.map((r) => r[0]));
  const treatAsMs = isMsHeader || (!isChromHeader && maxX > 60);

  if (treatAsMs) {
    parsedRows.sort((a, b) => a[0] - b[0]);
    const mz = new Float64Array(parsedRows.map((r) => r[0]));
    const intensity = new Float64Array(parsedRows.map((r) => r[1]));
    let tic = 0;
    let maxI = 0;
    let maxMz = 0;
    for (let i = 0; i < mz.length; i++) {
      tic += Math.max(0, intensity[i]);
      if (intensity[i] > maxI) {
        maxI = intensity[i];
        maxMz = mz[i];
      }
    }
    const scan: MsScan = {
      index: 0,
      id: 'ms-csv',
      rtMin: 0,
      msLevel: 1,
      polarity: 'positive',
      tic,
      basePeakMz: maxMz,
      basePeakIntensity: maxI,
      mz,
      intensity,
    };
    return finalizeLcMsDataset(filename, [scan], 'uploaded', false, false, 'positive');
  }

  // Case 3: Chromatogram CSV (time, tic[, bpc])
  parsedRows.sort((a, b) => a[0] - b[0]);
  const scans: MsScan[] = parsedRows.map((r, idx) => ({
    index: idx,
    id: `chrom=${idx}`,
    rtMin: r[0],
    msLevel: 1,
    polarity: 'positive',
    tic: r[1],
    basePeakMz: 0,
    basePeakIntensity: r[2] ?? r[1],
    mz: new Float64Array(0),
    intensity: new Float64Array(0),
  }));
  return finalizeLcMsDataset(filename, scans, 'uploaded', false, true, 'positive');
}

function finalizeLcMsDataset(
  name: string,
  scans: MsScan[],
  source: 'demo' | 'uploaded',
  simulated: boolean,
  chromatogramOnly: boolean,
  polarity: LcMsDataset['polarity'],
): LcMsDataset {
  const n = scans.length;
  const rtMin = new Float64Array(n);
  const tic = new Float64Array(n);
  const bpc = new Float64Array(n);
  let bestIdx = 0;
  let bestTic = -1;

  for (let i = 0; i < n; i++) {
    rtMin[i] = scans[i].rtMin;
    tic[i] = scans[i].tic;
    bpc[i] = scans[i].basePeakIntensity;
    if (scans[i].tic > bestTic) {
      bestTic = scans[i].tic;
      bestIdx = i;
    }
  }

  const defaultTargetMz = scans[bestIdx]?.basePeakMz || 235.1693;
  return {
    name,
    source,
    simulated,
    chromatogramOnly,
    polarity,
    scans,
    rtMin,
    tic,
    bpc,
    defaultTargetMz: Number(defaultTargetMz.toFixed(4)),
    defaultSelectedScanIdx: bestIdx,
  };
}

/**
 * Compute an Extracted-Ion Chromatogram (XIC) across all scans for `targetMz ± toleranceDa`.
 */
export function extractXic(dataset: LcMsDataset, targetMz: number, toleranceDa: number): XicResult {
  const n = dataset.scans.length;
  const intensity = new Float64Array(n);
  const tol = Math.max(1e-4, Math.abs(toleranceDa));
  let maxIntensity = 0;
  let apexScanIdx = 0;

  for (let s = 0; s < n; s++) {
    const scan = dataset.scans[s];
    let sum = 0;
    const mz = scan.mz;
    const inten = scan.intensity;
    for (let k = 0; k < mz.length; k++) {
      if (Math.abs(mz[k] - targetMz) <= tol) {
        sum += inten[k];
      }
    }
    intensity[s] = sum;
    if (sum > maxIntensity) {
      maxIntensity = sum;
      apexScanIdx = s;
    }
  }

  // Trapezoidal integration over retention time (minutes)
  let area = 0;
  for (let i = 1; i < n; i++) {
    const dt = Math.max(0, dataset.rtMin[i] - dataset.rtMin[i - 1]);
    area += 0.5 * (intensity[i - 1] + intensity[i]) * dt;
  }

  return {
    targetMz,
    toleranceDa: tol,
    rtMin: dataset.rtMin,
    intensity,
    maxIntensity,
    apexRtMin: dataset.rtMin[apexScanIdx] ?? 0,
    apexScanIdx,
    area,
  };
}

/**
 * Match theoretical monoisotopic ESI adducts ([M+H]+, [M+Na]+, [M-H]-, etc.)
 * from a compound's exact monoisotopic mass against an observed MS scan, flagging ppm matches.
 */
export function matchAdductsToScan(
  scan: MsScan | undefined,
  exactMass: number,
  ppmTolerance = 15,
): AdductMatch[] {
  const adducts = computeEsiAdducts(exactMass);
  if (!scan || scan.mz.length === 0) {
    return adducts.map((adduct) => ({
      adduct,
      observedMz: null,
      observedIntensity: 0,
      relIntensityPct: 0,
      ppmError: null,
      matched: false,
    }));
  }

  const maxScanInt = Math.max(1e-9, scan.basePeakIntensity || Math.max(...Array.from(scan.intensity)));

  return adducts.map((adduct) => {
    const searchDa = Math.max(0.05, (adduct.mz * Math.max(ppmTolerance, 25)) / 1e6);
    let bestMz: number | null = null;
    let bestInt = 0;
    let bestAbsPpm = Infinity;

    for (let k = 0; k < scan.mz.length; k++) {
      const m = scan.mz[k];
      const iv = scan.intensity[k];
      if (iv <= 0) continue;
      if (Math.abs(m - adduct.mz) <= searchDa) {
        const ppm = ((m - adduct.mz) / adduct.mz) * 1e6;
        // Prefer strongest peak within ppmTolerance, or closest peak if outside
        const within = Math.abs(ppm) <= ppmTolerance;
        const bestWithin = bestAbsPpm <= ppmTolerance;
        if ((within && (!bestWithin || iv > bestInt)) || (!bestWithin && Math.abs(ppm) < bestAbsPpm)) {
          bestMz = m;
          bestInt = iv;
          bestAbsPpm = Math.abs(ppm);
        }
      }
    }

    if (bestMz === null) {
      return {
        adduct,
        observedMz: null,
        observedIntensity: 0,
        relIntensityPct: 0,
        ppmError: null,
        matched: false,
      };
    }

    const signedPpm = ((bestMz - adduct.mz) / adduct.mz) * 1e6;
    return {
      adduct,
      observedMz: Number(bestMz.toFixed(4)),
      observedIntensity: bestInt,
      relIntensityPct: Number(((bestInt / maxScanInt) * 100).toFixed(1)),
      ppmError: Number(signedPpm.toFixed(2)),
      matched: Math.abs(signedPpm) <= ppmTolerance && bestInt / maxScanInt >= 0.005,
    };
  });
}

/**
 * Generate a realistic simulated ESI-LC-MS dataset for Ibuprofen Ethyl Ester or Aspirin
 * (explicitly marked `simulated: true` in UI and Methods).
 */
export function generateDemoLcMs(compound: 'ibuprofen_ester' | 'aspirin' = 'ibuprofen_ester'): LcMsDataset {
  const nScans = 120;
  const maxRt = 10.0;
  const exactMass = compound === 'ibuprofen_ester' ? 234.16198 : 180.04226;
  const mh = exactMass + MASS_PROTON;
  const mna = exactMass + MASS_SODIUM_ION;
  const mk = exactMass + MASS_POTASSIUM_ION;
  const mMinusH = exactMass - MASS_PROTON;
  const cCount = compound === 'ibuprofen_ester' ? 15 : 9;
  const m1Ratio = cCount * 0.011; // ~1.1% per carbon for 13C M+1 isotope peak
  const m2Ratio = (cCount * (cCount - 1) * 0.011 * 0.011) / 2 + 0.004;

  const mainRt = compound === 'ibuprofen_ester' ? 6.15 : 3.85;
  const impRt = compound === 'ibuprofen_ester' ? 4.42 : 4.92;
  const impMz = compound === 'ibuprofen_ester' ? 207.1380 : 139.0390; // Hydrolyzed ibuprofen / salicylic acid [M+H]+
  const fragMz = compound === 'ibuprofen_ester' ? 161.1325 : 121.0284; // Acylium / decarboxylation fragment

  const scans: MsScan[] = [];
  let rng = compound === 'ibuprofen_ester' ? 4242 : 9191;
  const nextRand = () => {
    rng = (rng * 1664525 + 1013904223) >>> 0;
    return rng / 4294967296;
  };

  for (let i = 0; i < nScans; i++) {
    const rt = Number(((i / (nScans - 1)) * maxRt).toFixed(3));
    // Asymmetric Gaussian / EMG-like elution profiles
    const solventFront = 2.8e4 * Math.exp(-0.5 * ((rt - 0.85) / 0.16) ** 2);
    const mainEnv = 4.6e5 * Math.exp(-0.5 * ((rt - mainRt) / (rt > mainRt ? 0.22 : 0.17)) ** 2);
    const impEnv = 9.5e4 * Math.exp(-0.5 * ((rt - impRt) / 0.19) ** 2);

    const peaks: [number, number][] = [
      // Background / solvent matrix ions
      [102.1277, 1.4e4 + solventFront * 0.7 + nextRand() * 1200],
      [149.0233, 9.0e3 + solventFront * 0.9 + nextRand() * 900],
      [214.0891, 6.5e3 + solventFront * 0.5 + nextRand() * 700],
    ];

    if (impEnv > 800) {
      peaks.push([impMz + 0.0003, impEnv]);
      peaks.push([impMz + 1.0034, impEnv * 0.11]);
      peaks.push([impMz + 21.9819, impEnv * 0.24]);
    }

    if (mainEnv > 800) {
      // Tiny realistic calibration offset (~ +2.1 ppm)
      const calShift = (mh * 2.1) / 1e6;
      peaks.push([fragMz, mainEnv * 0.28]);
      peaks.push([mh + calShift, mainEnv]);
      peaks.push([mh + 1.00335 + calShift, mainEnv * m1Ratio]);
      peaks.push([mh + 2.0067 + calShift, mainEnv * m2Ratio]);
      peaks.push([mna + (mna * 1.8) / 1e6, mainEnv * 0.42]);
      peaks.push([mna + 1.00335, mainEnv * 0.42 * m1Ratio]);
      peaks.push([mk - (mk * 2.4) / 1e6, mainEnv * 0.11]);
      // Include weak diagnostic deprotonated ion signal for testing negative-ion lookup too
      peaks.push([mMinusH + (mMinusH * 1.5) / 1e6, mainEnv * 0.04]);
    }

    peaks.sort((a, b) => a[0] - b[0]);
    const mz = new Float64Array(peaks.map((p) => p[0]));
    const intensity = new Float64Array(peaks.map((p) => p[1]));

    let tic = 0;
    let maxI = 0;
    let maxMz = 0;
    for (let k = 0; k < mz.length; k++) {
      tic += intensity[k];
      if (intensity[k] > maxI) {
        maxI = intensity[k];
        maxMz = mz[k];
      }
    }

    scans.push({
      index: i,
      id: `scan=${i + 1}`,
      rtMin: rt,
      msLevel: 1,
      polarity: 'positive',
      tic,
      basePeakMz: maxMz,
      basePeakIntensity: maxI,
      mz,
      intensity,
    });
  }

  return finalizeLcMsDataset(
    compound === 'ibuprofen_ester' ? 'Ibuprofen_EthylEster_ESI_LCMS.mzML (simulated)' : 'Aspirin_ESI_LCMS.mzML (simulated)',
    scans,
    'demo',
    true,
    false,
    'positive',
  );
}
