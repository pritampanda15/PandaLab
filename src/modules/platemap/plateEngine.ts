/**
 * PlateMap Engine — Open-Source Plate Reader, ELISA & HTS Analysis Core
 * Replaces SoftMax Pro / BioTek Gen5 / GraphPad Prism plate workflows:
 *  - Universal parsers: 96-well (8x12) & 384-well (16x24) plate-grid blocks
 *    (SoftMax Pro, BioTek Gen5 incl. interleaved dual-wavelength, Tecan, BMG LABTECH)
 *    and long-format CSV (`Well, Value[, Wavelength]` or multi-wavelength columns)
 *  - Dual-wavelength optical correction (e.g. 450 nm − 570 nm) & blank subtraction
 *  - Damped Levenberg–Marquardt 4PL & 5PL (Gottschalk–Dunn) nonlinear least-squares
 *    with exact asymptotic SE & 95% CI via `nonlinearParamUncertainty` (`src/lib/stats.ts`)
 *  - Linear and log–log standard curves via `linearRegression` (`src/lib/stats.ts`)
 *  - Unknown back-calculation × dilution with LLOQ/ULOQ flags, replicate CV%, standard recovery %
 *  - HTS screening QC: Zhang et al. (1999) Z'-factor, S/B ratio, S/N ratio
 *  - Per-compound IC50 / pIC50 fitting from 384-well dose-response rows
 */

import {
  invertSquare,
  linearRegression,
  nonlinearParamUncertainty,
  summarize,
  Summary,
  tQuantile,
} from '../../lib/stats';

export type PlateFormat = 96 | 384;
export type WellRole = 'empty' | 'blank' | 'standard' | 'unknown' | 'pos_ctrl' | 'neg_ctrl';
export type CurveModel = '4pl' | '5pl' | 'linear' | 'log-log';
export type WeightingMode = 'none' | '1/y' | '1/y2';
export type PlateSourceFormat = 'softmax' | 'gen5' | 'tecan' | 'bmg' | 'long-csv' | 'matrix-csv' | 'demo';
export type AssayViewMode = 'elisa' | 'screening';

export const ROW_LETTERS = 'ABCDEFGHIJKLMNOP';

export interface WellAssignment {
  role: WellRole;
  sampleName?: string;
  conc?: number;
  dilution?: number;
}

export type PlateLayoutMap = Record<string, WellAssignment>;

export interface WavelengthLayer {
  id: string;
  label: string;
  nm?: number;
  grid: (number | null)[][];
}

export interface PlateDataset {
  name: string;
  sourceFormat: PlateSourceFormat;
  format: PlateFormat;
  rows: number;
  cols: number;
  signalUnit: string;
  concUnit: string;
  wavelengths: WavelengthLayer[];
  defaultPrimaryId: string;
  defaultReferenceId: string | null;
}

export interface SerialDilutionSpec {
  startRow: number;
  startCol: number;
  direction: 'down' | 'right';
  topConc: number;
  dilutionFactor: number;
  steps: number;
  replicates: number;
  role: 'standard' | 'unknown';
  sampleName?: string;
  dilution?: number;
  format: PlateFormat;
}

export interface FittedParam {
  name: string;
  symbol: string;
  value: number;
  se: number;
  ci95: [number, number];
}

export interface StandardCurveFit {
  model: CurveModel;
  weighting: WeightingMode;
  params: FittedParam[];
  bottom: number;
  top: number;
  ec50: number;
  /** Exact concentration producing 50% response between bottom & top (equals ec50 for 4PL) */
  ec50True: number;
  ec50Se: number;
  ec50Ci95: [number, number];
  /** Log10-parameterized 95% CI guaranteed strictly positive on log scales */
  ec50LogCi95: [number, number];
  hill: number;
  hillSe: number;
  asym: number;
  asymSe: number;
  slope: number;
  intercept: number;
  r2: number;
  adjR2: number;
  rmse: number;
  aicc: number;
  dof: number;
  n: number;
  lloq: number;
  uloq: number;
  yAtLloq: number;
  yAtUloq: number;
  increasing: boolean;
  predict: (x: number) => number;
  invert: (y: number) => number;
  curvePoints: { x: number; y: number }[];
}

export interface StandardLevelResult {
  conc: number;
  wellIds: string[];
  netSignals: number[];
  meanSignal: number;
  sdSignal: number;
  cvPct: number;
  backCalcConc: number;
  recoveryPct: number;
  recoveryOk: boolean;
}

export type QuantificationFlag = 'in_range' | 'below_lloq' | 'above_uloq' | 'no_fit';

export interface UnknownWellResult {
  wellId: string;
  row: number;
  col: number;
  sampleName: string;
  dilution: number;
  rawSignal: number | null;
  correctedSignal: number | null;
  netSignal: number | null;
  wellConc: number;
  adjustedConc: number;
  flag: QuantificationFlag;
  nominalConc?: number;
  recoveryPct?: number;
}

export interface UnknownGroupResult {
  sampleName: string;
  dilution: number;
  n: number;
  nInRange: number;
  wells: UnknownWellResult[];
  signalMean: number;
  signalSd: number;
  signalCvPct: number;
  inWellConcMean: number;
  concMean: number;
  concSd: number;
  concSem: number;
  concCi95: [number, number];
  concCvPct: number;
  flag: QuantificationFlag | 'partial_oor';
  highCv: boolean;
}

export interface ScreeningQcResult {
  posSummary: Summary;
  negSummary: Summary;
  posCvPct: number;
  negCvPct: number;
  zPrime: number;
  sbRatio: number;
  snRatio: number;
  signalWindow: number;
  tier: 'excellent' | 'marginal' | 'unusable';
  assayDirection: 'inhibition' | 'activation';
  posWells: { wellId: string; wellIndex: number; value: number }[];
  negWells: { wellId: string; wellIndex: number; value: number }[];
  otherWells: { wellId: string; wellIndex: number; value: number; role: WellRole }[];
}

export type CompoundCall = 'active' | 'partial' | 'inactive' | 'poor_fit';

export interface CompoundDoseResponse {
  name: string;
  n: number;
  concentrations: number[];
  fit: StandardCurveFit | null;
  ic50: number;
  ic50Se: number;
  ic50Ci95: [number, number];
  ic50LogCi95: [number, number];
  pIC50: number;
  hill: number;
  top: number;
  bottom: number;
  r2: number;
  maxInhibitionPct: number;
  maxConc: number;
  minConc: number;
  status: CompoundCall;
  points: { conc: number; signal: number; pctInhibition: number | null; wellId: string }[];
}

export interface PlateAnalysisOptions {
  primaryWavelengthId: string;
  referenceWavelengthId: string | null;
  subtractBlank: boolean;
  model: CurveModel;
  weighting: WeightingMode;
  customLloq?: number | null;
  customUloq?: number | null;
}

export interface PlateAnalysisResult {
  correctedGrid: (number | null)[][];
  netGrid: (number | null)[][];
  signalMin: number;
  signalMax: number;
  blankSummary: Summary & { cvPct: number; wellIds: string[] };
  standardLevels: StandardLevelResult[];
  meanRecoveryPct: number;
  standardCurve: StandardCurveFit | null;
  unknownWells: UnknownWellResult[];
  unknownGroups: UnknownGroupResult[];
  screeningQc: ScreeningQcResult | null;
  compoundFits: CompoundDoseResponse[];
  recommendedView: AssayViewMode;
}

// ── Coordinate & Plate Helpers ────────────────────────────────────────────────

export function getPlateDimensions(format: PlateFormat): { rows: number; cols: number } {
  return format === 384 ? { rows: 16, cols: 24 } : { rows: 8, cols: 12 };
}

export function wellId(row: number, col: number): string {
  return `${ROW_LETTERS[row] ?? '?'}${col + 1}`;
}

export function parseWellId(raw: string): { row: number; col: number } | null {
  const m = raw.trim().toUpperCase().match(/^([A-P])\s*0?([1-9]|1[0-9]|2[0-4])$/);
  if (!m) return null;
  const row = ROW_LETTERS.indexOf(m[1]);
  const col = parseInt(m[2], 10) - 1;
  if (row < 0 || col < 0 || col >= 24) return null;
  return { row, col };
}

export function createEmptyGrid(rows: number, cols: number): (number | null)[][] {
  return Array.from({ length: rows }, () => new Array<number | null>(cols).fill(null));
}

export function applySerialDilution(layout: PlateLayoutMap, spec: SerialDilutionSpec): PlateLayoutMap {
  const { rows, cols } = getPlateDimensions(spec.format);
  const next: PlateLayoutMap = { ...layout };
  const factor = Math.max(1.0001, spec.dilutionFactor);
  const steps = Math.max(1, Math.round(spec.steps));
  const reps = Math.max(1, Math.round(spec.replicates));
  const dilution = spec.dilution && spec.dilution > 0 ? spec.dilution : 1;

  for (let s = 0; s < steps; s++) {
    const rawConc = spec.topConc / Math.pow(factor, s);
    const conc = Number(rawConc.toPrecision(6));
    for (let rIdx = 0; rIdx < reps; rIdx++) {
      const r = spec.direction === 'down' ? spec.startRow + s : spec.startRow + rIdx;
      const c = spec.direction === 'down' ? spec.startCol + rIdx : spec.startCol + s;
      if (r < 0 || r >= rows || c < 0 || c >= cols) continue;
      const id = wellId(r, c);
      next[id] =
        spec.role === 'standard'
          ? { role: 'standard', conc }
          : {
              role: 'unknown',
              sampleName: spec.sampleName?.trim() || `Compound ${ROW_LETTERS[r]}`,
              conc,
              dilution,
            };
    }
  }
  return next;
}

// ── Deterministic Seeded PRNG for Demos ───────────────────────────────────────

function mulberry32(seed: number): () => number {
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
  return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
}

// ── Universal Plate Reader File Parsers ───────────────────────────────────────

function splitDelimitedLine(line: string, delim: string): string[] {
  if (delim === 'whitespace') {
    return line.trim().split(/\s+/);
  }
  const out: string[] = [];
  let cur = '';
  let inQuotes = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (ch === '"') {
      if (inQuotes && line[i + 1] === '"') {
        cur += '"';
        i++;
      } else {
        inQuotes = !inQuotes;
      }
    } else if (ch === delim && !inQuotes) {
      out.push(cur.trim());
      cur = '';
    } else {
      cur += ch;
    }
  }
  out.push(cur.trim());
  return out;
}

function detectDelimiter(lines: string[]): string {
  const sample = lines.slice(0, 60);
  let tabs = 0;
  let commas = 0;
  let semis = 0;
  for (const l of sample) {
    tabs += (l.match(/\t/g) || []).length;
    commas += (l.match(/,/g) || []).length;
    semis += (l.match(/;/g) || []).length;
  }
  if (tabs >= commas && tabs >= semis && tabs > 0) return '\t';
  if (semis > commas && semis > 0) return ';';
  if (commas > 0) return ',';
  return 'whitespace';
}

function parseNumberCell(raw: string | undefined): number | null {
  if (!raw) return null;
  const s = raw.trim().replace(/^"|"$/g, '');
  if (!s) return null;
  if (/^(ovrflw|over|nan|na|n\/a|#n\/a|-|null|empty|blank)$/i.test(s)) return null;
  // Handle European decimal comma only when string has single comma & no dots
  const normalized = /^\-?\d+,\d+$/.test(s) ? s.replace(',', '.') : s;
  const n = Number(normalized);
  return Number.isFinite(n) ? n : null;
}

function extractWavelengthNm(text: string): number | undefined {
  const nmExplicit = text.match(/(\d{3}(?:\.\d+)?)\s*nm\b/i);
  if (nmExplicit) {
    const v = Number(nmExplicit[1]);
    if (v >= 200 && v <= 1000) return Math.round(v);
  }
  const keyed = text.match(/(?:wavelength|lambda|od|abs|read\s*\d*[:_\s-]*|raw\s*data\s*\(?|em|ex)[\s:=_-]*(\d{3})\b/i);
  if (keyed) {
    const v = Number(keyed[1]);
    if (v >= 200 && v <= 1000) return v;
  }
  const standalone = text.trim().match(/^(\d{3})$/);
  if (standalone) {
    const v = Number(standalone[1]);
    if (v >= 200 && v <= 1000) return v;
  }
  return undefined;
}

function detectSourceFormat(text: string): PlateSourceFormat {
  const head = text.slice(0, 2500);
  if (/##BLOCKS|SoftMax|~End|Plate:\s/i.test(head)) return 'softmax';
  if (/BioTek|Gen5|Synergy|Epoch|Cytation/i.test(head)) return 'gen5';
  if (/Tecan|Magellan|Spark|Infinite/i.test(head)) return 'tecan';
  if (/BMG|CLARIOstar|PHERAstar|FLUOstar|SPECTROstar/i.test(head)) return 'bmg';
  return 'matrix-csv';
}

function chooseDefaultWavelengths(layers: WavelengthLayer[]): {
  primaryId: string;
  referenceId: string | null;
} {
  if (layers.length === 0) return { primaryId: 'wl_0', referenceId: null };
  if (layers.length === 1) return { primaryId: layers[0].id, referenceId: null };

  // Prefer classic ELISA absorbance pairing (e.g. 450 nm primary, 570/540/620/630/650 nm reference)
  const refCand = layers.find(
    (l, i) =>
      i > 0 &&
      (/ref|background|corr/i.test(l.label) ||
        (l.nm !== undefined && l.nm >= 540 && l.nm <= 700 && layers[0].nm !== undefined && layers[0].nm < l.nm)),
  );
  if (refCand) {
    return { primaryId: layers[0].id, referenceId: refCand.id };
  }
  // If 2 layers both have nm values and the second is higher, auto-pair
  if (layers.length === 2 && layers[0].nm && layers[1].nm) {
    return { primaryId: layers[0].id, referenceId: layers[1].id };
  }
  return { primaryId: layers[0].id, referenceId: null };
}

function inferSignalUnit(layers: WavelengthLayer[], text: string): string {
  if (/\bRLU\b|luminescen/i.test(text)) return 'RLU';
  if (/\bRFU\b|fluorescen/i.test(text)) return 'RFU';
  if (/\bOD\b|absorban|\d{3}\s*nm/i.test(text) || layers.some((l) => l.nm !== undefined)) return 'OD';
  const vals = layers.flatMap((l) => l.grid.flat()).filter((v): v is number => v !== null);
  const maxV = vals.length ? Math.max(...vals) : 0;
  return maxV > 20 ? 'RLU' : 'OD';
}

function tryParseLongFormat(lines: string[], delim: string, filename: string, fullText: string): PlateDataset | null {
  for (let i = 0; i < Math.min(40, lines.length); i++) {
    const cells = splitDelimitedLine(lines[i], delim);
    if (cells.length < 2) continue;
    const lower = cells.map((c) => c.toLowerCase().trim());

    const wellIdx = lower.findIndex((c) => /^(well(\s*(id|pos|position|name))?|position|pos)$/.test(c));
    const rowIdx = lower.findIndex((c) => /^well\s*row$|^row$/.test(c));
    const colIdx = lower.findIndex((c) => /^well\s*col(umn)?$|^col(umn)?$/.test(c));

    if (wellIdx < 0 && !(rowIdx >= 0 && colIdx >= 0)) continue;

    const wlColIdx = lower.findIndex((c) => /^(wavelength|channel|lambda|read|nm|filter)$/.test(c));

    // Find value column(s)
    const valColIndices: number[] = [];
    for (let c = 0; c < lower.length; c++) {
      if (c === wellIdx || c === rowIdx || c === colIdx || c === wlColIdx) continue;
      if (
        /^(value|val|od\d*|abs(orbance)?\d*|signal|rfu|rlu|raw(\s*data.*)?|measurement|intensity|counts|result|\d{3}\s*(nm)?)$/.test(
          lower[c],
        ) ||
        extractWavelengthNm(cells[c]) !== undefined
      ) {
        valColIndices.push(c);
      }
    }

    // Fallback: inspect next data row for numeric columns
    if (valColIndices.length === 0 && i + 1 < lines.length) {
      const nextCells = splitDelimitedLine(lines[i + 1], delim);
      for (let c = 0; c < nextCells.length; c++) {
        if (c === wellIdx || c === rowIdx || c === colIdx || c === wlColIdx) continue;
        if (parseNumberCell(nextCells[c]) !== null) valColIndices.push(c);
      }
    }
    if (valColIndices.length === 0) continue;

    // Parse entries
    const entries: { row: number; col: number; layerKey: string; label: string; nm?: number; value: number }[] = [];
    let maxRow = 0;
    let maxCol = 0;

    for (let r = i + 1; r < lines.length; r++) {
      const rowCells = splitDelimitedLine(lines[r], delim);
      if (rowCells.length < 2) continue;

      let pos: { row: number; col: number } | null = null;
      if (wellIdx >= 0) {
        pos = parseWellId(rowCells[wellIdx] || '');
      } else if (rowIdx >= 0 && colIdx >= 0) {
        pos = parseWellId(`${(rowCells[rowIdx] || '').trim()}${(rowCells[colIdx] || '').trim()}`);
      }
      if (!pos) continue;

      if (wlColIdx >= 0 && valColIndices.length === 1) {
        const val = parseNumberCell(rowCells[valColIndices[0]]);
        if (val === null) continue;
        const wlRaw = (rowCells[wlColIdx] || 'Primary').trim() || 'Primary';
        const nm = extractWavelengthNm(wlRaw);
        const label = nm ? `${nm} nm` : wlRaw;
        entries.push({ row: pos.row, col: pos.col, layerKey: label, label, nm, value: val });
        if (pos.row > maxRow) maxRow = pos.row;
        if (pos.col > maxCol) maxCol = pos.col;
      } else {
        for (const vc of valColIndices) {
          const val = parseNumberCell(rowCells[vc]);
          if (val === null) continue;
          const hdr = cells[vc] || `Channel ${vc + 1}`;
          const nm = extractWavelengthNm(hdr);
          const label = nm ? `${nm} nm` : hdr;
          entries.push({ row: pos.row, col: pos.col, layerKey: label, label, nm, value: val });
          if (pos.row > maxRow) maxRow = pos.row;
          if (pos.col > maxCol) maxCol = pos.col;
        }
      }
    }

    if (entries.length < 4) continue;

    const format: PlateFormat = maxRow >= 8 || maxCol >= 12 ? 384 : 96;
    const { rows, cols } = getPlateDimensions(format);
    const layerMap = new Map<string, WavelengthLayer>();

    for (const e of entries) {
      let layer = layerMap.get(e.layerKey);
      if (!layer) {
        layer = {
          id: `wl_${layerMap.size}`,
          label: e.label,
          nm: e.nm,
          grid: createEmptyGrid(rows, cols),
        };
        layerMap.set(e.layerKey, layer);
      }
      if (e.row < rows && e.col < cols) {
        layer.grid[e.row][e.col] = e.value;
      }
    }

    const wavelengths = Array.from(layerMap.values());
    const { primaryId, referenceId } = chooseDefaultWavelengths(wavelengths);

    return {
      name: filename.replace(/\.[^.]+$/, ''),
      sourceFormat: 'long-csv',
      format,
      rows,
      cols,
      signalUnit: inferSignalUnit(wavelengths, fullText),
      concUnit: 'pg/mL',
      wavelengths,
      defaultPrimaryId: primaryId,
      defaultReferenceId: referenceId,
    };
  }
  return null;
}

function isColumnHeaderRow(cells: string[]): { colStartIdx: number; colCount: number } | null {
  // Look for consecutive integers 1, 2, 3, ..., N (N >= 8, usually 12 or 24)
  for (let start = 0; start <= Math.min(3, cells.length - 8); start++) {
    let expected = 1;
    let matched = 0;
    for (let k = start; k < cells.length; k++) {
      const cleaned = cells[k].trim().replace(/^0+/, '');
      if (cleaned === String(expected)) {
        matched++;
        expected++;
      } else if (matched > 0) {
        break;
      } else {
        break;
      }
    }
    if (matched >= 8) {
      return { colStartIdx: start, colCount: matched };
    }
  }
  return null;
}

interface ParsedBlock {
  label: string;
  nm?: number;
  rowsMap: Map<number, (number | null)[]>;
  maxCol: number;
}

function tryParseMatrixBlocks(lines: string[], delim: string, filename: string, fullText: string): PlateDataset | null {
  const blocks: ParsedBlock[] = [];
  let pendingLabel = '';
  let pendingNm: number | undefined;
  let i = 0;

  while (i < lines.length) {
    const rawLine = lines[i].trim();
    if (!rawLine) {
      i++;
      continue;
    }

    // Check metadata lines for wavelength hints (SoftMax Pro / Gen5 / Tecan / BMG)
    const cells = splitDelimitedLine(lines[i], delim);
    const colHdr = isColumnHeaderRow(cells);

    // Check if this line itself starts a labeled plate block without explicit 1..12 header (A, v1, v2, ...)
    const firstUpper = (cells[0] || '').trim().toUpperCase();
    const startsWithRowA =
      !colHdr &&
      firstUpper === 'A' &&
      cells.length >= 9 &&
      cells.slice(1, 9).filter((c) => parseNumberCell(c) !== null).length >= 6;

    if (!colHdr && !startsWithRowA) {
      const nmFound = extractWavelengthNm(rawLine);
      if (nmFound !== undefined) {
        pendingNm = nmFound;
        pendingLabel = `${nmFound} nm`;
      } else if (
        /(?:read\s*\d+|wavelength|raw\s*data|fluorescence|luminescence|absorbance|label\s*\d+|plate\s*\d+)/i.test(rawLine)
      ) {
        pendingLabel = rawLine.replace(/[\t,;]+/g, ' ').trim().slice(0, 32);
      }
      i++;
      continue;
    }

    // We found a matrix block!
    const colStart = colHdr ? colHdr.colStartIdx : 1;
    const expectedCols = colHdr ? colHdr.colCount : cells.length - 1;
    const labelCol = Math.max(0, colStart - 1);

    if (colHdr) i++; // advance past 1..12 header row

    // Support Gen5 interleaved multi-wavelength rows within a single grid block!
    const subBlocks = new Map<string, ParsedBlock>();
    const defaultKey = pendingLabel || (pendingNm ? `${pendingNm} nm` : `Read ${blocks.length + 1}`);
    const ensureSubBlock = (key: string, nm?: number): ParsedBlock => {
      let b = subBlocks.get(key);
      if (!b) {
        b = { label: key, nm, rowsMap: new Map(), maxCol: 0 };
        subBlocks.set(key, b);
      }
      return b;
    };

    let lastRowIdx = -1;
    let blockRowsRead = 0;

    while (i < lines.length) {
      const line = lines[i];
      if (!line.trim()) {
        if (blockRowsRead > 0) break;
        i++;
        continue;
      }
      if (/^~End\b/i.test(line.trim())) {
        i++;
        break;
      }
      const rCells = splitDelimitedLine(line, delim);
      if (isColumnHeaderRow(rCells) && blockRowsRead > 0) break;

      const rowToken = (rCells[labelCol] || '').trim().toUpperCase();
      let rowIndex = -1;
      if (/^[A-P]$/.test(rowToken)) {
        rowIndex = ROW_LETTERS.indexOf(rowToken);
        lastRowIdx = rowIndex;
      } else if (rowToken === '' && lastRowIdx >= 0) {
        // Gen5 interleaved second wavelength row directly under row A..P
        rowIndex = lastRowIdx;
      } else {
        if (blockRowsRead > 0) break;
        i++;
        continue;
      }

      // Extract numeric row values across expectedCols (up to 24)
      const maxColsToScan = Math.min(24, Math.max(expectedCols, rCells.length - colStart));
      const vals: (number | null)[] = [];
      let numericCount = 0;

      // Detect trailing Gen5 wavelength label column (e.g. cell after col 12 is "450" or "570")
      let trailingWlLabel: string | null = null;
      let trailingNm: number | undefined;
      let effectiveCols = maxColsToScan;

      if (rCells.length > colStart + expectedCols) {
        const tailToken = (rCells[colStart + expectedCols] || '').trim();
        const nmTrail = extractWavelengthNm(tailToken);
        if (nmTrail !== undefined || /^(450|570|540|620|650|405|490|read|abs|ref)/i.test(tailToken)) {
          trailingNm = nmTrail;
          trailingWlLabel = nmTrail ? `${nmTrail} nm` : tailToken;
          effectiveCols = expectedCols;
        }
      }

      for (let c = 0; c < effectiveCols; c++) {
        const v = parseNumberCell(rCells[colStart + c]);
        vals.push(v);
        if (v !== null) numericCount++;
      }

      if (numericCount === 0) {
        if (blockRowsRead > 0) break;
        i++;
        continue;
      }

      const key = trailingWlLabel || defaultKey;
      const nm = trailingNm ?? (trailingWlLabel ? undefined : pendingNm);
      const sb = ensureSubBlock(key, nm);
      sb.rowsMap.set(rowIndex, vals);
      if (vals.length > sb.maxCol) sb.maxCol = vals.length;
      blockRowsRead++;
      i++;
    }

    for (const sb of subBlocks.values()) {
      if (sb.rowsMap.size >= 2) {
        blocks.push(sb);
      }
    }
    pendingLabel = '';
    pendingNm = undefined;
  }

  // Fallback: pure headerless numeric 8x12 or 16x24 matrix
  if (blocks.length === 0) {
    const numRows: (number | null)[][] = [];
    for (const line of lines) {
      const cells = splitDelimitedLine(line, delim);
      if (cells.length >= 12) {
        const nums = cells.slice(0, cells.length >= 24 ? 24 : 12).map(parseNumberCell);
        if (nums.filter((v) => v !== null).length >= 8) {
          numRows.push(nums);
        }
      }
    }
    if (numRows.length === 8 || numRows.length === 16) {
      const rowsMap = new Map<number, (number | null)[]>();
      numRows.forEach((r, idx) => rowsMap.set(idx, r));
      blocks.push({ label: 'Primary', rowsMap, maxCol: numRows[0].length });
    }
  }

  if (blocks.length === 0) return null;

  let maxRow = 0;
  let maxCol = 0;
  for (const b of blocks) {
    for (const rIdx of b.rowsMap.keys()) {
      if (rIdx > maxRow) maxRow = rIdx;
    }
    if (b.maxCol > maxCol) maxCol = b.maxCol;
  }

  const format: PlateFormat = maxRow >= 8 || maxCol > 12 ? 384 : 96;
  const { rows, cols } = getPlateDimensions(format);

  const wavelengths: WavelengthLayer[] = blocks.map((b, idx) => {
    const grid = createEmptyGrid(rows, cols);
    for (const [rIdx, vals] of b.rowsMap.entries()) {
      if (rIdx >= rows) continue;
      for (let c = 0; c < Math.min(cols, vals.length); c++) {
        grid[rIdx][c] = vals[c];
      }
    }
    return {
      id: `wl_${idx}`,
      label: b.label || `Read ${idx + 1}`,
      nm: b.nm,
      grid,
    };
  });

  const { primaryId, referenceId } = chooseDefaultWavelengths(wavelengths);
  return {
    name: filename.replace(/\.[^.]+$/, ''),
    sourceFormat: detectSourceFormat(fullText),
    format,
    rows,
    cols,
    signalUnit: inferSignalUnit(wavelengths, fullText),
    concUnit: 'pg/mL',
    wavelengths,
    defaultPrimaryId: primaryId,
    defaultReferenceId: referenceId,
  };
}

export function parsePlateText(rawText: string, filename = 'plate_data.csv'): PlateDataset {
  const cleaned = rawText.replace(/^\uFEFF/, '').replace(/\r\n/g, '\n').replace(/\r/g, '\n');
  const lines = cleaned.split('\n');
  const nonEmpty = lines.filter((l) => l.trim().length > 0);
  if (nonEmpty.length < 2) {
    throw new Error('File is empty or too short to contain plate measurements.');
  }

  const delim = detectDelimiter(nonEmpty);

  // Try long format first (explicit Well column), then matrix blocks
  const longParsed = tryParseLongFormat(nonEmpty, delim, filename, cleaned);
  if (longParsed) return longParsed;

  const matrixParsed = tryParseMatrixBlocks(lines, delim, filename, cleaned);
  if (matrixParsed) return matrixParsed;

  throw new Error(
    'Unrecognized plate format. Provide a 96/384-well grid (SoftMax Pro, Gen5, Tecan, BMG) or long CSV (Well, Value[, Wavelength]).',
  );
}

// ── Dual-Wavelength & Blank Subtraction ───────────────────────────────────────

export function subtractWavelengths(
  primary: (number | null)[][],
  reference: (number | null)[][] | null,
): (number | null)[][] {
  if (!reference) {
    return primary.map((row) => [...row]);
  }
  return primary.map((row, r) =>
    row.map((val, c) => {
      if (val === null) return null;
      const refVal = reference[r]?.[c];
      return refVal !== null && refVal !== undefined ? val - refVal : val;
    }),
  );
}

export function computeBlankSummary(
  grid: (number | null)[][],
  layout: PlateLayoutMap,
): Summary & { cvPct: number; wellIds: string[] } {
  const vals: number[] = [];
  const ids: string[] = [];
  for (let r = 0; r < grid.length; r++) {
    for (let c = 0; c < grid[r].length; c++) {
      const id = wellId(r, c);
      if (layout[id]?.role === 'blank') {
        const v = grid[r][c];
        if (v !== null && Number.isFinite(v)) {
          vals.push(v);
          ids.push(id);
        }
      }
    }
  }
  const s = summarize(vals);
  const cvPct = Number.isFinite(s.mean) && Math.abs(s.mean) > 1e-12 ? (s.sd / Math.abs(s.mean)) * 100 : NaN;
  return { ...s, cvPct, wellIds: ids };
}

export function applyBlankSubtraction(
  grid: (number | null)[][],
  blankMean: number,
  enabled: boolean,
): (number | null)[][] {
  if (!enabled || !Number.isFinite(blankMean)) {
    return grid.map((row) => [...row]);
  }
  return grid.map((row) => row.map((v) => (v !== null ? v - blankMean : null)));
}

// ── 4PL & 5PL Logistic Model Functions & Damped Levenberg–Marquardt ───────────

export function eval4PL(x: number, bottom: number, top: number, ec50: number, hill: number): number {
  if (!(x > 0)) return hill >= 0 ? bottom : top;
  const safeEc50 = Math.max(1e-30, ec50);
  const z = Math.max(-60, Math.min(60, -hill * (Math.log(x) - Math.log(safeEc50))));
  return bottom + (top - bottom) / (1 + Math.exp(z));
}

export function eval5PL(x: number, bottom: number, top: number, ec50: number, hill: number, asym: number): number {
  if (!(x > 0)) return hill >= 0 ? bottom : top;
  const safeEc50 = Math.max(1e-30, ec50);
  const safeAsym = Math.max(1e-4, asym);
  const z = -hill * (Math.log(x) - Math.log(safeEc50));
  const log1pExpZ = z > 30 ? z : z < -30 ? Math.exp(z) : Math.log1p(Math.exp(z));
  const expo = Math.min(60, safeAsym * log1pExpZ);
  return bottom + (top - bottom) / Math.exp(expo);
}

export function invertLogistic(
  y: number,
  bottom: number,
  top: number,
  ec50: number,
  hill: number,
  asym = 1,
): number {
  if (!Number.isFinite(y) || !Number.isFinite(bottom) || !Number.isFinite(top) || top === bottom || hill === 0) {
    return NaN;
  }
  if (!(ec50 > 0) || !(asym > 0)) return NaN;
  const denom = y - bottom;
  if (denom === 0) return NaN;
  const ratio = (top - bottom) / denom;
  if (!(ratio > 1)) return NaN;
  const inner = Math.pow(ratio, 1 / asym) - 1;
  if (!(inner > 0)) return NaN;
  return ec50 * Math.pow(inner, -1 / hill);
}

interface Bound {
  min: number;
  max: number;
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function levenbergMarquardt(
  residuals: (p: number[]) => number[],
  p0: number[],
  bounds: Bound[],
  maxIter = 120,
): { params: number[]; sse: number } {
  const k = p0.length;
  let p = p0.map((v, j) => clamp(v, bounds[j].min, bounds[j].max));
  let r = residuals(p);
  const n = r.length;
  let sse = r.reduce((a, v) => a + v * v, 0);
  let lambda = 1e-2;

  for (let iter = 0; iter < maxIter; iter++) {
    // Central-difference Jacobian of residual vector r(p)
    const J: number[][] = Array.from({ length: n }, () => new Array<number>(k).fill(0));
    for (let j = 0; j < k; j++) {
      const span = bounds[j].max - bounds[j].min;
      const h = Math.min(span * 1e-3, Math.max(1e-7, Math.abs(p[j]) * 1e-5));
      const pp = [...p];
      const pm = [...p];
      pp[j] = clamp(p[j] + h, bounds[j].min, bounds[j].max);
      pm[j] = clamp(p[j] - h, bounds[j].min, bounds[j].max);
      const dh = pp[j] - pm[j];
      if (dh <= 0) continue;
      const rp = residuals(pp);
      const rm = residuals(pm);
      for (let i = 0; i < n; i++) {
        J[i][j] = (rp[i] - rm[i]) / dh;
      }
    }

    // Normal equations: (J^T J + lambda * diag(J^T J)) * delta = -J^T r
    const A: number[][] = Array.from({ length: k }, () => new Array<number>(k).fill(0));
    const g = new Array<number>(k).fill(0);
    for (let a = 0; a < k; a++) {
      for (let b = a; b < k; b++) {
        let s = 0;
        for (let i = 0; i < n; i++) s += J[i][a] * J[i][b];
        A[a][b] = s;
        A[b][a] = s;
      }
      let sg = 0;
      for (let i = 0; i < n; i++) sg += J[i][a] * r[i];
      g[a] = -sg;
    }

    let accepted = false;
    let maxStep = 0;
    for (let sub = 0; sub < 14; sub++) {
      const damped = A.map((row, a) =>
        row.map((val, b) => (a === b ? val + lambda * Math.max(1e-6, val) + 1e-12 : val)),
      );
      const inv = invertSquare(damped);
      if (!inv) {
        lambda = Math.min(1e9, lambda * 10);
        continue;
      }
      const delta = new Array<number>(k).fill(0);
      for (let a = 0; a < k; a++) {
        let s = 0;
        for (let b = 0; b < k; b++) s += inv[a][b] * g[b];
        delta[a] = s;
      }
      const pCand = p.map((v, j) => clamp(v + delta[j], bounds[j].min, bounds[j].max));
      const rCand = residuals(pCand);
      const sseCand = rCand.reduce((a, v) => a + v * v, 0);

      if (Number.isFinite(sseCand) && sseCand < sse) {
        maxStep = Math.max(...pCand.map((v, j) => Math.abs(v - p[j])));
        const relImprove = (sse - sseCand) / Math.max(1e-15, sse);
        p = pCand;
        r = rCand;
        sse = sseCand;
        lambda = Math.max(1e-9, lambda / 3);
        accepted = true;
        if (relImprove < 1e-11 && maxStep < 1e-8) {
          return { params: p, sse };
        }
        break;
      }
      lambda = Math.min(1e9, lambda * 5);
    }
    if (!accepted) break;
  }

  return { params: p, sse };
}

function residualWeight(y: number, weighting: WeightingMode, yFloor: number): number {
  if (weighting === 'none') return 1;
  const denom = Math.max(yFloor, Math.abs(y));
  return weighting === '1/y' ? 1 / Math.sqrt(denom) : 1 / denom;
}

export function fitStandardCurve(
  points: { x: number; y: number }[],
  model: CurveModel = '4pl',
  weighting: WeightingMode = 'none',
  customLloq?: number | null,
  customUloq?: number | null,
): StandardCurveFit | null {
  const valid = points
    .filter((pt) => Number.isFinite(pt.x) && pt.x > 0 && Number.isFinite(pt.y))
    .sort((a, b) => a.x - b.x);
  const n = valid.length;
  const minPts = model === '5pl' ? 5 : model === '4pl' ? 4 : 2;
  if (n < minPts) return null;

  const xs = valid.map((p) => p.x);
  const ys = valid.map((p) => p.y);
  const minX = xs[0];
  const maxX = xs[n - 1];
  const minY = Math.min(...ys);
  const maxY = Math.max(...ys);
  const ySpan = Math.max(1e-9, maxY - minY);
  const yMean = ys.reduce((a, b) => a + b, 0) / n;
  const sst = ys.reduce((a, y) => a + (y - yMean) ** 2, 0);
  const yFloor = Math.max(1e-4, ySpan * 0.02);

  // Determine overall direction from lowest vs highest concentration quartile
  const qCount = Math.max(1, Math.floor(n / 4));
  const lowXMeanY = ys.slice(0, qCount).reduce((a, b) => a + b, 0) / qCount;
  const highXMeanY = ys.slice(n - qCount).reduce((a, b) => a + b, 0) / qCount;
  const increasing = highXMeanY >= lowXMeanY;

  const lloq = customLloq && customLloq > 0 ? customLloq : minX;
  const uloq = customUloq && customUloq > 0 ? customUloq : maxX;

  const buildCurveSamples = (predictFn: (x: number) => number): { x: number; y: number }[] => {
    const logLo = Math.log10(minX) - 0.3;
    const logHi = Math.log10(maxX) + 0.3;
    return Array.from({ length: 120 }, (_, idx) => {
      const x = Math.pow(10, logLo + (idx / 119) * (logHi - logLo));
      return { x, y: predictFn(x) };
    });
  };

  if (model === 'linear') {
    const lr = linearRegression(xs, ys);
    const predict = (x: number) => lr.intercept + lr.slope * x;
    const invert = (y: number) => {
      if (Math.abs(lr.slope) < 1e-18) return NaN;
      const x = (y - lr.intercept) / lr.slope;
      return x > 0 ? x : NaN;
    };
    const sse = valid.reduce((a, p) => a + (p.y - predict(p.x)) ** 2, 0);
    const k = 2;
    const dof = Math.max(1, n - k);
    const adjR2 = n > k ? 1 - ((1 - lr.r2) * (n - 1)) / (n - k) : lr.r2;
    const aicc =
      n > k + 1 ? n * Math.log(Math.max(1e-30, sse / n)) + 2 * k + (2 * k * (k + 1)) / (n - k - 1) : NaN;
    return {
      model,
      weighting: 'none',
      params: [
        { name: 'Slope', symbol: 'm', value: lr.slope, se: lr.slopeSe, ci95: lr.slopeCi95 },
        { name: 'Intercept', symbol: 'b', value: lr.intercept, se: lr.interceptSe, ci95: lr.interceptCi95 },
      ],
      bottom: minY,
      top: maxY,
      ec50: NaN,
      ec50True: NaN,
      ec50Se: NaN,
      ec50Ci95: [NaN, NaN],
      ec50LogCi95: [NaN, NaN],
      hill: NaN,
      hillSe: NaN,
      asym: 1,
      asymSe: NaN,
      slope: lr.slope,
      intercept: lr.intercept,
      r2: lr.r2,
      adjR2,
      rmse: lr.residualSd,
      aicc,
      dof,
      n,
      lloq,
      uloq,
      yAtLloq: predict(lloq),
      yAtUloq: predict(uloq),
      increasing: lr.slope >= 0,
      predict,
      invert,
      curvePoints: buildCurveSamples(predict),
    };
  }

  if (model === 'log-log') {
    const posPts = valid.filter((p) => p.y > 0);
    if (posPts.length < 2) return null;
    const lxs = posPts.map((p) => Math.log10(p.x));
    const lys = posPts.map((p) => Math.log10(p.y));
    const lr = linearRegression(lxs, lys);
    const predict = (x: number) => (x > 0 ? Math.pow(10, lr.intercept + lr.slope * Math.log10(x)) : NaN);
    const invert = (y: number) =>
      y > 0 && Math.abs(lr.slope) > 1e-18 ? Math.pow(10, (Math.log10(y) - lr.intercept) / lr.slope) : NaN;
    const sseOrig = posPts.reduce((a, p) => a + (p.y - predict(p.x)) ** 2, 0);
    const k = 2;
    const dof = Math.max(1, posPts.length - k);
    const adjR2 = posPts.length > k ? 1 - ((1 - lr.r2) * (posPts.length - 1)) / (posPts.length - k) : lr.r2;
    const aicc =
      posPts.length > k + 1
        ? posPts.length * Math.log(Math.max(1e-30, sseOrig / posPts.length)) +
          2 * k +
          (2 * k * (k + 1)) / (posPts.length - k - 1)
        : NaN;
    return {
      model,
      weighting: 'none',
      params: [
        { name: 'Log Slope', symbol: 'm', value: lr.slope, se: lr.slopeSe, ci95: lr.slopeCi95 },
        { name: 'Log Intercept', symbol: 'b', value: lr.intercept, se: lr.interceptSe, ci95: lr.interceptCi95 },
      ],
      bottom: minY,
      top: maxY,
      ec50: NaN,
      ec50True: NaN,
      ec50Se: NaN,
      ec50Ci95: [NaN, NaN],
      ec50LogCi95: [NaN, NaN],
      hill: lr.slope,
      hillSe: lr.slopeSe,
      asym: 1,
      asymSe: NaN,
      slope: lr.slope,
      intercept: lr.intercept,
      r2: lr.r2,
      adjR2,
      rmse: Math.sqrt(sseOrig / dof),
      aicc,
      dof,
      n: posPts.length,
      lloq,
      uloq,
      yAtLloq: predict(lloq),
      yAtUloq: predict(uloq),
      increasing: lr.slope >= 0,
      predict,
      invert,
      curvePoints: buildCurveSamples(predict),
    };
  }

  // ── 4PL & 5PL Nonlinear Least-Squares via Multi-Start Levenberg–Marquardt ──
  const weights = ys.map((y) => residualWeight(y, weighting, yFloor));
  const logMinX = Math.log10(minX);
  const logMaxX = Math.log10(maxX);
  const logSpan = Math.max(0.5, logMaxX - logMinX);
  const midY = (minY + maxY) / 2;

  // Estimate initial log10(EC50) from point closest to midpoint response
  let closestIdx = Math.floor(n / 2);
  let bestDist = Infinity;
  for (let i = 0; i < n; i++) {
    const d = Math.abs(ys[i] - midY);
    if (d < bestDist) {
      bestDist = d;
      closestIdx = i;
    }
  }
  const initLogEc50 = Math.log10(xs[closestIdx]);
  const hillSign = increasing ? 1 : -1;

  const bounds4: Bound[] = [
    { min: minY - ySpan * 1.5, max: maxY },
    { min: minY, max: maxY + ySpan * 1.8 },
    { min: logMinX - 2.5, max: logMaxX + 2.5 },
    { min: increasing ? 0.15 : -8.0, max: increasing ? 8.0 : -0.15 },
  ];

  const res4Log = (theta: number[]) => {
    const [bot, top, logEc50, hill] = theta;
    const ec50 = Math.pow(10, logEc50);
    return valid.map((pt, i) => weights[i] * (pt.y - eval4PL(pt.x, bot, top, ec50, hill)));
  };

  const starts4: number[][] = [
    [minY - ySpan * 0.02, maxY + ySpan * 0.05, initLogEc50, hillSign * 1.0],
    [minY, maxY, (logMinX + logMaxX) / 2, hillSign * 1.4],
    [minY - ySpan * 0.05, maxY + ySpan * 0.15, logMinX + logSpan * 0.35, hillSign * 0.8],
    [minY, maxY + ySpan * 0.1, logMinX + logSpan * 0.65, hillSign * 1.8],
  ];

  let best4 = { params: starts4[0], sse: Infinity };
  for (const s0 of starts4) {
    const sol = levenbergMarquardt(res4Log, s0, bounds4, 100);
    if (sol.sse < best4.sse) best4 = sol;
  }

  if (model === '4pl') {
    const [bottom, top, logEc50, hill] = best4.params;
    const ec50 = Math.pow(10, logEc50);

    // Exact Jacobian parameter uncertainty in natural parameter space [bottom, top, ec50, hill]
    const natRes4 = (p: number[]) => valid.map((pt, i) => weights[i] * (pt.y - eval4PL(pt.x, p[0], p[1], p[2], p[3])));
    const uncNat = nonlinearParamUncertainty(natRes4, [bottom, top, ec50, hill]);
    // Log10-EC50 uncertainty for strictly positive log-scale CI
    const uncLog = nonlinearParamUncertainty(res4Log, [bottom, top, logEc50, hill]);
    const tq = tQuantile(0.975, uncLog.dof);
    const logSe = uncLog.se[2];
    const ec50LogCi95: [number, number] = Number.isFinite(logSe)
      ? [Math.pow(10, logEc50 - tq * logSe), Math.pow(10, logEc50 + tq * logSe)]
      : [NaN, NaN];

    const predict = (x: number) => eval4PL(x, bottom, top, ec50, hill);
    const invert = (y: number) => invertLogistic(y, bottom, top, ec50, hill, 1);
    const sseUnweighted = valid.reduce((a, pt) => a + (pt.y - predict(pt.x)) ** 2, 0);
    const k = 4;
    const dof = Math.max(1, n - k);
    const r2 = sst > 0 ? Math.max(0, 1 - sseUnweighted / sst) : 1;
    const adjR2 = n > k ? 1 - ((1 - r2) * (n - 1)) / (n - k) : r2;
    const rmse = Math.sqrt(sseUnweighted / dof);
    const aicc =
      n > k + 1 ? n * Math.log(Math.max(1e-30, sseUnweighted / n)) + 2 * k + (2 * k * (k + 1)) / (n - k - 1) : NaN;

    return {
      model: '4pl',
      weighting,
      params: [
        { name: 'Bottom', symbol: 'A', value: bottom, se: uncNat.se[0], ci95: uncNat.ci95[0] },
        { name: 'Top', symbol: 'D', value: top, se: uncNat.se[1], ci95: uncNat.ci95[1] },
        { name: increasing ? 'EC50' : 'IC50', symbol: 'C', value: ec50, se: uncNat.se[2], ci95: uncNat.ci95[2] },
        { name: 'Hill Slope', symbol: 'B', value: hill, se: uncNat.se[3], ci95: uncNat.ci95[3] },
      ],
      bottom,
      top,
      ec50,
      ec50True: ec50,
      ec50Se: uncNat.se[2],
      ec50Ci95: uncNat.ci95[2],
      ec50LogCi95,
      hill,
      hillSe: uncNat.se[3],
      asym: 1,
      asymSe: 0,
      slope: NaN,
      intercept: NaN,
      r2,
      adjR2,
      rmse,
      aicc,
      dof,
      n,
      lloq,
      uloq,
      yAtLloq: predict(lloq),
      yAtUloq: predict(uloq),
      increasing,
      predict,
      invert,
      curvePoints: buildCurveSamples(predict),
    };
  }

  // ── 5PL (Gottschalk & Dunn asymmetric logistic) initialized from 4PL ──
  const bounds5: Bound[] = [...bounds4, { min: Math.log(0.15), max: Math.log(8.0) }];
  const res5Log = (theta: number[]) => {
    const [bot, top, logEc50, hill, logAsym] = theta;
    const ec50 = Math.pow(10, logEc50);
    const asym = Math.exp(logAsym);
    return valid.map((pt, i) => weights[i] * (pt.y - eval5PL(pt.x, bot, top, ec50, hill, asym)));
  };

  const starts5: number[][] = [
    [...best4.params, 0],
    [...best4.params, Math.log(1.6)],
    [...best4.params, Math.log(0.6)],
  ];

  let best5 = { params: starts5[0], sse: Infinity };
  for (const s0 of starts5) {
    const sol = levenbergMarquardt(res5Log, s0, bounds5, 130);
    if (sol.sse < best5.sse) best5 = sol;
  }

  const [bottom, top, logEc50, hill, logAsym] = best5.params;
  const ec50 = Math.pow(10, logEc50);
  const asym = Math.exp(logAsym);
  const ec50True = ec50 * Math.pow(Math.max(1e-12, Math.pow(2, 1 / asym) - 1), -1 / hill);

  const natRes5 = (p: number[]) =>
    valid.map((pt, i) => weights[i] * (pt.y - eval5PL(pt.x, p[0], p[1], p[2], p[3], p[4])));
  const uncNat = nonlinearParamUncertainty(natRes5, [bottom, top, ec50, hill, asym]);
  const uncLog = nonlinearParamUncertainty(res5Log, [bottom, top, logEc50, hill, logAsym]);
  const tq = tQuantile(0.975, uncLog.dof);
  const logSe = uncLog.se[2];
  const ec50LogCi95: [number, number] = Number.isFinite(logSe)
    ? [Math.pow(10, Math.log10(ec50True) - tq * logSe), Math.pow(10, Math.log10(ec50True) + tq * logSe)]
    : [NaN, NaN];

  const predict = (x: number) => eval5PL(x, bottom, top, ec50, hill, asym);
  const invert = (y: number) => invertLogistic(y, bottom, top, ec50, hill, asym);
  const sseUnweighted = valid.reduce((a, pt) => a + (pt.y - predict(pt.x)) ** 2, 0);
  const k = 5;
  const dof = Math.max(1, n - k);
  const r2 = sst > 0 ? Math.max(0, 1 - sseUnweighted / sst) : 1;
  const adjR2 = n > k ? 1 - ((1 - r2) * (n - 1)) / (n - k) : r2;
  const rmse = Math.sqrt(sseUnweighted / dof);
  const aicc =
    n > k + 1 ? n * Math.log(Math.max(1e-30, sseUnweighted / n)) + 2 * k + (2 * k * (k + 1)) / (n - k - 1) : NaN;

  return {
    model: '5pl',
    weighting,
    params: [
      { name: 'Bottom', symbol: 'A', value: bottom, se: uncNat.se[0], ci95: uncNat.ci95[0] },
      { name: 'Top', symbol: 'D', value: top, se: uncNat.se[1], ci95: uncNat.ci95[1] },
      { name: 'Inflection (C)', symbol: 'C', value: ec50, se: uncNat.se[2], ci95: uncNat.ci95[2] },
      { name: 'Hill Slope', symbol: 'B', value: hill, se: uncNat.se[3], ci95: uncNat.ci95[3] },
      { name: 'Asymmetry', symbol: 'S', value: asym, se: uncNat.se[4], ci95: uncNat.ci95[4] },
    ],
    bottom,
    top,
    ec50,
    ec50True,
    ec50Se: uncNat.se[2],
    ec50Ci95: uncNat.ci95[2],
    ec50LogCi95,
    hill,
    hillSe: uncNat.se[3],
    asym,
    asymSe: uncNat.se[4],
    slope: NaN,
    intercept: NaN,
    r2,
    adjR2,
    rmse,
    aicc,
    dof,
    n,
    lloq,
    uloq,
    yAtLloq: predict(lloq),
    yAtUloq: predict(uloq),
    increasing,
    predict,
    invert,
    curvePoints: buildCurveSamples(predict),
  };
}

// ── Screening QC (Zhang et al. 1999 Z'-factor & S/B ratio) ────────────────────

export function computeScreeningQc(grid: (number | null)[][], layout: PlateLayoutMap): ScreeningQcResult | null {
  const posWells: { wellId: string; wellIndex: number; value: number }[] = [];
  const negWells: { wellId: string; wellIndex: number; value: number }[] = [];
  const otherWells: { wellId: string; wellIndex: number; value: number; role: WellRole }[] = [];

  const rows = grid.length;
  const cols = grid[0]?.length ?? 0;

  // Order by column-major plate index (classic HTS scatter order: Pos Cols -> Compounds -> Neg Cols)
  let idx = 0;
  for (let c = 0; c < cols; c++) {
    for (let r = 0; r < rows; r++) {
      idx++;
      const val = grid[r][c];
      if (val === null || !Number.isFinite(val)) continue;
      const id = wellId(r, c);
      const role: WellRole = layout[id]?.role ?? 'empty';
      if (role === 'pos_ctrl') {
        posWells.push({ wellId: id, wellIndex: idx, value: val });
      } else if (role === 'neg_ctrl') {
        negWells.push({ wellId: id, wellIndex: idx, value: val });
      } else if (role !== 'empty') {
        otherWells.push({ wellId: id, wellIndex: idx, value: val, role });
      }
    }
  }

  if (posWells.length < 2 || negWells.length < 2) return null;

  const posSummary = summarize(posWells.map((w) => w.value));
  const negSummary = summarize(negWells.map((w) => w.value));
  const sep = Math.abs(posSummary.mean - negSummary.mean);
  const zPrime = sep > 1e-12 ? 1 - (3 * (posSummary.sd + negSummary.sd)) / sep : NaN;

  const hiMean = Math.max(posSummary.mean, negSummary.mean);
  const loMean = Math.min(posSummary.mean, negSummary.mean);
  const sbRatio = loMean > 1e-9 && hiMean > 0 ? hiMean / loMean : NaN;

  const pooledSd = Math.sqrt(posSummary.sd ** 2 + negSummary.sd ** 2);
  const snRatio = pooledSd > 1e-12 ? sep / pooledSd : NaN;
  const hiSd = posSummary.mean >= negSummary.mean ? posSummary.sd : negSummary.sd;
  const signalWindow = hiSd > 1e-12 ? (sep - 3 * (posSummary.sd + negSummary.sd)) / hiSd : NaN;

  const posCvPct = Math.abs(posSummary.mean) > 1e-12 ? (posSummary.sd / Math.abs(posSummary.mean)) * 100 : NaN;
  const negCvPct = Math.abs(negSummary.mean) > 1e-12 ? (negSummary.sd / Math.abs(negSummary.mean)) * 100 : NaN;

  const tier: 'excellent' | 'marginal' | 'unusable' =
    zPrime >= 0.5 ? 'excellent' : zPrime >= 0 ? 'marginal' : 'unusable';
  const assayDirection: 'inhibition' | 'activation' = posSummary.mean < negSummary.mean ? 'inhibition' : 'activation';

  return {
    posSummary,
    negSummary,
    posCvPct,
    negCvPct,
    zPrime,
    sbRatio,
    snRatio,
    signalWindow,
    tier,
    assayDirection,
    posWells,
    negWells,
    otherWells,
  };
}

// ── Complete Plate Analysis Pipeline ──────────────────────────────────────────

export function analyzePlate(
  dataset: PlateDataset,
  layout: PlateLayoutMap,
  options: PlateAnalysisOptions,
): PlateAnalysisResult {
  const primaryLayer =
    dataset.wavelengths.find((w) => w.id === options.primaryWavelengthId) ?? dataset.wavelengths[0];
  const refLayer = options.referenceWavelengthId
    ? dataset.wavelengths.find((w) => w.id === options.referenceWavelengthId) ?? null
    : null;

  const correctedGrid = subtractWavelengths(primaryLayer.grid, refLayer?.grid ?? null);
  const blankSummary = computeBlankSummary(correctedGrid, layout);
  const netGrid = applyBlankSubtraction(correctedGrid, blankSummary.mean, options.subtractBlank);

  let signalMin = Infinity;
  let signalMax = -Infinity;
  for (let r = 0; r < dataset.rows; r++) {
    for (let c = 0; c < dataset.cols; c++) {
      const v = netGrid[r][c];
      if (v !== null && Number.isFinite(v)) {
        if (v < signalMin) signalMin = v;
        if (v > signalMax) signalMax = v;
      }
    }
  }
  if (!Number.isFinite(signalMin)) {
    signalMin = 0;
    signalMax = 1;
  }

  // 1. Collect standards and fit standard curve
  const stdPoints: { x: number; y: number; wellId: string }[] = [];
  for (let r = 0; r < dataset.rows; r++) {
    for (let c = 0; c < dataset.cols; c++) {
      const id = wellId(r, c);
      const cell = layout[id];
      const v = netGrid[r][c];
      if (cell?.role === 'standard' && cell.conc && cell.conc > 0 && v !== null && Number.isFinite(v)) {
        stdPoints.push({ x: cell.conc, y: v, wellId: id });
      }
    }
  }

  const standardCurve = fitStandardCurve(
    stdPoints,
    options.model,
    options.weighting,
    options.customLloq,
    options.customUloq,
  );

  // Group standard levels & compute back-calculated recovery %
  const stdByConc = new Map<number, { wellIds: string[]; netSignals: number[] }>();
  for (const pt of stdPoints) {
    const entry = stdByConc.get(pt.x) ?? { wellIds: [], netSignals: [] };
    entry.wellIds.push(pt.wellId);
    entry.netSignals.push(pt.y);
    stdByConc.set(pt.x, entry);
  }

  const standardLevels: StandardLevelResult[] = Array.from(stdByConc.entries())
    .sort((a, b) => b[0] - a[0])
    .map(([conc, grp]) => {
      const s = summarize(grp.netSignals);
      const cvPct = Math.abs(s.mean) > 1e-12 ? (s.sd / Math.abs(s.mean)) * 100 : NaN;
      const backCalcConc = standardCurve ? standardCurve.invert(s.mean) : NaN;
      const recoveryPct = Number.isFinite(backCalcConc) && conc > 0 ? (backCalcConc / conc) * 100 : NaN;
      const recoveryOk = Number.isFinite(recoveryPct) && recoveryPct >= 80 && recoveryPct <= 120;
      return {
        conc,
        wellIds: grp.wellIds,
        netSignals: grp.netSignals,
        meanSignal: s.mean,
        sdSignal: s.sd,
        cvPct,
        backCalcConc,
        recoveryPct,
        recoveryOk,
      };
    });

  const validRecs = standardLevels.map((s) => s.recoveryPct).filter((v) => Number.isFinite(v));
  const meanRecoveryPct = validRecs.length ? validRecs.reduce((a, b) => a + b, 0) / validRecs.length : NaN;

  // 2. Screening QC (Z'-factor & S/B ratio)
  const screeningQc = computeScreeningQc(netGrid, layout);

  // 3. Unknown interpolation (ELISA) vs Per-Compound Dose-Response (HTS)
  const unknownWells: UnknownWellResult[] = [];
  const drByCompound = new Map<
    string,
    { conc: number; signal: number; pctInhibition: number | null; wellId: string }[]
  >();

  for (let r = 0; r < dataset.rows; r++) {
    for (let c = 0; c < dataset.cols; c++) {
      const id = wellId(r, c);
      const cell = layout[id];
      if (cell?.role !== 'unknown') continue;

      const sampleName = cell.sampleName?.trim() || id;
      const dilution = cell.dilution && cell.dilution > 0 ? cell.dilution : 1;
      const rawSignal = primaryLayer.grid[r][c];
      const correctedSignal = correctedGrid[r][c];
      const netSignal = netGrid[r][c];

      // Collect dose-response wells (unknowns with explicit concentration)
      if (cell.conc && cell.conc > 0 && netSignal !== null && Number.isFinite(netSignal)) {
        let pctInh: number | null = null;
        if (screeningQc) {
          const denom = screeningQc.negSummary.mean - screeningQc.posSummary.mean;
          if (Math.abs(denom) > 1e-9) {
            pctInh = ((screeningQc.negSummary.mean - netSignal) / denom) * 100;
          }
        }
        const list = drByCompound.get(sampleName) ?? [];
        list.push({ conc: cell.conc, signal: netSignal, pctInhibition: pctInh, wellId: id });
        drByCompound.set(sampleName, list);
      }

      // Back-calculate unknown against standard curve if available
      let wellConc = NaN;
      let adjustedConc = NaN;
      let flag: QuantificationFlag = 'no_fit';

      if (standardCurve && netSignal !== null && Number.isFinite(netSignal)) {
        const inv = standardCurve.invert(netSignal);
        const yLo = Math.min(standardCurve.yAtLloq, standardCurve.yAtUloq);
        const yHi = Math.max(standardCurve.yAtLloq, standardCurve.yAtUloq);

        if (standardCurve.increasing) {
          if (netSignal < yLo || (Number.isFinite(inv) && inv < standardCurve.lloq)) {
            flag = 'below_lloq';
            wellConc = Number.isFinite(inv) ? inv : NaN;
          } else if (netSignal > yHi || (Number.isFinite(inv) && inv > standardCurve.uloq)) {
            flag = 'above_uloq';
            wellConc = Number.isFinite(inv) ? inv : NaN;
          } else if (Number.isFinite(inv)) {
            flag = 'in_range';
            wellConc = inv;
          } else {
            flag = netSignal <= standardCurve.bottom ? 'below_lloq' : 'above_uloq';
          }
        } else {
          // Decreasing standard curve (e.g. competitive ELISA)
          if (netSignal > yHi || (Number.isFinite(inv) && inv < standardCurve.lloq)) {
            flag = 'below_lloq';
            wellConc = Number.isFinite(inv) ? inv : NaN;
          } else if (netSignal < yLo || (Number.isFinite(inv) && inv > standardCurve.uloq)) {
            flag = 'above_uloq';
            wellConc = Number.isFinite(inv) ? inv : NaN;
          } else if (Number.isFinite(inv)) {
            flag = 'in_range';
            wellConc = inv;
          } else {
            flag = netSignal >= standardCurve.top ? 'below_lloq' : 'above_uloq';
          }
        }
        if (Number.isFinite(wellConc)) {
          adjustedConc = wellConc * dilution;
        }
      }

      const recoveryPct =
        cell.conc && cell.conc > 0 && Number.isFinite(adjustedConc) ? (adjustedConc / cell.conc) * 100 : undefined;

      unknownWells.push({
        wellId: id,
        row: r,
        col: c,
        sampleName,
        dilution,
        rawSignal,
        correctedSignal,
        netSignal,
        wellConc,
        adjustedConc,
        flag,
        nominalConc: cell.conc,
        recoveryPct,
      });
    }
  }

  // Group unknowns by sampleName (preserving plate encounter order)
  const unkMap = new Map<string, UnknownWellResult[]>();
  for (const w of unknownWells) {
    const arr = unkMap.get(w.sampleName) ?? [];
    arr.push(w);
    unkMap.set(w.sampleName, arr);
  }

  const unknownGroups: UnknownGroupResult[] = Array.from(unkMap.entries()).map(([sampleName, wells]) => {
    const sigVals = wells.map((w) => w.netSignal).filter((v): v is number => v !== null && Number.isFinite(v));
    const sigS = summarize(sigVals);
    const signalCvPct = Math.abs(sigS.mean) > 1e-12 ? (sigS.sd / Math.abs(sigS.mean)) * 100 : NaN;

    const inRangeWells = wells.filter((w) => w.flag === 'in_range' && Number.isFinite(w.adjustedConc));
    const finiteConcs = wells.map((w) => w.adjustedConc).filter((v) => Number.isFinite(v));
    const finiteInWell = wells.map((w) => w.wellConc).filter((v) => Number.isFinite(v));

    const concSource = inRangeWells.length > 0 ? inRangeWells.map((w) => w.adjustedConc) : finiteConcs;
    const inWellSource = inRangeWells.length > 0 ? inRangeWells.map((w) => w.wellConc) : finiteInWell;
    const concS = summarize(concSource);
    const inWellS = summarize(inWellSource);
    const concCvPct = Math.abs(concS.mean) > 1e-12 ? (concS.sd / Math.abs(concS.mean)) * 100 : NaN;

    let flag: UnknownGroupResult['flag'] = 'no_fit';
    if (standardCurve) {
      const belowCount = wells.filter((w) => w.flag === 'below_lloq').length;
      const aboveCount = wells.filter((w) => w.flag === 'above_uloq').length;
      if (inRangeWells.length === wells.length) flag = 'in_range';
      else if (belowCount === wells.length) flag = 'below_lloq';
      else if (aboveCount === wells.length) flag = 'above_uloq';
      else if (inRangeWells.length > 0) flag = 'partial_oor';
      else flag = belowCount >= aboveCount ? 'below_lloq' : 'above_uloq';
    }

    return {
      sampleName,
      dilution: wells[0]?.dilution ?? 1,
      n: wells.length,
      nInRange: inRangeWells.length,
      wells,
      signalMean: sigS.mean,
      signalSd: sigS.sd,
      signalCvPct,
      inWellConcMean: inWellS.mean,
      concMean: concS.mean,
      concSd: concS.sd,
      concSem: concS.sem,
      concCi95: concS.ci95,
      concCvPct,
      flag,
      highCv: (Number.isFinite(signalCvPct) && signalCvPct > 20) || (Number.isFinite(concCvPct) && concCvPct > 20),
    };
  });

  // 4. Per-compound IC50 fitting for dose-response rows
  const drModel: CurveModel = options.model === '5pl' ? '5pl' : '4pl';
  const compoundFits: CompoundDoseResponse[] = [];

  for (const [name, pts] of drByCompound.entries()) {
    const distinctConcs = Array.from(new Set(pts.map((p) => p.conc))).sort((a, b) => a - b);
    if (distinctConcs.length < 4) continue;

    const minConc = distinctConcs[0];
    const maxConc = distinctConcs[distinctConcs.length - 1];
    const topConcPts = pts.filter((p) => p.conc === maxConc);
    const topConcSignal = summarize(topConcPts.map((p) => p.signal)).mean;

    // Estimate max inhibition % relative to screening controls (or curve span if no controls)
    let maxInhibitionPct = NaN;
    if (screeningQc) {
      const span = screeningQc.negSummary.mean - screeningQc.posSummary.mean;
      if (Math.abs(span) > 1e-9) {
        maxInhibitionPct = ((screeningQc.negSummary.mean - topConcSignal) / span) * 100;
      }
    } else {
      const lowConcPts = pts.filter((p) => p.conc === minConc);
      const lowSignal = summarize(lowConcPts.map((p) => p.signal)).mean;
      if (Math.abs(lowSignal) > 1e-9) {
        maxInhibitionPct = ((lowSignal - topConcSignal) / Math.abs(lowSignal)) * 100;
      }
    }

    const fit = fitStandardCurve(
      pts.map((p) => ({ x: p.conc, y: p.signal })),
      drModel,
      options.weighting,
    );

    // Scientific call classification (never report a hallucinated IC50 for flat/inactive compounds)
    const sigSpan = Math.max(...pts.map((p) => p.signal)) - Math.min(...pts.map((p) => p.signal));
    const ctrlSpan = screeningQc ? Math.abs(screeningQc.negSummary.mean - screeningQc.posSummary.mean) : sigSpan;
    const relSpan = ctrlSpan > 1e-9 ? sigSpan / ctrlSpan : 1;

    let status: CompoundCall = 'inactive';
    let ic50 = NaN;
    let pIC50 = NaN;

    if (!fit || relSpan < 0.22 || (Number.isFinite(maxInhibitionPct) && maxInhibitionPct < 25)) {
      status = 'inactive';
    } else if (fit.r2 < 0.65) {
      status = 'poor_fit';
      ic50 = fit.ec50True;
    } else if (fit.ec50True > maxConc * 1.5 || fit.ec50True < minConc * 0.1) {
      status = Number.isFinite(maxInhibitionPct) && maxInhibitionPct >= 35 ? 'partial' : 'inactive';
      ic50 = fit.ec50True;
    } else {
      status = Number.isFinite(maxInhibitionPct) && maxInhibitionPct < 70 ? 'partial' : 'active';
      ic50 = fit.ec50True;
    }

    if (Number.isFinite(ic50) && ic50 > 0) {
      // Convert concUnit (nM -> M = 1e-9; uM -> 1e-6; default nM) for pIC50
      const molarScale =
        /µm|um/i.test(dataset.concUnit) ? 1e-6 : /mm/i.test(dataset.concUnit) ? 1e-3 : /pm/i.test(dataset.concUnit) ? 1e-12 : 1e-9;
      pIC50 = -Math.log10(ic50 * molarScale);
    }

    compoundFits.push({
      name,
      n: pts.length,
      concentrations: distinctConcs,
      fit,
      ic50,
      ic50Se: fit ? fit.ec50Se : NaN,
      ic50Ci95: fit ? fit.ec50Ci95 : [NaN, NaN],
      ic50LogCi95: fit ? fit.ec50LogCi95 : [NaN, NaN],
      pIC50,
      hill: fit ? fit.hill : NaN,
      top: fit ? fit.top : NaN,
      bottom: fit ? fit.bottom : NaN,
      r2: fit ? fit.r2 : NaN,
      maxInhibitionPct,
      maxConc,
      minConc,
      status,
      points: pts,
    });
  }

  const recommendedView: AssayViewMode =
    compoundFits.length > 0 && !standardCurve ? 'screening' : dataset.format === 384 && screeningQc ? 'screening' : 'elisa';

  return {
    correctedGrid,
    netGrid,
    signalMin,
    signalMax,
    blankSummary,
    standardLevels,
    meanRecoveryPct,
    standardCurve,
    unknownWells,
    unknownGroups,
    screeningQc,
    compoundFits,
    recommendedView,
  };
}

// ── Realistic Preloaded Demos ─────────────────────────────────────────────────

/**
 * Demo 1: 96-well Human IL-6 Sandwich ELISA (dual-wavelength 450 nm − 570 nm).
 * - 8-point 2-fold standard curve (1000 → 7.8125 pg/mL) in duplicate (A1:H2)
 * - 4 assay-diluent blanks (A3:D3)
 * - 8 unknown clinical/experimental samples in triplicate (A4:H6) with varied dilution factors
 *   including an <LLOQ and >ULOQ sample to demonstrate real bioanalytical flagging
 * - High / Low QC controls in col 12 (A12:D12 Pos Ctrl, E12:H12 Neg Ctrl)
 */
export function createDemoElisa96(): { dataset: PlateDataset; layout: PlateLayoutMap } {
  const rng = mulberry32(20260450);
  const rows = 8;
  const cols = 12;
  const grid450 = createEmptyGrid(rows, cols);
  const grid570 = createEmptyGrid(rows, cols);
  const layout: PlateLayoutMap = {};

  // True assay parameters (subtle realistic 5PL asymmetry s = 1.05, blank baseline = 0.048)
  const trueBottom = 0.014;
  const trueTop = 2.86;
  const trueEc50 = 135; // pg/mL
  const trueHill = 1.12;
  const trueAsym = 1.05;
  const blankOd = 0.048;

  const sampleTrueOd = (concPgMl: number, noiseCv = 0.022): number => {
    const net = concPgMl > 0 ? eval5PL(concPgMl, trueBottom, trueTop, trueEc50, trueHill, trueAsym) : 0;
    const noisy = (net + blankOd) * (1 + randn(rng) * noiseCv) + randn(rng) * 0.004;
    return Math.max(0.01, noisy);
  };

  // Fill optical reference background (570 nm ~0.042–0.056 with slight plate-edge effect)
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const edge = r === 0 || r === 7 || c === 0 || c === 11 ? 0.008 : 0;
      const dust = (r === 2 && c === 4) || (r === 5 && c === 1) ? 0.032 : 0; // realistic smudge corrected by 570 nm
      grid570[r][c] = Number((0.043 + edge + dust + randn(rng) * 0.0025).toFixed(4));
    }
  }

  // 1. 8-point 2-fold standard curve in duplicate (A1:H2)
  const stdLayout = applySerialDilution(
    {},
    {
      startRow: 0,
      startCol: 0,
      direction: 'down',
      topConc: 1000,
      dilutionFactor: 2,
      steps: 8,
      replicates: 2,
      role: 'standard',
      format: 96,
    },
  );
  Object.assign(layout, stdLayout);
  for (let r = 0; r < 8; r++) {
    for (let c = 0; c < 2; c++) {
      const id = wellId(r, c);
      const conc = layout[id].conc!;
      const net450 = sampleTrueOd(conc, 0.02);
      grid450[r][c] = Number((net450 + grid570[r][c]!).toFixed(4));
    }
  }

  // 2. Blanks (A3:D3)
  for (let r = 0; r < 4; r++) {
    const id = wellId(r, 2);
    layout[id] = { role: 'blank' };
    const od = blankOd + randn(rng) * 0.003;
    grid450[r][2] = Number((od + grid570[r][2]!).toFixed(4));
  }

  // 3. Unknowns in triplicate across rows A–H, cols 4–6 (and 4 extra samples in cols 8–10 rows A–D)
  const sampleSpecs: {
    name: string;
    row: number;
    startCol: number;
    reps: number;
    dilution: number;
    trueUndiluted: number;
  }[] = [
    { name: 'Healthy Ctrl', row: 0, startCol: 3, reps: 3, dilution: 1, trueUndiluted: 24 },
    { name: 'Donor A (Day 0)', row: 1, startCol: 3, reps: 3, dilution: 2, trueUndiluted: 225 },
    { name: 'Donor B (+LPS)', row: 2, startCol: 3, reps: 3, dilution: 5, trueUndiluted: 1420 },
    { name: 'Donor C (Acute)', row: 3, startCol: 3, reps: 3, dilution: 10, trueUndiluted: 4650 },
    { name: 'Donor D (+mAb)', row: 4, startCol: 3, reps: 3, dilution: 2, trueUndiluted: 112 },
    { name: 'PBMC Stim', row: 5, startCol: 3, reps: 3, dilution: 4, trueUndiluted: 1880 },
    { name: 'Low (<LLOQ)', row: 6, startCol: 3, reps: 3, dilution: 1, trueUndiluted: 2.2 },
    { name: 'High (>ULOQ)', row: 7, startCol: 3, reps: 3, dilution: 1, trueUndiluted: 2400 },
  ];

  for (const sp of sampleSpecs) {
    const inWellConc = sp.trueUndiluted / sp.dilution;
    for (let k = 0; k < sp.reps; k++) {
      const c = sp.startCol + k;
      const id = wellId(sp.row, c);
      layout[id] = { role: 'unknown', sampleName: sp.name, dilution: sp.dilution };
      const od = sampleTrueOd(inWellConc, 0.035);
      grid450[sp.row][c] = Number((od + grid570[sp.row][c]!).toFixed(4));
    }
  }

  // Additional duplicate biological samples in cols 8–10 (rows A–D) so plate looks realistic & complete
  const extraSamples = [
    { name: 'QC Mid (200)', row: 0, startCol: 7, reps: 3, dilution: 1, trueUndiluted: 200 },
    { name: 'Treated 24h', row: 1, startCol: 7, reps: 3, dilution: 2, trueUndiluted: 310 },
  ];
  for (const sp of extraSamples) {
    const inWellConc = sp.trueUndiluted / sp.dilution;
    for (let k = 0; k < sp.reps; k++) {
      const c = sp.startCol + k;
      const id = wellId(sp.row, c);
      layout[id] = { role: 'unknown', sampleName: sp.name, dilution: sp.dilution };
      const od = sampleTrueOd(inWellConc, 0.028);
      grid450[sp.row][c] = Number((od + grid570[sp.row][c]!).toFixed(4));
    }
  }

  // 4. Positive & Negative Assay Controls in Col 12 (A12:D12 Pos, E12:H12 Neg)
  for (let r = 0; r < 4; r++) {
    const id = wellId(r, 11);
    layout[id] = { role: 'pos_ctrl' };
    grid450[r][11] = Number((sampleTrueOd(800, 0.025) + grid570[r][11]!).toFixed(4));
  }
  for (let r = 4; r < 8; r++) {
    const id = wellId(r, 11);
    layout[id] = { role: 'neg_ctrl' };
    grid450[r][11] = Number((blankOd + 0.005 + randn(rng) * 0.004 + grid570[r][11]!).toFixed(4));
  }

  // Empty wells carry background optical density (~blank)
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      if (grid450[r][c] === null) {
        grid450[r][c] = Number((0.045 + randn(rng) * 0.003 + grid570[r][c]!).toFixed(4));
      }
    }
  }

  return {
    dataset: {
      name: 'Human IL-6 Sandwich ELISA',
      sourceFormat: 'demo',
      format: 96,
      rows,
      cols,
      signalUnit: 'OD',
      concUnit: 'pg/mL',
      wavelengths: [
        { id: 'wl_450', label: '450 nm', nm: 450, grid: grid450 },
        { id: 'wl_570', label: '570 nm (Ref)', nm: 570, grid: grid570 },
      ],
      defaultPrimaryId: 'wl_450',
      defaultReferenceId: 'wl_570',
    },
    layout,
  };
}

/**
 * Demo 2: 384-well Kinase Inhibitor Dose-Response Screen (Luminescence RLU).
 * - Cols 1–2 (A1:P2, 32 wells): Positive Control (10 µM Staurosporine, ~1,850 RLU)
 * - Cols 23–24 (A23:P24, 32 wells): Negative Control (0.1% DMSO vehicle, ~48,200 RLU)
 * - Rows A–P (16 compounds), Cols 3–12 (Rep 1) & Cols 13–22 (Rep 2):
 *   10-point 3-fold serial dilution (30,000 nM down to 1.524 nM)
 */
export function createDemoScreen384(): { dataset: PlateDataset; layout: PlateLayoutMap } {
  const rng = mulberry32(20260384);
  const rows = 16;
  const cols = 24;
  const grid = createEmptyGrid(rows, cols);
  const layout: PlateLayoutMap = {};

  const posMean = 1850;
  const negMean = 48200;

  // Controls: Cols 1–2 Pos Ctrl, Cols 23–24 Neg Ctrl
  for (let r = 0; r < rows; r++) {
    for (const c of [0, 1]) {
      layout[wellId(r, c)] = { role: 'pos_ctrl' };
      grid[r][c] = Math.round(Math.max(200, posMean + randn(rng) * 165));
    }
    for (const c of [22, 23]) {
      layout[wellId(r, c)] = { role: 'neg_ctrl' };
      grid[r][c] = Math.round(Math.max(5000, negMean + randn(rng) * 1850));
    }
  }

  // 16 compounds (one per row A–P), spanning potent leads, moderate hits, partial, and inactives
  const compounds: { name: string; ic50: number; hill: number; bottomFrac: number }[] = [
    { name: 'Staurosporine', ic50: 14, hill: -1.18, bottomFrac: 0.0 },
    { name: 'WM-102', ic50: 38, hill: -1.05, bottomFrac: 0.01 },
    { name: 'WM-103', ic50: 82, hill: -1.32, bottomFrac: 0.02 },
    { name: 'WM-104', ic50: 175, hill: -0.96, bottomFrac: 0.03 },
    { name: 'WM-105', ic50: 340, hill: -1.12, bottomFrac: 0.04 },
    { name: 'WM-106', ic50: 690, hill: -1.04, bottomFrac: 0.05 },
    { name: 'WM-107', ic50: 1350, hill: -1.24, bottomFrac: 0.04 },
    { name: 'WM-108', ic50: 2600, hill: -0.92, bottomFrac: 0.06 },
    { name: 'WM-109', ic50: 4900, hill: -1.08, bottomFrac: 0.08 },
    { name: 'WM-110', ic50: 9200, hill: -1.0, bottomFrac: 0.1 },
    { name: 'WM-111 (Partial)', ic50: 410, hill: -1.15, bottomFrac: 0.44 },
    { name: 'WM-112', ic50: 118, hill: -1.58, bottomFrac: 0.02 },
    { name: 'WM-113', ic50: 54, hill: -1.09, bottomFrac: 0.01 },
    { name: 'WM-114 (Inactive)', ic50: 5e6, hill: -1.0, bottomFrac: 0.96 },
    { name: 'WM-115 (Inactive)', ic50: 5e6, hill: -1.0, bottomFrac: 0.98 },
    { name: 'WM-116 (Inactive)', ic50: 5e6, hill: -1.0, bottomFrac: 0.95 },
  ];

  const topConc = 30000; // 30 µM in nM
  const fold = 3;

  for (let r = 0; r < rows; r++) {
    const cmpd = compounds[r];
    const bottom = posMean + cmpd.bottomFrac * (negMean - posMean);
    const top = negMean;

    // 10-point 3-fold dilution in duplicate: cols 3..12 (idx 2..11) and cols 13..22 (idx 12..21)
    for (let rep = 0; rep < 2; rep++) {
      for (let step = 0; step < 10; step++) {
        const c = 2 + rep * 10 + step;
        const conc = Number((topConc / Math.pow(fold, step)).toPrecision(5));
        const id = wellId(r, c);
        layout[id] = {
          role: 'unknown',
          sampleName: cmpd.name,
          conc,
          dilution: 1,
        };
        const trueSig = eval4PL(conc, bottom, top, cmpd.ic50, cmpd.hill);
        const noise = randn(rng) * (Math.max(220, trueSig * 0.042));
        grid[r][c] = Math.round(Math.max(150, trueSig + noise));
      }
    }
  }

  return {
    dataset: {
      name: 'Kinase Inhibitor 384-Well HTS Screen',
      sourceFormat: 'demo',
      format: 384,
      rows,
      cols,
      signalUnit: 'RLU',
      concUnit: 'nM',
      wavelengths: [{ id: 'wl_lum', label: 'Luminescence (RLU)', grid }],
      defaultPrimaryId: 'wl_lum',
      defaultReferenceId: null,
    },
    layout,
  };
}
