/**
 * qPCRMap Scientific Engine
 * Client-side parsers, MIQE quality control, Livak 2^-ddCt, Vandesompele multi-reference
 * geometric-mean normalization, Pfaffl efficiency-corrected quantification, OLS standard-curve
 * efficiency with exact 95% CIs, biological-replicate dCt hypothesis testing, and -dF/dT
 * melt-curve derivative peak calling.
 *
 * References:
 *  - Bustin et al. (2009) The MIQE guidelines. Clin. Chem. 55, 611–622.
 *  - Livak & Schmittgen (2001) Methods 25, 402–408 (2^-ΔΔCt).
 *  - Vandesompele et al. (2002) Genome Biol. 3, research0034.1 (multi-reference geometric mean).
 *  - Pfaffl (2001) Nucleic Acids Res. 29, e45 (efficiency-corrected relative expression).
 *  - Yuan et al. (2006) BMC Bioinformatics 7, 85 (statistical inference on ΔCt values).
 */

import {
  AnovaResult,
  formatP,
  holmCorrection,
  LinearFit,
  linearRegression,
  oneWayAnova,
  summarize,
  Summary,
  TTestResult,
  welchTTest,
} from '../../lib/stats';

// ── Data Structures ──────────────────────────────────────────────────────────

export type WellTask = 'Unknown' | 'Standard' | 'NTC' | 'NRT';
export type QuantMethod = 'livak' | 'pfaffl';
export type DetectedFileFormat =
  | 'demo'
  | 'biorad-cfx-cq'
  | 'quantstudio-cq'
  | 'generic-cq'
  | 'amplification-curves'
  | 'melt-curves';

export interface QpcrWell {
  /** Canonical well coordinate, e.g. A01..H12 (supports up to 384-well P24) */
  well: string;
  row: number; // 0-based (A=0)
  col: number; // 0-based (1=0)
  sample: string; // Biological sample identifier (e.g. Control_1)
  condition: string; // Experimental group (e.g. Control, Treated)
  bioRep: string; // Biological replicate identifier within condition (e.g. 1, 2, 3)
  target: string; // Gene / assay name
  task: WellTask;
  cq: number | null; // null if Undetermined / N/A
  quantity: number | null; // Starting quantity for standard-curve wells
  omit?: boolean;
  fluor?: string;
}

export interface AmplificationData {
  cycles: number[];
  /** Well coordinate -> fluorescence trajectory aligned with cycles */
  traces: Record<string, number[]>;
  unit: string;
  threshold: number;
  sourceFormat: string;
}

export interface MeltData {
  temperatures: number[];
  /** Well coordinate -> raw fluorescence curve aligned with temperatures */
  fluorescence: Record<string, number[]>;
  /** Optional instrument-provided -dF/dT aligned with temperatures */
  rawDerivative?: Record<string, number[]>;
  sourceFormat: string;
}

export interface QpcrDataset {
  name: string;
  sourceFormat: DetectedFileFormat;
  instrument: string;
  wells: QpcrWell[];
  amplification: AmplificationData | null;
  melt: MeltData | null;
  parseNotes: string[];
}

export interface QpcrAnalysisOptions {
  refGenes: string[];
  calibratorCondition: string;
  method: QuantMethod;
  /** Technical-replicate outlier threshold: flag if |Cq - median| > threshold */
  outlierThreshold: number;
  /** Late amplification QC threshold (MIQE default: 35 cycles) */
  lateCqThreshold: number;
  /** Optional per-target efficiency overrides as fractional efficiency (e.g. 1.0 = 100%, E = 2.0) */
  customEfficiencies?: Record<string, number>;
}

export interface TechnicalReplicateGroup {
  sample: string;
  condition: string;
  bioRep: string;
  target: string;
  wells: string[];
  rawCqs: (number | null)[];
  usedCqs: number[];
  outlierWells: string[];
  medianCq: number;
  meanCq: number;
  sdCq: number;
  highSpread: boolean;
}

export interface BioReplicatePoint {
  sample: string;
  condition: string;
  bioRep: string;
  target: string;
  targetCq: number;
  refCompositeCq: number;
  /** Standard ΔCq = Cq_target − mean(Cq_ref) (Livak / Vandesompele equal-efficiency) */
  dCt: number;
  /** Efficiency-weighted ΔCq = log2(E_t)*Cq_t − mean(log2(E_r)*Cq_r) */
  effDCt: number;
  /** ΔΔCq = ΔCq_sample − mean(ΔCq_calibrator) */
  ddCt: number;
  /** Livak 2^(-ΔΔCq) */
  livakFoldChange: number;
  /** Pfaffl–Vandesompele efficiency-corrected NRQ */
  pfafflRatio: number;
  /** Active relative expression (livakFoldChange or pfafflRatio) */
  relativeExpression: number;
  /** Active log2 relative expression */
  log2Expression: number;
  nTechUsed: number;
  nTechOutliers: number;
}

export interface ConditionExpressionSummary {
  condition: string;
  nBio: number;
  dCtSummary: Summary;
  effDCtSummary: Summary;
  ddCtSummary: Summary;
  linearSummary: Summary;
  log2Summary: Summary;
  /** Geometric mean relative expression = 2^(mean log2 expression) */
  geometricMean: number;
  /** Asymmetric 95% CI on linear scale derived from t-interval on log2 expression */
  geometricCi95: [number, number];
  replicates: BioReplicatePoint[];
}

export interface PairwiseComparison {
  target: string;
  conditionA: string;
  conditionB: string; // typically calibrator
  test: TTestResult;
  pRaw: number;
  pAdjusted: number;
  pFormatted: string;
  foldChangeRatio: number;
  log2FoldChange: number;
}

export interface TargetExpressionResult {
  target: string;
  efficiency: number; // fractional efficiency, e.g. 0.98 = 98% (amplification factor E = 1 + efficiency)
  efficiencySource: 'standard-curve' | 'custom' | 'assumed-100';
  byCondition: Record<string, ConditionExpressionSummary>;
  /** Exact omnibus test when >2 conditions; null for 2 conditions */
  anova: AnovaResult | null;
  anovaPAdjusted: number | null;
  /** Welch t-tests strictly on biological-replicate ΔCq (or eff-ΔCq in Pfaffl) vs calibrator */
  comparisons: PairwiseComparison[];
}

export interface StandardCurveResult {
  target: string;
  points: { well: string; quantity: number; log10Quantity: number; cq: number }[];
  fit: LinearFit;
  /** Fractional efficiency: 10^(-1/slope) - 1 (1.0 = 100%) */
  efficiency: number;
  /** Exact 95% CI for fractional efficiency propagated monotonically from slope 95% CI */
  efficiencyCi95: [number, number];
  /** Amplification factor E = 1 + efficiency = 10^(-1/slope) */
  amplificationFactor: number;
  miqePass: boolean;
  miqeNote: string;
}

export interface MeltPeak {
  tm: number;
  height: number;
  relativeHeight: number;
  isPrimerDimerCandidate: boolean;
}

export interface MeltWellResult {
  well: string;
  target: string;
  sample: string;
  task: WellTask;
  temperatures: number[];
  derivative: number[]; // -dF/dT
  peaks: MeltPeak[];
  primaryTm: number | null;
  multiPeak: boolean;
  primerDimerFlag: boolean;
  tmShiftFlag: boolean;
}

export interface QcWarning {
  id: string;
  category: 'outlier' | 'ntc' | 'late-cq' | 'melt' | 'standard-curve' | 'reference' | 'undetermined';
  severity: 'pass' | 'warn' | 'error';
  title: string;
  detail: string;
  wells: string[];
}

export interface PlateCell {
  well: string;
  row: number;
  col: number;
  rowLabel: string;
  colLabel: number;
  entry: QpcrWell | null;
  isOutlier: boolean;
  isLateCq: boolean;
  isNtcContaminated: boolean;
  isPrimerDimer: boolean;
}

export interface QpcrAnalysisResult {
  options: QpcrAnalysisOptions;
  allTargets: string[];
  allConditions: string[];
  refGenesUsed: string[];
  targetGenesAnalyzed: string[];
  techGroups: TechnicalReplicateGroup[];
  flaggedOutlierWells: Set<string>;
  lateCqWells: QpcrWell[];
  ntcWells: QpcrWell[];
  ntcContaminatedWells: QpcrWell[];
  undeterminedUnknownWells: QpcrWell[];
  standardCurves: StandardCurveResult[];
  targetResults: TargetExpressionResult[];
  meltResults: MeltWellResult[];
  primerDimerWells: MeltWellResult[];
  plateGrid: PlateCell[]; // 96 wells (8 x 12)
  warnings: QcWarning[];
  vandesompeleRefStabilitySd: number | null;
}

// ── Common Housekeeping Gene Detection ───────────────────────────────────────

const COMMON_REF_GENES = new Set([
  'ACTB',
  'GAPDH',
  'RPLP0',
  'RPL13A',
  'HPRT1',
  'HPRT',
  'B2M',
  'TBP',
  '18S',
  'RN18S1',
  'UBC',
  'PPIA',
  'YWHAZ',
  'SDHA',
  'TUBA1A',
  'PGK1',
  'GUSB',
  'HMBS',
  'EEF1A1',
]);

export function detectDefaultRefGenes(targets: string[]): string[] {
  const matched = targets.filter((t) => COMMON_REF_GENES.has(t.trim().toUpperCase()));
  if (matched.length > 0) return matched;
  return targets.length > 0 ? [targets[0]] : [];
}

export function detectDefaultCalibrator(conditions: string[]): string {
  const controlMatch = conditions.find((c) =>
    /^(ctrl|control|vehicle|veh|dmso|wt|wild[\s_-]?type|untreated|mock|baseline|pbs|shctrl|siCtrl|scramble)/i.test(
      c.trim(),
    ),
  );
  return controlMatch ?? conditions[0] ?? 'Control';
}

// ── Well & Delimiter Utilities ───────────────────────────────────────────────

const ROW_LETTERS = 'ABCDEFGHIJKLMNOP';

export function formatWell(row: number, col: number): string {
  const r = ROW_LETTERS[row] ?? 'A';
  return `${r}${String(col + 1).padStart(2, '0')}`;
}

export function parseWellCoordinate(raw: string): { well: string; row: number; col: number } | null {
  const s = raw.trim().toUpperCase();
  const m = s.match(/^([A-P])\s*0?(\d{1,2})$/);
  if (m) {
    const row = ROW_LETTERS.indexOf(m[1]);
    const col = parseInt(m[2], 10) - 1;
    if (row >= 0 && col >= 0 && col < 24) {
      return { well: formatWell(row, col), row, col };
    }
  }
  // Numeric well index 1..96 (row-major, QuantStudio Well column fallback)
  if (/^\d{1,3}$/.test(s)) {
    const n = parseInt(s, 10);
    if (n >= 1 && n <= 96) {
      const row = Math.floor((n - 1) / 12);
      const col = (n - 1) % 12;
      return { well: formatWell(row, col), row, col };
    }
  }
  return null;
}

/** Parse one delimited line honoring RFC-4180 double-quoted fields */
function splitDelimitedLine(line: string, delimiter: string): string[] {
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
    } else if (ch === delimiter && !inQuotes) {
      out.push(cur.trim());
      cur = '';
    } else {
      cur += ch;
    }
  }
  out.push(cur.trim());
  return out;
}

function detectDelimiter(line: string): string {
  const tabs = (line.match(/\t/g) ?? []).length;
  const commas = (line.match(/,/g) ?? []).length;
  const semis = (line.match(/;/g) ?? []).length;
  if (tabs >= commas && tabs >= semis && tabs > 0) return '\t';
  if (semis > commas && semis > 0) return ';';
  return ',';
}

function parseCqValue(raw: string | undefined): number | null {
  if (!raw) return null;
  const cleaned = raw.trim().replace(/^["']|["']$/g, '');
  if (!cleaned || /^(undetermined|n\/a|na|nan|null|-+|none|no\s*ct|no\s*cq|undet\.?)$/i.test(cleaned)) {
    return null;
  }
  // Support European decimal comma when delimiter was tab/semicolon
  const normalized = /^-?\d+,\d+$/.test(cleaned) ? cleaned.replace(',', '.') : cleaned;
  const v = Number(normalized);
  return Number.isFinite(v) && v > 0 && v < 60 ? v : null;
}

function parseNumeric(raw: string | undefined): number | null {
  if (!raw) return null;
  const cleaned = raw.trim().replace(/^["']|["']$/g, '').replace(/,/g, '');
  if (!cleaned || /^(n\/a|na|nan|-+|null)$/i.test(cleaned)) return null;
  const v = Number(cleaned);
  return Number.isFinite(v) ? v : null;
}

function inferTask(rawTask: string | undefined, sample: string, quantity: number | null): WellTask {
  const t = (rawTask ?? '').trim().toLowerCase();
  const s = sample.trim().toLowerCase();
  if (/^(ntc|neg|negative|no[\s_-]*template|blank|water|h2o)/.test(t) || /^(ntc|no[\s_-]*template|blank|water|h2o)\b/.test(s)) {
    return 'NTC';
  }
  if (/^(nrt|no[\s_-]*rt|-rt)/.test(t) || /^(nrt|no[\s_-]*rt|-rt)\b/.test(s)) {
    return 'NRT';
  }
  if (/^(std|standard|cal)/.test(t) || /^(std|standard)[\s_-]/.test(s) || (quantity !== null && quantity > 0 && !t.includes('unkn'))) {
    return 'Standard';
  }
  return 'Unknown';
}

/**
 * Infer experimental Condition and Biological Replicate ID from a sample name
 * when explicit Condition / BioRep columns are not provided.
 * Examples:
 *  - "Control_1" -> { condition: "Control", bioRep: "1" }
 *  - "Treated-Rep2" -> { condition: "Treated", bioRep: "2" }
 *  - "Drug B3" -> { condition: "Drug", bioRep: "B3" }
 */
export function inferConditionAndBioRep(
  sample: string,
  explicitCondition?: string,
  explicitBioRep?: string,
): { condition: string; bioRep: string } {
  const condClean = explicitCondition?.trim();
  const repClean = explicitBioRep?.trim();
  if (condClean && repClean) return { condition: condClean, bioRep: repClean };

  const s = sample.trim();
  // Pattern: <Condition>[ _-](Rep|BioRep|Bio|R|B|#)?<digits>
  const m = s.match(/^(.+?)[\s_-]+(?:biorep|bio|rep|br|r|b|#)?\s*(\d+)$/i);
  if (m) {
    return {
      condition: condClean || m[1].trim(),
      bioRep: repClean || m[2],
    };
  }
  // Pattern: <Condition><digit> e.g. Ctrl1, Trt2
  const m2 = s.match(/^([A-Za-z][A-Za-z0-9\s/-]*?[A-Za-z])(\d+)$/);
  if (m2) {
    return {
      condition: condClean || m2[1].trim(),
      bioRep: repClean || m2[2],
    };
  }
  return {
    condition: condClean || s || 'Sample',
    bioRep: repClean || '1',
  };
}

// ── File Parsers ─────────────────────────────────────────────────────────────

export type ParsedQpcrFileResult =
  | { kind: 'cq'; wells: QpcrWell[]; format: DetectedFileFormat; instrument: string; notes: string[] }
  | { kind: 'amplification'; amplification: AmplificationData; notes: string[] }
  | { kind: 'melt'; melt: MeltData; notes: string[] };

/**
 * Parse a Bio-Rad CFX "Quantification Cq Results", QuantStudio / Applied Biosystems
 * text export (skipping metadata header lines until the Well table), or generic CSV/TSV
 * (`Well, Sample, Target, Cq`).
 */
export function parseQpcrCqTable(
  text: string,
  filename = 'qpcr_results.csv',
): { wells: QpcrWell[]; format: DetectedFileFormat; instrument: string; notes: string[] } {
  const cleanText = text.replace(/^\uFEFF/, '').replace(/\r\n/g, '\n').replace(/\r/g, '\n');
  const lines = cleanText.split('\n');
  const notes: string[] = [];

  let isQuantStudioMeta = false;
  let instrument = 'Generic CSV/TSV';
  let headerIdx = -1;
  let delimiter = ',';

  for (let i = 0; i < lines.length; i++) {
    const raw = lines[i].trim();
    if (!raw) continue;
    if (raw.startsWith('*') || raw.startsWith('#')) {
      isQuantStudioMeta = true;
      const instMatch = raw.match(/Instrument\s+(?:Name|Type)\s*=\s*(.+)/i);
      if (instMatch) instrument = instMatch[1].trim();
      continue;
    }
    const delim = detectDelimiter(lines[i]);
    const cols = splitDelimitedLine(lines[i], delim).map((c) => c.toLowerCase().replace(/\s+/g, ' ').trim());
    const hasWell = cols.some((c) => c === 'well' || c === 'well position' || c === 'pos' || c === 'position');
    const hasTargetOrSample = cols.some(
      (c) =>
        c === 'target' ||
        c === 'target name' ||
        c === 'gene' ||
        c === 'assay' ||
        c === 'sample' ||
        c === 'sample name',
    );
    const hasCq = cols.some((c) => c === 'cq' || c === 'ct' || c === 'cт' || c === 'c(t)' || c === 'cp');
    if (hasWell && (hasTargetOrSample || hasCq)) {
      headerIdx = i;
      delimiter = delim;
      break;
    }
  }

  if (headerIdx < 0) {
    throw new Error(
      `Could not find a qPCR Cq table header (expected columns such as Well, Sample, Target, Cq/CT) in ${filename}.`,
    );
  }

  const headerCells = splitDelimitedLine(lines[headerIdx], delimiter);
  const normHeaders = headerCells.map((h) => h.toLowerCase().replace(/\s+/g, ' ').trim());

  const findCol = (exact: string[], partial: string[] = []): number => {
    for (const key of exact) {
      const idx = normHeaders.indexOf(key);
      if (idx >= 0) return idx;
    }
    for (const key of partial) {
      const idx = normHeaders.findIndex((h) => h.includes(key));
      if (idx >= 0) return idx;
    }
    return -1;
  };

  // QuantStudio often has both numeric "Well" (1..96) and "Well Position" (A1..H12)
  const wellPosCol = findCol(['well position', 'well_position', 'well coord']);
  const wellCol = findCol(['well', 'pos', 'position']);
  const sampleCol = findCol(['sample', 'sample name', 'sample_name', 'sample id', 'specimen']);
  const targetCol = findCol(['target', 'target name', 'target_name', 'gene', 'gene name', 'assay', 'detector']);
  const cqCol = findCol(['cq', 'ct', 'cт', 'c(t)', 'cp', 'ct value', 'cq value'], ['cq', 'ct']);
  const taskCol = findCol(['content', 'task', 'role', 'well type', 'type']);
  const condCol = findCol(['condition', 'group', 'treatment', 'biological set name', 'biogroup', 'biogroup name']);
  const bioRepCol = findCol(['biorep', 'bio_rep', 'bio rep', 'biological replicate', 'replicate', 'rep', 'donor']);
  const qtyCol = findCol(['quantity', 'starting quantity (sq)', 'starting quantity', 'sq', 'concentration', 'conc', 'copies']);
  const omitCol = findCol(['omit', 'exclude', 'excluded']);
  const fluorCol = findCol(['fluor', 'reporter', 'dye', 'channel']);

  if (cqCol < 0) {
    throw new Error(`No Cq / CT column detected in ${filename}.`);
  }

  // Classify source format
  let format: DetectedFileFormat = 'generic-cq';
  const isBioRad =
    normHeaders.includes('content') &&
    (normHeaders.includes('fluor') || normHeaders.includes('biological set name') || normHeaders.some((h) => h.includes('starting quantity')));
  const isQuantStudio =
    isQuantStudioMeta ||
    (wellPosCol >= 0 && (normHeaders.includes('target name') || normHeaders.includes('sample name') || normHeaders.includes('task')));

  if (isQuantStudio) {
    format = 'quantstudio-cq';
    if (instrument === 'Generic CSV/TSV') instrument = 'Applied Biosystems QuantStudio';
    if (headerIdx > 0) notes.push(`Skipped ${headerIdx} QuantStudio metadata header line(s).`);
  } else if (isBioRad) {
    format = 'biorad-cfx-cq';
    instrument = 'Bio-Rad CFX Maestro / CFX Manager';
  }

  const wells: QpcrWell[] = [];
  for (let i = headerIdx + 1; i < lines.length; i++) {
    const rawLine = lines[i].trim();
    if (!rawLine) continue;
    // Stop if a second section header begins (e.g. QuantStudio multi-section export)
    if (rawLine.startsWith('[') || rawLine.startsWith('*')) continue;

    const cells = splitDelimitedLine(lines[i], delimiter);
    if (cells.length < 3) continue;

    const rawWellStr =
      (wellPosCol >= 0 && cells[wellPosCol] ? cells[wellPosCol] : '') ||
      (wellCol >= 0 && cells[wellCol] ? cells[wellCol] : '');
    const coord = parseWellCoordinate(rawWellStr);
    if (!coord) continue;

    const sampleRaw = sampleCol >= 0 ? cells[sampleCol] : '';
    const targetRaw = targetCol >= 0 ? cells[targetCol] : '';
    const taskRaw = taskCol >= 0 ? cells[taskCol] : '';
    const qtyVal = qtyCol >= 0 ? parseNumeric(cells[qtyCol]) : null;
    const cqVal = parseCqValue(cells[cqCol]);
    const omitVal = omitCol >= 0 ? /^(true|1|yes|omit|x)$/i.test(cells[omitCol]) : false;
    const fluorVal = fluorCol >= 0 ? cells[fluorCol] : undefined;

    if (!sampleRaw && !targetRaw && cqVal === null && !taskRaw) continue;

    const task = inferTask(taskRaw, sampleRaw, qtyVal);
    const sample = sampleRaw || (task === 'NTC' ? 'NTC' : task === 'Standard' ? `Std_${qtyVal ?? coord.well}` : coord.well);
    const target = targetRaw || 'Target_1';

    const explicitCond = condCol >= 0 ? cells[condCol] : undefined;
    const explicitRep = bioRepCol >= 0 ? cells[bioRepCol] : undefined;
    const { condition, bioRep } =
      task === 'Unknown'
        ? inferConditionAndBioRep(sample, explicitCond, explicitRep)
        : { condition: task, bioRep: '1' };

    wells.push({
      well: coord.well,
      row: coord.row,
      col: coord.col,
      sample,
      condition,
      bioRep,
      target,
      task,
      cq: cqVal,
      quantity: qtyVal,
      omit: omitVal,
      fluor: fluorVal || undefined,
    });
  }

  if (wells.length === 0) {
    throw new Error(`Parsed header in ${filename} but found 0 valid well rows.`);
  }

  notes.push(`Loaded ${wells.length} well records (${format}).`);
  return { wells, format, instrument, notes };
}

/**
 * Parse amplification curves from either:
 *  - Wide matrix (`Cycle, A1, A2, ...` — Bio-Rad CFX Amplification Results or generic CSV/TSV)
 *  - Long tidy table (`Well, Well Position, Cycle, Target Name, Rn, Delta Rn` — QuantStudio Amplification Data)
 */
export function parseAmplificationCurves(
  text: string,
  filename = 'amplification.csv',
): { amplification: AmplificationData; notes: string[] } {
  const cleanText = text.replace(/^\uFEFF/, '').replace(/\r\n/g, '\n').replace(/\r/g, '\n');
  const lines = cleanText.split('\n');
  const notes: string[] = [];

  let headerIdx = -1;
  let delimiter = ',';
  for (let i = 0; i < lines.length; i++) {
    const raw = lines[i].trim();
    if (!raw || raw.startsWith('*') || raw.startsWith('#')) continue;
    const delim = detectDelimiter(lines[i]);
    const cols = splitDelimitedLine(lines[i], delim).map((c) => c.toLowerCase().trim());
    if (cols.some((c) => c === 'cycle' || c === 'cycle number')) {
      headerIdx = i;
      delimiter = delim;
      break;
    }
  }
  if (headerIdx < 0) {
    throw new Error(`No Cycle header found for amplification curves in ${filename}.`);
  }

  const headers = splitDelimitedLine(lines[headerIdx], delimiter);
  const norm = headers.map((h) => h.toLowerCase().replace(/\s+/g, ' ').trim());
  const cycleCol = norm.findIndex((h) => h === 'cycle' || h === 'cycle number');

  // Check if long/tidy QuantStudio format (has Well/Well Position AND Rn/Delta Rn/RFU)
  const wellPosCol = norm.indexOf('well position');
  const wellCol = norm.indexOf('well');
  const deltaRnCol = norm.findIndex((h) => h === 'delta rn' || h === 'drn' || h === 'Δrn' || h === 'rfu' || h === 'fluorescence');
  const rnCol = norm.indexOf('rn');
  const isLong = (wellPosCol >= 0 || wellCol >= 0) && (deltaRnCol >= 0 || rnCol >= 0);

  if (isLong) {
    const valCol = deltaRnCol >= 0 ? deltaRnCol : rnCol;
    const unit = deltaRnCol >= 0 ? headers[deltaRnCol] : 'Rn';
    const wellMaps = new Map<string, Map<number, number>>();
    const cycleSet = new Set<number>();

    for (let i = headerIdx + 1; i < lines.length; i++) {
      const raw = lines[i].trim();
      if (!raw || raw.startsWith('*')) continue;
      const cells = splitDelimitedLine(lines[i], delimiter);
      const coord = parseWellCoordinate(
        (wellPosCol >= 0 && cells[wellPosCol] ? cells[wellPosCol] : '') || (wellCol >= 0 ? cells[wellCol] : ''),
      );
      const cyc = parseNumeric(cells[cycleCol]);
      const val = parseNumeric(cells[valCol]);
      if (!coord || cyc === null || val === null) continue;
      cycleSet.add(cyc);
      if (!wellMaps.has(coord.well)) wellMaps.set(coord.well, new Map());
      wellMaps.get(coord.well)!.set(cyc, val);
    }

    const cycles = Array.from(cycleSet).sort((a, b) => a - b);
    const traces: Record<string, number[]> = {};
    for (const [w, mp] of wellMaps.entries()) {
      traces[w] = cycles.map((c) => mp.get(c) ?? NaN);
    }
    const maxVal = Math.max(...Object.values(traces).flat().filter(Number.isFinite), 1);
    const threshold = Number((maxVal * 0.08).toPrecision(2));
    notes.push(`Parsed ${Object.keys(traces).length} amplification curves (${cycles.length} cycles, QuantStudio tidy format).`);
    return {
      amplification: { cycles, traces, unit, threshold, sourceFormat: 'quantstudio-amp' },
      notes,
    };
  }

  // Wide format: Cycle x well columns
  const wellCols: { colIdx: number; well: string }[] = [];
  for (let c = 0; c < headers.length; c++) {
    if (c === cycleCol) continue;
    const coord = parseWellCoordinate(headers[c]);
    if (coord) wellCols.push({ colIdx: c, well: coord.well });
  }
  if (wellCols.length === 0) {
    throw new Error(`Amplification file ${filename} has a Cycle column but no valid well columns (e.g. A01, B1).`);
  }

  const cycles: number[] = [];
  const traces: Record<string, number[]> = {};
  for (const wc of wellCols) traces[wc.well] = [];

  for (let i = headerIdx + 1; i < lines.length; i++) {
    const raw = lines[i].trim();
    if (!raw) continue;
    const cells = splitDelimitedLine(lines[i], delimiter);
    const cyc = parseNumeric(cells[cycleCol]);
    if (cyc === null) continue;
    cycles.push(cyc);
    for (const wc of wellCols) {
      const v = parseNumeric(cells[wc.colIdx]);
      traces[wc.well].push(v ?? NaN);
    }
  }

  const maxVal = Math.max(...Object.values(traces).flat().filter(Number.isFinite), 1);
  const threshold = maxVal > 50 ? Math.round(maxVal * 0.08) : Number((maxVal * 0.08).toPrecision(2));
  notes.push(`Parsed ${wellCols.length} amplification curves across ${cycles.length} cycles.`);
  return {
    amplification: { cycles, traces, unit: maxVal > 50 ? 'RFU' : 'ΔRn', threshold, sourceFormat: 'wide-amp' },
    notes,
  };
}

/**
 * Parse melt curves from either:
 *  - Wide matrix (`Temperature, A1, A2, ...` — Bio-Rad CFX Melt Curve RFU or Derivative CSV)
 *  - Long tidy table (`Well, Well Position, Temperature, Fluorescence, Derivative` — QuantStudio Melt Raw Data)
 */
export function parseMeltCurves(
  text: string,
  filename = 'melt_curves.csv',
): { melt: MeltData; notes: string[] } {
  const cleanText = text.replace(/^\uFEFF/, '').replace(/\r\n/g, '\n').replace(/\r/g, '\n');
  const lines = cleanText.split('\n');
  const notes: string[] = [];

  let headerIdx = -1;
  let delimiter = ',';
  for (let i = 0; i < lines.length; i++) {
    const raw = lines[i].trim();
    if (!raw || raw.startsWith('*') || raw.startsWith('#')) continue;
    const delim = detectDelimiter(lines[i]);
    const cols = splitDelimitedLine(lines[i], delim).map((c) => c.toLowerCase().trim());
    if (cols.some((c) => c === 'temperature' || c === 'temp' || c === 'temp (°c)' || c === 'temperature (°c)' || c === 'temp_c')) {
      headerIdx = i;
      delimiter = delim;
      break;
    }
  }
  if (headerIdx < 0) {
    throw new Error(`No Temperature header found for melt curves in ${filename}.`);
  }

  const headers = splitDelimitedLine(lines[headerIdx], delimiter);
  const norm = headers.map((h) => h.toLowerCase().replace(/\s+/g, ' ').trim());
  const tempCol = norm.findIndex(
    (h) => h === 'temperature' || h === 'temp' || h === 'temp (°c)' || h === 'temperature (°c)' || h === 'temp_c',
  );

  const wellPosCol = norm.indexOf('well position');
  const wellCol = norm.indexOf('well');
  const fluorCol = norm.findIndex((h) => h === 'fluorescence' || h === 'rfu' || h === 'rn');
  const derivCol = norm.findIndex((h) => h === 'derivative' || h.includes('-df/dt') || h.includes('-d(rfu)/dt'));
  const isLong = (wellPosCol >= 0 || wellCol >= 0) && (fluorCol >= 0 || derivCol >= 0);

  if (isLong) {
    const fluorMaps = new Map<string, Map<number, number>>();
    const derivMaps = new Map<string, Map<number, number>>();
    const tempSet = new Set<number>();

    for (let i = headerIdx + 1; i < lines.length; i++) {
      const raw = lines[i].trim();
      if (!raw || raw.startsWith('*')) continue;
      const cells = splitDelimitedLine(lines[i], delimiter);
      const coord = parseWellCoordinate(
        (wellPosCol >= 0 && cells[wellPosCol] ? cells[wellPosCol] : '') || (wellCol >= 0 ? cells[wellCol] : ''),
      );
      const temp = parseNumeric(cells[tempCol]);
      if (!coord || temp === null) continue;
      tempSet.add(temp);
      if (fluorCol >= 0) {
        const f = parseNumeric(cells[fluorCol]);
        if (f !== null) {
          if (!fluorMaps.has(coord.well)) fluorMaps.set(coord.well, new Map());
          fluorMaps.get(coord.well)!.set(temp, f);
        }
      }
      if (derivCol >= 0) {
        const d = parseNumeric(cells[derivCol]);
        if (d !== null) {
          if (!derivMaps.has(coord.well)) derivMaps.set(coord.well, new Map());
          derivMaps.get(coord.well)!.set(temp, d);
        }
      }
    }

    const temperatures = Array.from(tempSet).sort((a, b) => a - b);
    const fluorescence: Record<string, number[]> = {};
    const rawDerivative: Record<string, number[]> = {};
    for (const [w, mp] of fluorMaps.entries()) fluorescence[w] = temperatures.map((t) => mp.get(t) ?? NaN);
    for (const [w, mp] of derivMaps.entries()) rawDerivative[w] = temperatures.map((t) => mp.get(t) ?? NaN);

    notes.push(`Parsed ${Math.max(Object.keys(fluorescence).length, Object.keys(rawDerivative).length)} melt curves (${temperatures.length} temperature points).`);
    return {
      melt: {
        temperatures,
        fluorescence,
        rawDerivative: Object.keys(rawDerivative).length > 0 ? rawDerivative : undefined,
        sourceFormat: 'quantstudio-melt',
      },
      notes,
    };
  }

  // Wide format: Temperature x well columns
  const wellCols: { colIdx: number; well: string }[] = [];
  for (let c = 0; c < headers.length; c++) {
    if (c === tempCol) continue;
    const coord = parseWellCoordinate(headers[c]);
    if (coord) wellCols.push({ colIdx: c, well: coord.well });
  }
  if (wellCols.length === 0) {
    throw new Error(`Melt file ${filename} has a Temperature column but no valid well columns.`);
  }

  const temperatures: number[] = [];
  const data: Record<string, number[]> = {};
  for (const wc of wellCols) data[wc.well] = [];

  for (let i = headerIdx + 1; i < lines.length; i++) {
    const raw = lines[i].trim();
    if (!raw) continue;
    const cells = splitDelimitedLine(lines[i], delimiter);
    const temp = parseNumeric(cells[tempCol]);
    if (temp === null) continue;
    temperatures.push(temp);
    for (const wc of wellCols) {
      const v = parseNumeric(cells[wc.colIdx]);
      data[wc.well].push(v ?? NaN);
    }
  }

  // Heuristic: Bio-Rad "Melt Curve Derivative Results" already contains -dF/dT (starts near 0, peaks, returns to 0)
  const looksDerivativeByName = /deriv|df\/dt|d\(rfu\)/i.test(filename);
  const sampleTrace = data[wellCols[0].well] ?? [];
  const startVal = sampleTrace[0] ?? 0;
  const endVal = sampleTrace[sampleTrace.length - 1] ?? 0;
  const maxTrace = Math.max(...sampleTrace.filter(Number.isFinite), 0);
  // Raw melt fluorescence starts high at 60°C and drops monotonically toward low plateau at 95°C
  const looksDerivativeByShape = maxTrace > 0 && startVal < maxTrace * 0.25 && endVal < maxTrace * 0.25;
  const isDerivative = looksDerivativeByName || looksDerivativeByShape;

  notes.push(
    `Parsed ${wellCols.length} melt curves (${temperatures.length} points, ${isDerivative ? 'pre-computed −dF/dT' : 'raw fluorescence'}).`,
  );

  return {
    melt: isDerivative
      ? { temperatures, fluorescence: {}, rawDerivative: data, sourceFormat: 'wide-melt-derivative' }
      : { temperatures, fluorescence: data, sourceFormat: 'wide-melt-rfu' },
    notes,
  };
}

/** Auto-detect and parse any qPCR file (Cq table, amplification curves, or melt curves) */
export function parseQpcrFile(text: string, filename: string): ParsedQpcrFileResult {
  const cleanText = text.replace(/^\uFEFF/, '').replace(/\r\n/g, '\n').replace(/\r/g, '\n');
  const lines = cleanText.split('\n');

  for (let i = 0; i < Math.min(lines.length, 80); i++) {
    const raw = lines[i].trim();
    if (!raw || raw.startsWith('*') || raw.startsWith('#')) continue;
    const delim = detectDelimiter(lines[i]);
    const cols = splitDelimitedLine(lines[i], delim).map((c) => c.toLowerCase().replace(/\s+/g, ' ').trim());

    if (cols.some((c) => c === 'temperature' || c === 'temp' || c === 'temp (°c)' || c === 'temperature (°c)' || c === 'temp_c')) {
      const res = parseMeltCurves(cleanText, filename);
      return { kind: 'melt', ...res };
    }
    if (cols.some((c) => c === 'cycle' || c === 'cycle number')) {
      const res = parseAmplificationCurves(cleanText, filename);
      return { kind: 'amplification', ...res };
    }
    if (
      cols.some((c) => c === 'well' || c === 'well position' || c === 'pos' || c === 'position') &&
      cols.some((c) => c === 'cq' || c === 'ct' || c === 'cт' || c === 'c(t)' || c === 'cp')
    ) {
      const res = parseQpcrCqTable(cleanText, filename);
      return { kind: 'cq', ...res };
    }
  }

  // Fallback attempt as Cq table to surface a clear error message
  const res = parseQpcrCqTable(cleanText, filename);
  return { kind: 'cq', ...res };
}

// ── Amplification Threshold Cq Calling ───────────────────────────────────────

/**
 * Call Cq from an amplification fluorescence trace by log-linear interpolation
 * across a user-specified fluorescence threshold.
 */
export function callCqFromTrace(cycles: number[], fluorescence: number[], threshold: number): number | null {
  if (cycles.length < 3 || fluorescence.length !== cycles.length || !(threshold > 0)) return null;
  // Require the trace to stay below threshold early and rise above threshold
  for (let i = 1; i < cycles.length; i++) {
    const y0 = fluorescence[i - 1];
    const y1 = fluorescence[i];
    if (!Number.isFinite(y0) || !Number.isFinite(y1)) continue;
    if (y0 < threshold && y1 >= threshold) {
      // Confirm upward sustained amplification (not a single-cycle spike)
      const next = i + 1 < cycles.length ? fluorescence[i + 1] : y1;
      if (Number.isFinite(next) && next >= threshold * 0.95) {
        if (y0 > 0 && y1 > 0) {
          // Log-linear interpolation in exponential phase
          const ly0 = Math.log10(y0);
          const ly1 = Math.log10(y1);
          const lth = Math.log10(threshold);
          const frac = ly1 !== ly0 ? (lth - ly0) / (ly1 - ly0) : 0.5;
          return cycles[i - 1] + frac * (cycles[i] - cycles[i - 1]);
        }
        const frac = y1 !== y0 ? (threshold - y0) / (y1 - y0) : 0.5;
        return cycles[i - 1] + frac * (cycles[i] - cycles[i - 1]);
      }
    }
  }
  return null;
}

/**
 * Build a standalone QpcrDataset from an uploaded amplification-curve file alone
 * by calling Cq at the threshold for every well.
 */
export function buildDatasetFromAmplification(
  amp: AmplificationData,
  filename: string,
  notes: string[] = [],
): QpcrDataset {
  const wells: QpcrWell[] = [];
  for (const [wellId, trace] of Object.entries(amp.traces)) {
    const coord = parseWellCoordinate(wellId);
    if (!coord) continue;
    const cq = callCqFromTrace(amp.cycles, trace, amp.threshold);
    wells.push({
      well: coord.well,
      row: coord.row,
      col: coord.col,
      sample: coord.well,
      condition: `Row_${ROW_LETTERS[coord.row] ?? 'A'}`,
      bioRep: String(coord.col + 1),
      target: 'Target_1',
      task: 'Unknown',
      cq: cq !== null ? Number(cq.toFixed(2)) : null,
      quantity: null,
      fluor: amp.unit,
    });
  }
  return {
    name: filename,
    sourceFormat: 'amplification-curves',
    instrument: amp.sourceFormat,
    wells,
    amplification: amp,
    melt: null,
    parseNotes: [...notes, `Called Cq from amplification threshold (${amp.threshold} ${amp.unit}) for ${wells.length} wells.`],
  };
}

// ── Melt-Curve Derivative (-dF/dT) & Peak Calling ────────────────────────────

/**
 * Compute negative first derivative -dF/dT using 5-point quadratic Savitzky–Golay
 * differentiation on uniform grids (falling back to central finite differences on
 * edges or non-uniform grids).
 */
export function computeNegativeMeltDerivative(temperatures: number[], fluorescence: number[]): number[] {
  const n = Math.min(temperatures.length, fluorescence.length);
  if (n < 3) return new Array(n).fill(0);

  // Check grid uniformity
  const dt0 = temperatures[1] - temperatures[0];
  let uniform = dt0 > 0;
  for (let i = 2; i < n && uniform; i++) {
    if (Math.abs(temperatures[i] - temperatures[i - 1] - dt0) > Math.max(1e-3, dt0 * 0.05)) {
      uniform = false;
    }
  }

  const out = new Array<number>(n).fill(0);
  if (uniform && n >= 5) {
    // Savitzky–Golay 5-point quadratic 1st derivative: f'(x_i) = (-2f_{i-2} - f_{i-1} + f_{i+1} + 2f_{i+2}) / (10 * dt)
    // Negative derivative = -f'(x_i)
    for (let i = 2; i < n - 2; i++) {
      const f = fluorescence;
      if (
        Number.isFinite(f[i - 2]) &&
        Number.isFinite(f[i - 1]) &&
        Number.isFinite(f[i + 1]) &&
        Number.isFinite(f[i + 2])
      ) {
        out[i] = -(-2 * f[i - 2] - f[i - 1] + f[i + 1] + 2 * f[i + 2]) / (10 * dt0);
      }
    }
    // Edge points via one-sided / central difference
    out[0] = -(fluorescence[1] - fluorescence[0]) / dt0;
    out[1] = -(fluorescence[2] - fluorescence[0]) / (2 * dt0);
    out[n - 2] = -(fluorescence[n - 1] - fluorescence[n - 3]) / (2 * dt0);
    out[n - 1] = -(fluorescence[n - 1] - fluorescence[n - 2]) / dt0;
  } else {
    for (let i = 0; i < n; i++) {
      const i0 = Math.max(0, i - 1);
      const i1 = Math.min(n - 1, i + 1);
      const dt = temperatures[i1] - temperatures[i0];
      out[i] = dt !== 0 ? -(fluorescence[i1] - fluorescence[i0]) / dt : 0;
    }
  }
  return out;
}

/**
 * Detect melt peaks on -dF/dT with parabolic sub-step Tm interpolation,
 * minimum prominence/height threshold, and minimum temperature separation.
 */
export function detectMeltPeaks(
  temperatures: number[],
  derivative: number[],
  minRelativeHeight = 0.16,
  minSeparationC = 2.0,
): MeltPeak[] {
  const n = Math.min(temperatures.length, derivative.length);
  if (n < 5) return [];

  const finiteVals = derivative.filter(Number.isFinite);
  if (finiteVals.length === 0) return [];
  const maxVal = Math.max(...finiteVals);
  // Require meaningful derivative signal above flat noise
  if (!(maxVal > 1e-4)) return [];

  const minAbsHeight = maxVal * minRelativeHeight;
  const rawCandidates: { idx: number; tm: number; height: number }[] = [];

  for (let i = 1; i < n - 1; i++) {
    const y0 = derivative[i - 1];
    const y1 = derivative[i];
    const y2 = derivative[i + 1];
    if (!Number.isFinite(y0) || !Number.isFinite(y1) || !Number.isFinite(y2)) continue;
    if (y1 >= y0 && y1 > y2 && y1 >= minAbsHeight) {
      // Check local prominence over a ±3 °C window to ignore shoulders/noise ripples
      let leftMin = y1;
      for (let j = i - 1; j >= 0 && temperatures[i] - temperatures[j] <= 4.0; j--) {
        if (derivative[j] < leftMin) leftMin = derivative[j];
      }
      let rightMin = y1;
      for (let j = i + 1; j < n && temperatures[j] - temperatures[i] <= 4.0; j++) {
        if (derivative[j] < rightMin) rightMin = derivative[j];
      }
      const prominence = y1 - Math.max(leftMin, rightMin);
      if (prominence < maxVal * 0.08) continue;

      // Parabolic vertex refinement
      const denom = y0 - 2 * y1 + y2;
      const dt = (temperatures[i + 1] - temperatures[i - 1]) / 2;
      const delta = denom !== 0 ? Math.max(-0.5, Math.min(0.5, (0.5 * (y0 - y2)) / denom)) : 0;
      const tm = temperatures[i] + delta * dt;
      rawCandidates.push({ idx: i, tm, height: y1 });
    }
  }

  // Greedy non-maximum suppression by height so closely spaced ripples collapse into the dominant peak
  rawCandidates.sort((a, b) => b.height - a.height);
  const kept: { tm: number; height: number }[] = [];
  for (const cand of rawCandidates) {
    if (kept.every((k) => Math.abs(k.tm - cand.tm) >= minSeparationC)) {
      kept.push({ tm: cand.tm, height: cand.height });
    }
  }

  const primaryTm = kept[0]?.tm ?? null;
  const primaryHeight = kept[0]?.height ?? maxVal;

  return kept.map((p, idx) => ({
    tm: Number(p.tm.toFixed(2)),
    height: p.height,
    relativeHeight: primaryHeight > 0 ? p.height / primaryHeight : 0,
    isPrimerDimerCandidate:
      (idx > 0 && primaryTm !== null && p.tm < primaryTm - 2.0) || (idx === 0 && p.tm < 77.5),
  }));
}

// ── Standard Curve Fitting ───────────────────────────────────────────────────

/**
 * Fit Cq vs log10(quantity) by OLS linear regression (`src/lib/stats.ts`),
 * computing PCR amplification efficiency E = 10^(-1/slope) - 1 and its exact
 * monotonic 95% confidence interval propagated from the slope's 95% CI.
 */
export function fitStandardCurve(target: string, stdWells: QpcrWell[]): StandardCurveResult | null {
  const valid = stdWells
    .filter((w) => !w.omit && w.cq !== null && Number.isFinite(w.cq) && w.quantity !== null && w.quantity > 0)
    .map((w) => ({
      well: w.well,
      quantity: w.quantity as number,
      log10Quantity: Math.log10(w.quantity as number),
      cq: w.cq as number,
    }))
    .sort((a, b) => a.log10Quantity - b.log10Quantity);

  if (valid.length < 3) return null;
  const distinctQty = new Set(valid.map((p) => p.log10Quantity.toFixed(6)));
  if (distinctQty.size < 2) return null;

  const xs = valid.map((p) => p.log10Quantity);
  const ys = valid.map((p) => p.cq);
  const fit = linearRegression(xs, ys);
  if (!Number.isFinite(fit.slope) || fit.slope >= 0) return null;

  const amplificationFactor = Math.pow(10, -1 / fit.slope);
  const efficiency = amplificationFactor - 1;

  // Monotone propagation of slope 95% CI [sLo, sHi] -> efficiency 95% CI
  // For s < 0, E(s) = 10^(-1/s) - 1 is strictly increasing in s.
  const [sLo, sHi] = fit.slopeCi95;
  const efficiencyCi95: [number, number] =
    Number.isFinite(sLo) && Number.isFinite(sHi) && sLo < 0 && sHi < 0
      ? [Math.pow(10, -1 / sLo) - 1, Math.pow(10, -1 / sHi) - 1]
      : [NaN, NaN];

  const effPct = efficiency * 100;
  const miqePass = effPct >= 90 && effPct <= 110 && fit.r2 >= 0.98;
  const miqeNote = miqePass
    ? `MIQE compliant (90–110% efficiency, R² ≥ 0.98)`
    : effPct < 90 || effPct > 110
      ? `Efficiency ${effPct.toFixed(1)}% outside MIQE 90–110% target range`
      : `Linearity R² = ${fit.r2.toFixed(4)} below 0.98 MIQE threshold`;

  return {
    target,
    points: valid,
    fit,
    efficiency,
    efficiencyCi95,
    amplificationFactor,
    miqePass,
    miqeNote,
  };
}

// ── Full MIQE qPCR Analysis Engine ───────────────────────────────────────────

export function analyzeQpcrDataset(
  dataset: QpcrDataset,
  rawOptions: Partial<QpcrAnalysisOptions> = {},
): QpcrAnalysisResult {
  const unknownWells = dataset.wells.filter((w) => w.task === 'Unknown' && !w.omit);
  const allTargets = Array.from(new Set(dataset.wells.map((w) => w.target)));
  const unknownTargets = Array.from(new Set(unknownWells.map((w) => w.target)));
  const allConditions = Array.from(new Set(unknownWells.map((w) => w.condition)));

  const defaultRefs = detectDefaultRefGenes(unknownTargets);
  const refGenesInput =
    rawOptions.refGenes && rawOptions.refGenes.length > 0
      ? rawOptions.refGenes.filter((r) => unknownTargets.includes(r))
      : defaultRefs;
  const refGenesUsed = refGenesInput.length > 0 ? refGenesInput : defaultRefs;

  const calibratorCondition =
    rawOptions.calibratorCondition && allConditions.includes(rawOptions.calibratorCondition)
      ? rawOptions.calibratorCondition
      : detectDefaultCalibrator(allConditions);

  const options: QpcrAnalysisOptions = {
    refGenes: refGenesUsed,
    calibratorCondition,
    method: rawOptions.method ?? 'livak',
    outlierThreshold: rawOptions.outlierThreshold ?? 0.5,
    lateCqThreshold: rawOptions.lateCqThreshold ?? 35,
    customEfficiencies: rawOptions.customEfficiencies ?? {},
  };

  // 1. Standard Curves (per target)
  const stdByTarget = new Map<string, QpcrWell[]>();
  for (const w of dataset.wells) {
    if (w.task === 'Standard' && !w.omit) {
      const list = stdByTarget.get(w.target) ?? [];
      list.push(w);
      stdByTarget.set(w.target, list);
    }
  }
  const standardCurves: StandardCurveResult[] = [];
  const stdEffMap = new Map<string, number>();
  for (const [target, list] of stdByTarget.entries()) {
    const sc = fitStandardCurve(target, list);
    if (sc) {
      standardCurves.push(sc);
      stdEffMap.set(target, sc.efficiency);
    }
  }

  // Helper to resolve per-target amplification efficiency
  const resolveEfficiency = (
    target: string,
  ): { efficiency: number; source: 'standard-curve' | 'custom' | 'assumed-100' } => {
    if (options.method === 'livak') {
      return { efficiency: 1.0, source: 'assumed-100' };
    }
    const custom = options.customEfficiencies?.[target];
    if (typeof custom === 'number' && Number.isFinite(custom) && custom > 0.3 && custom < 2.0) {
      return { efficiency: custom, source: 'custom' };
    }
    const fitted = stdEffMap.get(target);
    if (typeof fitted === 'number' && Number.isFinite(fitted) && fitted > 0.3 && fitted < 2.0) {
      return { efficiency: fitted, source: 'standard-curve' };
    }
    return { efficiency: 1.0, source: 'assumed-100' };
  };

  // 2. Technical Replicate Grouping & Outlier Flagging (|Cq - median| > threshold)
  const techMap = new Map<string, QpcrWell[]>();
  for (const w of unknownWells) {
    const key = `${w.sample}||${w.condition}||${w.bioRep}||${w.target}`;
    const list = techMap.get(key) ?? [];
    list.push(w);
    techMap.set(key, list);
  }

  const techGroups: TechnicalReplicateGroup[] = [];
  const flaggedOutlierWells = new Set<string>();
  const sampleTargetMean = new Map<string, TechnicalReplicateGroup>();

  for (const groupWells of techMap.values()) {
    const first = groupWells[0];
    const finiteEntries = groupWells.filter((w) => w.cq !== null && Number.isFinite(w.cq)) as (QpcrWell & {
      cq: number;
    })[];
    const finiteCqs = finiteEntries.map((w) => w.cq);
    const med = finiteCqs.length > 0 ? summarize(finiteCqs).median : NaN;

    const outlierWells: string[] = [];
    const keptCqs: number[] = [];

    if (finiteEntries.length >= 3) {
      for (const w of finiteEntries) {
        if (Math.abs(w.cq - med) > options.outlierThreshold) {
          outlierWells.push(w.well);
          flaggedOutlierWells.add(w.well);
        } else {
          keptCqs.push(w.cq);
        }
      }
    } else if (finiteEntries.length === 2) {
      // For duplicates, flag if difference exceeds 2 * threshold (both > threshold from median)
      const diff = Math.abs(finiteEntries[0].cq - finiteEntries[1].cq);
      if (diff > options.outlierThreshold * 2) {
        // Keep both for mean but mark spread warning; avoid dropping an entire bio replicate
        keptCqs.push(...finiteCqs);
      } else {
        keptCqs.push(...finiteCqs);
      }
    } else {
      keptCqs.push(...finiteCqs);
    }

    const finalUsed = keptCqs.length > 0 ? keptCqs : finiteCqs;
    const sum = summarize(finalUsed);
    const rawSum = summarize(finiteCqs);
    const highSpread =
      (Number.isFinite(rawSum.sd) && rawSum.sd > options.outlierThreshold && outlierWells.length === 0) ||
      (finiteEntries.length === 2 && Math.abs(finiteEntries[0].cq - finiteEntries[1].cq) > options.outlierThreshold * 2);

    const tg: TechnicalReplicateGroup = {
      sample: first.sample,
      condition: first.condition,
      bioRep: first.bioRep,
      target: first.target,
      wells: groupWells.map((w) => w.well),
      rawCqs: groupWells.map((w) => w.cq),
      usedCqs: finalUsed,
      outlierWells,
      medianCq: med,
      meanCq: sum.mean,
      sdCq: sum.sd,
      highSpread,
    };
    techGroups.push(tg);
    sampleTargetMean.set(`${first.sample}||${first.target}`, tg);
  }

  // 3. Biological-Replicate Normalization (Vandesompele Geometric Mean of Refs + Livak & Pfaffl)
  const bioSamples = Array.from(
    new Map(
      unknownWells.map((w) => [w.sample, { sample: w.sample, condition: w.condition, bioRep: w.bioRep }]),
    ).values(),
  );

  // Reference gene stability check (SD of reference-to-reference delta across samples, or SD of composite ref Cq)
  let vandesompeleRefStabilitySd: number | null = null;
  if (refGenesUsed.length >= 2) {
    const diffs: number[] = [];
    for (const s of bioSamples) {
      const r0 = sampleTargetMean.get(`${s.sample}||${refGenesUsed[0]}`)?.meanCq;
      const r1 = sampleTargetMean.get(`${s.sample}||${refGenesUsed[1]}`)?.meanCq;
      if (r0 !== undefined && r1 !== undefined && Number.isFinite(r0) && Number.isFinite(r1)) {
        diffs.push(r0 - r1);
      }
    }
    if (diffs.length >= 2) vandesompeleRefStabilitySd = summarize(diffs).sd;
  } else if (refGenesUsed.length === 1) {
    const vals = bioSamples
      .map((s) => sampleTargetMean.get(`${s.sample}||${refGenesUsed[0]}`)?.meanCq)
      .filter((v): v is number => v !== undefined && Number.isFinite(v));
    if (vals.length >= 2) vandesompeleRefStabilitySd = summarize(vals).sd;
  }

  // Precompute calibrator mean Cq per gene (for exact Pfaffl–Vandesompele RQ)
  const calMeanCqByGene = new Map<string, number>();
  for (const gene of unknownTargets) {
    const calVals = bioSamples
      .filter((s) => s.condition === calibratorCondition)
      .map((s) => sampleTargetMean.get(`${s.sample}||${gene}`)?.meanCq)
      .filter((v): v is number => v !== undefined && Number.isFinite(v));
    if (calVals.length > 0) {
      calMeanCqByGene.set(gene, summarize(calVals).mean);
    }
  }

  const targetGenesAnalyzed = unknownTargets.filter((t) => !refGenesUsed.includes(t));
  const rawTargetResults: TargetExpressionResult[] = [];
  const allPairwiseRefs: { targetIdx: number; compIdx: number; pRaw: number }[] = [];
  const allAnovaRefs: { targetIdx: number; pRaw: number }[] = [];

  for (const target of targetGenesAnalyzed) {
    const { efficiency: targetEff, source: effSource } = resolveEfficiency(target);
    const eTarget = 1 + targetEff;
    const calMeanTarget = calMeanCqByGene.get(target);

    // Build per-biological-replicate ΔCq values
    const bioPoints: BioReplicatePoint[] = [];
    for (const s of bioSamples) {
      const tgTarget = sampleTargetMean.get(`${s.sample}||${target}`);
      if (!tgTarget || !Number.isFinite(tgTarget.meanCq)) continue;

      const refCqs: { gene: string; cq: number; eFactor: number }[] = [];
      for (const rg of refGenesUsed) {
        const tgRef = sampleTargetMean.get(`${s.sample}||${rg}`);
        if (tgRef && Number.isFinite(tgRef.meanCq)) {
          const rEff = resolveEfficiency(rg).efficiency;
          refCqs.push({ gene: rg, cq: tgRef.meanCq, eFactor: 1 + rEff });
        }
      }
      if (refCqs.length === 0) continue;

      // Arithmetic mean of ref Cq is mathematically equivalent to geometric mean of 2^-Cq (Vandesompele 2002)
      const refCompositeCq = refCqs.reduce((acc, r) => acc + r.cq, 0) / refCqs.length;
      const dCt = tgTarget.meanCq - refCompositeCq;

      // Efficiency-weighted ΔCq = log2(E_t)*Cq_t - mean(log2(E_r)*Cq_r)
      const effRefMean = refCqs.reduce((acc, r) => acc + Math.log2(r.eFactor) * r.cq, 0) / refCqs.length;
      const effDCt = Math.log2(eTarget) * tgTarget.meanCq - effRefMean;

      // Exact Pfaffl–Vandesompele NRQ relative to calibrator mean Cq
      let pfafflRatio = NaN;
      if (calMeanTarget !== undefined && Number.isFinite(calMeanTarget)) {
        const rqTarget = Math.pow(eTarget, calMeanTarget - tgTarget.meanCq);
        let sumLogRqRef = 0;
        let validRefs = 0;
        for (const r of refCqs) {
          const calMeanRef = calMeanCqByGene.get(r.gene);
          if (calMeanRef !== undefined && Number.isFinite(calMeanRef)) {
            const rqRef = Math.pow(r.eFactor, calMeanRef - r.cq);
            sumLogRqRef += Math.log(rqRef);
            validRefs++;
          }
        }
        if (validRefs > 0) {
          const nf = Math.exp(sumLogRqRef / validRefs);
          pfafflRatio = rqTarget / nf;
        }
      }

      bioPoints.push({
        sample: s.sample,
        condition: s.condition,
        bioRep: s.bioRep,
        target,
        targetCq: tgTarget.meanCq,
        refCompositeCq,
        dCt,
        effDCt,
        ddCt: NaN,
        livakFoldChange: NaN,
        pfafflRatio,
        relativeExpression: NaN,
        log2Expression: NaN,
        nTechUsed: tgTarget.usedCqs.length,
        nTechOutliers: tgTarget.outlierWells.length,
      });
    }

    // Calibrator mean ΔCq
    const calPoints = bioPoints.filter((p) => p.condition === calibratorCondition);
    const calMeanDCt = calPoints.length > 0 ? summarize(calPoints.map((p) => p.dCt)).mean : 0;

    for (const p of bioPoints) {
      p.ddCt = p.dCt - calMeanDCt;
      p.livakFoldChange = Math.pow(2, -p.ddCt);
      const activeLinear = options.method === 'pfaffl' && Number.isFinite(p.pfafflRatio) ? p.pfafflRatio : p.livakFoldChange;
      p.relativeExpression = activeLinear;
      p.log2Expression = activeLinear > 0 ? Math.log2(activeLinear) : NaN;
    }

    // Group summaries per condition
    const byCondition: Record<string, ConditionExpressionSummary> = {};
    for (const cond of allConditions) {
      const reps = bioPoints.filter((p) => p.condition === cond);
      const dCtSummary = summarize(reps.map((r) => r.dCt));
      const effDCtSummary = summarize(reps.map((r) => r.effDCt));
      const ddCtSummary = summarize(reps.map((r) => r.ddCt));
      const linearSummary = summarize(reps.map((r) => r.relativeExpression));
      const log2Summary = summarize(reps.map((r) => r.log2Expression));
      const geometricMean = Number.isFinite(log2Summary.mean) ? Math.pow(2, log2Summary.mean) : NaN;
      const geometricCi95: [number, number] =
        Number.isFinite(log2Summary.ci95[0]) && Number.isFinite(log2Summary.ci95[1])
          ? [Math.pow(2, log2Summary.ci95[0]), Math.pow(2, log2Summary.ci95[1])]
          : [NaN, NaN];

      byCondition[cond] = {
        condition: cond,
        nBio: reps.length,
        dCtSummary,
        effDCtSummary,
        ddCtSummary,
        linearSummary,
        log2Summary,
        geometricMean,
        geometricCi95,
        replicates: reps,
      };
    }

    // Hypothesis tests STRICTLY on biological-replicate ΔCq (never on linear fold-change!)
    const getStatValues = (cond: string) =>
      (byCondition[cond]?.replicates ?? []).map((r) => (options.method === 'pfaffl' ? r.effDCt : r.dCt));

    let anova: AnovaResult | null = null;
    const validGroups = allConditions.map(getStatValues).filter((g) => g.length >= 2);
    if (allConditions.length > 2 && validGroups.length >= 3) {
      anova = oneWayAnova(validGroups);
    }

    const comparisons: PairwiseComparison[] = [];
    const calVals = getStatValues(calibratorCondition);
    for (const cond of allConditions) {
      if (cond === calibratorCondition) continue;
      const condVals = getStatValues(cond);
      if (condVals.length >= 2 && calVals.length >= 2) {
        const test = welchTTest(condVals, calVals);
        const log2FC =
          (byCondition[cond]?.log2Summary.mean ?? NaN) -
          (byCondition[calibratorCondition]?.log2Summary.mean ?? 0);
        const fcRatio = Number.isFinite(log2FC) ? Math.pow(2, log2FC) : NaN;
        comparisons.push({
          target,
          conditionA: cond,
          conditionB: calibratorCondition,
          test,
          pRaw: test.p,
          pAdjusted: test.p, // updated below after Holm correction
          pFormatted: formatP(test.p),
          foldChangeRatio: fcRatio,
          log2FoldChange: log2FC,
        });
      }
    }

    const tIdx = rawTargetResults.length;
    comparisons.forEach((c, cIdx) => {
      if (Number.isFinite(c.pRaw)) allPairwiseRefs.push({ targetIdx: tIdx, compIdx: cIdx, pRaw: c.pRaw });
    });
    if (anova && Number.isFinite(anova.p)) {
      allAnovaRefs.push({ targetIdx: tIdx, pRaw: anova.p });
    }

    rawTargetResults.push({
      target,
      efficiency: targetEff,
      efficiencySource: effSource,
      byCondition,
      anova,
      anovaPAdjusted: anova ? anova.p : null,
      comparisons,
    });
  }

  // Holm–Bonferroni multiple-testing correction across all tested comparisons
  if (allPairwiseRefs.length > 0) {
    const adjusted = holmCorrection(allPairwiseRefs.map((r) => r.pRaw));
    allPairwiseRefs.forEach((ref, i) => {
      const comp = rawTargetResults[ref.targetIdx].comparisons[ref.compIdx];
      comp.pAdjusted = adjusted[i];
      comp.pFormatted = formatP(adjusted[i]);
    });
  }
  if (allAnovaRefs.length > 0) {
    const adjusted = holmCorrection(allAnovaRefs.map((r) => r.pRaw));
    allAnovaRefs.forEach((ref, i) => {
      rawTargetResults[ref.targetIdx].anovaPAdjusted = adjusted[i];
    });
  }

  // 4. Melt-Curve Derivative (-dF/dT) & Primer-Dimer Peak Analysis
  const wellLookup = new Map<string, QpcrWell>();
  for (const w of dataset.wells) wellLookup.set(w.well, w);

  const meltResults: MeltWellResult[] = [];
  if (dataset.melt && dataset.melt.temperatures.length >= 5) {
    const temps = dataset.melt.temperatures;
    const meltWellIds = Array.from(
      new Set([
        ...Object.keys(dataset.melt.fluorescence),
        ...Object.keys(dataset.melt.rawDerivative ?? {}),
      ]),
    );

    for (const wellId of meltWellIds) {
      const wMeta = wellLookup.get(wellId);
      const deriv =
        dataset.melt.rawDerivative?.[wellId] ??
        computeNegativeMeltDerivative(temps, dataset.melt.fluorescence[wellId] ?? []);
      const peaks = detectMeltPeaks(temps, deriv);
      const primaryTm = peaks[0]?.tm ?? null;
      const multiPeak = peaks.length >= 2;
      const primerDimerFlag = multiPeak || peaks.some((p) => p.isPrimerDimerCandidate);

      meltResults.push({
        well: wellId,
        target: wMeta?.target ?? 'Unknown',
        sample: wMeta?.sample ?? wellId,
        task: wMeta?.task ?? 'Unknown',
        temperatures: temps,
        derivative: deriv,
        peaks,
        primaryTm,
        multiPeak,
        primerDimerFlag,
        tmShiftFlag: false,
      });
    }

    // Check per-target primary Tm consistency (> 1.5 °C shift from target median)
    const tmsByTarget = new Map<string, number[]>();
    for (const mr of meltResults) {
      if (mr.task !== 'NTC' && mr.primaryTm !== null) {
        const list = tmsByTarget.get(mr.target) ?? [];
        list.push(mr.primaryTm);
        tmsByTarget.set(mr.target, list);
      }
    }
    for (const mr of meltResults) {
      const list = tmsByTarget.get(mr.target);
      if (list && list.length >= 3 && mr.primaryTm !== null) {
        const medTm = summarize(list).median;
        if (Math.abs(mr.primaryTm - medTm) > 1.5) mr.tmShiftFlag = true;
      }
    }
  }

  const primerDimerWells = meltResults.filter((m) => m.primerDimerFlag);
  const primerDimerWellSet = new Set(primerDimerWells.map((m) => m.well));

  // 5. QC Warnings (NTC contamination, Cq > 35, Outliers, Standard Curve, Melt, Undetermined)
  const ntcWells = dataset.wells.filter((w) => w.task === 'NTC' && !w.omit);
  const ntcContaminatedWells = ntcWells.filter((w) => w.cq !== null && Number.isFinite(w.cq));
  const ntcContaminatedSet = new Set(ntcContaminatedWells.map((w) => w.well));
  const lateCqWells = dataset.wells.filter(
    (w) => !w.omit && w.cq !== null && Number.isFinite(w.cq) && w.cq > options.lateCqThreshold,
  );
  const undeterminedUnknownWells = unknownWells.filter((w) => w.cq === null);

  const warnings: QcWarning[] = [];

  if (ntcWells.length === 0) {
    warnings.push({
      id: 'ntc-missing',
      category: 'ntc',
      severity: 'warn',
      title: 'No NTC control wells present',
      detail: 'MIQE guidelines recommend at least one no-template control (NTC) per target assay.',
      wells: [],
    });
  } else if (ntcContaminatedWells.length > 0) {
    const worstCq = Math.min(...ntcContaminatedWells.map((w) => w.cq as number));
    warnings.push({
      id: 'ntc-contamination',
      category: 'ntc',
      severity: worstCq < 35 ? 'error' : 'warn',
      title: `NTC amplification detected (${ntcContaminatedWells.length} well${ntcContaminatedWells.length === 1 ? '' : 's'})`,
      detail: `${ntcContaminatedWells.map((w) => `${w.well} ${w.target} Cq=${w.cq!.toFixed(1)}`).join(', ')} — inspect melt curve for primer-dimer vs reagent contamination.`,
      wells: ntcContaminatedWells.map((w) => w.well),
    });
  } else {
    warnings.push({
      id: 'ntc-clean',
      category: 'ntc',
      severity: 'pass',
      title: `NTC controls clean (${ntcWells.length} well${ntcWells.length === 1 ? '' : 's'})`,
      detail: 'All no-template control wells were Undetermined across 40 cycles.',
      wells: ntcWells.map((w) => w.well),
    });
  }

  if (lateCqWells.length > 0) {
    warnings.push({
      id: 'late-cq',
      category: 'late-cq',
      severity: 'warn',
      title: `Late amplification Cq > ${options.lateCqThreshold} (${lateCqWells.length} well${lateCqWells.length === 1 ? '' : 's'})`,
      detail: `${lateCqWells.slice(0, 5).map((w) => `${w.well} (${w.cq!.toFixed(1)})`).join(', ')}${lateCqWells.length > 5 ? '…' : ''} — Poisson stochasticity and primer-dimer risk increase above Cq ${options.lateCqThreshold}.`,
      wells: lateCqWells.map((w) => w.well),
    });
  } else {
    warnings.push({
      id: 'cq-range-ok',
      category: 'late-cq',
      severity: 'pass',
      title: `All called Cq ≤ ${options.lateCqThreshold}`,
      detail: 'No late-cycle amplification warnings.',
      wells: [],
    });
  }

  if (flaggedOutlierWells.size > 0) {
    const list = Array.from(flaggedOutlierWells);
    warnings.push({
      id: 'tech-outliers',
      category: 'outlier',
      severity: 'warn',
      title: `Technical-replicate outliers excluded (${list.length})`,
      detail: `Wells ${list.join(', ')} exceeded |Cq − median| > ${options.outlierThreshold.toFixed(2)} cycles and were excluded from bio-replicate means.`,
      wells: list,
    });
  } else {
    warnings.push({
      id: 'tech-precision-ok',
      category: 'outlier',
      severity: 'pass',
      title: 'Technical replicates concordant',
      detail: `All technical replicates within ±${options.outlierThreshold.toFixed(2)} Cq of group median.`,
      wells: [],
    });
  }

  if (meltResults.length > 0) {
    if (primerDimerWells.length > 0) {
      warnings.push({
        id: 'melt-dimer',
        category: 'melt',
        severity: 'error',
        title: `Primer-dimer / multi-peak melt (${primerDimerWells.length} well${primerDimerWells.length === 1 ? '' : 's'})`,
        detail: primerDimerWells
          .slice(0, 4)
          .map(
            (m) =>
              `${m.well} (${m.target}): ${m.peaks.map((p) => `${p.tm.toFixed(1)}°C`).join(' + ')}`,
          )
          .join('; '),
        wells: primerDimerWells.map((m) => m.well),
      });
    } else {
      warnings.push({
        id: 'melt-clean',
        category: 'melt',
        severity: 'pass',
        title: 'Single-peak melt specificity verified',
        detail: `All ${meltResults.length} melt curves show a single amplicon peak.`,
        wells: [],
      });
    }
  }

  for (const sc of standardCurves) {
    warnings.push({
      id: `std-${sc.target}`,
      category: 'standard-curve',
      severity: sc.miqePass ? 'pass' : 'warn',
      title: `${sc.target} standard curve: E = ${(sc.efficiency * 100).toFixed(1)}% (R² = ${sc.fit.r2.toFixed(4)})`,
      detail: sc.miqeNote,
      wells: sc.points.map((p) => p.well),
    });
  }

  if (undeterminedUnknownWells.length > 0) {
    warnings.push({
      id: 'undetermined',
      category: 'undetermined',
      severity: 'warn',
      title: `${undeterminedUnknownWells.length} undetermined sample well(s)`,
      detail: `Wells ${undeterminedUnknownWells.slice(0, 6).map((w) => w.well).join(', ')} returned no Cq call.`,
      wells: undeterminedUnknownWells.map((w) => w.well),
    });
  }

  // 6. 96-Well Plate Matrix (A01–H12)
  const plateGrid: PlateCell[] = [];
  for (let r = 0; r < 8; r++) {
    for (let c = 0; c < 12; c++) {
      const well = formatWell(r, c);
      const entry = wellLookup.get(well) ?? null;
      plateGrid.push({
        well,
        row: r,
        col: c,
        rowLabel: ROW_LETTERS[r],
        colLabel: c + 1,
        entry,
        isOutlier: flaggedOutlierWells.has(well),
        isLateCq: entry !== null && entry.cq !== null && entry.cq > options.lateCqThreshold,
        isNtcContaminated: ntcContaminatedSet.has(well),
        isPrimerDimer: primerDimerWellSet.has(well),
      });
    }
  }

  return {
    options,
    allTargets,
    allConditions,
    refGenesUsed,
    targetGenesAnalyzed,
    techGroups,
    flaggedOutlierWells,
    lateCqWells,
    ntcWells,
    ntcContaminatedWells,
    undeterminedUnknownWells,
    standardCurves,
    targetResults: rawTargetResults,
    meltResults,
    primerDimerWells,
    plateGrid,
    warnings,
    vandesompeleRefStabilitySd,
  };
}

// ── Realistic Preloaded Demo Dataset ─────────────────────────────────────────

function seededRandom(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (1664525 * s + 1013904223) >>> 0;
    return s / 0x100000000;
  };
}

function gaussianNoise(rand: () => number, sd: number): number {
  const u1 = Math.max(1e-9, rand());
  const u2 = rand();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2) * sd;
}

/**
 * Generate a realistic, deterministic 96-well MIQE demonstration qPCR dataset:
 *  - 2 reference genes: ACTB, GAPDH (Vandesompele geometric-mean normalization)
 *  - 3 target genes: VEGFA (~5.2× up), MYC (~0.36× down), CDKN1A (~2.8× up)
 *  - 2 conditions: Control vs Treated (hypoxia-mimetic / stress induction)
 *  - 3 biological replicates × 3 technical replicates per condition per gene (90 wells)
 *  - 1 technical-replicate outlier + multi-peak primer-dimer melt well (F12, MYC Treated_3 rep 3)
 *  - 5-point 10-fold standard curve (H07–H11, VEGFA, 10^5..10^1 copies, E ≈ 98.1%, R² > 0.999)
 *  - 1 NTC well (H12, MYC NTC, late Cq = 37.4 triggering NTC + Cq > 35 QC alerts)
 *  - Full 40-cycle amplification curves calibrated to exact threshold crossing (200 RFU)
 *  - Full 60–95 °C melt curves (0.5 °C step) with target-specific Tm and primer-dimer secondary peak
 */
export function createDemoQpcrDataset(): QpcrDataset {
  const rand = seededRandom(20261217);
  const wells: QpcrWell[] = [];

  const bioSamples = [
    { sample: 'Control_1', condition: 'Control', bioRep: '1', loadShift: -0.14 },
    { sample: 'Control_2', condition: 'Control', bioRep: '2', loadShift: 0.06 },
    { sample: 'Control_3', condition: 'Control', bioRep: '3', loadShift: 0.11 },
    { sample: 'Treated_1', condition: 'Treated', bioRep: '1', loadShift: 0.08 },
    { sample: 'Treated_2', condition: 'Treated', bioRep: '2', loadShift: -0.10 },
    { sample: 'Treated_3', condition: 'Treated', bioRep: '3', loadShift: 0.04 },
  ];

  // Gene baseline Cq (Control), biological ddCt shift under Treated, and bio-replicate scatter
  const geneSpecs: {
    target: string;
    ctrlCq: number;
    treatShift: number; // negative = upregulated, positive = downregulated
    bioOffsets: number[]; // length 6 matching bioSamples
    tm: number;
    eff: number;
  }[] = [
    {
      target: 'ACTB',
      ctrlCq: 18.45,
      treatShift: 0.02,
      bioOffsets: [-0.04, 0.03, 0.01, -0.02, 0.04, -0.02],
      tm: 85.4,
      eff: 1.99,
    },
    {
      target: 'GAPDH',
      ctrlCq: 19.62,
      treatShift: -0.03,
      bioOffsets: [0.03, -0.02, -0.01, 0.03, -0.03, 0.01],
      tm: 83.2,
      eff: 1.97,
    },
    {
      target: 'VEGFA',
      ctrlCq: 25.30,
      treatShift: -2.42, // ~5.35-fold upregulation
      bioOffsets: [-0.14, 0.12, 0.02, -0.18, 0.15, 0.03],
      tm: 86.8,
      eff: 1.981,
    },
    {
      target: 'MYC',
      ctrlCq: 22.85,
      treatShift: 1.48, // ~0.36-fold (2.8x downregulation)
      bioOffsets: [0.11, -0.09, -0.02, -0.12, 0.14, -0.02],
      tm: 84.3,
      eff: 1.96,
    },
    {
      target: 'CDKN1A',
      ctrlCq: 24.40,
      treatShift: -1.52, // ~2.87-fold upregulation
      bioOffsets: [-0.16, 0.14, 0.02, 0.13, -0.15, 0.02],
      tm: 81.9,
      eff: 1.95,
    },
  ];

  // Fill 90 experimental wells (A01..H06): 5 genes x 6 bio samples x 3 tech reps
  let wellIdx = 0;
  for (const gene of geneSpecs) {
    for (let sIdx = 0; sIdx < bioSamples.length; sIdx++) {
      const s = bioSamples[sIdx];
      const baseCq =
        gene.ctrlCq +
        s.loadShift +
        (s.condition === 'Treated' ? gene.treatShift : 0) +
        gene.bioOffsets[sIdx];

      for (let tech = 0; tech < 3; tech++) {
        const row = Math.floor(wellIdx / 12);
        const col = wellIdx % 12;
        const well = formatWell(row, col);
        let cq = baseCq + gaussianNoise(rand, 0.075);

        // Inject realistic technical pipetting outlier + primer-dimer artifact in F12 (MYC, Treated_3, rep 3)
        if (well === 'F12') {
          cq = baseCq + 0.86;
        }

        wells.push({
          well,
          row,
          col,
          sample: s.sample,
          condition: s.condition,
          bioRep: s.bioRep,
          target: gene.target,
          task: 'Unknown',
          cq: Number(cq.toFixed(2)),
          quantity: null,
          fluor: 'SYBR',
        });
        wellIdx++;
      }
    }
  }

  // H07..H11: 5-point 10-fold standard curve for VEGFA (10^5 -> 10^1 copies, slope ≈ -3.368, E ≈ 98.1%)
  const stdPoints: { qty: number; cq: number }[] = [
    { qty: 1e5, cq: 17.44 },
    { qty: 1e4, cq: 20.76 },
    { qty: 1e3, cq: 24.19 },
    { qty: 1e2, cq: 27.51 },
    { qty: 1e1, cq: 30.92 },
  ];
  for (let i = 0; i < stdPoints.length; i++) {
    const row = Math.floor(wellIdx / 12);
    const col = wellIdx % 12;
    const well = formatWell(row, col);
    wells.push({
      well,
      row,
      col,
      sample: `Std_1e${5 - i}`,
      condition: 'Standard',
      bioRep: '1',
      target: 'VEGFA',
      task: 'Standard',
      cq: stdPoints[i].cq,
      quantity: stdPoints[i].qty,
      fluor: 'SYBR',
    });
    wellIdx++;
  }

  // H12: NTC for MYC with late primer-dimer amplification (Cq = 37.4 -> triggers NTC + Cq > 35 alerts)
  {
    const row = Math.floor(wellIdx / 12);
    const col = wellIdx % 12;
    const well = formatWell(row, col);
    wells.push({
      well,
      row,
      col,
      sample: 'NTC_MYC',
      condition: 'NTC',
      bioRep: '1',
      target: 'MYC',
      task: 'NTC',
      cq: 37.42,
      quantity: null,
      fluor: 'SYBR',
    });
  }

  // Build 40-cycle amplification curves calibrated to exact Cq threshold crossing (200 RFU)
  const cycles = Array.from({ length: 40 }, (_, i) => i + 1);
  const threshold = 200;
  const fBase = 16;
  const ampTraces: Record<string, number[]> = {};
  const geneSpecMap = new Map(geneSpecs.map((g) => [g.target, g]));

  for (const w of wells) {
    const spec = geneSpecMap.get(w.target);
    const k = Math.log(spec?.eff ?? 1.98);
    const fMax = w.task === 'NTC' ? 1150 : 2550 + gaussianNoise(rand, 95);
    const cq = w.cq ?? 45;
    const cInflect = cq + Math.log(fMax / (threshold - fBase) - 1) / k;
    ampTraces[w.well] = cycles.map((c) => {
      const sig = fBase + fMax / (1 + Math.exp(-k * (c - cInflect)));
      const noise = gaussianNoise(rand, 2.2);
      return Number(Math.max(0, sig + noise).toFixed(2));
    });
  }

  // Build melt curves (60.0 to 95.0 °C, step 0.5 °C -> 71 points)
  // Using analytical integral of Gaussian melt peaks so -dF/dT peaks match target Tm cleanly.
  const temperatures = Array.from({ length: 71 }, (_, i) => Number((60 + i * 0.5).toFixed(1)));
  const meltFluor: Record<string, number[]> = {};

  // Approximate erf via Abramowitz & Stegun 7.1.26 for smooth cumulative melt drop
  const erfApprox = (x: number): number => {
    const sign = x < 0 ? -1 : 1;
    const a = Math.abs(x);
    const t = 1 / (1 + 0.3275911 * a);
    const poly =
      t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    return sign * (1 - poly * Math.exp(-a * a));
  };

  for (const w of wells) {
    const spec = geneSpecMap.get(w.target);
    const primaryTm = (spec?.tm ?? 84.0) + gaussianNoise(rand, 0.12);
    const amp = w.task === 'NTC' ? 920 : 2300 + gaussianNoise(rand, 70);
    const sigma = 1.05;

    // F12 is the single multi-peak primer-dimer well: secondary peak at 73.8 °C alongside 84.3 °C MYC amplicon.
    // H12 (MYC NTC, Cq = 37.42) shows a low-amplitude carryover amplicon peak at 84.3 °C (distinct from primer-dimer).
    const isDimerSample = w.well === 'F12';

    meltFluor[w.well] = temperatures.map((T) => {
      let val = 85; // high-temp residual baseline
      const mainWeight = isDimerSample ? 0.68 : 1.0;
      val += amp * mainWeight * 0.5 * (1 - erfApprox((T - primaryTm) / (sigma * Math.SQRT2)));
      if (isDimerSample) {
        val += amp * 0.42 * 0.5 * (1 - erfApprox((T - 73.8) / (1.1 * Math.SQRT2)));
      }
      // Subtle linear temperature-quenching slope + tiny fluorescence read noise
      val += (95 - T) * 1.4 + gaussianNoise(rand, 1.5);
      return Number(Math.max(0, val).toFixed(2));
    });
  }

  return {
    name: 'Hypoxia Transcriptional Panel (96-well MIQE Demo)',
    sourceFormat: 'demo',
    instrument: 'Demo 96-Well SYBR Green Run (CFX / QuantStudio compatible)',
    wells,
    amplification: {
      cycles,
      traces: ampTraces,
      unit: 'RFU',
      threshold,
      sourceFormat: 'demo-amp',
    },
    melt: {
      temperatures,
      fluorescence: meltFluor,
      sourceFormat: 'demo-melt',
    },
    parseNotes: [
      'Preloaded 96-well SYBR Green MIQE dataset: 2 reference genes (ACTB, GAPDH), 3 targets (VEGFA, MYC, CDKN1A), Control vs Treated (3 bio × 3 tech replicates), 5-point 10-fold standard curve, 1 primer-dimer well (F12), and 1 late-Cq NTC well (H12).',
    ],
  };
}
