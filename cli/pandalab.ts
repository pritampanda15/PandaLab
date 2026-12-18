/**
 * PandaLab Headless Batch CLI
 *
 * Pure DOM-free command-line runner invoking PandaLab's scientific parsers and analysis engines
 * across flow cytometry (.fcs), cloning/plasmid (.gbk/.gb/.fasta/.fa), 1D NMR (.jdx/.dx),
 * and biophysical binding (.csv/.tsv: SPR/BLI, ITC, NanoDSF) files.
 *
 * Usage:
 *   npx tsx cli/pandalab.ts analyze <file> [--out <dir>] [--format json,csv,methods]
 *   npx tsx cli/pandalab.ts batch <dir> [--out <dir>] [--format json,csv,methods]
 *   npx tsx cli/pandalab.ts --help
 */

import {
  computeMedian,
  FcsDataset,
  parseCytometryCsv,
  parseFcsBuffer,
} from '../src/modules/flowmap/fcsParser.ts';
import {
  designCloningPrimers,
  parseFasta,
  parseGenBank,
  PlasmidData,
} from '../src/modules/clonemap/cloneEngine.ts';
import {
  parseJcampDx,
  processNmrSpectrum,
} from '../src/modules/nmrmap/nmrEngine.ts';
import {
  BindModality,
  parseBindingCsv,
} from '../src/modules/bindmap/kineticsEngine.ts';
import { summarize } from '../src/lib/stats.ts';

// Minimal structural interfaces for Node built-ins (keeps `tsc --noEmit` green without @types/node)
interface NodeDirent {
  name: string;
  isFile: () => boolean;
}
interface NodeFs {
  existsSync: (p: string) => boolean;
  statSync: (p: string) => { isDirectory: () => boolean };
  readFileSync: (p: string) => Uint8Array;
  readdirSync: (p: string, opts: { withFileTypes: true }) => NodeDirent[];
  mkdirSync: (p: string, opts?: { recursive?: boolean }) => void;
  writeFileSync: (p: string, data: string, encoding: string) => void;
}
interface NodePath {
  resolve: (...parts: string[]) => string;
  join: (...parts: string[]) => string;
}
interface NodeUrl {
  fileURLToPath: (url: string | URL) => string;
}
interface NodeProcessLike {
  argv: string[];
  exitCode?: number;
  stdout: { write: (chunk: string) => unknown };
}

interface NodeIo {
  fs: NodeFs;
  path: NodePath;
  url: NodeUrl;
}

let cachedIo: NodeIo | null = null;

async function getNodeIo(): Promise<NodeIo> {
  if (cachedIo) return cachedIo;
  const fsSpec = 'node:fs';
  const pathSpec = 'node:path';
  const urlSpec = 'node:url';
  const fs = (await import(/* @vite-ignore */ fsSpec)) as unknown as NodeFs;
  const path = (await import(/* @vite-ignore */ pathSpec)) as unknown as NodePath;
  const url = (await import(/* @vite-ignore */ urlSpec)) as unknown as NodeUrl;
  cachedIo = { fs, path, url };
  return cachedIo;
}

function getProcess(): NodeProcessLike | undefined {
  return (globalThis as { process?: NodeProcessLike }).process;
}

function pureBasename(filePath: string): string {
  const norm = filePath.replace(/\\/g, '/');
  const idx = norm.lastIndexOf('/');
  return idx >= 0 ? norm.slice(idx + 1) : norm;
}

function pureExtname(filePath: string): string {
  const base = pureBasename(filePath);
  const dot = base.lastIndexOf('.');
  return dot > 0 ? base.slice(dot) : '';
}

function pureStem(filename: string): string {
  const base = pureBasename(filename);
  const ext = pureExtname(base);
  return ext ? base.slice(0, -ext.length) : base;
}

export type DetectedModality =
  | 'fcs'
  | 'flow-csv'
  | 'gbk'
  | 'fasta'
  | 'jdx'
  | 'spr'
  | 'itc'
  | 'dsf';

export type OutputFormat = 'json' | 'csv' | 'methods';

export interface CliAnalysisResult {
  file: string;
  filename: string;
  modality: DetectedModality;
  studio: 'FlowMap' | 'CloneMap' | 'NMRMap' | 'BindMap';
  analyzedAt: string;
  metrics: Record<string, unknown>;
  table: {
    name: string;
    headers: string[];
    rows: (string | number)[][];
  };
  methodsText: string;
}

export interface AnalyzeOptions {
  cofactor?: number;
  modalityOverride?: DetectedModality;
  nmrThresholdPct?: number;
}

export interface BatchResult {
  directory: string;
  analyzedAt: string;
  totalFiles: number;
  succeeded: number;
  failed: number;
  results: CliAnalysisResult[];
  errors: { file: string; error: string }[];
}

export interface ParsedCliArgs {
  command: 'help' | 'version' | 'analyze' | 'batch' | 'unknown';
  target?: string;
  outDir?: string;
  formats: Set<OutputFormat>;
  noMethods: boolean;
  cofactor: number;
  modalityOverride?: DetectedModality;
  rawCommand?: string;
}

const CLI_VERSION = '1.0.0';

const SUPPORTED_EXTENSIONS = new Set([
  '.fcs',
  '.gbk',
  '.gb',
  '.fasta',
  '.fa',
  '.fna',
  '.jdx',
  '.dx',
  '.csv',
  '.tsv',
]);

export function formatHelpText(): string {
  return [
    `PandaLab Batch CLI v${CLI_VERSION} — Headless wet-lab data analysis`,
    '',
    'USAGE:',
    '  npx tsx cli/pandalab.ts analyze <file> [--out <dir>] [--format json,csv,methods] [options]',
    '  npx tsx cli/pandalab.ts batch <dir> [--out <dir>] [--format json,csv,methods] [options]',
    '  npx tsx cli/pandalab.ts --help',
    '',
    'COMMANDS:',
    '  analyze <file>   Analyze a single raw lab file and emit metrics, CSV table, and Methods text',
    '  batch <dir>      Auto-detect and analyze every supported lab file in a directory',
    '',
    'SUPPORTED FORMATS (auto-detected):',
    '  .fcs                  FlowMap binary FCS 2.0/3.0/3.1 (compensation + asinh + channel stats)',
    '  .gbk, .gb             CloneMap GenBank plasmid (features, GC%, restriction scan, Gibson primers)',
    '  .fasta, .fa, .fna     CloneMap FASTA DNA sequence (auto-ORF annotation + restriction scan)',
    '  .jdx, .dx             NMRMap JCAMP-DX 1D NMR (baseline, multiplet picking, J-Hz, ACS SI text)',
    '  .csv, .tsv            BindMap SPR/BLI (1:1 Langmuir), ITC (Wiseman), NanoDSF (Tm), or Flow CSV',
    '',
    'OPTIONS:',
    '  --out <dir>           Output directory for JSON metrics, CSV tables, and Methods .txt files',
    '  --format <list>       Comma-separated outputs: json,csv,methods (default: json,csv,methods)',
    '  --no-methods          Skip writing standalone .methods.txt files',
    '  --cofactor <num>      FlowMap asinh cofactor (default: 150)',
    '  --modality <type>     Force modality: fcs|flow-csv|gbk|fasta|jdx|spr|itc|dsf',
    '  -h, --help            Show this help message',
    '  -v, --version         Print CLI version',
    '',
    'EXAMPLES:',
    '  npx tsx cli/pandalab.ts analyze sample_data/sample_SPR_sensorgram.csv --out out --format json,csv',
    '  npx tsx cli/pandalab.ts batch sample_data --out out/batch',
  ].join('\n');
}

function fmtSci(v: number): string {
  if (!Number.isFinite(v) || v === 0) return '0';
  const exp = Math.floor(Math.log10(Math.abs(v)));
  const mant = v / Math.pow(10, exp);
  return `${mant.toFixed(2)}×10^${exp}`;
}

export function escapeCsvCell(value: string | number): string {
  const s = String(value);
  if (s.includes(',') || s.includes('"') || s.includes('\n') || s.includes('\r')) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

export function toCsvString(headers: string[], rows: (string | number)[][]): string {
  const lines = [headers.map(escapeCsvCell).join(',')];
  for (const row of rows) {
    lines.push(row.map(escapeCsvCell).join(','));
  }
  return `${lines.join('\n')}\n`;
}

/**
 * Auto-detect file modality from extension, filename, and header content (pure / DOM-free).
 */
export function detectFileModality(filename: string, textPreview?: string): DetectedModality {
  const ext = pureExtname(filename).toLowerCase();
  const base = pureBasename(filename).toLowerCase();

  if (ext === '.fcs') return 'fcs';
  if (ext === '.gbk' || ext === '.gb') return 'gbk';
  if (ext === '.fasta' || ext === '.fa' || ext === '.fna') return 'fasta';
  if (ext === '.jdx' || ext === '.dx') return 'jdx';

  if (ext === '.csv' || ext === '.tsv') {
    const firstNonComment = (textPreview ?? '')
      .split(/\r?\n/)
      .map((l) => l.trim())
      .find((l) => l.length > 0 && !l.startsWith('#'));
    const header = (firstNonComment ?? '').toLowerCase();

    if (/\bfsc\b|\bssc\b|fsc-a|ssc-a/.test(header)) {
      return 'flow-csv';
    }
    if (/temp|f350|f330|tm/.test(header) || /dsf|melt/.test(base)) {
      return 'dsf';
    }
    if (
      /molar|ratio|kcal|heat|dh|inj|enthalpy/.test(header) ||
      /\bitc\b|wiseman|calorim/.test(base)
    ) {
      return 'itc';
    }
    if (
      /time|\d+\s*(pm|nm|um|µm|mm)\b|ru\b|sensorgram/.test(header) ||
      /\bspr\b|\bbli\b|sensorgram|biacore|octet/.test(base)
    ) {
      return 'spr';
    }
    const sep = header.includes('\t') ? '\t' : ',';
    const colCount = header ? header.split(sep).length : 0;
    return colCount === 2 ? 'itc' : 'spr';
  }

  throw new Error(`Unsupported file extension "${ext || '(none)'}" for "${filename}".`);
}

function summarizeFlowDataset(
  ds: FcsDataset,
  filePath: string,
  modality: 'fcs' | 'flow-csv',
): CliAnalysisResult {
  const n = ds.eventCount;
  const allIndices = Array.from({ length: n }, (_, i) => i);

  const channelSummaries = ds.channels.map((ch) => {
    const step = Math.max(1, Math.floor(n / 10_000));
    const sampled: number[] = [];
    for (let i = 0; i < n; i += step) sampled.push(ch.raw[i]);
    const stats = summarize(sampled);
    const sorted = [...sampled].sort((a, b) => a - b);
    const p05 = sorted[Math.floor(sorted.length * 0.05)] ?? 0;
    const p95 = sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * 0.95))] ?? 0;
    const medianRaw = computeMedian(ch.raw, allIndices);

    return {
      index: ch.index + 1,
      shortName: ch.shortName,
      stainName: ch.stainName || ch.shortName,
      displayLabel: ch.displayLabel,
      isScatter: ch.isScatter,
      medianRaw,
      meanRaw: Number(stats.mean.toFixed(2)),
      sdRaw: Number(stats.sd.toFixed(2)),
      p05Raw: Number(p05.toFixed(2)),
      p95Raw: Number(p95.toFixed(2)),
    };
  });

  const clusterCounts: Record<string, number> = {};
  if (ds.clusterIds) {
    for (let i = 0; i < ds.clusterIds.length; i++) {
      const key = `cluster_${ds.clusterIds[i]}`;
      clusterCounts[key] = (clusterCounts[key] ?? 0) + 1;
    }
  }

  const methodsText =
    `Flow cytometry data (${ds.name}, ${ds.version}, n = ${ds.eventCount.toLocaleString()} events across ${ds.channels.length} channels) ` +
    `were parsed in PandaLab FlowMap CLI` +
    `${ds.compensated ? ' with Gauss-Jordan spillover matrix inversion compensation' : ds.hasSpillover ? ' (spillover matrix detected, uncompensated)' : ' (no spillover matrix in header)'}. ` +
    `Fluorescence intensities were biexponentially transformed via asinh(x / ${ds.cofactor}) with robust 0.5–99.6th percentile normalization, ` +
    `and per-channel medians, means, SDs, and 5th–95th percentiles were quantified.`;

  return {
    file: filePath,
    filename: pureBasename(filePath),
    modality,
    studio: 'FlowMap',
    analyzedAt: new Date().toISOString(),
    metrics: {
      name: ds.name,
      version: ds.version,
      eventCount: ds.eventCount,
      channelCount: ds.channels.length,
      cofactor: ds.cofactor,
      compensated: ds.compensated,
      hasSpillover: ds.hasSpillover,
      clusters: clusterCounts,
      channels: channelSummaries,
    },
    table: {
      name: 'flow_channel_summary',
      headers: [
        'Channel_Idx',
        'Short_Name',
        'Stain_Name',
        'Type',
        'Median_Raw',
        'Mean_Raw',
        'SD_Raw',
        'P05_Raw',
        'P95_Raw',
      ],
      rows: channelSummaries.map((c) => [
        c.index,
        c.shortName,
        c.stainName,
        c.isScatter ? 'Scatter' : 'Fluorescence',
        c.medianRaw,
        c.meanRaw,
        c.sdRaw,
        c.p05Raw,
        c.p95Raw,
      ]),
    },
    methodsText,
  };
}

function summarizePlasmid(
  plasmid: PlasmidData,
  filePath: string,
  modality: 'gbk' | 'fasta',
): CliAnalysisResult {
  const primaryOrf =
    plasmid.features.find((f) => f.role === 'orf') ?? plasmid.features[0] ?? null;
  const gibsonPrimers =
    primaryOrf && plasmid.sequence.length >= 60
      ? designCloningPrimers(plasmid, primaryOrf, 'gibson')
      : [];

  const uniqueEnzymes = plasmid.uniqueSites.map((s) => `${s.enzyme} (${s.position} bp)`);
  const methodsText =
    `DNA construct ${plasmid.name} (${plasmid.length.toLocaleString()} bp, ${plasmid.circular ? 'circular' : 'linear'}, ` +
    `GC content ${plasmid.gcPercent.toFixed(1)}%) was parsed from ${modality.toUpperCase()} in PandaLab CloneMap CLI, ` +
    `identifying ${plasmid.features.length} annotated feature(s) and ${plasmid.uniqueSites.length} unique restriction site(s) ` +
    `from the restriction enzyme panel` +
    `${uniqueEnzymes.length > 0 ? ` (${uniqueEnzymes.slice(0, 6).join(', ')}${uniqueEnzymes.length > 6 ? ', …' : ''})` : ''}.` +
    `${gibsonPrimers.length === 2 ? ` Gibson Assembly primers targeting ${primaryOrf!.name} were designed with salt-adjusted Tm (50 mM Na+) of ${gibsonPrimers[0].tmAnneal.toFixed(1)} °C (Fwd) and ${gibsonPrimers[1].tmAnneal.toFixed(1)} °C (Rev).` : ''}`;

  return {
    file: filePath,
    filename: pureBasename(filePath),
    modality,
    studio: 'CloneMap',
    analyzedAt: new Date().toISOString(),
    metrics: {
      name: plasmid.name,
      lengthBp: plasmid.length,
      circular: plasmid.circular,
      gcPercent: Number(plasmid.gcPercent.toFixed(2)),
      featureCount: plasmid.features.length,
      uniqueRestrictionSiteCount: plasmid.uniqueSites.length,
      uniqueSites: plasmid.uniqueSites,
      features: plasmid.features,
      gibsonPrimers,
    },
    table: {
      name: 'plasmid_features',
      headers: ['ID', 'Name', 'Type', 'Role', 'Start_bp', 'End_bp', 'Length_bp', 'Strand'],
      rows: plasmid.features.map((f) => [
        f.id,
        f.name,
        f.type,
        f.role,
        f.start,
        f.end,
        f.end - f.start + 1,
        f.strand === 1 ? '+' : '-',
      ]),
    },
    methodsText,
  };
}

function summarizeNmr(
  text: string,
  filePath: string,
  thresholdPct: number,
): CliAnalysisResult {
  const filename = pureBasename(filePath);
  const spec = parseJcampDx(text, filename);
  const processed = processNmrSpectrum(spec, 0, 0, true, thresholdPct, 1);

  const ppmMax = spec.ppm.length > 0 ? spec.ppm[0] : 0;
  const ppmMin = spec.ppm.length > 0 ? spec.ppm[spec.ppm.length - 1] : 0;

  const methodsText =
    `1D ${spec.nucleus} NMR spectrum (${spec.name}, ${spec.freqMHz} MHz, ${spec.solvent}, ${spec.ppm.length} points spanning ` +
    `${ppmMax.toFixed(2)}–${ppmMin.toFixed(2)} ppm) was processed in PandaLab NMRMap CLI with 0th/1st-order phase correction (0°/0°), ` +
    `rolling 15th-percentile baseline subtraction, automated peak picking (${thresholdPct}% threshold), J-coupling multiplet classification, ` +
    `and proton integration. ACS SI summary: ${processed.acsText}`;

  return {
    file: filePath,
    filename,
    modality: 'jdx',
    studio: 'NMRMap',
    analyzedAt: new Date().toISOString(),
    metrics: {
      name: spec.name,
      nucleus: spec.nucleus,
      freqMHz: spec.freqMHz,
      solvent: spec.solvent,
      numPoints: spec.ppm.length,
      ppmRange: [Number(ppmMax.toFixed(3)), Number(ppmMin.toFixed(3))],
      multipletCount: processed.multiplets.length,
      acsText: processed.acsText,
      multiplets: processed.multiplets,
    },
    table: {
      name: 'nmr_multiplets',
      headers: [
        'ID',
        'Center_ppm',
        'Start_ppm',
        'End_ppm',
        'Pattern',
        'J_Hz',
        'Protons',
        'Raw_Area',
        'Max_Rel_Intensity',
      ],
      rows: processed.multiplets.map((m) => [
        m.id,
        m.centerPpm.toFixed(2),
        m.startPpm.toFixed(3),
        m.endPpm.toFixed(3),
        m.pattern,
        m.jHz.length ? m.jHz.map((j) => j.toFixed(1)).join(';') : '',
        m.protons,
        Number(m.rawArea.toFixed(3)),
        Number(m.maxIntensity.toFixed(4)),
      ]),
    },
    methodsText,
  };
}

function summarizeBinding(
  text: string,
  filePath: string,
  modality: BindModality,
): CliAnalysisResult {
  const filename = pureBasename(filePath);
  const parsed = parseBindingCsv(text, filename, modality);

  if (modality === 'spr' && parsed.spr) {
    const spr = parsed.spr;
    const methodsText =
      `Surface plasmon resonance / BLI binding kinetics (${spr.name}, ${spr.traces.length} analyte concentrations from ` +
      `${spr.traces[0]?.label} to ${spr.traces[spr.traces.length - 1]?.label}, dissociation at t = ${spr.dissocTime} s) ` +
      `were globally fitted via Nelder-Mead simplex optimization to a 1:1 Langmuir binding ODE model in PandaLab BindMap CLI, ` +
      `yielding kon = ${fmtSci(spr.ka)} M⁻¹s⁻¹, koff = ${fmtSci(spr.kd)} s⁻¹, equilibrium KD = ${spr.kdNm.toFixed(2)} nM ` +
      `(steady-state KD = ${spr.steadyStateKdNm.toFixed(2)} nM), Rmax = ${spr.rmax.toFixed(1)} ${spr.unit}, ` +
      `and R² = ${spr.rSquared.toFixed(4)} (χ² = ${spr.chi2.toFixed(2)}, RMSE = ${spr.rmsePct.toFixed(2)}% of Rmax).`;

    return {
      file: filePath,
      filename,
      modality: 'spr',
      studio: 'BindMap',
      analyzedAt: new Date().toISOString(),
      metrics: {
        name: spr.name,
        unit: spr.unit,
        traceCount: spr.traces.length,
        concentrationsNm: spr.traces.map((t) => t.concNm),
        dissocTimeSec: spr.dissocTime,
        kon_M_inv_s_inv: spr.ka,
        koff_s_inv: spr.kd,
        kdNm: Number(spr.kdNm.toFixed(4)),
        steadyStateKdNm: Number(spr.steadyStateKdNm.toFixed(4)),
        rmax: Number(spr.rmax.toFixed(3)),
        chi2: Number(spr.chi2.toFixed(4)),
        rmsePct: Number(spr.rmsePct.toFixed(3)),
        rSquared: Number(spr.rSquared.toFixed(5)),
        qcFlags: spr.qcFlags,
      },
      table: {
        name: 'spr_kinetics',
        headers: ['Parameter', 'Value', 'Unit'],
        rows: [
          ['kon', spr.ka.toExponential(3), 'M^-1 s^-1'],
          ['koff', spr.kd.toExponential(3), 's^-1'],
          ['KD (kinetic)', spr.kdNm.toFixed(3), 'nM'],
          ['KD (steady-state)', spr.steadyStateKdNm.toFixed(3), 'nM'],
          ['Rmax', spr.rmax.toFixed(2), spr.unit],
          ['Dissociation_Time', spr.dissocTime.toFixed(1), 's'],
          ['Chi2', spr.chi2.toFixed(3), `${spr.unit}^2`],
          ['RMSE_Pct_Rmax', spr.rmsePct.toFixed(2), '%'],
          ['R^2', spr.rSquared.toFixed(5), ''],
        ],
      },
      methodsText,
    };
  }

  if (modality === 'itc' && parsed.itc) {
    const itc = parsed.itc;
    const methodsText =
      `Isothermal titration calorimetry (${itc.name}, T = ${itc.tempK.toFixed(2)} K) binding isotherms were fitted to a ` +
      `single-site Wiseman model via Nelder-Mead optimization in PandaLab BindMap CLI, yielding KD = ${itc.kdNm.toFixed(1)} nM, ` +
      `stoichiometry N = ${itc.nStoich.toFixed(2)}, ΔH = ${itc.deltaH.toFixed(2)} kcal mol⁻¹, −TΔS = ${itc.negTdeltaS.toFixed(2)} kcal mol⁻¹, ` +
      `and ΔG = ${itc.deltaG.toFixed(2)} kcal mol⁻¹ (R² = ${itc.rSquared.toFixed(4)}).`;

    return {
      file: filePath,
      filename,
      modality: 'itc',
      studio: 'BindMap',
      analyzedAt: new Date().toISOString(),
      metrics: {
        name: itc.name,
        tempK: itc.tempK,
        injections: itc.molarRatios.length,
        kdNm: Number(itc.kdNm.toFixed(3)),
        nStoich: Number(itc.nStoich.toFixed(4)),
        deltaH_kcal_mol: Number(itc.deltaH.toFixed(3)),
        negTdeltaS_kcal_mol: Number(itc.negTdeltaS.toFixed(3)),
        deltaG_kcal_mol: Number(itc.deltaG.toFixed(3)),
        rSquared: Number(itc.rSquared.toFixed(5)),
      },
      table: {
        name: 'itc_isotherm',
        headers: ['Molar_Ratio', 'Observed_kcal_mol', 'Wiseman_Fit_kcal_mol'],
        rows: itc.molarRatios.map((x, i) => [
          x.toFixed(3),
          itc.heatsKcalMol[i].toFixed(3),
          itc.fittedHeats[i].toFixed(3),
        ]),
      },
      methodsText,
    };
  }

  if (modality === 'dsf' && parsed.dsf) {
    const dsf = parsed.dsf;
    const methodsText =
      `NanoDSF intrinsic tryptophan fluorescence thermal unfolding (${dsf.name}, F350/F330 ratio) was analyzed via ` +
      `central-difference first-derivative inflection calling in PandaLab BindMap CLI, yielding Tm(Apo) = ${dsf.tmApo.toFixed(1)} °C, ` +
      `Tm(+Ligand) = ${dsf.tmLig.toFixed(1)} °C, and ΔTm = ${dsf.deltaTm >= 0 ? '+' : ''}${dsf.deltaTm.toFixed(1)} °C.`;

    return {
      file: filePath,
      filename,
      modality: 'dsf',
      studio: 'BindMap',
      analyzedAt: new Date().toISOString(),
      metrics: {
        name: dsf.name,
        points: dsf.temps.length,
        tmApo_C: Number(dsf.tmApo.toFixed(2)),
        tmLig_C: Number(dsf.tmLig.toFixed(2)),
        deltaTm_C: Number(dsf.deltaTm.toFixed(2)),
      },
      table: {
        name: 'nanodsf_melt',
        headers: ['Temp_C', 'Apo_F350_330', 'Ligand_F350_330', 'dApo_dT', 'dLig_dT'],
        rows: dsf.temps.map((t, i) => [
          t,
          dsf.apoRatio[i].toFixed(4),
          dsf.ligRatio[i].toFixed(4),
          dsf.apoDeriv[i].toFixed(5),
          dsf.ligDeriv[i].toFixed(5),
        ]),
      },
      methodsText,
    };
  }

  throw new Error(`Failed to parse "${filename}" as ${modality.toUpperCase()}.`);
}

/**
 * Analyze a raw lab file from bytes in memory (pure & DOM-free).
 */
export function analyzeFileBuffer(
  bytes: Uint8Array,
  filePath: string,
  options: AnalyzeOptions = {},
): CliAnalysisResult {
  const filename = pureBasename(filePath);
  const cofactor = options.cofactor ?? 150;
  const nmrThresholdPct = options.nmrThresholdPct ?? 12;

  const ext = pureExtname(filename).toLowerCase();
  const isBinaryFcs = ext === '.fcs';
  const textContent = isBinaryFcs ? '' : new TextDecoder('utf-8').decode(bytes);
  const modality = options.modalityOverride ?? detectFileModality(filename, textContent.slice(0, 2048));

  if (modality === 'fcs') {
    const ab = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer;
    const ds = parseFcsBuffer(ab, filename, cofactor, true);
    return summarizeFlowDataset(ds, filePath, 'fcs');
  }
  if (modality === 'flow-csv') {
    const ds = parseCytometryCsv(textContent, filename, cofactor);
    return summarizeFlowDataset(ds, filePath, 'flow-csv');
  }
  if (modality === 'gbk') {
    const plasmid = parseGenBank(textContent, filename);
    return summarizePlasmid(plasmid, filePath, 'gbk');
  }
  if (modality === 'fasta') {
    const plasmid = parseFasta(textContent, filename);
    return summarizePlasmid(plasmid, filePath, 'fasta');
  }
  if (modality === 'jdx') {
    return summarizeNmr(textContent, filePath, nmrThresholdPct);
  }
  return summarizeBinding(textContent, filePath, modality);
}

/**
 * Analyze a single file on disk.
 */
export async function analyzeFilePath(
  filePath: string,
  options: AnalyzeOptions = {},
): Promise<CliAnalysisResult> {
  const { fs, path } = await getNodeIo();
  const resolved = path.resolve(filePath);
  if (!fs.existsSync(resolved)) {
    throw new Error(`Input file not found: ${resolved}`);
  }
  const raw = fs.readFileSync(resolved);
  const bytes = new Uint8Array(raw.buffer, raw.byteOffset, raw.byteLength);
  return analyzeFileBuffer(bytes, resolved, options);
}

/**
 * Write JSON metrics, CSV table, and Methods `.txt` artifacts for a single analysis result.
 */
export async function writeAnalysisOutputs(
  result: CliAnalysisResult,
  outDir: string,
  formats: Set<OutputFormat>,
  noMethods = false,
): Promise<string[]> {
  const { fs, path } = await getNodeIo();
  fs.mkdirSync(outDir, { recursive: true });
  const stem = pureStem(result.filename).replace(/[^a-zA-Z0-9._-]+/g, '_');

  const written: string[] = [];

  if (formats.has('json')) {
    const jsonPath = path.join(outDir, `${stem}.metrics.json`);
    fs.writeFileSync(
      jsonPath,
      JSON.stringify(
        {
          file: result.filename,
          modality: result.modality,
          studio: result.studio,
          analyzedAt: result.analyzedAt,
          metrics: result.metrics,
          methodsText: result.methodsText,
        },
        null,
        2,
      ) + '\n',
      'utf-8',
    );
    written.push(jsonPath);
  }

  if (formats.has('csv')) {
    const csvPath = path.join(outDir, `${stem}.table.csv`);
    fs.writeFileSync(csvPath, toCsvString(result.table.headers, result.table.rows), 'utf-8');
    written.push(csvPath);
  }

  if (!noMethods && (formats.has('methods') || formats.has('json') || formats.has('csv'))) {
    const methodsPath = path.join(outDir, `${stem}.methods.txt`);
    fs.writeFileSync(methodsPath, `${result.methodsText}\n`, 'utf-8');
    written.push(methodsPath);
  }

  return written;
}

/**
 * Run batch analysis over all supported lab files in a directory.
 */
export async function runBatchDirectory(
  dirPath: string,
  outDir: string | undefined,
  formats: Set<OutputFormat>,
  options: AnalyzeOptions & { noMethods?: boolean } = {},
): Promise<BatchResult> {
  const { fs, path } = await getNodeIo();
  const resolvedDir = path.resolve(dirPath);
  if (!fs.existsSync(resolvedDir) || !fs.statSync(resolvedDir).isDirectory()) {
    throw new Error(`Input directory not found: ${resolvedDir}`);
  }

  const entries = fs
    .readdirSync(resolvedDir, { withFileTypes: true })
    .filter((d) => d.isFile() && !d.name.startsWith('.'))
    .map((d) => d.name)
    .filter((name) => SUPPORTED_EXTENSIONS.has(pureExtname(name).toLowerCase()))
    .sort();

  const results: CliAnalysisResult[] = [];
  const errors: { file: string; error: string }[] = [];

  for (const name of entries) {
    const fullPath = path.join(resolvedDir, name);
    try {
      const res = await analyzeFilePath(fullPath, options);
      results.push(res);
      if (outDir) {
        await writeAnalysisOutputs(res, outDir, formats, options.noMethods);
      }
    } catch (err) {
      errors.push({
        file: name,
        error: err instanceof Error ? err.message : String(err),
      });
    }
  }

  const batch: BatchResult = {
    directory: resolvedDir,
    analyzedAt: new Date().toISOString(),
    totalFiles: entries.length,
    succeeded: results.length,
    failed: errors.length,
    results,
    errors,
  };

  if (outDir) {
    fs.mkdirSync(outDir, { recursive: true });
    if (formats.has('json')) {
      fs.writeFileSync(
        path.join(outDir, 'batch_summary.json'),
        JSON.stringify(
          {
            directory: batch.directory,
            analyzedAt: batch.analyzedAt,
            totalFiles: batch.totalFiles,
            succeeded: batch.succeeded,
            failed: batch.failed,
            files: results.map((r) => ({
              filename: r.filename,
              studio: r.studio,
              modality: r.modality,
              metrics: r.metrics,
            })),
            errors,
          },
          null,
          2,
        ) + '\n',
        'utf-8',
      );
    }

    if (formats.has('csv')) {
      const summaryRows = results.map((r) => [
        r.filename,
        r.studio,
        r.modality,
        r.table.name,
        r.table.rows.length,
        'ok',
      ]);
      for (const e of errors) {
        summaryRows.push([e.file, '', '', '', 0, `error: ${e.error}`]);
      }
      fs.writeFileSync(
        path.join(outDir, 'batch_summary.csv'),
        toCsvString(['Filename', 'Studio', 'Modality', 'Table', 'Rows', 'Status'], summaryRows),
        'utf-8',
      );
    }

    if (!options.noMethods) {
      const combinedMethods = results
        .map((r) => `[${r.filename} — ${r.studio} (${r.modality})]\n${r.methodsText}`)
        .join('\n\n');
      fs.writeFileSync(path.join(outDir, 'batch_methods.txt'), `${combinedMethods}\n`, 'utf-8');
    }
  }

  return batch;
}

export function parseCliArgs(argv: string[]): ParsedCliArgs {
  const formats = new Set<OutputFormat>(['json', 'csv', 'methods']);
  let explicitFormat = false;
  let outDir: string | undefined;
  let noMethods = false;
  let cofactor = 150;
  let modalityOverride: DetectedModality | undefined;
  const positionals: string[] = [];

  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === '-h' || arg === '--help' || arg === 'help') {
      return { command: 'help', formats, noMethods, cofactor };
    }
    if (arg === '-v' || arg === '--version') {
      return { command: 'version', formats, noMethods, cofactor };
    }
    if (arg === '--out' || arg === '-o') {
      outDir = argv[++i];
      continue;
    }
    if (arg.startsWith('--out=')) {
      outDir = arg.slice('--out='.length);
      continue;
    }
    if (arg === '--format' || arg === '-f') {
      const list = (argv[++i] ?? '').split(',').map((s) => s.trim().toLowerCase()).filter(Boolean);
      formats.clear();
      explicitFormat = true;
      for (const item of list) {
        if (item === 'json') formats.add('json');
        else if (item === 'csv') formats.add('csv');
        else if (item === 'methods' || item === 'txt') formats.add('methods');
      }
      continue;
    }
    if (arg.startsWith('--format=')) {
      const list = arg.slice('--format='.length).split(',').map((s) => s.trim().toLowerCase()).filter(Boolean);
      formats.clear();
      explicitFormat = true;
      for (const item of list) {
        if (item === 'json') formats.add('json');
        else if (item === 'csv') formats.add('csv');
        else if (item === 'methods' || item === 'txt') formats.add('methods');
      }
      continue;
    }
    if (arg === '--no-methods') {
      noMethods = true;
      continue;
    }
    if (arg === '--cofactor') {
      const val = parseFloat(argv[++i] ?? '150');
      if (Number.isFinite(val) && val > 0) cofactor = val;
      continue;
    }
    if (arg === '--modality') {
      modalityOverride = (argv[++i] ?? '').toLowerCase() as DetectedModality;
      continue;
    }
    positionals.push(arg);
  }

  if (explicitFormat && formats.size === 0) {
    formats.add('json');
  }

  const cmd = positionals[0];
  if (!cmd) return { command: 'help', formats, noMethods, cofactor };
  if (cmd === 'analyze' || cmd === 'batch') {
    return {
      command: cmd,
      target: positionals[1],
      outDir,
      formats,
      noMethods,
      cofactor,
      modalityOverride,
    };
  }
  return { command: 'unknown', rawCommand: cmd, formats, noMethods, cofactor };
}

async function runCli(argv: string[]): Promise<number> {
  const parsed = parseCliArgs(argv);

  if (parsed.command === 'help') {
    console.log(formatHelpText());
    return 0;
  }
  if (parsed.command === 'version') {
    console.log(`pandalab-cli ${CLI_VERSION}`);
    return 0;
  }
  if (parsed.command === 'unknown') {
    console.error(`Unknown command: "${parsed.rawCommand}". Run with --help for usage.`);
    return 1;
  }

  if (!parsed.target) {
    console.error(`Missing path argument for "${parsed.command}". Run with --help for usage.`);
    return 1;
  }

  const { path } = await getNodeIo();
  const proc = getProcess();

  try {
    if (parsed.command === 'analyze') {
      const result = await analyzeFilePath(parsed.target, {
        cofactor: parsed.cofactor,
        modalityOverride: parsed.modalityOverride,
      });
      if (parsed.outDir) {
        const files = await writeAnalysisOutputs(
          result,
          parsed.outDir,
          parsed.formats,
          parsed.noMethods,
        );
        console.log(
          `[PandaLab] Analyzed ${result.filename} (${result.studio} / ${result.modality}) -> ${files.length} file(s) in ${path.resolve(parsed.outDir)}`,
        );
        for (const f of files) console.log(`  - ${f}`);
      } else if (parsed.formats.size === 1 && parsed.formats.has('csv')) {
        const csv = toCsvString(result.table.headers, result.table.rows);
        if (proc) proc.stdout.write(csv);
        else console.log(csv);
      } else if (parsed.formats.size === 1 && parsed.formats.has('methods')) {
        console.log(result.methodsText);
      } else {
        console.log(
          JSON.stringify(
            {
              file: result.filename,
              studio: result.studio,
              modality: result.modality,
              metrics: result.metrics,
              methodsText: result.methodsText,
            },
            null,
            2,
          ),
        );
      }
      return 0;
    }

    if (parsed.command === 'batch') {
      const batch = await runBatchDirectory(parsed.target, parsed.outDir, parsed.formats, {
        cofactor: parsed.cofactor,
        modalityOverride: parsed.modalityOverride,
        noMethods: parsed.noMethods,
      });
      if (parsed.outDir) {
        console.log(
          `[PandaLab] Batch complete: ${batch.succeeded}/${batch.totalFiles} succeeded (${batch.failed} failed) -> ${path.resolve(parsed.outDir)}`,
        );
        for (const r of batch.results) {
          console.log(`  [ok] ${r.filename} (${r.studio} / ${r.modality})`);
        }
        for (const e of batch.errors) {
          console.error(`  [err] ${e.file}: ${e.error}`);
        }
      } else {
        console.log(
          JSON.stringify(
            {
              directory: batch.directory,
              totalFiles: batch.totalFiles,
              succeeded: batch.succeeded,
              failed: batch.failed,
              files: batch.results.map((r) => ({
                filename: r.filename,
                studio: r.studio,
                modality: r.modality,
                metrics: r.metrics,
              })),
              errors: batch.errors,
            },
            null,
            2,
          ),
        );
      }
      return batch.failed > 0 && batch.succeeded === 0 ? 1 : 0;
    }
  } catch (err) {
    console.error(`[PandaLab Error] ${err instanceof Error ? err.message : String(err)}`);
    return 1;
  }

  return 0;
}

async function maybeExecuteDirect(): Promise<void> {
  const proc = getProcess();
  const entry = proc?.argv?.[1];
  if (!entry || !proc) return;
  try {
    const { path, url } = await getNodeIo();
    if (path.resolve(entry) === path.resolve(url.fileURLToPath(import.meta.url))) {
      proc.exitCode = await runCli(proc.argv.slice(2));
    }
  } catch {
    // Imported in a non-Node or bundled context; skip direct CLI execution.
  }
}

void maybeExecuteDirect();
