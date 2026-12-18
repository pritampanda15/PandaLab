/**
 * Journal Publication Presets, 7 BioGrace Color Palettes & Typography System
 * Exact physical column widths (mm -> pt), NPG / Okabe-Ito / ACS / Tol / Viridis / Grayscale palettes,
 * custom per-series color overrides, font family/scale, line weight, DPI, and CVD simulation matrices.
 */

export const MM_TO_PT = 72 / 25.4; // 2.834645669 pt per mm

export type JournalId = 'nature' | 'cell' | 'science' | 'acs' | 'elsevier' | 'pnas';
export type ColumnWidthKey = 'single' | 'medium' | 'double';
export type PaletteId =
  | 'nature-npg'
  | 'okabe-ito'
  | 'acs-classic'
  | 'tol-bright'
  | 'tol-muted'
  | 'viridis-discrete'
  | 'grayscale-pub';

export type FontFamilyChoice = 'sans-serif' | 'serif' | 'monospace';
export type CvdSimulationMode = 'none' | 'deuteranopia' | 'protanopia' | 'tritanopia' | 'grayscale';

export interface PaletteColors {
  blue: string;
  red: string;
  teal: string;
  navy: string;
  orange: string;
  charcoal: string;
  darkCharcoal: string;
  grid: string;
  muted: string;
  categorical: [string, string, string, string, string];
}

export interface PaletteSpec {
  id: PaletteId;
  name: string;
  shortName: string;
  subtitle: string;
  cvdSafe: boolean;
  colors: PaletteColors;
}

export const PALETTES: Record<PaletteId, PaletteSpec> = {
  'nature-npg': {
    id: 'nature-npg',
    name: 'Nature (NPG)',
    shortName: 'NPG',
    subtitle: 'Sky blue, brick red, organic teal & navy',
    cvdSafe: false,
    colors: {
      blue: '#4DBBD5',
      red: '#E64B35',
      teal: '#00A087',
      navy: '#3C5488',
      orange: '#F39B7F',
      charcoal: '#424242',
      darkCharcoal: '#3D1B24',
      grid: '#E5E7EB',
      muted: '#6B7280',
      categorical: ['#4DBBD5', '#E64B35', '#00A087', '#3C5488', '#F39B7F'],
    },
  },
  'okabe-ito': {
    id: 'okabe-ito',
    name: 'Okabe–Ito',
    shortName: 'Okabe–Ito',
    subtitle: 'Universal colorblind-safe gold standard',
    cvdSafe: true,
    colors: {
      blue: '#0072B2',
      red: '#D55E00',
      teal: '#009E73',
      navy: '#332288',
      orange: '#E69F00',
      charcoal: '#333333',
      darkCharcoal: '#1A1A1A',
      grid: '#E5E7EB',
      muted: '#64748B',
      categorical: ['#0072B2', '#D55E00', '#009E73', '#CC79A7', '#E69F00'],
    },
  },
  'acs-classic': {
    id: 'acs-classic',
    name: 'ACS Classic',
    shortName: 'ACS',
    subtitle: 'Deep navy, crimson, forest & amber',
    cvdSafe: false,
    colors: {
      blue: '#2E86C1',
      red: '#C0392B',
      teal: '#1E8449',
      navy: '#1B4F72',
      orange: '#D68910',
      charcoal: '#2C3E50',
      darkCharcoal: '#17202A',
      grid: '#E5E7EB',
      muted: '#6B7280',
      categorical: ['#1B4F72', '#C0392B', '#1E8449', '#D68910', '#6C3483'],
    },
  },
  'tol-bright': {
    id: 'tol-bright',
    name: 'Paul Tol Bright',
    shortName: 'Tol Bright',
    subtitle: 'High-clarity CVD-safe scientific hues',
    cvdSafe: true,
    colors: {
      blue: '#4477AA',
      red: '#EE6677',
      teal: '#228833',
      navy: '#AA3377',
      orange: '#CCBB44',
      charcoal: '#333333',
      darkCharcoal: '#111111',
      grid: '#E5E7EB',
      muted: '#666666',
      categorical: ['#4477AA', '#EE6677', '#228833', '#CCBB44', '#66CCEE'],
    },
  },
  'tol-muted': {
    id: 'tol-muted',
    name: 'Paul Tol Muted',
    shortName: 'Tol Muted',
    subtitle: 'Low-glare hues for dense multi-group plots',
    cvdSafe: true,
    colors: {
      blue: '#88CCEE',
      red: '#CC6677',
      teal: '#44AA99',
      navy: '#332288',
      orange: '#DDCC77',
      charcoal: '#3A3A3A',
      darkCharcoal: '#1F1F1F',
      grid: '#E5E7EB',
      muted: '#6B7280',
      categorical: ['#332288', '#CC6677', '#44AA99', '#88CCEE', '#DDCC77'],
    },
  },
  'viridis-discrete': {
    id: 'viridis-discrete',
    name: 'Viridis Discrete',
    shortName: 'Viridis',
    subtitle: 'Perceptually uniform & grayscale-safe luminance',
    cvdSafe: true,
    colors: {
      blue: '#3B528B',
      red: '#440154',
      teal: '#21918C',
      navy: '#2C728E',
      orange: '#5EC962',
      charcoal: '#2D2D2D',
      darkCharcoal: '#111111',
      grid: '#E5E7EB',
      muted: '#6B7280',
      categorical: ['#440154', '#3B528B', '#21918C', '#5EC962', '#D6B717'],
    },
  },
  'grayscale-pub': {
    id: 'grayscale-pub',
    name: 'Grayscale Pub',
    shortName: 'Grayscale',
    subtitle: 'Print-ready monochrome journal proof',
    cvdSafe: true,
    colors: {
      blue: '#4A4A4A',
      red: '#1A1A1A',
      teal: '#737373',
      navy: '#2E2E2E',
      orange: '#9A9A9A',
      charcoal: '#222222',
      darkCharcoal: '#111111',
      grid: '#E0E0E0',
      muted: '#777777',
      categorical: ['#111111', '#4A4A4A', '#737373', '#9A9A9A', '#2E2E2E'],
    },
  },
};

export const PALETTE_LIST: PaletteSpec[] = Object.values(PALETTES);

export const FONT_FAMILIES: Record<FontFamilyChoice, { label: string; css: string }> = {
  'sans-serif': {
    label: 'Helvetica / Arial',
    css: 'Helvetica, Arial, sans-serif',
  },
  serif: {
    label: 'Times / Georgia',
    css: '"Times New Roman", Georgia, Times, serif',
  },
  monospace: {
    label: 'Courier / SF Mono',
    css: '"SF Mono", Courier, "Courier New", monospace',
  },
};

export interface CvdModeMeta {
  id: CvdSimulationMode;
  label: string;
  shortLabel: string;
  description: string;
  matrix: string;
}

export const CVD_MODES: CvdModeMeta[] = [
  {
    id: 'none',
    label: 'Normal Vision',
    shortLabel: 'Normal',
    description: 'Full trichromatic color rendering.',
    matrix: '1 0 0 0 0  0 1 0 0 0  0 0 1 0 0  0 0 0 1 0',
  },
  {
    id: 'deuteranopia',
    label: 'Deuteranopia (Red-Green)',
    shortLabel: 'Deuteranopia',
    description: 'Green-cone deficiency (~6% of men).',
    matrix: '0.367322 0.860646 -0.227968 0 0  0.280085 0.672501 0.047413 0 0  -0.011820 0.042940 0.968881 0 0  0 0 0 1 0',
  },
  {
    id: 'protanopia',
    label: 'Protanopia (Red-Blind)',
    shortLabel: 'Protanopia',
    description: 'Red-cone deficiency (~2% of men).',
    matrix: '0.152286 1.052583 -0.204868 0 0  0.114503 0.786281 0.099216 0 0  -0.003882 -0.048116 1.051998 0 0  0 0 0 1 0',
  },
  {
    id: 'tritanopia',
    label: 'Tritanopia (Blue-Yellow)',
    shortLabel: 'Tritanopia',
    description: 'Blue-cone deficiency.',
    matrix: '1.255528 -0.076749 -0.178779 0 0  -0.078411 0.930809 0.147602 0 0  0.004733 0.691367 0.303900 0 0  0 0 0 1 0',
  },
  {
    id: 'grayscale',
    label: 'B&W Print Proof',
    shortLabel: 'B&W Print',
    description: 'Perceptual luminance grayscale print proof.',
    matrix: '0.2126 0.7152 0.0722 0 0  0.2126 0.7152 0.0722 0 0  0.2126 0.7152 0.0722 0 0  0 0 0 1 0',
  },
];

export interface JournalSpec {
  id: JournalId;
  name: string;
  shortName: string;
  publisher: string;
  examples: string;
  widthsMm: Record<ColumnWidthKey, number>;
  maxHeightMm: number;
  fontFamily: string;
  sequenceFont: string;
  panelLabelCase: 'lower' | 'upper';
  panelLabelPt: number;
  axisTitlePt: number;
  annotationPt: number;
  tickLabelPt: number;
  legendPt: number;
  axisStrokePt: number;
  dataStrokePt: number;
  recommendedDpi: number;
  preferredFormats: string[];
  notes: string;
}

export const JOURNAL_SPECS: Record<JournalId, JournalSpec> = {
  nature: {
    id: 'nature',
    name: 'Nature Portfolio',
    shortName: 'Nature',
    publisher: 'Springer Nature',
    examples: 'Nature, Nat. Biotechnol., Nat. Methods, Nat. Med.',
    widthsMm: { single: 89, medium: 120, double: 183 },
    maxHeightMm: 247,
    fontFamily: 'Helvetica, Arial, sans-serif',
    sequenceFont: 'Courier, "Courier New", monospace',
    panelLabelCase: 'lower',
    panelLabelPt: 8,
    axisTitlePt: 7,
    annotationPt: 6,
    tickLabelPt: 5.5,
    legendPt: 5.5,
    axisStrokePt: 0.65,
    dataStrokePt: 1.15,
    recommendedDpi: 600,
    preferredFormats: ['PDF', 'SVG', 'EPS'],
    notes: 'Lowercase bold 8 pt panel labels (a, b, c); 5–7 pt Helvetica/Arial; NPG palette; open top/right spines.',
  },
  cell: {
    id: 'cell',
    name: 'Cell Press',
    shortName: 'Cell',
    publisher: 'Elsevier / Cell Press',
    examples: 'Cell, Immunity, Molecular Cell, Cancer Cell',
    widthsMm: { single: 85, medium: 114, double: 174 },
    maxHeightMm: 230,
    fontFamily: 'Helvetica, Arial, sans-serif',
    sequenceFont: 'Courier, "Courier New", monospace',
    panelLabelCase: 'upper',
    panelLabelPt: 9.5,
    axisTitlePt: 7,
    annotationPt: 6.2,
    tickLabelPt: 6,
    legendPt: 6,
    axisStrokePt: 0.7,
    dataStrokePt: 1.2,
    recommendedDpi: 600,
    preferredFormats: ['PDF', 'EPS', 'TIFF'],
    notes: 'Uppercase bold 9.5 pt panel labels (A, B, C); 6–8 pt Helvetica/Arial; 85/114/174 mm column grid.',
  },
  science: {
    id: 'science',
    name: 'Science (AAAS)',
    shortName: 'Science',
    publisher: 'AAAS',
    examples: 'Science, Sci. Immunol., Sci. Transl. Med.',
    widthsMm: { single: 55, medium: 120, double: 175 },
    maxHeightMm: 233,
    fontFamily: 'Helvetica, Arial, sans-serif',
    sequenceFont: 'Courier, "Courier New", monospace',
    panelLabelCase: 'upper',
    panelLabelPt: 9,
    axisTitlePt: 7,
    annotationPt: 6,
    tickLabelPt: 5.5,
    legendPt: 5.5,
    axisStrokePt: 0.65,
    dataStrokePt: 1.1,
    recommendedDpi: 600,
    preferredFormats: ['PDF', 'EPS', 'SVG'],
    notes: 'Uppercase bold 9 pt panel labels (A, B, C); compact 55 mm 1-col / 120 mm 2-col / 175 mm 3-col layout.',
  },
  acs: {
    id: 'acs',
    name: 'ACS Publications',
    shortName: 'ACS',
    publisher: 'American Chemical Society',
    examples: 'JACS, J. Med. Chem., ACS Nano, Anal. Chem.',
    widthsMm: { single: 82.5, medium: 125, double: 177.8 },
    maxHeightMm: 240,
    fontFamily: 'Arial, Helvetica, sans-serif',
    sequenceFont: 'Courier, "Courier New", monospace',
    panelLabelCase: 'upper',
    panelLabelPt: 8.5,
    axisTitlePt: 7,
    annotationPt: 6,
    tickLabelPt: 5.8,
    legendPt: 5.8,
    axisStrokePt: 0.7,
    dataStrokePt: 1.15,
    recommendedDpi: 600,
    preferredFormats: ['PDF', 'EPS', 'TIFF'],
    notes: 'Exact 3.25 in (82.5 mm) single & 7.0 in (177.8 mm) double columns; Arial/Helvetica; ideal for NMR & SAR.',
  },
  elsevier: {
    id: 'elsevier',
    name: 'Elsevier / The Lancet',
    shortName: 'Elsevier',
    publisher: 'Elsevier',
    examples: 'The Lancet, J. Mol. Biol., Biomaterials, EJMC',
    widthsMm: { single: 90, medium: 140, double: 190 },
    maxHeightMm: 240,
    fontFamily: 'Arial, Helvetica, sans-serif',
    sequenceFont: 'Courier, "Courier New", monospace',
    panelLabelCase: 'upper',
    panelLabelPt: 9,
    axisTitlePt: 7,
    annotationPt: 6,
    tickLabelPt: 6,
    legendPt: 6,
    axisStrokePt: 0.68,
    dataStrokePt: 1.2,
    recommendedDpi: 500,
    preferredFormats: ['PDF', 'EPS', 'TIFF'],
    notes: 'Wide 90 / 140 / 190 mm columns; Arial/Helvetica ≥ 6 pt; 500–1000 DPI line art / 300 DPI halftones.',
  },
  pnas: {
    id: 'pnas',
    name: 'PNAS / eLife',
    shortName: 'PNAS',
    publisher: 'National Academy of Sciences',
    examples: 'PNAS, eLife, PLOS Biology',
    widthsMm: { single: 87, medium: 114, double: 178 },
    maxHeightMm: 230,
    fontFamily: 'Helvetica, Arial, sans-serif',
    sequenceFont: 'Courier, "Courier New", monospace',
    panelLabelCase: 'upper',
    panelLabelPt: 9,
    axisTitlePt: 7,
    annotationPt: 6,
    tickLabelPt: 5.8,
    legendPt: 5.8,
    axisStrokePt: 0.65,
    dataStrokePt: 1.15,
    recommendedDpi: 600,
    preferredFormats: ['PDF', 'EPS', 'SVG'],
    notes: '87 / 114 / 178 mm grid; bold uppercase panel identifiers; high-clarity Helvetica sans-serif.',
  },
};

export const JOURNAL_LIST: JournalSpec[] = [
  JOURNAL_SPECS.nature,
  JOURNAL_SPECS.cell,
  JOURNAL_SPECS.science,
  JOURNAL_SPECS.acs,
  JOURNAL_SPECS.elsevier,
  JOURNAL_SPECS.pnas,
];

export interface StyleOverrides {
  journalId: JournalId;
  column: ColumnWidthKey;
  paletteId: PaletteId;
  customSlots: Partial<Record<'blue' | 'red' | 'teal' | 'navy' | 'orange', string>>;
  fontFamily: FontFamilyChoice;
  fontScale: number;        // 0.85 .. 1.25
  lineScale: number;        // 0.75 .. 1.6
  heightScale: number;      // 0.8 .. 1.5 (panel aspect / height multiplier)
  dpi: 300 | 600 | 1200;
  transparentBg: boolean;
  cvdMode: CvdSimulationMode;
}

export const DEFAULT_STYLE_OVERRIDES: StyleOverrides = {
  journalId: 'nature',
  column: 'double',
  paletteId: 'nature-npg',
  customSlots: {},
  fontFamily: 'sans-serif',
  fontScale: 1.0,
  lineScale: 1.0,
  heightScale: 1.0,
  dpi: 600,
  transparentBg: false,
  cvdMode: 'none',
};

export interface FigureConfig {
  journal: JournalSpec;
  column: ColumnWidthKey;
  paletteId: PaletteId;
  paletteSpec: PaletteSpec;
  colors: PaletteColors;
  widthMm: number;
  widthPt: number;
  fontFamilyChoice: FontFamilyChoice;
  fontScale: number;
  lineScale: number;
  /** Multiply plot heights by this factor (panel aspect control, 0.8–1.5) */
  heightScale: number;
  dpi: 300 | 600 | 1200;
  transparentBg: boolean;
  cvdMode: CvdSimulationMode;
}

export function buildFigureConfig(
  input: JournalId | StyleOverrides,
  columnArg?: ColumnWidthKey,
  paletteArg?: PaletteId,
): FigureConfig {
  const opts: StyleOverrides =
    typeof input === 'string'
      ? {
          ...DEFAULT_STYLE_OVERRIDES,
          journalId: input,
          column: columnArg ?? 'double',
          paletteId: paletteArg ?? 'nature-npg',
        }
      : input;

  const baseJournal = JOURNAL_SPECS[opts.journalId] ?? JOURNAL_SPECS.nature;
  const paletteSpec = PALETTES[opts.paletteId] ?? PALETTES['nature-npg'];
  const baseColors = paletteSpec.colors;

  const blue = opts.customSlots.blue || baseColors.blue;
  const red = opts.customSlots.red || baseColors.red;
  const teal = opts.customSlots.teal || baseColors.teal;
  const navy = opts.customSlots.navy || baseColors.navy;
  const orange = opts.customSlots.orange || baseColors.orange;

  const colors: PaletteColors = {
    ...baseColors,
    blue,
    red,
    teal,
    navy,
    orange,
    categorical: [blue, red, teal, navy, orange],
  };

  const fs = Math.max(0.85, Math.min(1.25, opts.fontScale || 1));
  const ls = Math.max(0.75, Math.min(1.6, opts.lineScale || 1));

  // Resolve typography & strokes dynamically with user font/line scale
  const journal: JournalSpec = {
    ...baseJournal,
    fontFamily: FONT_FAMILIES[opts.fontFamily]?.css || baseJournal.fontFamily,
    panelLabelPt: Number((baseJournal.panelLabelPt * fs).toFixed(2)),
    axisTitlePt: Number((baseJournal.axisTitlePt * fs).toFixed(2)),
    annotationPt: Number((baseJournal.annotationPt * fs).toFixed(2)),
    tickLabelPt: Number(Math.max(5.0, baseJournal.tickLabelPt * fs).toFixed(2)),
    legendPt: Number(Math.max(5.0, baseJournal.legendPt * fs).toFixed(2)),
    axisStrokePt: Number((baseJournal.axisStrokePt * ls).toFixed(2)),
    dataStrokePt: Number((baseJournal.dataStrokePt * ls).toFixed(2)),
    recommendedDpi: opts.dpi,
  };

  const widthMm = baseJournal.widthsMm[opts.column];
  return {
    journal,
    column: opts.column,
    paletteId: opts.paletteId,
    paletteSpec,
    colors,
    widthMm,
    widthPt: Number((widthMm * MM_TO_PT).toFixed(2)),
    fontFamilyChoice: opts.fontFamily,
    fontScale: fs,
    lineScale: ls,
    heightScale: Math.max(0.8, Math.min(1.5, opts.heightScale || 1)),
    dpi: opts.dpi,
    transparentBg: opts.transparentBg,
    cvdMode: opts.cvdMode,
  };
}

export function formatPanelLabel(index: number, journal: JournalSpec): string {
  const letter = String.fromCharCode(97 + (index % 26));
  return journal.panelLabelCase === 'lower' ? letter : letter.toUpperCase();
}
