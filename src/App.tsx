import React, { Suspense, lazy, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { motion } from 'motion/react';
import {
  Activity,
  ArrowUpRight,
  Dna,
  FlaskConical,
  FolderOpen,
  Grid3x3,
  LayoutGrid,
  Layers,
  Moon,
  Rows3,
  Save,
  ScatterChart,
  Sun,
  TrendingUp,
  Waves,
} from 'lucide-react';
import {
  buildFigureConfig,
  ColumnWidthKey,
  DEFAULT_STYLE_OVERRIDES,
  JOURNAL_LIST,
  JournalId,
  PALETTE_LIST,
  PaletteId,
  StyleOverrides,
} from './lib/journalPresets';
import { exportProjectJson, importProjectJson, usePersistentState } from './lib/projectStore';
import { useComposerPanels } from './lib/composerStore';
import { MagneticDropZone } from './components/shared/MagneticDropZone';
import { initWasm } from './wasm';
import type { StudioProps } from './modules/types';

// Code-split every studio so each loads only when opened
const FlowMapStudio = lazy(() => import('./modules/flowmap/FlowMapStudio').then((m) => ({ default: m.FlowMapStudio })));
const CloneMapStudio = lazy(() => import('./modules/clonemap/CloneMapStudio').then((m) => ({ default: m.CloneMapStudio })));
const BindMapStudio = lazy(() => import('./modules/bindmap/BindMapStudio').then((m) => ({ default: m.BindMapStudio })));
const NmrMapStudio = lazy(() => import('./modules/nmrmap/NmrMapStudio').then((m) => ({ default: m.NmrMapStudio })));
const BlotMapStudio = lazy(() => import('./modules/blotmap/BlotMapStudio').then((m) => ({ default: m.BlotMapStudio })));
const QpcrMapStudio = lazy(() => import('./modules/qpcrmap/QpcrMapStudio').then((m) => ({ default: m.QpcrMapStudio })));
const PlateMapStudio = lazy(() => import('./modules/platemap/PlateMapStudio').then((m) => ({ default: m.PlateMapStudio })));
const GelMapStudio = lazy(() => import('./modules/gelmap/GelMapStudio').then((m) => ({ default: m.GelMapStudio })));
const BiophysMapStudio = lazy(() => import('./modules/biophysmap/BiophysMapStudio').then((m) => ({ default: m.BiophysMapStudio })));
const ComposerStudio = lazy(() => import('./modules/composer/ComposerStudio').then((m) => ({ default: m.ComposerStudio })));

type StudioId = 'flow' | 'clone' | 'bind' | 'nmr' | 'blot' | 'qpcr' | 'plate' | 'gel' | 'biophys';
type ModuleId = 'overview' | StudioId | 'composer';

interface StudioMeta {
  id: StudioId;
  name: string;
  replaces: string;
  domain: string;
  description: string;
  formats: string[];
  icon: React.ComponentType<{ className?: string; strokeWidth?: number }>;
  accentVar: string;
  component: React.LazyExoticComponent<React.FC<StudioProps>>;
}

const STUDIOS: StudioMeta[] = [
  {
    id: 'flow',
    name: 'FlowMap',
    replaces: 'Replaces BD FlowJo',
    domain: 'Flow & Mass Cytometry',
    description: 'Binary FCS 3.1, compensation editor, drawable gate trees, real UMAP + FlowSOM, batch gating, overlays, and MFI heatmaps.',
    formats: ['.fcs', '.wsp', '.csv'],
    icon: ScatterChart,
    accentVar: 'var(--npg-blue)',
    component: FlowMapStudio as React.LazyExoticComponent<React.FC<StudioProps>>,
  },
  {
    id: 'clone',
    name: 'CloneMap',
    replaces: 'Replaces SnapGene & Geneious',
    domain: 'Plasmids, Cloning & Sanger',
    description: 'Circular and linear maps, virtual digest gels, Sanger contigs, CRISPR guide design, translation, and Gibson/Golden Gate primers.',
    formats: ['.gbk', '.dna', '.ab1', '.fastq'],
    icon: Dna,
    accentVar: 'var(--npg-teal)',
    component: CloneMapStudio as React.LazyExoticComponent<React.FC<StudioProps>>,
  },
  {
    id: 'bind',
    name: 'BindMap',
    replaces: 'Replaces Biacore, Octet & Origin',
    domain: 'SPR, BLI, ITC & NanoDSF',
    description: 'Global kinetic models with 95% CIs, mass-transport and bivalent fits, two-site ITC, NanoDSF, and 4PL/5PL dose-response.',
    formats: ['.csv', '.tsv', '.txt'],
    icon: Activity,
    accentVar: 'var(--npg-red)',
    component: BindMapStudio as React.LazyExoticComponent<React.FC<StudioProps>>,
  },
  {
    id: 'nmr',
    name: 'NMRMap',
    replaces: 'Replaces MestReNova',
    domain: 'NMR & LC-MS Verification',
    description: '¹H/¹³C/DEPT, 2D COSY/HSQC processing, structure-to-peak assignment from SMILES, LC-MS viewer, and ACS SI text.',
    formats: ['.jdx', 'Bruker', '.mzML'],
    icon: Waves,
    accentVar: 'var(--npg-navy)',
    component: NmrMapStudio as React.LazyExoticComponent<React.FC<StudioProps>>,
  },
  {
    id: 'blot',
    name: 'BlotMap',
    replaces: 'Replaces LI-COR & Imaris',
    domain: 'Western Blots & Microscopy',
    description: 'Auto lane/band detection, rolling-ball background, saturation checks, cell segmentation, z-stack projection, and colocalization.',
    formats: ['.tif', 'OME-TIFF', '.png'],
    icon: Layers,
    accentVar: 'var(--npg-teal)',
    component: BlotMapStudio as React.LazyExoticComponent<React.FC<StudioProps>>,
  },
  {
    id: 'qpcr',
    name: 'qPCRMap',
    replaces: 'Replaces Bio-Rad CFX & QuantStudio',
    domain: 'qPCR Quantification',
    description: 'ΔΔCt and Pfaffl relative quantification, standard curves and efficiency, melt-curve QC, and replicate statistics.',
    formats: ['.csv', '.txt'],
    icon: TrendingUp,
    accentVar: 'var(--npg-orange)',
    component: QpcrMapStudio,
  },
  {
    id: 'plate',
    name: 'PlateMap',
    replaces: 'Replaces SoftMax Pro & Prism',
    domain: 'Plate Readers & ELISA',
    description: '96/384-well layouts, blank subtraction, ELISA 4PL/5PL standard curves, interpolation, Z′ factor, and dose-response heatmaps.',
    formats: ['.csv', '.txt'],
    icon: Grid3x3,
    accentVar: 'var(--npg-blue)',
    component: PlateMapStudio,
  },
  {
    id: 'gel',
    name: 'GelMap',
    replaces: 'Replaces Image Lab',
    domain: 'Agarose & SDS-PAGE Gels',
    description: 'Lane and band detection, ladder calibration, log-linear size estimation, and band-intensity quantification.',
    formats: ['.tif', '.png', '.jpg'],
    icon: Rows3,
    accentVar: 'var(--npg-navy)',
    component: GelMapStudio,
  },
  {
    id: 'biophys',
    name: 'BiophysMap',
    replaces: 'Replaces CDNN, Zetasizer & ASTRA',
    domain: 'CD, DLS & SEC-MALS',
    description: 'CD secondary-structure deconvolution, DLS cumulants and size distributions, and SEC-MALS molar mass analysis.',
    formats: ['.csv', '.txt'],
    icon: FlaskConical,
    accentVar: 'var(--npg-red)',
    component: BiophysMapStudio,
  },
];

function detectModuleForFile(file: File): StudioId {
  const name = file.name.toLowerCase();
  if (name.endsWith('.fcs') || name.endsWith('.wsp')) return 'flow';
  if (/\.(gbk|gb|fasta|fa|fna|ab1|fastq|fq|dna)$/.test(name)) return 'clone';
  if (/\.(jdx|dx|1r|fid|mzml)$/.test(name) || /^(1r|2rr|fid|acqus|procs|proc2s)$/.test(name) || /lcms|tic|xic/.test(name)) return 'nmr';
  if (/gel|agarose|page/.test(name) && /\.(tif|tiff|png|jpg|jpeg)$/.test(name)) return 'gel';
  if (/\.(tif|tiff|png|jpg|jpeg|webp)$/.test(name)) return 'blot';
  if (/qpcr|cq|ct_|quantstudio|cfx|melt/.test(name)) return 'qpcr';
  if (/plate|elisa|well|absorb|od450/.test(name)) return 'plate';
  if (/cd_|circular|jasco|chirascan|dls|mals|secmals|astra|sec_|zeta/.test(name)) return 'biophys';
  if (/nmr|ppm/.test(name)) return 'nmr';
  return 'bind';
}

const NAV_ITEMS: [ModuleId, string][] = [
  ['overview', 'All Maps'],
  ...STUDIOS.map((s) => [s.id, s.name] as [ModuleId, string]),
  ['composer', 'Composer'],
];

function StudioFallback() {
  return (
    <div className="w-full flex-1 flex items-center justify-center py-24 text-[13px] text-[var(--text-secondary)]">
      Loading studio…
    </div>
  );
}

export default function App() {
  const [activeModule, setActiveModule] = useState<ModuleId>('overview');
  const [styleState, setStyleState] = usePersistentState<StyleOverrides>('app.style', DEFAULT_STYLE_OVERRIDES);
  const [theme, setTheme] = usePersistentState<'light' | 'dark'>('app.theme', 'light');
  const [routedFile, setRoutedFile] = useState<{ module: StudioId; file: File; seq: number } | null>(null);
  const [projectMsg, setProjectMsg] = useState<string | null>(null);
  const projectInputRef = useRef<HTMLInputElement>(null);
  const composerPanels = useComposerPanels();

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
  }, [theme]);

  useEffect(() => {
    void initWasm();
  }, []);

  const updateStyle = useCallback(
    (patch: Partial<StyleOverrides>) => setStyleState((prev) => ({ ...DEFAULT_STYLE_OVERRIDES, ...prev, ...patch })),
    [setStyleState],
  );

  const resolvedStyle = useMemo(() => ({ ...DEFAULT_STYLE_OVERRIDES, ...styleState }), [styleState]);
  const figureConfig = useMemo(() => buildFigureConfig(resolvedStyle), [resolvedStyle]);

  const flash = (msg: string) => {
    setProjectMsg(msg);
    setTimeout(() => setProjectMsg(null), 2400);
  };

  const handleSaveProject = () => {
    const blob = new Blob([exportProjectJson()], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `PandaLab_project_${new Date().toISOString().slice(0, 10)}.pandalab.json`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    flash('Project saved');
  };

  const handleOpenProject = async (file: File) => {
    const res = importProjectJson(await file.text());
    flash(res.ok ? `Project loaded (${res.keys} settings)` : res.error);
  };

  const handleUniversalFiles = (files: File[]) => {
    const first = files[0];
    if (!first) return;
    if (/\.(pandalab|wetmap)\.json$/i.test(first.name)) {
      void handleOpenProject(first);
      return;
    }
    const target = detectModuleForFile(first);
    setRoutedFile({ module: target, file: first, seq: Date.now() });
    setActiveModule(target);
  };

  const activeStudio = STUDIOS.find((s) => s.id === activeModule);

  return (
    <div className="min-h-screen w-full flex flex-col bg-[var(--bg-app)] text-[var(--text-primary)]">
      <header
        className="sticky top-0 z-30 w-full border-b border-[var(--border-hairline)]"
        style={{
          backgroundColor: 'var(--bg-toolbar)',
          backdropFilter: 'saturate(180%) blur(20px)',
          WebkitBackdropFilter: 'saturate(180%) blur(20px)',
        }}
      >
        {/* Row 1: brand, project actions, publication controls */}
        <div className="w-full px-4 sm:px-6 h-12 flex items-center justify-between gap-3">
          <div className="flex items-center gap-2 min-w-0">
            <button
              type="button"
              onClick={() => setActiveModule('overview')}
              className="inline-flex items-center gap-2.5 text-left cursor-pointer rounded-[8px] px-1.5 py-1 hover:bg-[var(--bg-hover)] transition-colors duration-150 shrink-0"
            >
              <img
                src={theme === 'dark' ? './pandalab-icon-dark.svg' : './pandalab-icon.svg'}
                alt="PandaLab logo"
                width={26}
                height={26}
                className="w-[26px] h-[26px] shrink-0 object-contain"
              />
              <span className="text-[15.5px] font-semibold tracking-[-0.025em] text-[var(--text-primary)]">
                Panda<span style={{ color: theme === 'dark' ? '#2DD4BF' : '#00A087' }}>Lab</span>
              </span>
            </button>

            <div className="hidden md:flex items-center gap-1 ml-2">
              <input
                ref={projectInputRef}
                type="file"
                accept=".json,.pandalab.json,.wetmap.json"
                className="hidden"
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) void handleOpenProject(f);
                  e.target.value = '';
                }}
              />
              <button
                type="button"
                onClick={() => projectInputRef.current?.click()}
                className="inline-flex items-center gap-1.5 h-7 px-2 rounded-[7px] text-[12px] font-medium text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-hover)] cursor-pointer"
              >
                <FolderOpen className="w-3.5 h-3.5" strokeWidth={1.8} />
                Open project
              </button>
              <button
                type="button"
                onClick={handleSaveProject}
                className="inline-flex items-center gap-1.5 h-7 px-2 rounded-[7px] text-[12px] font-medium text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-hover)] cursor-pointer"
              >
                <Save className="w-3.5 h-3.5" strokeWidth={1.8} />
                Save project
              </button>
              {projectMsg && <span className="text-[11.5px] text-[var(--status-ok)] ml-1">{projectMsg}</span>}
            </div>
          </div>

          <div className="flex items-center gap-1.5 shrink-0">
            <label className="inline-flex items-center gap-1.5 text-[12px] shrink-0">
              <span className="hidden xl:inline text-[var(--text-secondary)]">Journal</span>
              <select
                aria-label="Journal publication preset"
                value={resolvedStyle.journalId}
                onChange={(e) => updateStyle({ journalId: e.target.value as JournalId })}
                className="h-8 whitespace-nowrap rounded-[7px] bg-[var(--bg-surface)] border border-[var(--border-medium)] px-2.5 text-[12px] font-medium text-[var(--text-primary)] cursor-pointer shrink-0"
              >
                {JOURNAL_LIST.map((j) => (
                  <option key={j.id} value={j.id}>
                    {j.shortName} ({j.widthsMm[resolvedStyle.column]} mm)
                  </option>
                ))}
              </select>
            </label>

            <span className="hidden sm:inline-flex items-center shrink-0">
              <select
                aria-label="Figure column width"
                value={resolvedStyle.column}
                onChange={(e) => updateStyle({ column: e.target.value as ColumnWidthKey })}
                className="h-8 whitespace-nowrap rounded-[7px] bg-[var(--bg-surface)] border border-[var(--border-medium)] px-2.5 text-[12px] text-[var(--text-primary)] cursor-pointer shrink-0"
              >
                <option value="single">1-Col</option>
                <option value="medium">1.5-Col</option>
                <option value="double">2-Col</option>
              </select>
            </span>

            <span className="hidden md:inline-flex items-center shrink-0">
              <select
                aria-label="Publication color palette"
                value={resolvedStyle.paletteId}
                onChange={(e) => updateStyle({ paletteId: e.target.value as PaletteId, customSlots: {} })}
                className="h-8 whitespace-nowrap rounded-[7px] bg-[var(--bg-surface)] border border-[var(--border-medium)] px-2.5 text-[12px] text-[var(--text-primary)] cursor-pointer shrink-0"
              >
                {PALETTE_LIST.map((pal) => (
                  <option key={pal.id} value={pal.id}>
                    {pal.shortName}
                  </option>
                ))}
              </select>
            </span>

            <a
              href="https://github.com/pritampanda15/PandaLab"
              target="_blank"
              rel="noreferrer"
              aria-label="PandaLab on GitHub"
              title="View PandaLab on GitHub"
              className="w-8 h-8 inline-flex items-center justify-center rounded-[7px] bg-[var(--bg-surface)] border border-[var(--border-medium)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-hover)] transition-colors duration-150 shrink-0"
            >
              <svg width="16" height="16" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
                <path d="M12 2C6.477 2 2 6.484 2 12.017c0 4.425 2.865 8.18 6.839 9.504.5.092.682-.217.682-.483 0-.237-.008-.868-.013-1.703-2.782.605-3.369-1.343-3.369-1.343-.454-1.158-1.11-1.466-1.11-1.466-.908-.62.069-.608.069-.608 1.003.07 1.53 1.032 1.53 1.032.892 1.53 2.341 1.088 2.91.832.092-.647.35-1.088.636-1.338-2.22-.253-4.555-1.113-4.555-4.951 0-1.093.39-1.988 1.029-2.688-.103-.253-.446-1.272.098-2.65 0 0 .84-.27 2.75 1.026A9.564 9.564 0 0 1 12 6.844a9.59 9.59 0 0 1 2.504.337c1.909-1.296 2.747-1.027 2.747-1.027.546 1.379.202 2.398.1 2.651.64.7 1.028 1.595 1.028 2.688 0 3.848-2.339 4.695-4.566 4.943.359.309.678.92.678 1.855 0 1.338-.012 2.419-.012 2.747 0 .268.18.58.688.482A10.02 10.02 0 0 0 22 12.017C22 6.484 17.522 2 12 2Z" />
              </svg>
            </a>

            <button
              type="button"
              onClick={() => setTheme(theme === 'light' ? 'dark' : 'light')}
              aria-label={`Switch to ${theme === 'light' ? 'dark' : 'light'} studio chrome`}
              className="w-8 h-8 inline-flex items-center justify-center rounded-[7px] bg-[var(--bg-surface)] border border-[var(--border-medium)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-hover)] transition-colors duration-150 cursor-pointer shrink-0"
            >
              {theme === 'light' ? <Moon className="w-4 h-4" strokeWidth={1.75} /> : <Sun className="w-4 h-4" strokeWidth={1.75} />}
            </button>
          </div>
        </div>

        {/* Row 2: full-width studio tab strip */}
        <nav aria-label="PandaLab Studios" className="w-full h-10 px-4 sm:px-6 flex items-center gap-0.5 overflow-x-auto border-t border-[var(--border-hairline)]">
          {NAV_ITEMS.map(([id, label]) => {
            const isActive = activeModule === id;
            return (
              <button
                key={id}
                type="button"
                onClick={() => setActiveModule(id)}
                className={[
                  'relative z-10 h-7 px-3 text-[12.5px] font-medium rounded-[7px] whitespace-nowrap transition-colors duration-150 cursor-pointer inline-flex items-center gap-1.5',
                  isActive ? 'text-[var(--text-primary)]' : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]',
                ].join(' ')}
              >
                {isActive && (
                  <motion.span
                    layoutId="pandalab-nav-pill"
                    transition={{ type: 'spring', bounce: 0, duration: 0.32 }}
                    className="absolute inset-0 -z-10 rounded-[7px] bg-[var(--bg-surface)] shadow-[var(--shadow-sm)] border border-[var(--border-hairline)]"
                  />
                )}
                {id === 'composer' && <LayoutGrid className="w-3.5 h-3.5" strokeWidth={1.8} />}
                {label}
                {id === 'composer' && composerPanels.length > 0 && (
                  <span className="text-[10.5px] tabular-nums px-1.5 rounded-full bg-[var(--accent-soft)] text-[var(--accent)]">
                    {composerPanels.length}
                  </span>
                )}
              </button>
            );
          })}
        </nav>
      </header>

      <main className="flex-1 w-full flex flex-col">
        {activeModule === 'overview' && (
          <div className="w-full px-4 sm:px-6 lg:px-8 py-6 space-y-7">
            <section className="grid grid-cols-1 lg:grid-cols-[1.2fr_0.8fr] gap-6 items-center pt-1">
              <div className="space-y-3 min-w-0">
                <div className="inline-flex items-center gap-2.5">
                  <img
                    src={theme === 'dark' ? './pandalab-icon-dark.svg' : './pandalab-icon.svg'}
                    alt=""
                    width={36}
                    height={36}
                    className="w-9 h-9 shrink-0 object-contain"
                  />
                  <div>
                    <div className="text-[13.5px] font-semibold tracking-[-0.02em] text-[var(--text-primary)] leading-tight">
                      Panda<span style={{ color: theme === 'dark' ? '#2DD4BF' : '#00A087' }}>Lab</span>
                    </div>
                    <div className="text-[11.5px] text-[var(--text-tertiary)] leading-tight">
                      100% local · Open-source · Zero paywalls
                    </div>
                  </div>
                </div>
                <h1 className="text-[28px] sm:text-[36px] font-semibold tracking-[-0.03em] leading-[1.1] text-[var(--text-primary)] m-0">
                  Open-source wet-lab analysis with publication vector figures.
                </h1>
                <p className="text-[15px] leading-relaxed text-[var(--text-secondary)] max-w-[66ch] m-0">
                  Drop raw instrument files to analyze them locally in your browser, then style, annotate, compose, and export journal-exact figures with reproducible R and Python code.
                </p>
                <div className="flex flex-wrap items-center gap-2 pt-1">
                  <button
                    type="button"
                    onClick={() => setActiveModule('flow')}
                    className="inline-flex items-center gap-1.5 px-4 py-2 rounded-[9px] bg-[var(--accent)] text-white text-[13px] font-medium hover:bg-[var(--accent-hover)] transition-colors duration-150 cursor-pointer"
                  >
                    <span>Open FlowMap Studio</span>
                    <ArrowUpRight className="w-4 h-4" strokeWidth={1.9} />
                  </button>
                  <button
                    type="button"
                    onClick={() => setActiveModule('composer')}
                    className="inline-flex items-center gap-1.5 px-4 py-2 rounded-[9px] bg-[var(--bg-surface)] border border-[var(--border-medium)] text-[var(--text-primary)] text-[13px] font-medium hover:bg-[var(--bg-hover)] transition-colors duration-150 cursor-pointer"
                  >
                    <span>Open Figure Composer</span>
                  </button>
                </div>
              </div>

              <div className="space-y-2.5">
                <MagneticDropZone
                  accept=".fcs,.wsp,.gbk,.gb,.fasta,.fa,.ab1,.fastq,.jdx,.dx,.1r,.fid,.mzml,.tif,.tiff,.png,.jpg,.csv,.tsv,.txt,.json"
                  title="Drop any raw lab file to auto-open its studio"
                  subtitle="Runs entirely in your browser — files never leave this computer"
                  formats={['.fcs', '.gbk / .ab1', '.jdx / fid', '.tif', '.csv', '.pandalab.json']}
                  onFiles={handleUniversalFiles}
                  multiple={false}
                />
                <div className="flex flex-wrap items-center justify-between gap-2 px-1 text-[12px] text-[var(--text-tertiary)]">
                  <span>
                    Print preset: {figureConfig.journal.name} ({figureConfig.widthMm} mm) · {figureConfig.paletteSpec.name}
                  </span>
                </div>
              </div>
            </section>

            <section className="space-y-3">
              <div className="flex flex-wrap items-baseline justify-between gap-2">
                <h2 className="text-[16px] font-semibold tracking-[-0.015em] text-[var(--text-primary)] m-0">
                  Nine experimental studios
                </h2>
                <span className="text-[12.5px] text-[var(--text-secondary)]">
                  Each includes preloaded demo data, real file parsers, editable labels, annotations, and code export
                </span>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 2xl:grid-cols-5 gap-3.5">
                {STUDIOS.map((s) => {
                  const Icon = s.icon;
                  return (
                    <button
                      key={s.id}
                      type="button"
                      onClick={() => setActiveModule(s.id)}
                      className="group text-left rounded-[var(--radius-lg)] bg-[var(--bg-surface)] border border-[var(--border-hairline)] p-4 shadow-[var(--shadow-sm)] hover:border-[var(--border-strong)] hover:shadow-[var(--shadow-md)] transition-[border-color,box-shadow] duration-150 cursor-pointer flex flex-col justify-between gap-3"
                    >
                      <div className="space-y-2.5">
                        <div className="flex items-start justify-between gap-2">
                          <div className="flex items-center gap-2.5 min-w-0">
                            <span
                              className="w-8 h-8 rounded-[8px] flex items-center justify-center shrink-0"
                              style={{ backgroundColor: 'var(--bg-subtle)', color: s.accentVar }}
                            >
                              <Icon className="w-4 h-4" strokeWidth={1.85} />
                            </span>
                            <div className="min-w-0">
                              <div className="text-[14.5px] font-semibold text-[var(--text-primary)] leading-tight">{s.name}</div>
                              <div className="text-[12px] text-[var(--text-secondary)] leading-tight mt-0.5 truncate">{s.domain}</div>
                            </div>
                          </div>
                          <ArrowUpRight
                            className="w-4 h-4 text-[var(--text-tertiary)] group-hover:text-[var(--text-primary)] shrink-0 transition-colors duration-150"
                            strokeWidth={1.75}
                          />
                        </div>
                        <p className="text-[12.5px] leading-relaxed text-[var(--text-secondary)] m-0">{s.description}</p>
                      </div>
                      <div className="flex items-center justify-between gap-2 pt-2.5 border-t border-[var(--border-hairline)]">
                        <span className="text-[11px] font-medium text-[var(--text-tertiary)] truncate">{s.replaces}</span>
                        <div className="flex items-center gap-1 shrink-0">
                          {s.formats.slice(0, 2).map((fmt) => (
                            <span key={fmt} className="text-[10.5px] font-mono px-1.5 py-0.5 rounded bg-[var(--bg-subtle)] text-[var(--text-secondary)]">
                              {fmt}
                            </span>
                          ))}
                        </div>
                      </div>
                    </button>
                  );
                })}
              </div>
            </section>

            <section className="grid grid-cols-1 xl:grid-cols-2 gap-4">
              <div className="rounded-[var(--radius-lg)] bg-[var(--bg-surface)] border border-[var(--border-hairline)] p-4">
                <div className="flex flex-wrap items-baseline justify-between gap-2 mb-3">
                  <h2 className="text-[14px] font-semibold text-[var(--text-primary)] m-0">Journal specifications</h2>
                  <span className="text-[12px] text-[var(--text-secondary)]">Column widths, typography, and panel labels</span>
                </div>
                <div className="grid grid-cols-2 sm:grid-cols-3 gap-2">
                  {JOURNAL_LIST.map((j) => {
                    const selected = j.id === resolvedStyle.journalId;
                    return (
                      <button
                        key={j.id}
                        type="button"
                        onClick={() => updateStyle({ journalId: j.id })}
                        className={[
                          'text-left rounded-[10px] p-2.5 border transition-colors duration-150 cursor-pointer',
                          selected
                            ? 'bg-[var(--accent-soft)] border-[var(--accent)]'
                            : 'bg-[var(--bg-sidebar)] border-[var(--border-hairline)] hover:border-[var(--border-medium)]',
                        ].join(' ')}
                      >
                        <div className="text-[12.5px] font-semibold text-[var(--text-primary)]">{j.shortName}</div>
                        <div className="text-[11px] text-[var(--text-secondary)] tabular-nums mt-0.5">
                          {j.widthsMm.single} / {j.widthsMm.double} mm
                        </div>
                        <div className="text-[10.5px] text-[var(--text-tertiary)] mt-0.5">
                          {j.panelLabelCase === 'lower' ? 'a, b, c' : 'A, B, C'} ({j.panelLabelPt} pt)
                        </div>
                      </button>
                    );
                  })}
                </div>
              </div>

              <div className="rounded-[var(--radius-lg)] bg-[var(--bg-surface)] border border-[var(--border-hairline)] p-4">
                <div className="flex flex-wrap items-baseline justify-between gap-2 mb-3">
                  <h2 className="text-[14px] font-semibold text-[var(--text-primary)] m-0">Color palettes</h2>
                  <span className="text-[12px] text-[var(--text-secondary)]">Switch globally or set custom series colors in any studio</span>
                </div>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                  {PALETTE_LIST.map((pal) => {
                    const selected = pal.id === resolvedStyle.paletteId;
                    return (
                      <button
                        key={pal.id}
                        type="button"
                        onClick={() => updateStyle({ paletteId: pal.id, customSlots: {} })}
                        className={[
                          'text-left rounded-[10px] px-2.5 py-2 border transition-colors duration-150 cursor-pointer flex items-center justify-between gap-2',
                          selected
                            ? 'bg-[var(--accent-soft)] border-[var(--accent)]'
                            : 'bg-[var(--bg-sidebar)] border-[var(--border-hairline)] hover:border-[var(--border-medium)]',
                        ].join(' ')}
                      >
                        <div className="min-w-0">
                          <div className="text-[12px] font-semibold text-[var(--text-primary)] truncate">{pal.name}</div>
                          <div className="text-[10.5px] text-[var(--text-tertiary)] truncate">{pal.cvdSafe ? 'Colorblind-safe' : 'Journal standard'}</div>
                        </div>
                        <div className="flex items-center gap-1 shrink-0">
                          {pal.colors.categorical.map((hex, i) => (
                            <span key={i} className="w-3.5 h-3.5 rounded-[4px] border border-black/10" style={{ backgroundColor: hex }} />
                          ))}
                        </div>
                      </button>
                    );
                  })}
                </div>
              </div>
            </section>
          </div>
        )}

        <Suspense fallback={<StudioFallback />}>
          {activeStudio && (
            <activeStudio.component
              key={activeStudio.id}
              config={figureConfig}
              styleState={resolvedStyle}
              onUpdateStyle={updateStyle}
              externalFile={routedFile?.module === activeStudio.id ? routedFile.file : null}
            />
          )}
          {activeModule === 'composer' && (
            <ComposerStudio config={figureConfig} styleState={resolvedStyle} onUpdateStyle={updateStyle} />
          )}
        </Suspense>
      </main>
    </div>
  );
}
