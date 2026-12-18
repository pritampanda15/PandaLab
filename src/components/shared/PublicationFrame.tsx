import React, { useEffect, useState } from 'react';
import {
  Check,
  CheckCircle2,
  Code2,
  Copy,
  Download,
  Eye,
  FileCode2,
  FileImage,
  FileText,
  LayoutGrid,
  Pencil,
  ShieldCheck,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import { CVD_MODES, CvdSimulationMode, FigureConfig, MM_TO_PT } from '../../lib/journalPresets';
import {
  exportCsv,
  exportEps,
  exportPdf,
  exportPng,
  exportSvg,
  exportTiff,
  getSvgDimensionsPt,
  QCAuditResult,
  runNatureQCAudit,
  serializePublicationSvg,
} from '../../lib/figureExporter';
import { addComposerPanel } from '../../lib/composerStore';
import { FigureLabelController, InlineFigureEditor } from './InlineFigureEditor';
import { AnnotationLayer } from './AnnotationLayer';
import { CodeExportBundle, CodeExportSheet } from './CodeExportSheet';

interface PublicationFrameProps {
  svgRef: React.RefObject<SVGSVGElement | null>;
  config: FigureConfig;
  onChangeCvdMode: (mode: CvdSimulationMode) => void;
  labels: FigureLabelController;
  baseFilename: string;
  title: string;
  /** Project-store namespace for annotations (defaults to baseFilename) */
  storageKey?: string;
  /** Studio display name used when sending panels to the Figure Composer */
  studioName?: string;
  methodsText?: string;
  csvExport?: { headers: string[]; rows: (string | number)[][]; filename: string };
  /** Reproducible R / Python / CLI scripts and parameter log for the current figure */
  codeExport?: CodeExportBundle;
  /** Hide the annotation toolbar (e.g. Composer page) */
  disableAnnotations?: boolean;
  children: React.ReactNode;
  footerExtra?: React.ReactNode;
}

export const PublicationFrame: React.FC<PublicationFrameProps> = ({
  svgRef,
  config,
  onChangeCvdMode,
  labels,
  baseFilename,
  title,
  storageKey,
  studioName,
  methodsText,
  csvExport,
  codeExport,
  disableAnnotations = false,
  children,
  footerExtra,
}) => {
  const [zoom, setZoom] = useState<'fit' | 1 | 1.35>('fit');
  const [busyFormat, setBusyFormat] = useState<string | null>(null);
  const [qcOpen, setQcOpen] = useState(false);
  const [qcResult, setQcResult] = useState<QCAuditResult | null>(null);
  const [dims, setDims] = useState({ widthMm: config.widthMm, heightMm: Math.round(config.widthMm * 0.6) });
  const [copiedMethods, setCopiedMethods] = useState(false);
  const [codeOpen, setCodeOpen] = useState(false);
  const [composerToast, setComposerToast] = useState(false);

  const handleAddToComposer = () => {
    if (!svgRef.current) return;
    const { svgText, widthPt, heightPt } = serializePublicationSvg(svgRef.current, config);
    addComposerPanel({ title, studio: studioName || baseFilename.split('_')[0], svgText, widthPt, heightPt });
    setComposerToast(true);
    setTimeout(() => setComposerToast(false), 1800);
  };

  useEffect(() => {
    const id = requestAnimationFrame(() => {
      if (svgRef.current) {
        const d = getSvgDimensionsPt(svgRef.current, config);
        setDims({ widthMm: d.widthMm, heightMm: d.heightMm });
        setQcResult(runNatureQCAudit(svgRef.current, config));
      }
    });
    return () => cancelAnimationFrame(id);
  }, [svgRef, config, children]);

  const handleExport = async (fmt: 'svg' | 'pdf' | 'eps' | 'png' | 'tiff') => {
    if (!svgRef.current || busyFormat) return;
    setBusyFormat(fmt);
    try {
      if (fmt === 'svg') exportSvg(svgRef.current, baseFilename, config);
      else if (fmt === 'pdf') await exportPdf(svgRef.current, baseFilename, config);
      else if (fmt === 'eps') exportEps(svgRef.current, baseFilename, config);
      else if (fmt === 'png') await exportPng(svgRef.current, baseFilename, config, config.dpi);
      else if (fmt === 'tiff') await exportTiff(svgRef.current, baseFilename, config, 300);
    } catch (err) {
      console.error(`Export ${fmt} failed:`, err);
    } finally {
      setTimeout(() => setBusyFormat(null), 250);
    }
  };

  const handleCopyMethods = async () => {
    if (!methodsText) return;
    try {
      await navigator.clipboard.writeText(methodsText);
      setCopiedMethods(true);
      setTimeout(() => setCopiedMethods(false), 1800);
    } catch {
      // ignore
    }
  };

  const printPxWidth = Math.round(dims.widthMm * (96 / 25.4));
  const cvdFilterUrl = config.cvdMode !== 'none' ? `url(#pandalab-cvd-${config.cvdMode})` : undefined;

  return (
    <div className="flex flex-col gap-3 min-w-0 w-full">
      {/* Hidden GPU SVG colorblindness & B&W print-proof filter definitions */}
      <svg aria-hidden="true" width="0" height="0" className="absolute pointer-events-none">
        <defs>
          {CVD_MODES.filter((m) => m.id !== 'none').map((m) => (
            <filter key={m.id} id={`pandalab-cvd-${m.id}`} colorInterpolationFilters="sRGB">
              <feColorMatrix type="matrix" values={m.matrix} />
            </filter>
          ))}
        </defs>
      </svg>

      {/* Top Plate Title & Direct Export Strip */}
      <div className="flex flex-wrap items-center justify-between gap-2.5">
        <div className="flex flex-wrap items-center gap-2 min-w-0">
          <h2 className="text-[15px] font-semibold text-[var(--text-primary)] tracking-[-0.01em] truncate m-0">
            {title}
          </h2>
          <span className="text-[12px] text-[var(--text-secondary)] tabular-nums">
            {dims.widthMm.toFixed(1)} × {dims.heightMm.toFixed(1)} mm ({Math.round(dims.widthMm * MM_TO_PT)} × {Math.round(dims.heightMm * MM_TO_PT)} pt)
          </span>
          {qcResult && (
            <button
              type="button"
              onClick={() => setQcOpen((v) => !v)}
              className={[
                'inline-flex items-center gap-1.5 text-[11.5px] font-medium px-2 py-0.5 rounded-full border transition-colors duration-150 cursor-pointer',
                qcResult.passedAll
                  ? 'bg-[var(--status-ok-soft)] text-[var(--status-ok)] border-transparent'
                  : 'bg-[var(--status-warn-soft)] text-[var(--status-warn)] border-transparent',
              ].join(' ')}
            >
              <ShieldCheck className="w-3.5 h-3.5" strokeWidth={1.8} />
              <span>{config.journal.shortName} QC {qcResult.score}</span>
            </button>
          )}
        </div>

        {/* Zoom + Direct Export Strip */}
        <div className="flex flex-wrap items-center gap-1.5">
          <div className="inline-flex items-center rounded-[var(--radius-sm)] bg-[var(--bg-subtle)] p-0.5 text-[11.5px]">
            {(['fit', 1, 1.35] as const).map((z) => (
              <button
                key={String(z)}
                type="button"
                onClick={() => setZoom(z)}
                className={[
                  'px-2 py-0.5 rounded-[4px] font-medium transition-colors duration-150 cursor-pointer',
                  zoom === z
                    ? 'bg-[var(--bg-surface)] text-[var(--text-primary)] shadow-[var(--shadow-sm)]'
                    : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]',
                ].join(' ')}
              >
                {z === 'fit' ? 'Fill' : z === 1 ? '100%' : '135%'}
              </button>
            ))}
          </div>

          <div className="h-4 w-px bg-[var(--border-hairline)] mx-0.5" />

          <button
            type="button"
            disabled={!!busyFormat}
            onClick={() => handleExport('svg')}
            className="inline-flex items-center gap-1 text-[12px] font-medium px-2.5 py-1 rounded-[var(--radius-sm)] bg-[var(--bg-surface)] border border-[var(--border-medium)] text-[var(--text-primary)] hover:bg-[var(--bg-hover)] disabled:opacity-50 transition-colors duration-150 cursor-pointer"
          >
            <FileCode2 className="w-3.5 h-3.5 text-[var(--text-secondary)]" strokeWidth={1.75} />
            <span>SVG</span>
          </button>

          <button
            type="button"
            disabled={!!busyFormat}
            onClick={() => handleExport('pdf')}
            className="inline-flex items-center gap-1 text-[12px] font-medium px-2.5 py-1 rounded-[var(--radius-sm)] bg-[var(--accent)] text-white hover:bg-[var(--accent-hover)] disabled:opacity-50 transition-colors duration-150 cursor-pointer"
          >
            <Download className="w-3.5 h-3.5" strokeWidth={1.85} />
            <span>{busyFormat === 'pdf' ? 'Building…' : 'Vector PDF'}</span>
          </button>

          <button
            type="button"
            disabled={!!busyFormat}
            onClick={() => handleExport('eps')}
            className="inline-flex items-center gap-1 text-[12px] font-medium px-2.5 py-1 rounded-[var(--radius-sm)] bg-[var(--bg-surface)] border border-[var(--border-medium)] text-[var(--text-primary)] hover:bg-[var(--bg-hover)] disabled:opacity-50 transition-colors duration-150 cursor-pointer"
          >
            <FileText className="w-3.5 h-3.5 text-[var(--text-secondary)]" strokeWidth={1.75} />
            <span>EPS</span>
          </button>

          <button
            type="button"
            disabled={!!busyFormat}
            onClick={() => handleExport('png')}
            className="inline-flex items-center gap-1 text-[12px] font-medium px-2.5 py-1 rounded-[var(--radius-sm)] bg-[var(--bg-surface)] border border-[var(--border-medium)] text-[var(--text-primary)] hover:bg-[var(--bg-hover)] disabled:opacity-50 transition-colors duration-150 cursor-pointer"
          >
            <FileImage className="w-3.5 h-3.5 text-[var(--text-secondary)]" strokeWidth={1.75} />
            <span>{busyFormat === 'png' ? 'Rendering…' : `${config.dpi} DPI PNG`}</span>
          </button>

          <button
            type="button"
            disabled={!!busyFormat}
            onClick={() => handleExport('tiff')}
            className="inline-flex items-center gap-1 text-[12px] font-medium px-2.5 py-1 rounded-[var(--radius-sm)] bg-[var(--bg-surface)] border border-[var(--border-medium)] text-[var(--text-primary)] hover:bg-[var(--bg-hover)] disabled:opacity-50 transition-colors duration-150 cursor-pointer"
          >
            <span>{busyFormat === 'tiff' ? 'Encoding…' : 'TIFF'}</span>
          </button>

          {csvExport && (
            <button
              type="button"
              onClick={() => exportCsv(csvExport.headers, csvExport.rows, csvExport.filename)}
              className="inline-flex items-center gap-1 text-[12px] font-medium px-2.5 py-1 rounded-[var(--radius-sm)] bg-[var(--bg-surface)] border border-[var(--border-medium)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-hover)] transition-colors duration-150 cursor-pointer"
            >
              <span>CSV</span>
            </button>
          )}

          <div className="h-4 w-px bg-[var(--border-hairline)] mx-0.5" />

          {codeExport && (
            <button
              type="button"
              onClick={() => setCodeOpen(true)}
              className="inline-flex items-center gap-1 text-[12px] font-medium px-2.5 py-1 rounded-[var(--radius-sm)] bg-[var(--bg-surface)] border border-[var(--border-medium)] text-[var(--text-primary)] hover:bg-[var(--bg-hover)] transition-colors duration-150 cursor-pointer"
            >
              <Code2 className="w-3.5 h-3.5 text-[var(--text-secondary)]" strokeWidth={1.75} />
              <span>Code</span>
            </button>
          )}

          <button
            type="button"
            onClick={handleAddToComposer}
            className="inline-flex items-center gap-1 text-[12px] font-medium px-2.5 py-1 rounded-[var(--radius-sm)] bg-[var(--bg-surface)] border border-[var(--border-medium)] text-[var(--text-primary)] hover:bg-[var(--bg-hover)] transition-colors duration-150 cursor-pointer"
          >
            {composerToast ? (
              <Check className="w-3.5 h-3.5 text-[var(--status-ok)]" strokeWidth={2} />
            ) : (
              <LayoutGrid className="w-3.5 h-3.5 text-[var(--text-secondary)]" strokeWidth={1.75} />
            )}
            <span>{composerToast ? 'Added' : 'Add to Composer'}</span>
          </button>
        </div>
      </div>

      {codeExport && (
        <CodeExportSheet open={codeOpen} onClose={() => setCodeOpen(false)} bundle={codeExport} baseFilename={baseFilename} />
      )}

      {/* BioGrace Colorblindness (CVD) Print-Proof Bar + Inline Edit Cue */}
      <div className="flex flex-wrap items-center justify-between gap-2 px-3 py-1.5 rounded-[10px] bg-[var(--bg-surface)] border border-[var(--border-hairline)]">
        <div className="flex flex-wrap items-center gap-1">
          <span className="inline-flex items-center gap-1 text-[11.5px] font-medium text-[var(--text-secondary)] mr-1">
            <Eye className="w-3.5 h-3.5 text-[var(--accent)]" strokeWidth={1.8} />
            CVD Proof:
          </span>
          {CVD_MODES.map((m) => {
            const active = config.cvdMode === m.id;
            return (
              <button
                key={m.id}
                type="button"
                title={m.description}
                onClick={() => onChangeCvdMode(m.id)}
                className={[
                  'px-2 py-0.5 rounded-[6px] text-[11px] font-medium transition-colors duration-150 cursor-pointer',
                  active
                    ? 'bg-[var(--accent)] text-white'
                    : 'bg-[var(--bg-subtle)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]',
                ].join(' ')}
              >
                {m.shortLabel}
              </button>
            );
          })}
        </div>

        <div className="inline-flex items-center gap-1.5 text-[11.5px] text-[var(--text-tertiary)]">
          <Pencil className="w-3 h-3 text-[var(--accent)]" strokeWidth={1.8} />
          <span>Click figure text to edit · drag to reposition</span>
        </div>
      </div>

      {!disableAnnotations && (
        <div className="px-3 py-1.5 rounded-[10px] bg-[var(--bg-surface)] border border-[var(--border-hairline)]">
          <AnnotationLayer svgRef={svgRef} storageKey={storageKey || baseFilename} config={config} />
        </div>
      )}

      {/* Expandable Nature / Journal QC Drawer */}
      {qcOpen && qcResult && (
        <div className="rounded-[var(--radius-md)] bg-[var(--bg-surface)] border border-[var(--border-hairline)] px-4 py-3 shadow-[var(--shadow-sm)]">
          <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
            <span className="text-[12.5px] font-semibold text-[var(--text-primary)]">
              {config.journal.name} Publication Checklist
            </span>
            <span className="text-[11.5px] text-[var(--text-secondary)]">{config.journal.notes}</span>
          </div>
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2">
            {qcResult.items.map((item) => (
              <div
                key={item.id}
                className="flex items-start gap-2 text-[12px] px-2.5 py-1.5 rounded-[var(--radius-sm)] bg-[var(--bg-subtle)]"
              >
                <CheckCircle2
                  className={[
                    'w-3.5 h-3.5 mt-0.5 shrink-0',
                    item.passed ? 'text-[var(--status-ok)]' : 'text-[var(--status-warn)]',
                  ].join(' ')}
                  strokeWidth={2}
                />
                <div className="min-w-0">
                  <div className="text-[var(--text-primary)] font-medium leading-tight">{item.label}</div>
                  <div className="text-[11px] text-[var(--text-secondary)] tabular-nums">{item.detail}</div>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Full-Width White Publication Print Plate (with Floating Inline Editor) */}
      <div className="relative rounded-[var(--radius-lg)] bg-[var(--bg-subtle)] border border-[var(--border-hairline)] p-3.5 sm:p-5 overflow-x-auto">
        <InlineFigureEditor
          activeEdit={labels.activeEdit}
          onCommit={labels.set}
          onClose={labels.closeEdit}
        />

        <div
          className="mx-auto rounded-[4px] border border-[var(--paper-border)] shadow-[var(--paper-shadow)] transition-transform duration-150"
          style={{
            width: zoom === 'fit' ? '100%' : `${Math.round(printPxWidth * zoom)}px`,
            backgroundColor: config.transparentBg ? 'transparent' : 'var(--paper-bg)',
            backgroundImage: config.transparentBg
              ? 'linear-gradient(45deg, rgba(0,0,0,0.05) 25%, transparent 25%, transparent 75%, rgba(0,0,0,0.05) 75%), linear-gradient(45deg, rgba(0,0,0,0.05) 25%, transparent 25%, transparent 75%, rgba(0,0,0,0.05) 75%)'
              : undefined,
            backgroundSize: config.transparentBg ? '14px 14px' : undefined,
            backgroundPosition: config.transparentBg ? '0 0, 7px 7px' : undefined,
            filter: cvdFilterUrl,
          }}
        >
          {children}
        </div>
        <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2 text-[11px] text-[var(--text-tertiary)] px-1 tabular-nums">
          <span>
            {config.journal.name} · {config.paletteSpec.name} · {config.column} column · {config.journal.tickLabelPt}–{config.journal.panelLabelPt} pt
          </span>
          <span className="inline-flex items-center gap-1">
            {zoom === 'fit' ? <ZoomIn className="w-3 h-3" /> : <ZoomOut className="w-3 h-3" />}
            100% client-side vector rendering
          </span>
        </div>
      </div>

      {/* Auto-Generated Materials & Methods / SI Text */}
      {methodsText && (
        <div className="rounded-[var(--radius-md)] bg-[var(--bg-surface)] border border-[var(--border-hairline)] px-4 py-3">
          <div className="flex items-center justify-between gap-2 mb-1.5">
            <span className="text-[12.5px] font-semibold text-[var(--text-primary)]">
              Publication Methods &amp; SI Text
            </span>
            <button
              type="button"
              onClick={handleCopyMethods}
              className="inline-flex items-center gap-1.5 text-[11.5px] font-medium px-2.5 py-1 rounded-[var(--radius-sm)] bg-[var(--bg-subtle)] text-[var(--text-primary)] hover:bg-[var(--bg-control)] transition-colors duration-150 cursor-pointer"
            >
              {copiedMethods ? (
                <>
                  <Check className="w-3.5 h-3.5 text-[var(--status-ok)]" strokeWidth={2} />
                  <span>Copied</span>
                </>
              ) : (
                <>
                  <Copy className="w-3.5 h-3.5 text-[var(--text-secondary)]" strokeWidth={1.75} />
                  <span>Copy text</span>
                </>
              )}
            </button>
          </div>
          <p className="text-[12.5px] leading-relaxed text-[var(--text-secondary)] m-0 select-all">
            {methodsText}
          </p>
        </div>
      )}

      {footerExtra}
    </div>
  );
};
