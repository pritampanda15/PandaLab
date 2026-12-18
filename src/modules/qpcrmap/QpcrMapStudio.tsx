import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { AlertCircle, AlertTriangle, CheckCircle2, RotateCcw } from 'lucide-react';
import { formatPanelLabel } from '../../lib/journalPresets';
import { usePersistentState } from '../../lib/projectStore';
import { formatP } from '../../lib/stats';
import { PublicationFrame } from '../../components/shared/PublicationFrame';
import { StudioWorkbench } from '../../components/shared/StudioWorkbench';
import { EditableFieldDef, useFigureLabels } from '../../components/shared/InlineFigureEditor';
import { MagneticDropZone } from '../../components/shared/MagneticDropZone';
import {
  InspectorSection,
  MetricRow,
  SegmentedControl,
  SliderControl,
} from '../../components/shared/InspectorPrimitives';
import type { StudioProps } from '../types';
import {
  analyzeQpcrDataset,
  buildDatasetFromAmplification,
  callCqFromTrace,
  createDemoQpcrDataset,
  detectDefaultCalibrator,
  detectDefaultRefGenes,
  parseQpcrFile,
  QpcrDataset,
  QuantMethod,
} from './qpcrEngine';
import { buildMiqeMethodsText, buildQpcrCodeExport } from './codegen';

// ── Color Utilities for Sequential Cq Heatmap (Palette-Harmonized, No Gradients) ──

function hexToRgb(hex: string): [number, number, number] {
  const clean = hex.trim().replace('#', '');
  const full = clean.length === 3 ? clean.split('').map((c) => c + c).join('') : clean.slice(0, 6);
  const num = parseInt(full, 16);
  if (Number.isNaN(num)) return [60, 84, 136];
  return [(num >> 16) & 255, (num >> 8) & 255, num & 255];
}

function rgbToHex(r: number, g: number, b: number): string {
  const clamp = (v: number) => Math.max(0, Math.min(255, Math.round(v)));
  return (
    '#' +
    [clamp(r), clamp(g), clamp(b)]
      .map((v) => v.toString(16).padStart(2, '0'))
      .join('')
      .toUpperCase()
  );
}

/** Smooth 3-stop sequential interpolation: low Cq (dark navy) -> mid Cq (sky blue) -> high Cq (pale ice) */
function sequentialCqColor(cq: number, minCq: number, maxCq: number, darkHex: string, midHex: string): string {
  const t = Math.max(0, Math.min(1, (cq - minCq) / Math.max(1, maxCq - minCq)));
  const c0 = hexToRgb(darkHex);
  const c1 = hexToRgb(midHex);
  const c2: [number, number, number] = [242, 246, 250];
  if (t <= 0.5) {
    const u = t * 2;
    return rgbToHex(c0[0] + (c1[0] - c0[0]) * u, c0[1] + (c1[1] - c0[1]) * u, c0[2] + (c1[2] - c0[2]) * u);
  }
  const u = (t - 0.5) * 2;
  return rgbToHex(c1[0] + (c2[0] - c1[0]) * u, c1[1] + (c2[1] - c1[1]) * u, c1[2] + (c2[2] - c1[2]) * u);
}

function isDarkHex(hex: string): boolean {
  const [r, g, b] = hexToRgb(hex);
  const lum = (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255;
  return lum < 0.54;
}

/** Generate clean human-readable axis ticks covering [minVal, maxVal] */
function niceTicks(minVal: number, maxVal: number, targetCount = 5): number[] {
  if (!Number.isFinite(minVal) || !Number.isFinite(maxVal) || maxVal <= minVal) return [0, 1];
  const span = maxVal - minVal;
  const rawStep = span / Math.max(1, targetCount - 1);
  const mag = Math.pow(10, Math.floor(Math.log10(rawStep)));
  const norm = rawStep / mag;
  const step = (norm <= 1.2 ? 1 : norm <= 2.5 ? 2 : norm <= 5 ? 5 : 10) * mag;
  const start = Math.ceil(minVal / step - 1e-9) * step;
  const ticks: number[] = [];
  for (let v = start; v <= maxVal + step * 1e-6; v += step) {
    ticks.push(Number(v.toFixed(6)));
  }
  return ticks.length >= 2 ? ticks : [minVal, maxVal];
}

// ── Main Studio Component ────────────────────────────────────────────────────

export const QpcrMapStudio: React.FC<StudioProps> = ({
  config,
  styleState,
  onUpdateStyle,
  externalFile,
}) => {
  const svgRef = useRef<SVGSVGElement | null>(null);
  const labels = useFigureLabels('qpcrmap');

  const demoDataset = useMemo(() => createDemoQpcrDataset(), []);
  const [customDataset, setCustomDataset] = useState<QpcrDataset | null>(null);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [uploadNotice, setUploadNotice] = useState<string | null>(null);

  // Persistent analysis settings (storage key namespace: 'qpcrmap')
  const [method, setMethod] = usePersistentState<QuantMethod>('qpcrmap.method', 'livak');
  const [yScale, setYScale] = usePersistentState<'linear' | 'log2'>('qpcrmap.yScale', 'linear');
  const [outlierThreshold, setOutlierThreshold] = usePersistentState<number>('qpcrmap.outlierThreshold', 0.5);
  const [lateCqThreshold, setLateCqThreshold] = usePersistentState<number>('qpcrmap.lateCqThreshold', 35);
  const [showPlateHeatmap, setShowPlateHeatmap] = usePersistentState<boolean>('qpcrmap.showPlateHeatmap', true);
  const [ampLogScale, setAmpLogScale] = usePersistentState<boolean>('qpcrmap.ampLogScale', false);
  const [showSigBrackets, setShowSigBrackets] = usePersistentState<boolean>('qpcrmap.showSigBrackets', true);
  const [refGenes, setRefGenes] = usePersistentState<string[]>('qpcrmap.refGenes', ['ACTB', 'GAPDH']);
  const [calibrator, setCalibrator] = usePersistentState<string>('qpcrmap.calibrator', 'Control');
  const [customEfficiencies, setCustomEfficiencies] = usePersistentState<Record<string, number>>(
    'qpcrmap.customEfficiencies',
    {},
  );
  const [thresholdOverride, setThresholdOverride] = useState<number | null>(null);

  const dataset = customDataset ?? demoDataset;

  const handleFiles = useCallback(
    async (files: File[]) => {
      if (!files.length) return;
      setUploadError(null);
      setUploadNotice(null);
      try {
        let nextBase: QpcrDataset | null = null;
        let nextAmp = null as QpcrDataset['amplification'];
        let nextMelt = null as QpcrDataset['melt'];
        const notes: string[] = [];

        for (const file of files) {
          const text = await file.text();
          const parsed = parseQpcrFile(text, file.name);
          notes.push(...parsed.notes);
          if (parsed.kind === 'cq') {
            nextBase = {
              name: file.name.replace(/\.[^.]+$/, ''),
              sourceFormat: parsed.format,
              instrument: parsed.instrument,
              wells: parsed.wells,
              amplification: null,
              melt: null,
              parseNotes: parsed.notes,
            };
          } else if (parsed.kind === 'amplification') {
            nextAmp = parsed.amplification;
          } else if (parsed.kind === 'melt') {
            nextMelt = parsed.melt;
          }
        }

        if (nextBase) {
          const merged: QpcrDataset = {
            ...nextBase,
            amplification: nextAmp,
            melt: nextMelt,
            parseNotes: notes,
          };
          setCustomDataset(merged);
          setThresholdOverride(null);
          const unkTargets = Array.from(new Set(merged.wells.filter((w) => w.task === 'Unknown').map((w) => w.target)));
          const unkConds = Array.from(new Set(merged.wells.filter((w) => w.task === 'Unknown').map((w) => w.condition)));
          setRefGenes(detectDefaultRefGenes(unkTargets));
          setCalibrator(detectDefaultCalibrator(unkConds));
          setUploadNotice(notes.join(' · '));
        } else if (nextAmp && !customDataset) {
          const derived = buildDatasetFromAmplification(nextAmp, files[0].name, notes);
          if (nextMelt) derived.melt = nextMelt;
          setCustomDataset(derived);
          setThresholdOverride(null);
          setUploadNotice(notes.join(' · '));
        } else if (nextAmp || nextMelt) {
          const active = customDataset ?? demoDataset;
          setCustomDataset({
            ...active,
            amplification: nextAmp ?? active.amplification,
            melt: nextMelt ?? active.melt,
            parseNotes: [...active.parseNotes, ...notes],
          });
          if (nextAmp) setThresholdOverride(null);
          setUploadNotice(`Attached ${notes.join(' · ')}`);
        }
      } catch (err) {
        setUploadError(err instanceof Error ? err.message : 'Unable to parse qPCR file.');
      }
    },
    [customDataset, demoDataset, setCalibrator, setRefGenes],
  );

  useEffect(() => {
    if (externalFile) void handleFiles([externalFile]);
  }, [externalFile, handleFiles]);

  // Apply optional interactive threshold line to amplification display
  const activeThreshold = thresholdOverride ?? dataset.amplification?.threshold ?? 200;

  const handleRecalculateCqFromCurves = useCallback(() => {
    if (!dataset.amplification) return;
    const amp = dataset.amplification;
    const updatedWells = dataset.wells.map((w) => {
      const trace = amp.traces[w.well];
      if (!trace) return w;
      const cq = callCqFromTrace(amp.cycles, trace, activeThreshold);
      return { ...w, cq: cq !== null ? Number(cq.toFixed(2)) : null };
    });
    setCustomDataset({
      ...dataset,
      wells: updatedWells,
      amplification: { ...amp, threshold: activeThreshold },
      parseNotes: [...dataset.parseNotes, `Re-called Cq at threshold ${activeThreshold} ${amp.unit}.`],
    });
    setUploadNotice(`Re-called Cq from amplification curves at ${activeThreshold} ${amp.unit}.`);
  }, [activeThreshold, dataset]);

  const analysis = useMemo(
    () =>
      analyzeQpcrDataset(dataset, {
        refGenes,
        calibratorCondition: calibrator,
        method,
        outlierThreshold,
        lateCqThreshold,
        customEfficiencies,
      }),
    [dataset, refGenes, calibrator, method, outlierThreshold, lateCqThreshold, customEfficiencies],
  );

  const toggleRefGene = (gene: string) => {
    setRefGenes((prev) => {
      const validPrev = prev.filter((g) => analysis.allTargets.includes(g));
      if (validPrev.includes(gene)) {
        if (validPrev.length <= 1) return validPrev; // keep at least 1 reference gene
        return validPrev.filter((g) => g !== gene);
      }
      return [...validPrev, gene];
    });
  };

  // Consistent color maps across all panels
  const C = config.colors;
  const J = config.journal;
  const W = config.widthPt;
  const hs = config.heightScale;
  const wide = W >= 360;

  // Typography clamped to >= 5 pt (Nature_Figure_SKILL.md §23)
  const fsTick = Math.max(5, J.tickLabelPt);
  const fsLeg = Math.max(5, J.legendPt);
  const fsAnn = Math.max(5, J.annotationPt);
  const fsAxis = Math.max(5.5, J.axisTitlePt);

  // Condition colors: Calibrator = navy (neutral reference), Treated = red (treatment effect), others = teal/blue/orange
  const conditionColorMap = useMemo(() => {
    const ordered = [
      analysis.options.calibratorCondition,
      ...analysis.allConditions.filter((c) => c !== analysis.options.calibratorCondition),
    ];
    const palette = [C.navy, C.red, C.teal, C.blue, C.orange];
    const mp: Record<string, string> = {};
    ordered.forEach((c, i) => {
      mp[c] = palette[i % palette.length];
    });
    return mp;
  }, [analysis.allConditions, analysis.options.calibratorCondition, C]);

  // Target gene colors (consistent across Panels c & d)
  const targetColorMap = useMemo(() => {
    const palette = [C.navy, C.teal, C.blue, C.red, C.orange];
    const mp: Record<string, string> = {};
    analysis.allTargets.forEach((t, i) => {
      mp[t] = palette[i % palette.length];
    });
    return mp;
  }, [analysis.allTargets, C]);

  // ── Publication Texts, CSV & Code Export ──────────────────────────────────

  const methodsText = useMemo(
    () => buildMiqeMethodsText(dataset, analysis, yScale),
    [dataset, analysis, yScale],
  );

  const codeExport = useMemo(
    () =>
      buildQpcrCodeExport({
        dataset,
        analysis,
        yScale,
        ampLogScale,
        showPlateHeatmap,
      }),
    [dataset, analysis, yScale, ampLogScale, showPlateHeatmap],
  );

  const csvExport = useMemo(() => {
    const headers = [
      'Target',
      'Condition',
      'Sample',
      'BioRep',
      'Target_Cq',
      'Ref_Composite_Cq',
      'dCt',
      'ddCt',
      'Livak_2_neg_ddCt',
      'Pfaffl_NRQ',
      'Active_RelExpr',
      'Log2_RelExpr',
      'Efficiency_Pct',
      'Welch_p_raw',
      'Holm_p_adj',
      'Tech_Used',
      'Tech_Outliers',
    ];
    const rows: (string | number)[][] = [];
    for (const tr of analysis.targetResults) {
      for (const cond of analysis.allConditions) {
        const grp = tr.byCondition[cond];
        if (!grp) continue;
        const comp = tr.comparisons.find((c) => c.conditionA === cond);
        for (const rep of grp.replicates) {
          rows.push([
            tr.target,
            cond,
            rep.sample,
            rep.bioRep,
            rep.targetCq.toFixed(3),
            rep.refCompositeCq.toFixed(3),
            rep.dCt.toFixed(4),
            rep.ddCt.toFixed(4),
            rep.livakFoldChange.toFixed(4),
            Number.isFinite(rep.pfafflRatio) ? rep.pfafflRatio.toFixed(4) : '',
            rep.relativeExpression.toFixed(4),
            rep.log2Expression.toFixed(4),
            (tr.efficiency * 100).toFixed(1),
            comp && Number.isFinite(comp.pRaw) ? comp.pRaw.toExponential(3) : '',
            comp && Number.isFinite(comp.pAdjusted) ? comp.pAdjusted.toExponential(3) : '',
            rep.nTechUsed,
            rep.nTechOutliers,
          ]);
        }
      }
    }
    return {
      headers,
      rows,
      filename: `qPCRMap_${analysis.options.method}_results.csv`,
    };
  }, [analysis]);

  // Default panel & axis labels (all editable inline + in Palette & Legend tab)
  const activeStdCurve = analysis.standardCurves[0] ?? null;
  const exprYDefault =
    yScale === 'log2'
      ? `log₂(Rel. expr. vs ${analysis.options.calibratorCondition})`
      : `Rel. expression (${method === 'pfaffl' ? 'Pfaffl NRQ' : '2⁻ΔΔCq'})`;
  const ampYDefault = ampLogScale
    ? `log₁₀(${dataset.amplification?.unit ?? 'RFU'})`
    : `Fluorescence (${dataset.amplification?.unit ?? 'RFU'})`;

  const p0Default = `Relative expression (${method === 'pfaffl' ? 'Pfaffl' : 'Livak'} · ref: ${analysis.refGenesUsed.join('+')})`;
  const p1Default = activeStdCurve
    ? `Standard curve (${activeStdCurve.target} · E = ${(activeStdCurve.efficiency * 100).toFixed(1)}%)`
    : 'Standard curve (efficiency)';
  const p2Default = `Amplification curves (threshold = ${activeThreshold} ${dataset.amplification?.unit ?? 'RFU'})`;
  const p3Default =
    analysis.primerDimerWells.length > 0
      ? `Melt derivative (−dF/dT · ${analysis.primerDimerWells.length} primer-dimer flag)`
      : 'Melt curve derivative (−dF/dT)';
  const p4Default = '96-well plate Cq heatmap & QC flags';

  const editableFields: EditableFieldDef[] = useMemo(() => {
    const fields: EditableFieldDef[] = [
      ...analysis.allConditions.map((c) => ({
        key: `qpcr_cond_${c}`,
        label: `Condition Legend (${c})`,
        group: 'Legend' as const,
        defaultValue: c,
      })),
      ...analysis.allTargets.map((g) => ({
        key: `qpcr_gene_${g}`,
        label: `Gene Legend (${g})`,
        group: 'Legend' as const,
        defaultValue: g,
      })),
      { key: 'qpcr_expr_x', label: 'Expression X-Axis', group: 'Axes', defaultValue: 'Target gene' },
      { key: 'qpcr_expr_y', label: 'Expression Y-Axis', group: 'Axes', defaultValue: exprYDefault },
      { key: 'qpcr_std_x', label: 'Std Curve X-Axis', group: 'Axes', defaultValue: 'log₁₀(Quantity)' },
      { key: 'qpcr_std_y', label: 'Std Curve Y-Axis', group: 'Axes', defaultValue: 'Cq' },
      { key: 'qpcr_amp_x', label: 'Amplification X-Axis', group: 'Axes', defaultValue: 'Cycle' },
      { key: 'qpcr_amp_y', label: 'Amplification Y-Axis', group: 'Axes', defaultValue: ampYDefault },
      { key: 'qpcr_melt_x', label: 'Melt X-Axis', group: 'Axes', defaultValue: 'Temperature (°C)' },
      { key: 'qpcr_melt_y', label: 'Melt Y-Axis', group: 'Axes', defaultValue: '−dF/dT' },
      { key: 'qpcr_p0', label: 'Panel a Subtitle', group: 'Panels', defaultValue: p0Default },
      { key: 'qpcr_p1', label: 'Panel b Subtitle', group: 'Panels', defaultValue: p1Default },
      { key: 'qpcr_p2', label: 'Panel c Subtitle', group: 'Panels', defaultValue: p2Default },
      { key: 'qpcr_p3', label: 'Panel d Subtitle', group: 'Panels', defaultValue: p3Default },
    ];
    if (showPlateHeatmap) {
      fields.push({ key: 'qpcr_p4', label: 'Panel e Subtitle', group: 'Panels', defaultValue: p4Default });
    }
    return fields;
  }, [
    analysis.allConditions,
    analysis.allTargets,
    exprYDefault,
    ampYDefault,
    p0Default,
    p1Default,
    p2Default,
    p3Default,
    p4Default,
    showPlateHeatmap,
  ]);

  // ── Responsive Multi-Panel SVG Geometry (Points, scaled by heightScale) ───
  const pad = 11;
  const colGap = 14;
  const rowGap = wide ? 14 : 11;

  const row1PlotH = Math.round((wide ? 112 : 70) * hs);
  const row2PlotH = Math.round((wide ? 102 : 64) * hs);
  const platePlotH = Math.round((wide ? 88 : 64) * hs);

  const headerH = 17;
  const xAxisFooterH = 26;
  const row1TotalH = headerH + row1PlotH + xAxisFooterH;
  const row2TotalH = headerH + row2PlotH + xAxisFooterH;
  const plateTotalH = headerH + platePlotH + 22;

  const totalH = wide
    ? pad + row1TotalH + rowGap + row2TotalH + (showPlateHeatmap ? rowGap + plateTotalH : 0) + pad
    : pad +
      row1TotalH +
      rowGap +
      row1TotalH +
      rowGap +
      row2TotalH +
      rowGap +
      row2TotalH +
      (showPlateHeatmap ? rowGap + plateTotalH : 0) +
      pad;

  // Panel origins
  const innerW = W - pad * 2;
  const pAW = wide ? (innerW - colGap) * 0.55 : innerW;
  const pBW = wide ? (innerW - colGap) * 0.45 : innerW;
  const pCW = wide ? (innerW - colGap) * 0.50 : innerW;
  const pDW = wide ? (innerW - colGap) * 0.50 : innerW;

  const pAX = pad;
  const pAY = pad;
  const pBX = wide ? pad + pAW + colGap : pad;
  const pBY = wide ? pad : pAY + row1TotalH + rowGap;

  const pCX = pad;
  const pCY = wide ? pAY + row1TotalH + rowGap : pBY + row1TotalH + rowGap;
  const pDX = wide ? pad + pCW + colGap : pad;
  const pDY = wide ? pCY : pCY + row2TotalH + rowGap;

  const pEX = pad;
  const pEY = (wide ? pCY : pDY) + row2TotalH + rowGap;
  const pEW = innerW;

  // ── Inspector Sidebar Controls ────────────────────────────────────────────

  const unknownTargets = useMemo(
    () => Array.from(new Set(dataset.wells.filter((w) => w.task === 'Unknown').map((w) => w.target))),
    [dataset],
  );

  const ampMaxFluorescence = useMemo(() => {
    if (!dataset.amplification) return 2600;
    const vals = Object.values(dataset.amplification.traces).flat().filter(Number.isFinite);
    return vals.length > 0 ? Math.max(...vals) : 2600;
  }, [dataset.amplification]);

  const analysisControls = (
    <div>
      <InspectorSection
        title="Data Import"
        right={
          customDataset ? (
            <button
              type="button"
              onClick={() => {
                setCustomDataset(null);
                setThresholdOverride(null);
                setUploadError(null);
                setUploadNotice(null);
                setRefGenes(['ACTB', 'GAPDH']);
                setCalibrator('Control');
              }}
              className="inline-flex items-center gap-1 text-[11px] font-medium text-[var(--accent)] hover:underline cursor-pointer"
            >
              <RotateCcw className="w-3 h-3" />
              Demo
            </button>
          ) : (
            <span className="text-[10.5px] font-mono text-[var(--text-tertiary)]">96-well demo</span>
          )
        }
      >
        <MagneticDropZone
          compact
          accept=".csv,.tsv,.txt"
          title="Drop CFX, QuantStudio, or Cq CSV"
          subtitle="Supports Cq tables, amplification & melt curves"
          formats={['CFX CSV', 'QuantStudio TXT', 'Amp / Melt']}
          onFiles={handleFiles}
          multiple
        />
        {uploadError && (
          <p className="text-[11.5px] text-[var(--status-err)] bg-[var(--status-err-soft)] px-2.5 py-1.5 rounded-[6px] m-0">
            {uploadError}
          </p>
        )}
        {uploadNotice && !uploadError && (
          <p className="text-[11px] text-[var(--status-ok)] bg-[var(--status-ok-soft)] px-2.5 py-1.5 rounded-[6px] m-0">
            {uploadNotice}
          </p>
        )}
      </InspectorSection>

      <InspectorSection title="Quantification Model">
        <div className="space-y-2">
          <div className="space-y-1">
            <span className="text-[11.5px] text-[var(--text-secondary)]">Normalization equation</span>
            <SegmentedControl<QuantMethod>
              layoutGroup="qpcr-method"
              fullWidth
              value={method}
              onChange={setMethod}
              options={[
                { value: 'livak', label: 'Livak 2⁻ΔΔCq' },
                { value: 'pfaffl', label: 'Pfaffl (Eff.)' },
              ]}
            />
          </div>

          <div className="space-y-1">
            <span className="text-[11.5px] text-[var(--text-secondary)]">Expression axis scale</span>
            <SegmentedControl<'linear' | 'log2'>
              layoutGroup="qpcr-yscale"
              fullWidth
              value={yScale}
              onChange={setYScale}
              options={[
                { value: 'linear', label: 'Linear FC' },
                { value: 'log2', label: 'log₂ FC' },
              ]}
            />
          </div>

          <div className="space-y-1">
            <div className="flex items-center justify-between text-[11.5px]">
              <span className="text-[var(--text-secondary)]">Reference genes</span>
              <span className="text-[10.5px] text-[var(--text-tertiary)]">
                {analysis.refGenesUsed.length > 1 ? 'Vandesompele geomean' : 'Single ref'}
              </span>
            </div>
            <div className="flex flex-wrap gap-1">
              {unknownTargets.map((g) => {
                const isRef = analysis.refGenesUsed.includes(g);
                return (
                  <button
                    key={g}
                    type="button"
                    onClick={() => toggleRefGene(g)}
                    className={[
                      'px-2 py-0.5 rounded-[6px] text-[11px] font-medium border transition-colors cursor-pointer',
                      isRef
                        ? 'bg-[var(--accent)] text-white border-transparent'
                        : 'bg-[var(--bg-surface)] text-[var(--text-secondary)] border-[var(--border-hairline)] hover:text-[var(--text-primary)]',
                    ].join(' ')}
                  >
                    {g}
                  </button>
                );
              })}
            </div>
          </div>

          <label className="block space-y-1">
            <span className="text-[11.5px] text-[var(--text-secondary)]">Calibrator group (FC = 1.0)</span>
            <select
              value={analysis.options.calibratorCondition}
              onChange={(e) => setCalibrator(e.target.value)}
              className="wet-select w-full h-8 rounded-[7px] bg-[var(--bg-surface)] border border-[var(--border-medium)] px-2.5 text-[12px] text-[var(--text-primary)] cursor-pointer"
            >
              {analysis.allConditions.map((c) => (
                <option key={c} value={c}>
                  {c}
                </option>
              ))}
            </select>
          </label>

          {method === 'pfaffl' && (
            <div className="rounded-[8px] bg-[var(--bg-surface)] border border-[var(--border-hairline)] p-2 space-y-1.5">
              <div className="flex items-center justify-between text-[11px]">
                <span className="font-medium text-[var(--text-primary)]">Target efficiencies (Pfaffl)</span>
                {Object.keys(customEfficiencies).length > 0 && (
                  <button
                    type="button"
                    onClick={() => setCustomEfficiencies({})}
                    className="text-[10.5px] text-[var(--accent)] hover:underline cursor-pointer"
                  >
                    Reset
                  </button>
                )}
              </div>
              {unknownTargets.map((g) => {
                const sc = analysis.standardCurves.find((s) => s.target === g);
                const curEff = customEfficiencies[g] ?? (sc ? sc.efficiency : 1.0);
                const srcTag =
                  g in customEfficiencies ? 'custom' : sc ? 'std curve' : '100% assumed';
                return (
                  <div key={g} className="flex items-center justify-between gap-2 text-[11px]">
                    <span className="font-medium text-[var(--text-primary)] truncate">
                      {g} <span className="text-[10px] text-[var(--text-tertiary)]">({srcTag})</span>
                    </span>
                    <div className="flex items-center gap-1 shrink-0">
                      <input
                        type="number"
                        min={60}
                        max={140}
                        step={0.5}
                        value={Number((curEff * 100).toFixed(1))}
                        onChange={(e) => {
                          const v = parseFloat(e.target.value);
                          if (Number.isFinite(v) && v >= 50 && v <= 150) {
                            setCustomEfficiencies((prev) => ({ ...prev, [g]: v / 100 }));
                          }
                        }}
                        className="w-16 h-6 px-1.5 rounded-[5px] text-right font-mono text-[11px] bg-[var(--bg-subtle)] border border-[var(--border-hairline)] text-[var(--text-primary)]"
                      />
                      <span className="text-[10.5px] text-[var(--text-tertiary)]">%</span>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </InspectorSection>

      <InspectorSection title="QC Thresholds & Panels">
        <div className="space-y-2.5">
          <SliderControl
            label="Tech outlier |Cq − med|"
            value={outlierThreshold}
            min={0.2}
            max={1.5}
            step={0.05}
            displayValue={`${outlierThreshold.toFixed(2)} Cq`}
            onChange={setOutlierThreshold}
          />
          <SliderControl
            label="Late amplification flag"
            value={lateCqThreshold}
            min={32}
            max={38}
            step={0.5}
            displayValue={`Cq > ${lateCqThreshold.toFixed(1)}`}
            onChange={setLateCqThreshold}
          />
          {dataset.amplification && (
            <div className="space-y-1">
              <SliderControl
                label={`Amp threshold (${dataset.amplification.unit})`}
                value={activeThreshold}
                min={Number((ampMaxFluorescence * 0.02).toPrecision(2))}
                max={Number((ampMaxFluorescence * 0.4).toPrecision(2))}
                step={ampMaxFluorescence > 50 ? 10 : 0.02}
                displayValue={ampMaxFluorescence > 50 ? String(Math.round(activeThreshold)) : activeThreshold.toFixed(2)}
                onChange={(v) => setThresholdOverride(v)}
              />
              {thresholdOverride !== null && Math.abs(thresholdOverride - dataset.amplification.threshold) > 1e-6 && (
                <button
                  type="button"
                  onClick={handleRecalculateCqFromCurves}
                  className="w-full py-1 px-2 rounded-[6px] text-[11px] font-medium bg-[var(--accent-soft)] text-[var(--accent)] hover:opacity-90 cursor-pointer"
                >
                  Re-call Cq from threshold line
                </button>
              )}
            </div>
          )}

          <div className="space-y-1.5 pt-1">
            <label className="flex items-center justify-between text-[12px] cursor-pointer">
              <span className="text-[var(--text-secondary)]">96-well plate Cq heatmap (panel e)</span>
              <input
                type="checkbox"
                checked={showPlateHeatmap}
                onChange={(e) => setShowPlateHeatmap(e.target.checked)}
                className="accent-[var(--accent)] w-4 h-4 rounded cursor-pointer"
              />
            </label>
            <label className="flex items-center justify-between text-[12px] cursor-pointer">
              <span className="text-[var(--text-secondary)]">Significance brackets (Holm P)</span>
              <input
                type="checkbox"
                checked={showSigBrackets}
                onChange={(e) => setShowSigBrackets(e.target.checked)}
                className="accent-[var(--accent)] w-4 h-4 rounded cursor-pointer"
              />
            </label>
            <label className="flex items-center justify-between text-[12px] cursor-pointer">
              <span className="text-[var(--text-secondary)]">Log₁₀ amplification axis</span>
              <input
                type="checkbox"
                checked={ampLogScale}
                onChange={(e) => setAmpLogScale(e.target.checked)}
                className="accent-[var(--accent)] w-4 h-4 rounded cursor-pointer"
              />
            </label>
          </div>
        </div>
      </InspectorSection>

      <InspectorSection title="Expression & Efficiency Metrics">
        <div className="divide-y divide-[var(--border-hairline)]">
          {analysis.targetResults.map((tr) => {
            const comp = tr.comparisons[0];
            if (!comp) return null;
            const accent = comp.pAdjusted < 0.05 ? (comp.log2FoldChange >= 0 ? C.teal : C.red) : undefined;
            const anovaSuffix = tr.anova ? ` · ANOVA ${formatP(tr.anovaPAdjusted ?? tr.anova.p)}` : '';
            return (
              <MetricRow
                key={tr.target}
                label={`${tr.target} (${comp.conditionA})`}
                value={`${comp.foldChangeRatio.toFixed(2)}× · ${comp.pFormatted}${anovaSuffix}`}
                accent={accent}
              />
            );
          })}
          {activeStdCurve && (
            <>
              <MetricRow
                label={`Eff. (${activeStdCurve.target})`}
                value={`${(activeStdCurve.efficiency * 100).toFixed(1)}% (R²=${activeStdCurve.fit.r2.toFixed(4)})`}
                accent={activeStdCurve.miqePass ? C.teal : C.red}
              />
              {Number.isFinite(activeStdCurve.efficiencyCi95[0]) && (
                <MetricRow
                  label="Eff. 95% CI"
                  value={`${(activeStdCurve.efficiencyCi95[0] * 100).toFixed(1)}–${(activeStdCurve.efficiencyCi95[1] * 100).toFixed(1)}%`}
                />
              )}
            </>
          )}
          {analysis.vandesompeleRefStabilitySd !== null && (
            <MetricRow
              label="Ref stability SD"
              value={`${analysis.vandesompeleRefStabilitySd.toFixed(3)} Cq`}
            />
          )}
        </div>
      </InspectorSection>

      <InspectorSection title="MIQE QC Diagnostics">
        <div className="space-y-1.5">
          {analysis.warnings.map((w) => (
            <div
              key={w.id}
              className="flex items-start gap-2 px-2.5 py-2 rounded-[8px] bg-[var(--bg-surface)] border border-[var(--border-hairline)]"
            >
              {w.severity === 'pass' ? (
                <CheckCircle2 className="w-3.5 h-3.5 text-[var(--status-ok)] mt-0.5 shrink-0" />
              ) : w.severity === 'error' ? (
                <AlertCircle className="w-3.5 h-3.5 text-[var(--status-err)] mt-0.5 shrink-0" />
              ) : (
                <AlertTriangle className="w-3.5 h-3.5 text-[var(--status-warn)] mt-0.5 shrink-0" />
              )}
              <div className="min-w-0">
                <div className="text-[11.5px] font-medium text-[var(--text-primary)] leading-tight">{w.title}</div>
                <div className="text-[10.5px] text-[var(--text-secondary)] leading-snug mt-0.5">{w.detail}</div>
              </div>
            </div>
          ))}
        </div>
      </InspectorSection>
    </div>
  );

  // ── Render Publication Plate ──────────────────────────────────────────────

  return (
    <StudioWorkbench
      analysisControls={analysisControls}
      styleState={styleState}
      onUpdateStyle={onUpdateStyle}
      editableFields={editableFields}
      labels={labels}
    >
      <PublicationFrame
        svgRef={svgRef}
        config={config}
        onChangeCvdMode={(cvdMode) => onUpdateStyle({ cvdMode })}
        labels={labels}
        baseFilename={`qPCRMap_${method}`}
        title={`qPCRMap — ${dataset.name}`}
        studioName="qPCRMap"
        storageKey="qpcrmap.main"
        methodsText={methodsText}
        csvExport={csvExport}
        codeExport={codeExport}
      >
        <svg
          ref={svgRef}
          viewBox={`0 0 ${W} ${totalH}`}
          className="w-full h-auto block select-none"
          style={{ fontFamily: J.fontFamily }}
        >
          {!config.transparentBg && <rect data-bg="paper" x={0} y={0} width={W} height={totalH} fill="#FFFFFF" />}

          {/* ── PANEL a: Relative Expression (Bio-Replicates + Mean ± SD + Holm Brackets) ── */}
          {(() => {
            const ax = pAX + 30;
            const ay = pAY + headerH;
            const aw = Math.max(60, pAW - 36);
            const ah = row1PlotH;
            const targets = analysis.targetResults;
            const conds = [
              analysis.options.calibratorCondition,
              ...analysis.allConditions.filter((c) => c !== analysis.options.calibratorCondition),
            ];

            // Compute data Y bounds with clean headroom for significance brackets
            const allYVals: number[] = [0];
            if (yScale === 'linear') allYVals.push(1.2);
            for (const tr of targets) {
              for (const c of conds) {
                const s = tr.byCondition[c];
                if (!s) continue;
                const sum = yScale === 'log2' ? s.log2Summary : s.linearSummary;
                if (Number.isFinite(sum.mean)) {
                  const sd = Number.isFinite(sum.sd) ? sum.sd : 0;
                  allYVals.push(sum.mean + sd, sum.mean - sd);
                }
                for (const rep of s.replicates) {
                  const v = yScale === 'log2' ? rep.log2Expression : rep.relativeExpression;
                  if (Number.isFinite(v)) allYVals.push(v);
                }
              }
            }

            const rawMin = yScale === 'linear' ? 0 : Math.min(-1, ...allYVals);
            const rawMax = Math.max(yScale === 'linear' ? 2 : 1, ...allYVals);
            const span = Math.max(0.5, rawMax - rawMin);
            const yMin = yScale === 'linear' ? 0 : rawMin - span * 0.12;
            const yMax = rawMax + span * (showSigBrackets ? 0.28 : 0.14);
            const mapY = (v: number) => ay + ah - ((v - yMin) / (yMax - yMin)) * ah;
            const ticks = niceTicks(yMin, yMax, 5);
            const zeroY = mapY(0);

            const nTargets = Math.max(1, targets.length);
            const groupSlotW = aw / nTargets;
            const innerGroupW = groupSlotW * 0.76;
            const nConds = Math.max(1, conds.length);
            const barSlotW = innerGroupW / nConds;
            const barW = Math.min(22, barSlotW * 0.72);

            return (
              <g>
                <text
                  data-panel-label="true"
                  x={pAX}
                  y={pAY + 9}
                  fontSize={J.panelLabelPt}
                  fontWeight="bold"
                  fill={C.charcoal}
                >
                  {formatPanelLabel(0, J)}
                </text>
                <text
                  x={pAX + 11}
                  y={pAY + 9}
                  fontSize={fsAnn}
                  fill={C.muted}
                  {...labels.bindSvgText('qpcr_p0', 'Panel a Subtitle', p0Default)}
                >
                  {labels.get('qpcr_p0', p0Default)}
                </text>

                {/* Subtle horizontal reference line at FC = 1 (linear) or 0 (log2) */}
                <line
                  x1={ax}
                  y1={mapY(yScale === 'linear' ? 1 : 0)}
                  x2={ax + aw}
                  y2={mapY(yScale === 'linear' ? 1 : 0)}
                  stroke={yScale === 'log2' ? C.charcoal : C.muted}
                  strokeWidth={yScale === 'log2' ? J.axisStrokePt * 0.8 : 0.55}
                  strokeDasharray={yScale === 'linear' ? '2.5,2' : undefined}
                />

                {/* Bars (Mean) + SD Error Bars + Bio-Replicate Points */}
                {targets.map((tr, tIdx) => {
                  const gxCenter = ax + (tIdx + 0.5) * groupSlotW;
                  const gxStart = gxCenter - innerGroupW / 2;

                  const barCenters: Record<string, number> = {};
                  const barTops: Record<string, number> = {};

                  const barsAndPoints = conds.map((cond, cIdx) => {
                    const summary = tr.byCondition[cond];
                    const cx = gxStart + (cIdx + 0.5) * barSlotW;
                    barCenters[cond] = cx;
                    if (!summary || summary.nBio === 0) return null;

                    const statSum = yScale === 'log2' ? summary.log2Summary : summary.linearSummary;
                    const mean = statSum.mean;
                    const sd = Number.isFinite(statSum.sd) ? statSum.sd : 0;
                    const col = conditionColorMap[cond] ?? C.blue;

                    const yMean = mapY(mean);
                    const yTop = Math.min(zeroY, yMean);
                    const barH = Math.abs(zeroY - yMean);

                    const repVals = summary.replicates
                      .map((r) => (yScale === 'log2' ? r.log2Expression : r.relativeExpression))
                      .filter(Number.isFinite);
                    const highestVal = Math.max(mean + sd, ...repVals, yScale === 'log2' ? 0 : 0);
                    barTops[cond] = mapY(highestVal);

                    const errHiY = mapY(mean + sd);
                    const errLoY = mapY(yScale === 'linear' ? Math.max(0, mean - sd) : mean - sd);

                    return (
                      <g key={`${tr.target}-${cond}`}>
                        {/* Flat bar */}
                        <rect
                          x={cx - barW / 2}
                          y={yTop}
                          width={barW}
                          height={Math.max(0.6, barH)}
                          fill={col}
                          fillOpacity={0.22}
                          stroke={col}
                          strokeWidth={0.75 * config.lineScale}
                        />
                        {/* SD error bar */}
                        {sd > 0 && (
                          <g>
                            <line
                              x1={cx}
                              y1={errHiY}
                              x2={cx}
                              y2={errLoY}
                              stroke={C.charcoal}
                              strokeWidth={0.65 * config.lineScale}
                            />
                            <line
                              x1={cx - Math.min(3, barW * 0.28)}
                              y1={errHiY}
                              x2={cx + Math.min(3, barW * 0.28)}
                              y2={errHiY}
                              stroke={C.charcoal}
                              strokeWidth={0.65 * config.lineScale}
                            />
                            <line
                              x1={cx - Math.min(3, barW * 0.28)}
                              y1={errLoY}
                              x2={cx + Math.min(3, barW * 0.28)}
                              y2={errLoY}
                              stroke={C.charcoal}
                              strokeWidth={0.65 * config.lineScale}
                            />
                          </g>
                        )}
                        {/* Individual biological-replicate points with deterministic jitter */}
                        {summary.replicates.map((rep, rIdx) => {
                          const val = yScale === 'log2' ? rep.log2Expression : rep.relativeExpression;
                          if (!Number.isFinite(val)) return null;
                          const spread = Math.min(barW * 0.34, 4.2);
                          const frac =
                            summary.replicates.length <= 1
                              ? 0
                              : (rIdx / (summary.replicates.length - 1)) * 2 - 1;
                          const px = cx + frac * spread;
                          const py = mapY(val);
                          return (
                            <circle
                              key={rep.sample}
                              cx={px}
                              cy={py}
                              r={2.05}
                              fill={col}
                              stroke="#FFFFFF"
                              strokeWidth={0.5}
                            />
                          );
                        })}
                      </g>
                    );
                  });

                  // Significance brackets (Holm-adjusted Welch P strictly from ΔCq)
                  const brackets =
                    showSigBrackets &&
                    tr.comparisons.map((comp, compIdx) => {
                      const x1 = barCenters[comp.conditionB];
                      const x2 = barCenters[comp.conditionA];
                      if (x1 === undefined || x2 === undefined) return null;
                      const topA = barTops[comp.conditionA] ?? ay + 20;
                      const topB = barTops[comp.conditionB] ?? ay + 20;
                      const yBr = Math.max(ay + 9, Math.min(topA, topB) - 6 - compIdx * 10);
                      const tickLen = 2.6;
                      return (
                        <g key={`${tr.target}-sig-${comp.conditionA}`}>
                          <polyline
                            points={`${x1.toFixed(1)},${(yBr + tickLen).toFixed(1)} ${x1.toFixed(1)},${yBr.toFixed(1)} ${x2.toFixed(1)},${yBr.toFixed(1)} ${x2.toFixed(1)},${(yBr + tickLen).toFixed(1)}`}
                            fill="none"
                            stroke={C.charcoal}
                            strokeWidth={0.55 * config.lineScale}
                          />
                          <text
                            x={(x1 + x2) / 2}
                            y={yBr - 2}
                            textAnchor="middle"
                            fontSize={fsTick}
                            fontWeight={comp.pAdjusted < 0.05 ? 'bold' : 'normal'}
                            fill={comp.pAdjusted < 0.05 ? C.charcoal : C.muted}
                          >
                            {comp.pFormatted}
                          </text>
                        </g>
                      );
                    });

                  return (
                    <g key={tr.target}>
                      {barsAndPoints}
                      {brackets}
                      {/* X-axis gene label (italicized per gene symbol convention or crisp upright) */}
                      <text
                        x={gxCenter}
                        y={ay + ah + 9.5}
                        textAnchor="middle"
                        fontSize={fsTick}
                        fontStyle="italic"
                        fill={C.charcoal}
                      >
                        {tr.target}
                      </text>
                    </g>
                  );
                })}

                {/* Compact Condition Legend in top-right of Panel a */}
                {conds.map((cond, idx) => {
                  const legStep = Math.min(46, Math.max(28, aw / Math.max(2, conds.length)));
                  const lx = ax + aw - (conds.length - idx) * legStep + 2;
                  const ly = ay + 5;
                  const col = conditionColorMap[cond] ?? C.navy;
                  return (
                    <g key={`leg-${cond}`}>
                      <rect
                        x={lx}
                        y={ly - 4}
                        width={5.5}
                        height={5.5}
                        fill={col}
                        fillOpacity={0.3}
                        stroke={col}
                        strokeWidth={0.7}
                      />
                      <text
                        x={lx + 8}
                        y={ly + 0.5}
                        fontSize={fsLeg}
                        fill={C.charcoal}
                        {...labels.bindSvgText(`qpcr_cond_${cond}`, `Condition Legend (${cond})`, cond)}
                      >
                        {labels.get(`qpcr_cond_${cond}`, cond)}
                      </text>
                    </g>
                  );
                })}

                {/* Open L-axes */}
                <line x1={ax} y1={ay} x2={ax} y2={ay + ah} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
                <line x1={ax} y1={ay + ah} x2={ax + aw} y2={ay + ah} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
                {ticks.map((tk) => {
                  const py = mapY(tk);
                  if (py < ay - 1 || py > ay + ah + 1) return null;
                  return (
                    <g key={`ea-yt-${tk}`}>
                      <line x1={ax - 2} y1={py} x2={ax} y2={py} stroke={C.charcoal} strokeWidth={J.axisStrokePt * 0.8} />
                      <text x={ax - 3.5} y={py + 1.8} textAnchor="end" fontSize={fsTick} fill={C.charcoal}>
                        {Math.abs(tk) < 1e-9 ? '0' : Number.isInteger(tk) ? tk : tk.toFixed(1)}
                      </text>
                    </g>
                  );
                })}
                <text
                  x={ax + aw / 2}
                  y={ay + ah + 20}
                  textAnchor="middle"
                  fontSize={fsAxis}
                  fill={C.charcoal}
                  {...labels.bindSvgText('qpcr_expr_x', 'Expression X-Axis', 'Target gene')}
                >
                  {labels.get('qpcr_expr_x', 'Target gene')}
                </text>
                <text
                  x={pAX + 7}
                  y={ay + ah / 2}
                  textAnchor="middle"
                  fontSize={fsAxis}
                  fill={C.charcoal}
                  transform={`rotate(-90 ${pAX + 7} ${ay + ah / 2})`}
                  {...labels.bindSvgText('qpcr_expr_y', 'Expression Y-Axis', exprYDefault)}
                >
                  {labels.get('qpcr_expr_y', exprYDefault)}
                </text>
              </g>
            );
          })()}

          {/* ── PANEL b: Standard Curve (Cq vs log10(Quantity) + OLS + 95% Band) ── */}
          {(() => {
            const bx = pBX + 28;
            const by = pBY + headerH;
            const bw = Math.max(60, pBW - 34);
            const bh = row1PlotH;

            if (!activeStdCurve) {
              return (
                <g>
                  <text
                    data-panel-label="true"
                    x={pBX}
                    y={pBY + 9}
                    fontSize={J.panelLabelPt}
                    fontWeight="bold"
                    fill={C.charcoal}
                  >
                    {formatPanelLabel(1, J)}
                  </text>
                  <text
                    x={pBX + 11}
                    y={pBY + 9}
                    fontSize={fsAnn}
                    fill={C.muted}
                    {...labels.bindSvgText('qpcr_p1', 'Panel b Subtitle', p1Default)}
                  >
                    {labels.get('qpcr_p1', p1Default)}
                  </text>
                  <line x1={bx} y1={by} x2={bx} y2={by + bh} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
                  <line x1={bx} y1={by + bh} x2={bx + bw} y2={by + bh} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
                  <text x={bx + bw / 2} y={by + bh / 2} textAnchor="middle" fontSize={fsAnn} fill={C.muted}>
                    No Standard-task wells in loaded dataset
                  </text>
                </g>
              );
            }

            const pts = activeStdCurve.points;
            const fit = activeStdCurve.fit;
            const xMin = Math.floor(Math.min(...pts.map((p) => p.log10Quantity)) - 0.35);
            const xMax = Math.ceil(Math.max(...pts.map((p) => p.log10Quantity)) + 0.35);
            const yMin = Math.floor(Math.min(...pts.map((p) => p.cq)) - 2);
            const yMax = Math.ceil(Math.max(...pts.map((p) => p.cq)) + 2);
            const mapX = (x: number) => bx + ((x - xMin) / Math.max(1e-6, xMax - xMin)) * bw;
            const mapY = (y: number) => by + bh - ((y - yMin) / Math.max(1e-6, yMax - yMin)) * bh;

            const xTicks = niceTicks(xMin, xMax, 5);
            const yTicks = niceTicks(yMin, yMax, 5);

            // Compute OLS 95% confidence band for the fitted regression line
            const mx = pts.reduce((a, p) => a + p.log10Quantity, 0) / pts.length;
            const sxx = pts.reduce((a, p) => a + (p.log10Quantity - mx) ** 2, 0);
            const tHalfWidth = fit.slopeSe > 0 ? (fit.slopeCi95[1] - fit.slope) / fit.slopeSe : 0;
            const xGridStart = Math.min(...pts.map((p) => p.log10Quantity));
            const xGridEnd = Math.max(...pts.map((p) => p.log10Quantity));
            const upperPts: string[] = [];
            const lowerPts: string[] = [];
            for (let k = 0; k <= 24; k++) {
              const x = xGridStart + (k / 24) * (xGridEnd - xGridStart);
              const yhat = fit.intercept + fit.slope * x;
              const seMean = sxx > 0 ? fit.residualSd * Math.sqrt(1 / pts.length + ((x - mx) ** 2) / sxx) : 0;
              const delta = tHalfWidth * seMean;
              upperPts.push(`${mapX(x).toFixed(1)},${mapY(Math.min(yMax, yhat + delta)).toFixed(1)}`);
              lowerPts.unshift(`${mapX(x).toFixed(1)},${mapY(Math.max(yMin, yhat - delta)).toFixed(1)}`);
            }
            const bandPoly = [...upperPts, ...lowerPts].join(' ');

            const effPct = (activeStdCurve.efficiency * 100).toFixed(1);
            const ciText =
              Number.isFinite(activeStdCurve.efficiencyCi95[0]) && Number.isFinite(activeStdCurve.efficiencyCi95[1])
                ? ` (${(activeStdCurve.efficiencyCi95[0] * 100).toFixed(1)}–${(activeStdCurve.efficiencyCi95[1] * 100).toFixed(1)}%)`
                : '';

            return (
              <g>
                <text
                  data-panel-label="true"
                  x={pBX}
                  y={pBY + 9}
                  fontSize={J.panelLabelPt}
                  fontWeight="bold"
                  fill={C.charcoal}
                >
                  {formatPanelLabel(1, J)}
                </text>
                <text
                  x={pBX + 11}
                  y={pBY + 9}
                  fontSize={fsAnn}
                  fill={C.muted}
                  {...labels.bindSvgText('qpcr_p1', 'Panel b Subtitle', p1Default)}
                >
                  {labels.get('qpcr_p1', p1Default)}
                </text>

                {/* 95% OLS confidence band (flat vector polygon) */}
                <polygon points={bandPoly} fill={C.blue} fillOpacity={0.16} />

                {/* OLS fitted line */}
                <line
                  x1={mapX(xGridStart)}
                  y1={mapY(fit.intercept + fit.slope * xGridStart)}
                  x2={mapX(xGridEnd)}
                  y2={mapY(fit.intercept + fit.slope * xGridEnd)}
                  stroke={C.navy}
                  strokeWidth={J.dataStrokePt}
                />

                {/* Observed dilution points */}
                {pts.map((p) => (
                  <circle
                    key={p.well}
                    cx={mapX(p.log10Quantity)}
                    cy={mapY(p.cq)}
                    r={2.3}
                    fill={C.blue}
                    stroke={C.charcoal}
                    strokeWidth={0.5}
                  />
                ))}

                {/* Clean publication efficiency annotation (top-right open whitespace) */}
                <text
                  x={bx + bw - 2}
                  y={by + 10}
                  textAnchor="end"
                  fontSize={fsAnn}
                  fontWeight="bold"
                  fill={activeStdCurve.miqePass ? C.teal : C.red}
                >
                  E = {effPct}%{ciText}
                </text>
                <text x={bx + bw - 2} y={by + 18.5} textAnchor="end" fontSize={fsTick} fill={C.charcoal}>
                  Slope = {fit.slope.toFixed(2)} · R² = {fit.r2.toFixed(4)}
                </text>
                <text x={bx + bw - 2} y={by + 26.5} textAnchor="end" fontSize={fsTick} fill={C.muted}>
                  y = {fit.slope.toFixed(2)}x + {fit.intercept.toFixed(1)} (n = {fit.n})
                </text>

                {/* Open L-axes */}
                <line x1={bx} y1={by} x2={bx} y2={by + bh} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
                <line x1={bx} y1={by + bh} x2={bx + bw} y2={by + bh} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
                {xTicks.map((tk) => {
                  const px = mapX(tk);
                  if (px < bx - 1 || px > bx + bw + 1) return null;
                  return (
                    <g key={`sc-xt-${tk}`}>
                      <line x1={px} y1={by + bh} x2={px} y2={by + bh + 2} stroke={C.charcoal} strokeWidth={J.axisStrokePt * 0.8} />
                      <text x={px} y={by + bh + 9} textAnchor="middle" fontSize={fsTick} fill={C.charcoal}>
                        {Number.isInteger(tk) ? tk : tk.toFixed(1)}
                      </text>
                    </g>
                  );
                })}
                {yTicks.map((tk) => {
                  const py = mapY(tk);
                  if (py < by - 1 || py > by + bh + 1) return null;
                  return (
                    <g key={`sc-yt-${tk}`}>
                      <line x1={bx - 2} y1={py} x2={bx} y2={py} stroke={C.charcoal} strokeWidth={J.axisStrokePt * 0.8} />
                      <text x={bx - 3.5} y={py + 1.8} textAnchor="end" fontSize={fsTick} fill={C.charcoal}>
                        {Number.isInteger(tk) ? tk : tk.toFixed(1)}
                      </text>
                    </g>
                  );
                })}
                <text
                  x={bx + bw / 2}
                  y={by + bh + 20}
                  textAnchor="middle"
                  fontSize={fsAxis}
                  fill={C.charcoal}
                  {...labels.bindSvgText('qpcr_std_x', 'Std Curve X-Axis', 'log₁₀(Quantity)')}
                >
                  {labels.get('qpcr_std_x', 'log₁₀(Quantity)')}
                </text>
                <text
                  x={pBX + 7}
                  y={by + bh / 2}
                  textAnchor="middle"
                  fontSize={fsAxis}
                  fill={C.charcoal}
                  transform={`rotate(-90 ${pBX + 7} ${by + bh / 2})`}
                  {...labels.bindSvgText('qpcr_std_y', 'Std Curve Y-Axis', 'Cq')}
                >
                  {labels.get('qpcr_std_y', 'Cq')}
                </text>
              </g>
            );
          })()}

          {/* ── PANEL c: Amplification Curves with Threshold Line ── */}
          {(() => {
            const cx = pCX + 30;
            const cy = pCY + headerH;
            const cw = Math.max(60, pCW - 36);
            const ch = row2PlotH;
            const amp = dataset.amplification;

            if (!amp || amp.cycles.length < 2) {
              return (
                <g>
                  <text
                    data-panel-label="true"
                    x={pCX}
                    y={pCY + 9}
                    fontSize={J.panelLabelPt}
                    fontWeight="bold"
                    fill={C.charcoal}
                  >
                    {formatPanelLabel(2, J)}
                  </text>
                  <text
                    x={pCX + 11}
                    y={pCY + 9}
                    fontSize={fsAnn}
                    fill={C.muted}
                    {...labels.bindSvgText('qpcr_p2', 'Panel c Subtitle', p2Default)}
                  >
                    {labels.get('qpcr_p2', p2Default)}
                  </text>
                  <line x1={cx} y1={cy} x2={cx} y2={cy + ch} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
                  <line x1={cx} y1={cy + ch} x2={cx + cw} y2={cy + ch} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
                  <text x={cx + cw / 2} y={cy + ch / 2} textAnchor="middle" fontSize={fsAnn} fill={C.muted}>
                    Drop Amplification CSV (Cycle × Wells) to plot curves
                  </text>
                </g>
              );
            }

            const minCyc = Math.min(...amp.cycles);
            const maxCyc = Math.max(...amp.cycles);
            const wellLookup = new Map(dataset.wells.map((w) => [w.well, w]));
            const traceEntries = Object.entries(amp.traces);

            const allVals = traceEntries.flatMap(([, arr]) => arr).filter((v) => Number.isFinite(v) && v > 0);
            const maxF = Math.max(activeThreshold * 2, ...(allVals.length ? allVals : [1000])) * 1.06;
            const minLogF = Math.floor(Math.log10(Math.max(1e-3, activeThreshold * 0.08)));
            const maxLogF = Math.ceil(Math.log10(Math.max(10, maxF)));

            const mapX = (c: number) => cx + ((c - minCyc) / Math.max(1, maxCyc - minCyc)) * cw;
            const mapY = (v: number) => {
              if (ampLogScale) {
                const lv = Math.log10(Math.max(Math.pow(10, minLogF), v));
                const clamped = Math.max(minLogF, Math.min(maxLogF, lv));
                return cy + ch - ((clamped - minLogF) / Math.max(1e-6, maxLogF - minLogF)) * ch;
              }
              const clamped = Math.max(0, Math.min(maxF, v));
              return cy + ch - (clamped / maxF) * ch;
            };

            const xTicks = niceTicks(minCyc, maxCyc, 5);
            const yTicks = ampLogScale
              ? Array.from({ length: maxLogF - minLogF + 1 }, (_, i) => minLogF + i)
              : niceTicks(0, maxF, 4);

            // Render representative subset cleanly (all wells if <= 96, thin opacity so clusters stay legible)
            const step = traceEntries.length > 96 ? Math.ceil(traceEntries.length / 96) : 1;
            const thY = mapY(activeThreshold);

            return (
              <g>
                <text
                  data-panel-label="true"
                  x={pCX}
                  y={pCY + 9}
                  fontSize={J.panelLabelPt}
                  fontWeight="bold"
                  fill={C.charcoal}
                >
                  {formatPanelLabel(2, J)}
                </text>
                <text
                  x={pCX + 11}
                  y={pCY + 9}
                  fontSize={fsAnn}
                  fill={C.muted}
                  {...labels.bindSvgText('qpcr_p2', 'Panel c Subtitle', p2Default)}
                >
                  {labels.get('qpcr_p2', p2Default)}
                </text>

                {/* Late Cq vertical guide */}
                {lateCqThreshold >= minCyc && lateCqThreshold <= maxCyc && (
                  <g>
                    <line
                      x1={mapX(lateCqThreshold)}
                      y1={cy}
                      x2={mapX(lateCqThreshold)}
                      y2={cy + ch}
                      stroke={C.muted}
                      strokeWidth={0.5}
                      strokeDasharray="1.5,2"
                    />
                    <text x={mapX(lateCqThreshold) - 2} y={cy + 7} textAnchor="end" fontSize={5} fill={C.muted}>
                      Cq {lateCqThreshold}
                    </text>
                  </g>
                )}

                {/* Individual amplification traces */}
                {traceEntries
                  .filter((_, i) => i % step === 0)
                  .map(([wellId, vals]) => {
                    const meta = wellLookup.get(wellId);
                    const isNtc = meta?.task === 'NTC';
                    const isOutlier = analysis.flaggedOutlierWells.has(wellId);
                    const col = isNtc ? C.charcoal : targetColorMap[meta?.target ?? ''] ?? C.blue;
                    const ptsStr = amp.cycles
                      .map((c, idx) => {
                        const v = vals[idx];
                        return Number.isFinite(v) ? `${mapX(c).toFixed(1)},${mapY(v).toFixed(1)}` : null;
                      })
                      .filter(Boolean)
                      .join(' ');
                    return (
                      <polyline
                        key={`amp-${wellId}`}
                        points={ptsStr}
                        fill="none"
                        stroke={col}
                        strokeWidth={(isNtc || isOutlier ? 0.95 : 0.65) * config.lineScale}
                        strokeOpacity={isNtc ? 0.9 : isOutlier ? 0.85 : 0.42}
                        strokeDasharray={isNtc ? '3,2' : undefined}
                      />
                    );
                  })}

                {/* Fluorescence threshold line */}
                <line
                  x1={cx}
                  y1={thY}
                  x2={cx + cw}
                  y2={thY}
                  stroke={C.red}
                  strokeWidth={0.8 * config.lineScale}
                  strokeDasharray="3,2"
                />
                {(() => {
                  const legBottomY = cy + 6 + Math.min(6, analysis.allTargets.length) * 7.5;
                  const placeRight = thY < legBottomY + 8;
                  return (
                    <text
                      x={placeRight ? cx + cw - 2 : cx + 3}
                      y={Math.max(cy + 8, thY - 2.5)}
                      textAnchor={placeRight ? 'end' : 'start'}
                      fontSize={5}
                      fontWeight="bold"
                      fill={C.red}
                    >
                      Threshold ({ampMaxFluorescence > 50 ? Math.round(activeThreshold) : activeThreshold.toFixed(2)} {amp.unit})
                    </text>
                  );
                })()}

                {/* Compact Target Gene Legend (top-left, open flat baseline region) */}
                {analysis.allTargets.slice(0, 6).map((g, i) => {
                  const ly = cy + 6 + i * 7.5;
                  return (
                    <g key={`amp-leg-${g}`}>
                      <line
                        x1={cx + 3}
                        y1={ly}
                        x2={cx + 10}
                        y2={ly}
                        stroke={targetColorMap[g] ?? C.blue}
                        strokeWidth={1.1 * config.lineScale}
                      />
                      <text
                        x={cx + 12.5}
                        y={ly + 1.8}
                        fontSize={fsLeg}
                        fontStyle="italic"
                        fill={C.charcoal}
                        {...labels.bindSvgText(`qpcr_gene_${g}`, `Gene Legend (${g})`, g)}
                      >
                        {labels.get(`qpcr_gene_${g}`, g)}
                      </text>
                    </g>
                  );
                })}

                {/* Open L-axes */}
                <line x1={cx} y1={cy} x2={cx} y2={cy + ch} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
                <line x1={cx} y1={cy + ch} x2={cx + cw} y2={cy + ch} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
                {xTicks.map((tk) => {
                  const px = mapX(tk);
                  return (
                    <g key={`amp-xt-${tk}`}>
                      <line x1={px} y1={cy + ch} x2={px} y2={cy + ch + 2} stroke={C.charcoal} strokeWidth={J.axisStrokePt * 0.8} />
                      <text x={px} y={cy + ch + 9} textAnchor="middle" fontSize={fsTick} fill={C.charcoal}>
                        {Math.round(tk)}
                      </text>
                    </g>
                  );
                })}
                {yTicks.map((tk) => {
                  const py = ampLogScale ? mapY(Math.pow(10, tk)) : mapY(tk);
                  if (py < cy - 1 || py > cy + ch + 1) return null;
                  const lbl = ampLogScale
                    ? `10^${tk}`
                    : tk >= 1000
                      ? `${(tk / 1000).toFixed(1)}k`
                      : Number.isInteger(tk)
                        ? String(tk)
                        : tk.toFixed(1);
                  return (
                    <g key={`amp-yt-${tk}`}>
                      <line x1={cx - 2} y1={py} x2={cx} y2={py} stroke={C.charcoal} strokeWidth={J.axisStrokePt * 0.8} />
                      <text x={cx - 3.5} y={py + 1.8} textAnchor="end" fontSize={fsTick} fill={C.charcoal}>
                        {lbl}
                      </text>
                    </g>
                  );
                })}
                <text
                  x={cx + cw / 2}
                  y={cy + ch + 20}
                  textAnchor="middle"
                  fontSize={fsAxis}
                  fill={C.charcoal}
                  {...labels.bindSvgText('qpcr_amp_x', 'Amplification X-Axis', 'Cycle')}
                >
                  {labels.get('qpcr_amp_x', 'Cycle')}
                </text>
                <text
                  x={pCX + 7}
                  y={cy + ch / 2}
                  textAnchor="middle"
                  fontSize={fsAxis}
                  fill={C.charcoal}
                  transform={`rotate(-90 ${pCX + 7} ${cy + ch / 2})`}
                  {...labels.bindSvgText('qpcr_amp_y', 'Amplification Y-Axis', ampYDefault)}
                >
                  {labels.get('qpcr_amp_y', ampYDefault)}
                </text>
              </g>
            );
          })()}

          {/* ── PANEL d: Melt-Curve Derivative (-dF/dT) & Primer-Dimer Peak Flags ── */}
          {(() => {
            const dx = pDX + 28;
            const dy = pDY + headerH;
            const dw = Math.max(60, pDW - 34);
            const dh = row2PlotH;
            const melts = analysis.meltResults;

            if (melts.length === 0) {
              return (
                <g>
                  <text
                    data-panel-label="true"
                    x={pDX}
                    y={pDY + 9}
                    fontSize={J.panelLabelPt}
                    fontWeight="bold"
                    fill={C.charcoal}
                  >
                    {formatPanelLabel(3, J)}
                  </text>
                  <text
                    x={pDX + 11}
                    y={pDY + 9}
                    fontSize={fsAnn}
                    fill={C.muted}
                    {...labels.bindSvgText('qpcr_p3', 'Panel d Subtitle', p3Default)}
                  >
                    {labels.get('qpcr_p3', p3Default)}
                  </text>
                  <line x1={dx} y1={dy} x2={dx} y2={dy + dh} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
                  <line x1={dx} y1={dy + dh} x2={dx + dw} y2={dy + dh} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
                  <text x={dx + dw / 2} y={dy + dh / 2} textAnchor="middle" fontSize={fsAnn} fill={C.muted}>
                    Drop Melt CSV (Temperature × Wells) to inspect −dF/dT peaks
                  </text>
                </g>
              );
            }

            const temps = melts[0].temperatures;
            const minT = Math.min(...temps);
            const maxT = Math.max(...temps);
            const maxD = Math.max(
              10,
              ...melts.flatMap((m) => m.derivative).filter(Number.isFinite),
            ) * 1.15;

            const mapX = (t: number) => dx + ((t - minT) / Math.max(1e-6, maxT - minT)) * dw;
            const mapY = (v: number) => dy + dh - (Math.max(0, Math.min(maxD, v)) / maxD) * dh;
            const xTicks = niceTicks(minT, maxT, 6);
            const yTicks = niceTicks(0, maxD, 4);

            // Representative clean curves (up to 3 per target) + all primer-dimer / NTC wells so plot stays crisp
            const cleanByTarget = new Map<string, number>();
            const plottedMelts = melts.filter((m) => {
              if (m.primerDimerFlag || m.task === 'NTC') return true;
              const cnt = cleanByTarget.get(m.target) ?? 0;
              if (cnt >= 3) return false;
              cleanByTarget.set(m.target, cnt + 1);
              return true;
            });

            // Per-target mean primary Tm for vertical marker summary
            const targetTms: { target: string; tm: number; peakY: number }[] = [];
            for (const g of analysis.allTargets) {
              const gMelts = melts.filter((m) => m.target === g && m.task !== 'NTC' && !m.primerDimerFlag && m.primaryTm !== null);
              if (gMelts.length === 0) continue;
              const meanTm = gMelts.reduce((a, m) => a + (m.primaryTm as number), 0) / gMelts.length;
              const peakH = Math.max(...gMelts.map((m) => m.peaks[0]?.height ?? 0));
              targetTms.push({ target: g, tm: meanTm, peakY: mapY(peakH) });
            }

            const firstDimer = analysis.primerDimerWells[0] ?? null;
            const dimerPeak = firstDimer?.peaks.find((p) => p.isPrimerDimerCandidate) ?? firstDimer?.peaks[1] ?? null;

            return (
              <g>
                <text
                  data-panel-label="true"
                  x={pDX}
                  y={pDY + 9}
                  fontSize={J.panelLabelPt}
                  fontWeight="bold"
                  fill={C.charcoal}
                >
                  {formatPanelLabel(3, J)}
                </text>
                <text
                  x={pDX + 11}
                  y={pDY + 9}
                  fontSize={fsAnn}
                  fill={C.muted}
                  {...labels.bindSvgText('qpcr_p3', 'Panel d Subtitle', p3Default)}
                >
                  {labels.get('qpcr_p3', p3Default)}
                </text>

                {/* Target mean Tm vertical guides */}
                {targetTms.map((tmInfo) => (
                  <line
                    key={`tm-line-${tmInfo.target}`}
                    x1={mapX(tmInfo.tm)}
                    y1={Math.max(dy + 10, tmInfo.peakY)}
                    x2={mapX(tmInfo.tm)}
                    y2={dy + dh}
                    stroke={targetColorMap[tmInfo.target] ?? C.muted}
                    strokeWidth={0.45}
                    strokeDasharray="2,2"
                    strokeOpacity={0.65}
                  />
                ))}

                {/* Clean melt curves first, then highlighted primer-dimer curves on top */}
                {plottedMelts
                  .filter((m) => !m.primerDimerFlag)
                  .map((m) => {
                    const col = m.task === 'NTC' ? C.charcoal : targetColorMap[m.target] ?? C.blue;
                    const pts = m.temperatures
                      .map((t, idx) => `${mapX(t).toFixed(1)},${mapY(m.derivative[idx]).toFixed(1)}`)
                      .join(' ');
                    return (
                      <polyline
                        key={`melt-${m.well}`}
                        points={pts}
                        fill="none"
                        stroke={col}
                        strokeWidth={(m.task === 'NTC' ? 0.8 : 0.75) * config.lineScale}
                        strokeOpacity={m.task === 'NTC' ? 0.75 : 0.6}
                        strokeDasharray={m.task === 'NTC' ? '2.5,2' : undefined}
                      />
                    );
                  })}

                {analysis.primerDimerWells.map((m) => {
                  const pts = m.temperatures
                    .map((t, idx) => `${mapX(t).toFixed(1)},${mapY(m.derivative[idx]).toFixed(1)}`)
                    .join(' ');
                  return (
                    <polyline
                      key={`melt-dimer-${m.well}`}
                      points={pts}
                      fill="none"
                      stroke={C.red}
                      strokeWidth={J.dataStrokePt}
                    />
                  );
                })}

                {/* Direct primer-dimer peak annotation (two compact stacked lines above peak) */}
                {firstDimer && dimerPeak && (() => {
                  const px = mapX(dimerPeak.tm);
                  const py = mapY(dimerPeak.height);
                  const lblX = Math.max(dx + 32, Math.min(dx + dw - 28, px));
                  const lblY = Math.max(dy + 16, py - 15);
                  return (
                    <g>
                      <circle cx={px} cy={py} r={2.2} fill={C.red} stroke="#FFFFFF" strokeWidth={0.5} />
                      <line x1={px} y1={py - 2.8} x2={lblX} y2={lblY + 3} stroke={C.red} strokeWidth={0.6} />
                      <text x={lblX} y={lblY - 5.5} textAnchor="middle" fontSize={5} fontWeight="bold" fill={C.red}>
                        Primer-dimer
                      </text>
                      <text x={lblX} y={lblY + 0.5} textAnchor="middle" fontSize={5} fill={C.red}>
                        {dimerPeak.tm.toFixed(1)} °C ({firstDimer.well})
                      </text>
                    </g>
                  );
                })()}

                {/* Compact Tm readout in top-left open space */}
                {targetTms.slice(0, 5).map((tmInfo, i) => (
                  <text
                    key={`tm-lbl-${tmInfo.target}`}
                    x={dx + 3}
                    y={dy + 7 + i * 7.2}
                    fontSize={5}
                    fill={targetColorMap[tmInfo.target] ?? C.charcoal}
                  >
                    {tmInfo.target}: {tmInfo.tm.toFixed(1)} °C
                  </text>
                ))}

                {/* Open L-axes */}
                <line x1={dx} y1={dy} x2={dx} y2={dy + dh} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
                <line x1={dx} y1={dy + dh} x2={dx + dw} y2={dy + dh} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
                {xTicks.map((tk) => {
                  const px = mapX(tk);
                  return (
                    <g key={`melt-xt-${tk}`}>
                      <line x1={px} y1={dy + dh} x2={px} y2={dy + dh + 2} stroke={C.charcoal} strokeWidth={J.axisStrokePt * 0.8} />
                      <text x={px} y={dy + dh + 9} textAnchor="middle" fontSize={fsTick} fill={C.charcoal}>
                        {Math.round(tk)}
                      </text>
                    </g>
                  );
                })}
                {yTicks.map((tk) => {
                  const py = mapY(tk);
                  if (py < dy - 1 || py > dy + dh + 1) return null;
                  return (
                    <g key={`melt-yt-${tk}`}>
                      <line x1={dx - 2} y1={py} x2={dx} y2={py} stroke={C.charcoal} strokeWidth={J.axisStrokePt * 0.8} />
                      <text x={dx - 3.5} y={py + 1.8} textAnchor="end" fontSize={fsTick} fill={C.charcoal}>
                        {Math.round(tk)}
                      </text>
                    </g>
                  );
                })}
                <text
                  x={dx + dw / 2}
                  y={dy + dh + 20}
                  textAnchor="middle"
                  fontSize={fsAxis}
                  fill={C.charcoal}
                  {...labels.bindSvgText('qpcr_melt_x', 'Melt X-Axis', 'Temperature (°C)')}
                >
                  {labels.get('qpcr_melt_x', 'Temperature (°C)')}
                </text>
                <text
                  x={pDX + 7}
                  y={dy + dh / 2}
                  textAnchor="middle"
                  fontSize={fsAxis}
                  fill={C.charcoal}
                  transform={`rotate(-90 ${pDX + 7} ${dy + dh / 2})`}
                  {...labels.bindSvgText('qpcr_melt_y', 'Melt Y-Axis', '−dF/dT')}
                >
                  {labels.get('qpcr_melt_y', '−dF/dT')}
                </text>
              </g>
            );
          })()}

          {/* ── PANEL e (Optional Toggle): 96-Well Plate Cq Heatmap ── */}
          {showPlateHeatmap &&
            (() => {
              const ex = pEX + 14;
              const ey = pEY + headerH + 8;
              const colorBarSpace = wide ? 86 : 48;
              const gridW = Math.max(120, pEW - 18 - colorBarSpace);
              const gridH = platePlotH - 6;
              const cellW = gridW / 12;
              const cellH = gridH / 8;

              const cqVals = analysis.plateGrid
                .map((p) => p.entry?.cq)
                .filter((v): v is number => typeof v === 'number' && Number.isFinite(v));
              const cqMin = cqVals.length ? Math.min(16, Math.floor(Math.min(...cqVals))) : 15;
              const cqMax = cqVals.length ? Math.max(36, Math.ceil(Math.max(...cqVals))) : 38;

              const cbX = ex + gridW + 14;
              const cbW = 8;
              const cbH = gridH * 0.62;
              const cbY = ey;
              const steps = 16;

              return (
                <g>
                  <text
                    data-panel-label="true"
                    x={pEX}
                    y={pEY + 9}
                    fontSize={J.panelLabelPt}
                    fontWeight="bold"
                    fill={C.charcoal}
                  >
                    {formatPanelLabel(4, J)}
                  </text>
                  <text
                    x={pEX + 11}
                    y={pEY + 9}
                    fontSize={fsAnn}
                    fill={C.muted}
                    {...labels.bindSvgText('qpcr_p4', 'Panel e Subtitle', p4Default)}
                  >
                    {labels.get('qpcr_p4', p4Default)}
                  </text>

                  {/* Column numbers 1..12 */}
                  {Array.from({ length: 12 }, (_, c) => (
                    <text
                      key={`pc-${c}`}
                      x={ex + (c + 0.5) * cellW}
                      y={ey - 2.5}
                      textAnchor="middle"
                      fontSize={5}
                      fill={C.muted}
                    >
                      {c + 1}
                    </text>
                  ))}

                  {/* Row letters A..H */}
                  {['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H'].map((r, rIdx) => (
                    <text
                      key={`pr-${r}`}
                      x={ex - 4}
                      y={ey + (rIdx + 0.5) * cellH + 1.8}
                      textAnchor="end"
                      fontSize={5}
                      fontWeight="bold"
                      fill={C.muted}
                    >
                      {r}
                    </text>
                  ))}

                  {/* 96-well cells */}
                  {analysis.plateGrid.map((cell) => {
                    const x = ex + cell.col * cellW;
                    const y = ey + cell.row * cellH;
                    const hasCq = cell.entry !== null && cell.entry.cq !== null && Number.isFinite(cell.entry.cq);
                    const fill = hasCq
                      ? sequentialCqColor(cell.entry!.cq as number, cqMin, cqMax, C.navy, C.blue)
                      : '#F8FAFC';
                    const textFill = hasCq && isDarkHex(fill) ? '#FFFFFF' : C.charcoal;

                    return (
                      <g key={cell.well}>
                        <rect
                          x={x + 0.6}
                          y={y + 0.6}
                          width={Math.max(2, cellW - 1.2)}
                          height={Math.max(2, cellH - 1.2)}
                          fill={fill}
                          stroke={
                            cell.isPrimerDimer || cell.isNtcContaminated
                              ? C.red
                              : cell.isOutlier
                                ? C.orange
                                : '#E2E8F0'
                          }
                          strokeWidth={cell.isPrimerDimer || cell.isNtcContaminated || cell.isOutlier ? 1.05 : 0.4}
                        />
                        {cellW >= 22 && hasCq && (
                          <text
                            x={x + cellW / 2}
                            y={y + cellH / 2 + 1.8}
                            textAnchor="middle"
                            fontSize={5}
                            fill={textFill}
                          >
                            {cell.entry!.cq!.toFixed(1)}
                          </text>
                        )}
                        {cellW >= 22 && cell.entry && !hasCq && (
                          <text
                            x={x + cellW / 2}
                            y={y + cellH / 2 + 1.8}
                            textAnchor="middle"
                            fontSize={5}
                            fill={C.muted}
                          >
                            —
                          </text>
                        )}
                        {/* Compact task/QC corner indicator (accessible beyond color) */}
                        {cell.entry?.task === 'Standard' && (
                          <circle cx={x + 3.2} cy={y + 3.2} r={1.3} fill={C.teal} />
                        )}
                        {cell.entry?.task === 'NTC' && (
                          <rect x={x + 2} y={y + 2} width={2.4} height={2.4} fill={cell.isNtcContaminated ? C.red : C.charcoal} />
                        )}
                        {cell.isOutlier && (
                          <circle cx={x + cellW - 3.2} cy={y + 3.2} r={1.45} fill={C.orange} />
                        )}
                        {cell.isPrimerDimer && (
                          <polygon
                            points={`${(x + 2).toFixed(1)},${(y + cellH - 2).toFixed(1)} ${(x + 5.2).toFixed(1)},${(y + cellH - 2).toFixed(1)} ${(x + 3.6).toFixed(1)},${(y + cellH - 4.8).toFixed(1)}`}
                            fill={C.red}
                          />
                        )}
                      </g>
                    );
                  })}

                  {/* Discrete flat-vector sequential color bar (EPS-safe, no gradients) */}
                  <text x={cbX} y={cbY - 2.5} fontSize={5} fontWeight="bold" fill={C.charcoal}>
                    Cq
                  </text>
                  {Array.from({ length: steps }, (_, i) => {
                    const frac = i / (steps - 1);
                    const cqVal = cqMin + frac * (cqMax - cqMin);
                    const segH = cbH / steps;
                    return (
                      <rect
                        key={`cb-${i}`}
                        x={cbX}
                        y={cbY + i * segH}
                        width={cbW}
                        height={segH + 0.3}
                        fill={sequentialCqColor(cqVal, cqMin, cqMax, C.navy, C.blue)}
                      />
                    );
                  })}
                  <rect x={cbX} y={cbY} width={cbW} height={cbH} fill="none" stroke={C.charcoal} strokeWidth={0.45} />
                  <text x={cbX + cbW + 3} y={cbY + 3.5} fontSize={5} fill={C.charcoal}>
                    {cqMin}
                  </text>
                  <text x={cbX + cbW + 3} y={cbY + cbH / 2 + 1.8} fontSize={5} fill={C.charcoal}>
                    {Math.round((cqMin + cqMax) / 2)}
                  </text>
                  <text x={cbX + cbW + 3} y={cbY + cbH} fontSize={5} fill={C.charcoal}>
                    {cqMax}
                  </text>

                  {/* Compact Flag Legend below color bar */}
                  {wide && (
                    <g transform={`translate(${cbX}, ${cbY + cbH + 9})`}>
                      <circle cx={2.5} cy={0} r={1.6} fill={C.orange} />
                      <text x={7} y={1.8} fontSize={5} fill={C.charcoal}>
                        Outlier
                      </text>
                      <polygon points="1,9 4.4,9 2.7,6" fill={C.red} />
                      <text x={7} y={9.2} fontSize={5} fill={C.charcoal}>
                        Dimer
                      </text>
                      <rect x={1.2} y={13} width={2.6} height={2.6} fill={C.red} />
                      <text x={7} y={16.2} fontSize={5} fill={C.charcoal}>
                        NTC
                      </text>
                      <circle cx={2.5} cy={22} r={1.5} fill={C.teal} />
                      <text x={7} y={23.6} fontSize={5} fill={C.charcoal}>
                        Std
                      </text>
                    </g>
                  )}
                </g>
              );
            })()}
        </svg>
      </PublicationFrame>
    </StudioWorkbench>
  );
};

export default QpcrMapStudio;
