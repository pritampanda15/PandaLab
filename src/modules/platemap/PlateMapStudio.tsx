import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { AlertTriangle, CheckCircle2, Grid3x3, Sliders } from 'lucide-react';
import { formatPanelLabel, MM_TO_PT } from '../../lib/journalPresets';
import { usePersistentState } from '../../lib/projectStore';
import { PublicationFrame } from '../../components/shared/PublicationFrame';
import { StudioWorkbench } from '../../components/shared/StudioWorkbench';
import { EditableFieldDef, useFigureLabels } from '../../components/shared/InlineFigureEditor';
import { MagneticDropZone } from '../../components/shared/MagneticDropZone';
import { InspectorSection, MetricRow, SegmentedControl } from '../../components/shared/InspectorPrimitives';
import type { StudioProps } from '../types';
import {
  analyzePlate,
  AssayViewMode,
  createDemoElisa96,
  createDemoScreen384,
  CurveModel,
  parsePlateText,
  PlateDataset,
  PlateLayoutMap,
  ROW_LETTERS,
  WeightingMode,
  wellId,
} from './plateEngine';
import { buildPlateCodeExport } from './codegen';
import { PlateLayoutEditor } from './PlateLayoutEditor';

type DemoPreset = 'elisa96' | 'screen384';
type LayoutSlot = 'elisa96' | 'screen384' | 'custom96' | 'custom384';
type PersistedLayouts = Partial<Record<LayoutSlot, PlateLayoutMap>>;

/** Perceptually uniform sequential ramp (Brewer GnBu / luminance grayscale) — no rainbow */
const GNBU_STOPS: [number, number, number][] = [
  [247, 252, 249],
  [204, 235, 197],
  [123, 204, 196],
  [67, 162, 202],
  [8, 104, 172],
  [8, 48, 107],
];

function sequentialHeatmapColor(norm: number, grayscale: boolean): string {
  const t = Math.max(0, Math.min(1, Number.isFinite(norm) ? norm : 0));
  if (grayscale) {
    const v = Math.round(248 - t * 222);
    return `rgb(${v},${v},${v})`;
  }
  const scaled = t * (GNBU_STOPS.length - 1);
  const lo = Math.floor(scaled);
  const hi = Math.min(GNBU_STOPS.length - 1, lo + 1);
  const frac = scaled - lo;
  const r = Math.round(GNBU_STOPS[lo][0] + frac * (GNBU_STOPS[hi][0] - GNBU_STOPS[lo][0]));
  const g = Math.round(GNBU_STOPS[lo][1] + frac * (GNBU_STOPS[hi][1] - GNBU_STOPS[lo][1]));
  const b = Math.round(GNBU_STOPS[lo][2] + frac * (GNBU_STOPS[hi][2] - GNBU_STOPS[lo][2]));
  return `rgb(${r},${g},${b})`;
}

function fmtNum(v: number, sig = 3): string {
  if (!Number.isFinite(v)) return '—';
  const a = Math.abs(v);
  if (a === 0) return '0';
  if (a >= 10000 || a < 0.01) return v.toExponential(2);
  if (a >= 100) return v.toFixed(0);
  if (a >= 10) return v.toFixed(1);
  return Number(v.toPrecision(sig)).toString();
}

function fmtTick(v: number): string {
  if (!Number.isFinite(v)) return '';
  const a = Math.abs(v);
  if (a === 0) return '0';
  if (a >= 10000) return `${(v / 1000).toFixed(0)}k`;
  if (a >= 1000) return `${(v / 1000).toFixed(1)}k`;
  if (a >= 10) return v.toFixed(0);
  if (a >= 1) return v.toFixed(1);
  return v.toFixed(2);
}

function fmtLogTick(exp: number): string {
  if (exp >= -1 && exp <= 3) return String(Number(Math.pow(10, exp).toPrecision(2)));
  return `10^${exp}`;
}

export const PlateMapStudio: React.FC<StudioProps> = ({
  config,
  styleState,
  onUpdateStyle,
  externalFile,
}) => {
  const svgRef = useRef<SVGSVGElement | null>(null);
  const labels = useFigureLabels('platemap');

  // Preloaded deterministic demos
  const demoElisa = useMemo(() => createDemoElisa96(), []);
  const demoScreen = useMemo(() => createDemoScreen384(), []);

  const [demoPreset, setDemoPreset] = useState<DemoPreset>('elisa96');
  const [customDataset, setCustomDataset] = useState<PlateDataset | null>(null);
  const [uploadError, setUploadError] = useState<string | null>(null);

  // Persisted layouts across reloads & `.pandalab.json` exports
  const [savedLayouts, setSavedLayouts] = usePersistentState<PersistedLayouts>('platemap.layout', {});

  const dataset: PlateDataset =
    customDataset ?? (demoPreset === 'elisa96' ? demoElisa.dataset : demoScreen.dataset);

  const layoutSlot: LayoutSlot = customDataset
    ? customDataset.format === 384
      ? 'custom384'
      : 'custom96'
    : demoPreset;

  const defaultLayout: PlateLayoutMap =
    customDataset === null
      ? demoPreset === 'elisa96'
        ? demoElisa.layout
        : demoScreen.layout
      : {};

  const activeLayout: PlateLayoutMap = savedLayouts[layoutSlot] ?? defaultLayout;

  const setActiveLayout = useCallback(
    (next: PlateLayoutMap) => {
      setSavedLayouts((prev) => ({ ...prev, [layoutSlot]: next }));
    },
    [layoutSlot, setSavedLayouts],
  );

  const resetActiveLayout = useCallback(() => {
    setSavedLayouts((prev) => {
      const copy = { ...prev };
      delete copy[layoutSlot];
      return copy;
    });
  }, [layoutSlot, setSavedLayouts]);

  // Analysis controls
  const [primaryWlId, setPrimaryWlId] = useState<string>(demoElisa.dataset.defaultPrimaryId);
  const [refWlId, setRefWlId] = useState<string | null>(demoElisa.dataset.defaultReferenceId);
  const [subtractBlank, setSubtractBlank] = useState<boolean>(true);
  const [model, setModel] = useState<CurveModel>('4pl');
  const [weighting, setWeighting] = useState<WeightingMode>('none');
  const [viewOverride, setViewOverride] = useState<AssayViewMode | null>(null);
  const [showZPanelInElisa, setShowZPanelInElisa] = useState<boolean>(false);
  const [logUnknownY, setLogUnknownY] = useState<boolean>(true);
  const [editorOpen, setEditorOpen] = useState<boolean>(true);
  const [selectedWell, setSelectedWell] = useState<string | null>('A1');
  const [selectedCompound, setSelectedCompound] = useState<string | null>(null);

  // Sync wavelength selection when dataset changes
  useEffect(() => {
    setPrimaryWlId(dataset.defaultPrimaryId);
    setRefWlId(dataset.defaultReferenceId);
    setSubtractBlank(dataset.format === 96);
  }, [dataset]);

  const handleFiles = useCallback(
    async (files: File[]) => {
      const f = files[0];
      if (!f) return;
      setUploadError(null);
      try {
        const text = await f.text();
        const parsed = parsePlateText(text, f.name);
        setCustomDataset(parsed);
        setViewOverride(null);
        setSelectedWell('A1');
      } catch (err) {
        setUploadError(err instanceof Error ? err.message : 'Unable to parse plate file.');
      }
    },
    [],
  );

  useEffect(() => {
    if (externalFile) void handleFiles([externalFile]);
  }, [externalFile, handleFiles]);

  const effectivePrimaryId = dataset.wavelengths.some((w) => w.id === primaryWlId)
    ? primaryWlId
    : dataset.defaultPrimaryId;
  const effectiveRefId =
    refWlId && refWlId !== effectivePrimaryId && dataset.wavelengths.some((w) => w.id === refWlId)
      ? refWlId
      : null;

  const analysisOptions = useMemo(
    () => ({
      primaryWavelengthId: effectivePrimaryId,
      referenceWavelengthId: effectiveRefId,
      subtractBlank,
      model,
      weighting,
    }),
    [effectivePrimaryId, effectiveRefId, subtractBlank, model, weighting],
  );

  const analysis = useMemo(
    () => analyzePlate(dataset, activeLayout, analysisOptions),
    [dataset, activeLayout, analysisOptions],
  );

  const viewMode: AssayViewMode = viewOverride ?? analysis.recommendedView;
  const activeCompoundName = useMemo(() => {
    if (selectedCompound && analysis.compoundFits.some((c) => c.name === selectedCompound)) {
      return selectedCompound;
    }
    return analysis.compoundFits.find((c) => c.status === 'active')?.name ?? analysis.compoundFits[0]?.name ?? null;
  }, [analysis.compoundFits, selectedCompound]);

  const primaryWl = dataset.wavelengths.find((w) => w.id === effectivePrimaryId) ?? dataset.wavelengths[0];
  const refWl = effectiveRefId ? dataset.wavelengths.find((w) => w.id === effectiveRefId) ?? null : null;
  const signalAxisLabel = refWl
    ? `${dataset.signalUnit} (${primaryWl.label} − ${refWl.label})`
    : `${dataset.signalUnit} (${primaryWl.label})`;

  // ── Publication Typography, Geometry & Height Scale ─────────────────────────
  const C = config.colors;
  const J = config.journal;
  const W = config.widthPt;
  const pt = (sz: number) => Number(Math.max(5.0, sz).toFixed(2));
  const wide = W >= 330;
  const showPanelD =
    (viewMode === 'screening' && !!analysis.screeningQc) ||
    (viewMode === 'elisa' && showZPanelInElisa && !!analysis.screeningQc) ||
    (dataset.format === 384 && !!analysis.screeningQc);

  const pad = 11;
  const colGap = 14;
  const rowGap = 16;
  const maxAllowedH = config.journal.maxHeightMm * MM_TO_PT - 4;
  const baseRow1H = wide ? 152 : 128;
  const baseRow2H = wide ? 142 : 122;
  const rawTotalH = wide
    ? pad * 2 + baseRow1H * config.heightScale + rowGap + baseRow2H * config.heightScale
    : pad * 2 +
      (baseRow1H + baseRow2H + baseRow2H + (showPanelD ? baseRow2H : 0)) * config.heightScale +
      rowGap * (showPanelD ? 3 : 2);
  const hs = rawTotalH > maxAllowedH ? config.heightScale * (maxAllowedH / rawTotalH) : config.heightScale;

  const row1H = Math.round(baseRow1H * hs);
  const row2H = Math.round(baseRow2H * hs);
  const H = wide
    ? Math.round(pad * 2 + row1H + rowGap + row2H)
    : Math.round(pad * 2 + row1H + row2H * (showPanelD ? 3 : 2) + rowGap * (showPanelD ? 3 : 2));

  // Panel bounding boxes
  const innerW = W - pad * 2;
  const leftW = wide ? (innerW - colGap) * 0.51 : innerW;
  const rightW = wide ? innerW - colGap - leftW : innerW;

  const boxA = { x: pad, y: pad, w: leftW, h: row1H };
  const boxB = wide
    ? { x: pad + leftW + colGap, y: pad, w: rightW, h: row1H }
    : { x: pad, y: pad + row1H + rowGap, w: innerW, h: row2H };
  const boxC = wide
    ? { x: pad, y: pad + row1H + rowGap, w: showPanelD ? leftW : innerW, h: row2H }
    : { x: pad, y: boxB.y + boxB.h + rowGap, w: innerW, h: row2H };
  const boxD = wide
    ? { x: pad + leftW + colGap, y: pad + row1H + rowGap, w: rightW, h: row2H }
    : { x: pad, y: boxC.y + boxC.h + rowGap, w: innerW, h: row2H };

  // ── Methods Text, CSV Export & Code Export ──────────────────────────────────
  const methodsText = useMemo(() => {
    const preprocParts: string[] = [`${dataset.format}-well plate measurements (${dataset.name})`];
    if (refWl) {
      preprocParts.push(`dual-wavelength optical background correction (${primaryWl.label} minus ${refWl.label})`);
    } else {
      preprocParts.push(`readout at ${primaryWl.label}`);
    }
    if (subtractBlank && analysis.blankSummary.n > 0) {
      preprocParts.push(
        `blank subtraction using n = ${analysis.blankSummary.n} assay-blank wells (mean ${fmtNum(analysis.blankSummary.mean)} ± ${fmtNum(analysis.blankSummary.sd)} ${dataset.signalUnit})`,
      );
    }

    const modelDesc =
      model === '4pl'
        ? '4-parameter logistic (4PL) nonlinear least-squares regression via multi-start damped Levenberg–Marquardt optimization'
        : model === '5pl'
          ? '5-parameter asymmetric logistic (5PL, Gottschalk–Dunn) nonlinear least-squares regression via damped Levenberg–Marquardt optimization'
          : model === 'linear'
            ? 'ordinary linear least-squares regression'
            : 'log10–log10 linear regression';
    const wtDesc = weighting === 'none' ? '' : ` with ${weighting} residual weighting`;

    if (viewMode === 'elisa' && analysis.standardCurve) {
      const fit = analysis.standardCurve;
      const inRangeCount = analysis.unknownGroups.filter((g) => g.flag === 'in_range').length;
      const oorCount = analysis.unknownGroups.length - inRangeCount;
      const ecPart = Number.isFinite(fit.ec50True)
        ? `, EC50 = ${fmtNum(fit.ec50True)} ± ${fmtNum(fit.ec50Se)} ${dataset.concUnit} (95% CI ${fmtNum(fit.ec50LogCi95[0])}–${fmtNum(fit.ec50LogCi95[1])}), Hill slope = ${fmtNum(fit.hill)}`
        : `, slope = ${fmtNum(fit.slope)}, intercept = ${fmtNum(fit.intercept)}`;
      const asymPart = model === '5pl' ? `, asymmetry s = ${fmtNum(fit.asym)}` : '';
      const qcPart = analysis.screeningQc
        ? ` Assay window QC yielded Z′ = ${analysis.screeningQc.zPrime.toFixed(3)} (S/B = ${fmtNum(analysis.screeningQc.sbRatio)}×).`
        : '';
      return `Plate analysis in PandaLab PlateMap processed ${preprocParts.join(' with ')}. Standard curves (n = ${fit.n} wells across ${analysis.standardLevels.length} concentrations, working range LLOQ–ULOQ = ${fmtNum(fit.lloq)}–${fmtNum(fit.uloq)} ${dataset.concUnit}) were fitted by ${modelDesc}${wtDesc}; parameter standard errors and 95% confidence intervals were derived from the asymptotic numeric Jacobian covariance matrix σ²(JᵀJ)⁻¹ using exact Student-t quantiles (df = ${fit.dof}), yielding R² = ${fit.r2.toFixed(4)}, RMSE = ${fmtNum(fit.rmse)} ${dataset.signalUnit}${ecPart}${asymPart}, and mean standard recovery = ${fmtNum(analysis.meanRecoveryPct)}%. Unknown concentrations were back-calculated via exact analytical curve inversion multiplied by sample dilution factors (${inRangeCount} in-range sample groups, ${oorCount} flagged outside LLOQ/ULOQ).${qcPart}`;
    }

    const qc = analysis.screeningQc;
    const activeCount = analysis.compoundFits.filter((c) => c.status === 'active').length;
    const partialCount = analysis.compoundFits.filter((c) => c.status === 'partial').length;
    const topHit = analysis.compoundFits
      .filter((c) => c.status === 'active' && Number.isFinite(c.ic50))
      .sort((a, b) => a.ic50 - b.ic50)[0];
    const qcSentence = qc
      ? ` Assay quality control across positive (n = ${qc.posSummary.n}, CV = ${fmtNum(qc.posCvPct)}%) and negative (n = ${qc.negSummary.n}, CV = ${fmtNum(qc.negCvPct)}%) control wells gave a Zhang et al. (1999) Z′-factor of ${qc.zPrime.toFixed(3)} (${qc.tier}) and signal-to-background ratio S/B = ${fmtNum(qc.sbRatio)}×.`
      : '';
    const hitSentence = topHit
      ? ` Most potent hit: ${topHit.name} with IC50 = ${fmtNum(topHit.ic50)} ${dataset.concUnit} (95% CI ${fmtNum(topHit.ic50LogCi95[0])}–${fmtNum(topHit.ic50LogCi95[1])}, pIC50 = ${topHit.pIC50.toFixed(2)}, R² = ${topHit.r2.toFixed(4)}).`
      : '';
    return `High-throughput plate screening in PandaLab PlateMap analyzed ${preprocParts.join(' with ')}.${qcSentence} Per-compound concentration-response series (${analysis.compoundFits.length} compounds; ${activeCount} active, ${partialCount} partial inhibitors) were fitted using ${modelDesc}${wtDesc}, with asymptotic Jacobian 95% confidence intervals.${hitSentence}`;
  }, [dataset, refWl, primaryWl, subtractBlank, analysis, model, weighting, viewMode]);

  const csvExport = useMemo(() => {
    if (viewMode === 'screening' && analysis.compoundFits.length > 0) {
      return {
        headers: [
          'Compound',
          'Status',
          'n_Wells',
          `IC50_${dataset.concUnit}`,
          'IC50_SE',
          'IC50_CI95_Low',
          'IC50_CI95_High',
          'pIC50',
          'Hill_Slope',
          'R_Squared',
          'Max_Inhibition_Pct',
        ],
        rows: analysis.compoundFits.map((c) => [
          c.name,
          c.status,
          c.n,
          c.status === 'inactive' ? `>${c.maxConc}` : Number.isFinite(c.ic50) ? c.ic50.toFixed(3) : 'NA',
          Number.isFinite(c.ic50Se) ? c.ic50Se.toFixed(3) : 'NA',
          Number.isFinite(c.ic50LogCi95[0]) ? c.ic50LogCi95[0].toFixed(3) : 'NA',
          Number.isFinite(c.ic50LogCi95[1]) ? c.ic50LogCi95[1].toFixed(3) : 'NA',
          Number.isFinite(c.pIC50) ? c.pIC50.toFixed(3) : 'NA',
          Number.isFinite(c.hill) ? c.hill.toFixed(3) : 'NA',
          Number.isFinite(c.r2) ? c.r2.toFixed(4) : 'NA',
          Number.isFinite(c.maxInhibitionPct) ? c.maxInhibitionPct.toFixed(1) : 'NA',
        ]),
        filename: `PlateMap_${dataset.format}well_IC50_screen.csv`,
      };
    }

    const rows: (string | number)[][] = [];
    for (const st of analysis.standardLevels) {
      rows.push([
        'Standard',
        `${st.conc} ${dataset.concUnit}`,
        st.wellIds.length,
        1,
        st.meanSignal.toFixed(4),
        Number.isFinite(st.cvPct) ? st.cvPct.toFixed(2) : 'NA',
        Number.isFinite(st.backCalcConc) ? st.backCalcConc.toFixed(3) : 'NA',
        'NA',
        Number.isFinite(st.recoveryPct) ? st.recoveryPct.toFixed(1) : 'NA',
        st.recoveryOk ? 'OK' : 'Recovery OOR',
      ]);
    }
    for (const u of analysis.unknownGroups) {
      rows.push([
        'Unknown',
        u.sampleName,
        u.n,
        u.dilution,
        Number.isFinite(u.signalMean) ? u.signalMean.toFixed(4) : 'NA',
        Number.isFinite(u.signalCvPct) ? u.signalCvPct.toFixed(2) : 'NA',
        Number.isFinite(u.concMean) ? u.concMean.toFixed(3) : 'NA',
        Number.isFinite(u.concSd) ? u.concSd.toFixed(3) : 'NA',
        Number.isFinite(u.concCvPct) ? u.concCvPct.toFixed(2) : 'NA',
        u.flag,
      ]);
    }
    return {
      headers: [
        'Role',
        'Sample',
        'n',
        'Dilution',
        `Mean_${dataset.signalUnit}`,
        'Signal_CV_Pct',
        `Conc_${dataset.concUnit}`,
        `SD_${dataset.concUnit}`,
        'Recovery_or_ConcCV_Pct',
        'Flag',
      ],
      rows,
      filename: `PlateMap_${dataset.format}well_ELISA.csv`,
    };
  }, [viewMode, analysis, dataset]);

  const codeExport = useMemo(
    () => buildPlateCodeExport(dataset, activeLayout, analysisOptions, analysis, viewMode, activeCompoundName ?? undefined),
    [dataset, activeLayout, analysisOptions, analysis, viewMode, activeCompoundName],
  );

  // ── Editable SVG Fields Registry ────────────────────────────────────────────
  const editableFields: EditableFieldDef[] = useMemo(() => {
    const base: EditableFieldDef[] = [
      { key: 'pm_p0', label: 'Panel a Subtitle', group: 'Panels', defaultValue: `${dataset.format}-well heatmap (${dataset.signalUnit})` },
      {
        key: 'pm_p1',
        label: 'Panel b Subtitle',
        group: 'Panels',
        defaultValue:
          viewMode === 'elisa'
            ? `${model.toUpperCase()} standard curve & projected unknowns`
            : `${model === '5pl' ? '5PL' : '4PL'} compound dose-response curves`,
      },
      {
        key: 'pm_p2',
        label: 'Panel c Subtitle',
        group: 'Panels',
        defaultValue:
          viewMode === 'elisa'
            ? `Interpolated unknowns (mean ± SD)`
            : `Per-compound potency (IC50 ± 95% CI)`,
      },
      { key: 'pm_cbar', label: 'Color Bar Unit', group: 'Axes', defaultValue: signalAxisLabel },
      {
        key: 'pm_b_x',
        label: 'Panel b X-Axis',
        group: 'Axes',
        defaultValue: `Concentration (${dataset.concUnit})`,
      },
      { key: 'pm_b_y', label: 'Panel b Y-Axis', group: 'Axes', defaultValue: signalAxisLabel },
      {
        key: 'pm_c_y',
        label: 'Panel c Value Axis',
        group: 'Axes',
        defaultValue: viewMode === 'elisa' ? `Concentration (${dataset.concUnit})` : `IC50 (${dataset.concUnit})`,
      },
      { key: 'pm_leg_std', label: 'Legend: Standard', group: 'Legend', defaultValue: 'Std' },
      { key: 'pm_leg_unk', label: 'Legend: Unknown', group: 'Legend', defaultValue: 'Unknown' },
      { key: 'pm_leg_pos', label: 'Legend: Pos Ctrl', group: 'Legend', defaultValue: 'Pos Ctrl' },
      { key: 'pm_leg_neg', label: 'Legend: Neg Ctrl', group: 'Legend', defaultValue: 'Neg Ctrl' },
    ];
    if (showPanelD) {
      base.push(
        { key: 'pm_p3', label: 'Panel d Subtitle', group: 'Panels', defaultValue: "Screening QC (Z′-factor & controls)" },
        { key: 'pm_d_x', label: 'Panel d X-Axis', group: 'Axes', defaultValue: 'Well index (column order)' },
        { key: 'pm_d_y', label: 'Panel d Y-Axis', group: 'Axes', defaultValue: dataset.signalUnit },
      );
    }
    return base;
  }, [dataset.format, dataset.signalUnit, dataset.concUnit, viewMode, model, signalAxisLabel, showPanelD]);

  // ── Left Inspector Controls ─────────────────────────────────────────────────
  const analysisControls = (
    <div>
      <InspectorSection title="Plate Dataset & Demo">
        <MagneticDropZone
          compact
          accept=".csv,.tsv,.txt"
          title="Drop 96 / 384-well plate export"
          subtitle="SoftMax Pro, Gen5, Tecan, BMG, or long Well/Value CSV"
          formats={['.csv', '.tsv', '.txt']}
          onFiles={handleFiles}
          multiple={false}
        />
        {uploadError && (
          <p className="text-[11.5px] text-[var(--status-err)] bg-[var(--status-err-soft)] px-2.5 py-1.5 rounded-[6px] m-0">
            {uploadError}
          </p>
        )}

        <div className="grid grid-cols-2 gap-1.5 pt-0.5">
          {(
            [
              ['elisa96', '96-Well ELISA'],
              ['screen384', '384-Well Screen'],
            ] as const
          ).map(([k, lbl]) => (
            <button
              key={k}
              type="button"
              onClick={() => {
                setCustomDataset(null);
                setDemoPreset(k);
                setViewOverride(null);
                setUploadError(null);
                setSelectedWell('A1');
              }}
              className={[
                'text-[11.5px] font-medium py-1.5 px-2 rounded-[6px] border cursor-pointer transition-colors duration-150',
                !customDataset && demoPreset === k
                  ? 'bg-[var(--accent)] text-white border-transparent'
                  : 'bg-[var(--bg-surface)] text-[var(--text-secondary)] border-[var(--border-hairline)] hover:text-[var(--text-primary)]',
              ].join(' ')}
            >
              {lbl}
            </button>
          ))}
        </div>

        <div className="flex items-center justify-between gap-2 pt-1">
          <span className="text-[11.5px] text-[var(--text-secondary)]">Assay View</span>
          <SegmentedControl
            layoutGroup="plate-view"
            value={viewMode}
            onChange={(v) => setViewOverride(v)}
            options={[
              { value: 'elisa', label: 'ELISA' },
              { value: 'screening', label: 'HTS Screen' },
            ]}
          />
        </div>

        <button
          type="button"
          onClick={() => setEditorOpen((v) => !v)}
          className={[
            'w-full inline-flex items-center justify-center gap-1.5 py-1.5 px-2.5 rounded-[7px] text-[12px] font-medium border cursor-pointer transition-colors',
            editorOpen
              ? 'bg-[var(--bg-surface)] text-[var(--text-primary)] border-[var(--border-medium)]'
              : 'bg-[var(--bg-subtle)] text-[var(--text-secondary)] border-transparent hover:text-[var(--text-primary)]',
          ].join(' ')}
        >
          <Grid3x3 className="w-3.5 h-3.5 text-[var(--accent)]" />
          <span>{editorOpen ? 'Hide Plate Layout Editor' : 'Open Plate Layout Editor'}</span>
        </button>
      </InspectorSection>

      <InspectorSection title="Optical Correction & Blanks">
        {dataset.wavelengths.length > 1 && (
          <div className="grid grid-cols-2 gap-2">
            <label className="space-y-1 text-[11.5px]">
              <span className="text-[var(--text-secondary)]">Primary λ</span>
              <select
                value={effectivePrimaryId}
                onChange={(e) => setPrimaryWlId(e.target.value)}
                className="w-full h-7 px-2 rounded-[6px] bg-[var(--bg-surface)] border border-[var(--border-hairline)] text-[12px] text-[var(--text-primary)]"
              >
                {dataset.wavelengths.map((w) => (
                  <option key={w.id} value={w.id}>
                    {w.label}
                  </option>
                ))}
              </select>
            </label>
            <label className="space-y-1 text-[11.5px]">
              <span className="text-[var(--text-secondary)]">Subtract Ref λ</span>
              <select
                value={effectiveRefId ?? '__none__'}
                onChange={(e) => setRefWlId(e.target.value === '__none__' ? null : e.target.value)}
                className="w-full h-7 px-2 rounded-[6px] bg-[var(--bg-surface)] border border-[var(--border-hairline)] text-[12px] text-[var(--text-primary)]"
              >
                <option value="__none__">None</option>
                {dataset.wavelengths
                  .filter((w) => w.id !== effectivePrimaryId)
                  .map((w) => (
                    <option key={w.id} value={w.id}>
                      {w.label}
                    </option>
                  ))}
              </select>
            </label>
          </div>
        )}

        <label className="flex items-center justify-between gap-2 text-[12px] cursor-pointer">
          <span className="text-[var(--text-secondary)]">Subtract blank wells ({analysis.blankSummary.n})</span>
          <input
            type="checkbox"
            checked={subtractBlank}
            onChange={(e) => setSubtractBlank(e.target.checked)}
            className="accent-[var(--accent)] cursor-pointer"
          />
        </label>

        {analysis.blankSummary.n > 0 && (
          <MetricRow
            label="Blank mean ± SD"
            value={`${fmtNum(analysis.blankSummary.mean)} ± ${fmtNum(analysis.blankSummary.sd)}`}
          />
        )}
      </InspectorSection>

      <InspectorSection title="Curve Model & Display">
        <SegmentedControl
          layoutGroup="plate-model"
          fullWidth
          value={model}
          onChange={setModel}
          options={[
            { value: '4pl', label: '4PL' },
            { value: '5pl', label: '5PL' },
            { value: 'linear', label: 'Linear' },
            { value: 'log-log', label: 'Log-Log' },
          ]}
        />

        {(model === '4pl' || model === '5pl') && (
          <div className="flex items-center justify-between gap-2">
            <span className="text-[11.5px] text-[var(--text-secondary)]">Weighting</span>
            <SegmentedControl
              layoutGroup="plate-weight"
              value={weighting}
              onChange={setWeighting}
              options={[
                { value: 'none', label: 'OLS' },
                { value: '1/y', label: '1/y' },
                { value: '1/y2', label: '1/y²' },
              ]}
            />
          </div>
        )}

        {viewMode === 'elisa' && (
          <div className="space-y-1.5 pt-0.5">
            <label className="flex items-center justify-between gap-2 text-[12px] cursor-pointer">
              <span className="text-[var(--text-secondary)]">Log₁₀ Y-axis for unknowns</span>
              <input
                type="checkbox"
                checked={logUnknownY}
                onChange={(e) => setLogUnknownY(e.target.checked)}
                className="accent-[var(--accent)] cursor-pointer"
              />
            </label>
            {analysis.screeningQc && dataset.format === 96 && (
              <label className="flex items-center justify-between gap-2 text-[12px] cursor-pointer">
                <span className="text-[var(--text-secondary)]">Show Z′ control scatter (Panel d)</span>
                <input
                  type="checkbox"
                  checked={showZPanelInElisa}
                  onChange={(e) => setShowZPanelInElisa(e.target.checked)}
                  className="accent-[var(--accent)] cursor-pointer"
                />
              </label>
            )}
          </div>
        )}
      </InspectorSection>

      {/* ELISA Fit Parameters + Standard Recovery + Unknown Summary */}
      {viewMode === 'elisa' && (
        <>
          <InspectorSection title="Standard Curve Fit (95% CI)">
            {analysis.standardCurve ? (
              <div className="divide-y divide-[var(--border-hairline)]">
                <MetricRow label="Goodness of fit" value={`R² = ${analysis.standardCurve.r2.toFixed(4)}`} accent={C.navy} />
                <MetricRow label="RMSE · AICc" value={`${fmtNum(analysis.standardCurve.rmse)} · ${fmtNum(analysis.standardCurve.aicc)}`} />
                {analysis.standardCurve.params.map((p) => (
                  <div key={p.name} className="py-1 text-[11.5px]">
                    <div className="flex items-baseline justify-between gap-2">
                      <span className="text-[var(--text-secondary)]">{p.name}</span>
                      <span className="font-mono font-medium text-[var(--text-primary)] tabular-nums">
                        {fmtNum(p.value)} ± {fmtNum(p.se)}
                      </span>
                    </div>
                    <div className="text-[10.5px] font-mono text-[var(--text-tertiary)] text-right tabular-nums">
                      95% CI [{fmtNum(p.ci95[0])}, {fmtNum(p.ci95[1])}]
                    </div>
                  </div>
                ))}
                <MetricRow
                  label="LLOQ – ULOQ"
                  value={`${fmtNum(analysis.standardCurve.lloq)} – ${fmtNum(analysis.standardCurve.uloq)}`}
                />
                <MetricRow
                  label="Mean std recovery"
                  value={`${fmtNum(analysis.meanRecoveryPct)}%`}
                  accent={
                    Number.isFinite(analysis.meanRecoveryPct) &&
                    analysis.meanRecoveryPct >= 80 &&
                    analysis.meanRecoveryPct <= 120
                      ? C.teal
                      : C.red
                  }
                />
              </div>
            ) : (
              <p className="text-[11.5px] text-[var(--text-tertiary)] m-0">
                Assign ≥ 4 standard wells with concentrations in the layout editor to fit a standard curve.
              </p>
            )}
          </InspectorSection>

          {analysis.unknownGroups.length > 0 && (
            <InspectorSection title={`Interpolated Unknowns (${analysis.unknownGroups.length})`}>
              <div className="space-y-1 max-h-56 overflow-y-auto pr-0.5">
                {analysis.unknownGroups.map((g) => {
                  const isOk = g.flag === 'in_range';
                  const flagLabel =
                    g.flag === 'below_lloq'
                      ? '< LLOQ'
                      : g.flag === 'above_uloq'
                        ? '> ULOQ'
                        : g.flag === 'partial_oor'
                          ? 'Partial OOR'
                          : 'OK';
                  return (
                    <div
                      key={g.sampleName}
                      className="flex items-center justify-between gap-2 px-2 py-1.5 rounded-[7px] bg-[var(--bg-surface)] border border-[var(--border-hairline)] text-[11.5px]"
                    >
                      <div className="min-w-0">
                        <div className="font-medium text-[var(--text-primary)] truncate">
                          {g.sampleName}{' '}
                          <span className="text-[10.5px] text-[var(--text-tertiary)]">({g.dilution}×)</span>
                        </div>
                        <div className="text-[10.5px] font-mono text-[var(--text-secondary)] tabular-nums">
                          {Number.isFinite(g.concMean)
                            ? `${fmtNum(g.concMean)} ± ${fmtNum(g.concSd)} ${dataset.concUnit}`
                            : 'Out of curve bounds'}
                          {Number.isFinite(g.concCvPct) ? ` · CV ${g.concCvPct.toFixed(1)}%` : ''}
                        </div>
                      </div>
                      <span
                        className={[
                          'shrink-0 text-[10px] font-semibold px-1.5 py-0.5 rounded-full',
                          isOk
                            ? 'bg-[var(--status-ok-soft)] text-[var(--status-ok)]'
                            : 'bg-[var(--status-warn-soft)] text-[var(--status-warn)]',
                        ].join(' ')}
                      >
                        {flagLabel}
                      </span>
                    </div>
                  );
                })}
              </div>
            </InspectorSection>
          )}
        </>
      )}

      {/* Screening QC & Per-Compound IC50 Table */}
      {analysis.screeningQc && (viewMode === 'screening' || showZPanelInElisa) && (
        <InspectorSection title="Assay Screening QC (Zhang 1999)">
          <div className="flex items-start gap-2 px-2.5 py-2 rounded-[8px] bg-[var(--bg-surface)] border border-[var(--border-hairline)]">
            {analysis.screeningQc.tier === 'excellent' ? (
              <CheckCircle2 className="w-3.5 h-3.5 text-[var(--status-ok)] mt-0.5 shrink-0" />
            ) : (
              <AlertTriangle className="w-3.5 h-3.5 text-[var(--status-warn)] mt-0.5 shrink-0" />
            )}
            <div className="min-w-0 text-[11.5px]">
              <div className="font-medium text-[var(--text-primary)]">
                Z′-factor = {analysis.screeningQc.zPrime.toFixed(3)} ({analysis.screeningQc.tier})
              </div>
              <div className="text-[10.5px] text-[var(--text-secondary)]">
                S/B = {fmtNum(analysis.screeningQc.sbRatio)}× · S/N = {fmtNum(analysis.screeningQc.snRatio)}
              </div>
            </div>
          </div>
          <div className="divide-y divide-[var(--border-hairline)]">
            <MetricRow
              label={`Pos Ctrl (n=${analysis.screeningQc.posSummary.n})`}
              value={`${fmtNum(analysis.screeningQc.posSummary.mean)} (CV ${fmtNum(analysis.screeningQc.posCvPct)}%)`}
              accent={C.red}
            />
            <MetricRow
              label={`Neg Ctrl (n=${analysis.screeningQc.negSummary.n})`}
              value={`${fmtNum(analysis.screeningQc.negSummary.mean)} (CV ${fmtNum(analysis.screeningQc.negCvPct)}%)`}
              accent={C.navy}
            />
          </div>
        </InspectorSection>
      )}

      {viewMode === 'screening' && analysis.compoundFits.length > 0 && (
        <InspectorSection
          title={`Compound IC50s (${analysis.compoundFits.length})`}
          right={
            <span className="inline-flex items-center gap-1 text-[10.5px] text-[var(--text-tertiary)]">
              <Sliders className="w-3 h-3" /> Click to focus
            </span>
          }
        >
          <div className="space-y-1 max-h-64 overflow-y-auto pr-0.5">
            {analysis.compoundFits.map((c) => {
              const sel = c.name === activeCompoundName;
              return (
                <button
                  key={c.name}
                  type="button"
                  onClick={() => setSelectedCompound(c.name)}
                  className={[
                    'w-full text-left flex items-center justify-between gap-2 px-2 py-1.5 rounded-[7px] border text-[11.5px] cursor-pointer transition-colors',
                    sel
                      ? 'bg-[var(--accent-soft)] border-[var(--accent)]'
                      : 'bg-[var(--bg-surface)] border-[var(--border-hairline)] hover:bg-[var(--bg-hover)]',
                  ].join(' ')}
                >
                  <div className="min-w-0">
                    <div className="font-medium text-[var(--text-primary)] truncate">{c.name}</div>
                    <div className="text-[10.5px] font-mono text-[var(--text-secondary)] tabular-nums">
                      {c.status === 'inactive'
                        ? `> ${fmtNum(c.maxConc)} ${dataset.concUnit}`
                        : `IC50 ${fmtNum(c.ic50)} ${dataset.concUnit} · R² ${Number.isFinite(c.r2) ? c.r2.toFixed(3) : '—'}`}
                    </div>
                  </div>
                  <span
                    className={[
                      'shrink-0 text-[10px] font-semibold px-1.5 py-0.5 rounded-full',
                      c.status === 'active'
                        ? 'bg-[var(--status-ok-soft)] text-[var(--status-ok)]'
                        : c.status === 'partial'
                          ? 'bg-[var(--status-warn-soft)] text-[var(--status-warn)]'
                          : 'bg-[var(--bg-subtle)] text-[var(--text-tertiary)]',
                    ].join(' ')}
                  >
                    {c.status}
                  </span>
                </button>
              );
            })}
          </div>
        </InspectorSection>
      )}
    </div>
  );

  // ── SVG Panel Renderers ─────────────────────────────────────────────────────
  const grayscaleHeatmap = config.paletteId === 'grayscale-pub';
  const unknownWellOor = useMemo(() => {
    const s = new Set<string>();
    for (const u of analysis.unknownWells) {
      if (u.flag === 'below_lloq' || u.flag === 'above_uloq') s.add(u.wellId);
    }
    return s;
  }, [analysis.unknownWells]);

  const renderPanelAHeatmap = () => {
    const { x, y, w, h } = boxA;
    const cbarW = 8;
    const cbarPad = 38; // room for color bar + ticks + vertical unit title
    const headerLeft = 11;
    const headerTop = 21;
    const legendBottom = 14;

    const availW = Math.max(40, w - headerLeft - cbarPad);
    const availH = Math.max(30, h - headerTop - legendBottom);
    const cellSize = Math.min(availW / dataset.cols, availH / dataset.rows);
    const gridW = cellSize * dataset.cols;
    const gridH = cellSize * dataset.rows;
    const gx = x + headerLeft;
    const gy = y + headerTop + (availH - gridH) / 2;

    const minV = analysis.signalMin;
    const maxV = analysis.signalMax;
    const spanV = Math.max(1e-9, maxV - minV);
    const is384 = dataset.format === 384;

    const cbarX = gx + gridW + 7;
    const cbarY = gy;
    const cbarH = gridH;
    const strips = 28;
    const subtitleDefault = `${dataset.format}-well heatmap (${dataset.signalUnit})`;

    return (
      <g>
        <text data-panel-label="true" x={x} y={y + 8} fontSize={J.panelLabelPt} fontWeight="bold" fill={C.charcoal}>
          {formatPanelLabel(0, J)}
        </text>
        <text
          x={x + 11}
          y={y + 8}
          fontSize={pt(J.annotationPt)}
          fill={C.muted}
          {...labels.bindSvgText('pm_p0', 'Panel a Subtitle', subtitleDefault)}
        >
          {labels.get('pm_p0', subtitleDefault)}
        </text>

        {/* Column indices (sparse on 384-well so text stays >= 5 pt without overlap) */}
        {Array.from({ length: dataset.cols }, (_, c) => {
          const show = !is384 ? true : c === 0 || (c + 1) % 4 === 0;
          if (!show) return null;
          return (
            <text
              key={`hc-${c}`}
              x={gx + (c + 0.5) * cellSize}
              y={gy - 3}
              textAnchor="middle"
              fontSize={pt(J.tickLabelPt * 0.92)}
              fill={C.charcoal}
            >
              {c + 1}
            </text>
          );
        })}

        {/* Row indices */}
        {Array.from({ length: dataset.rows }, (_, r) => {
          const show = !is384 ? true : r % 2 === 0;
          if (!show) return null;
          return (
            <text
              key={`hr-${r}`}
              x={gx - 3}
              y={gy + (r + 0.5) * cellSize + 1.8}
              textAnchor="end"
              fontSize={pt(J.tickLabelPt * 0.92)}
              fill={C.charcoal}
            >
              {ROW_LETTERS[r]}
            </text>
          );
        })}

        {/* Plate border */}
        <rect
          x={gx}
          y={gy}
          width={gridW}
          height={gridH}
          fill="#FFFFFF"
          stroke={C.charcoal}
          strokeWidth={J.axisStrokePt * 0.9}
        />

        {/* Well cells with sequential heatmap fill & crisp vector role calls */}
        {Array.from({ length: dataset.rows }, (_, r) =>
          Array.from({ length: dataset.cols }, (_, c) => {
            const wid = wellId(r, c);
            const val = analysis.netGrid[r]?.[c];
            const assign = activeLayout[wid];
            const role = assign?.role ?? 'empty';
            const norm = val !== null && Number.isFinite(val) ? (val - minV) / spanV : 0;
            const cx = gx + c * cellSize;
            const cy = gy + r * cellSize;
            const fill =
              role === 'empty'
                ? '#F7F8FA'
                : val === null
                  ? '#FFFFFF'
                  : sequentialHeatmapColor(norm, grayscaleHeatmap);

            const isOor = unknownWellOor.has(wid);
            const inset = is384 ? 0.45 : 0.7;
            const badgeColor =
              role === 'standard'
                ? C.blue
                : role === 'pos_ctrl'
                  ? C.red
                  : role === 'neg_ctrl'
                    ? C.navy
                    : role === 'blank'
                      ? C.charcoal
                      : null;

            return (
              <g key={wid} onClick={() => setSelectedWell(wid)} style={{ cursor: 'pointer' }}>
                <rect
                  x={cx + inset / 2}
                  y={cy + inset / 2}
                  width={Math.max(0.5, cellSize - inset)}
                  height={Math.max(0.5, cellSize - inset)}
                  fill={fill}
                  stroke={C.grid}
                  strokeWidth={is384 ? 0.25 : 0.35}
                />
                {/* Crisp vector well-role call marks (zero sub-5pt text) */}
                {badgeColor && (
                  <rect
                    x={cx + inset}
                    y={cy + inset}
                    width={Math.max(0.5, cellSize - inset * 2)}
                    height={Math.max(1.1, cellSize * 0.19)}
                    fill={badgeColor}
                  />
                )}
                {isOor && (
                  <line
                    x1={cx + inset * 1.4}
                    y1={cy + cellSize - inset * 1.4}
                    x2={cx + cellSize - inset * 1.4}
                    y2={cy + inset * 1.4}
                    stroke={C.red}
                    strokeWidth={0.85}
                  />
                )}
                {selectedWell === wid && (
                  <rect
                    data-ui="true"
                    x={cx + 0.3}
                    y={cy + 0.3}
                    width={Math.max(0.5, cellSize - 0.6)}
                    height={Math.max(0.5, cellSize - 0.6)}
                    fill="none"
                    stroke={C.red}
                    strokeWidth={1.1}
                  />
                )}
              </g>
            );
          }),
        )}

        {/* Discrete flat-vector sequential color bar (EPS & PDF safe) */}
        {Array.from({ length: strips }, (_, k) => {
          const frac = 1 - k / (strips - 1);
          const sh = cbarH / strips;
          return (
            <rect
              key={`cb-${k}`}
              x={cbarX}
              y={cbarY + k * sh}
              width={cbarW}
              height={sh + 0.25}
              fill={sequentialHeatmapColor(frac, grayscaleHeatmap)}
            />
          );
        })}
        <rect x={cbarX} y={cbarY} width={cbarW} height={cbarH} fill="none" stroke={C.charcoal} strokeWidth={0.5} />
        {[1, 0.5, 0].map((f) => {
          const ty = cbarY + (1 - f) * cbarH;
          const v = minV + f * spanV;
          return (
            <g key={`cbt-${f}`}>
              <line x1={cbarX + cbarW} y1={ty} x2={cbarX + cbarW + 2} y2={ty} stroke={C.charcoal} strokeWidth={0.5} />
              <text x={cbarX + cbarW + 3.5} y={ty + 1.8} fontSize={pt(J.tickLabelPt * 0.92)} fill={C.charcoal}>
                {fmtTick(v)}
              </text>
            </g>
          );
        })}
        <text
          x={cbarX + cbarW + 24}
          y={cbarY + cbarH / 2}
          textAnchor="middle"
          fontSize={pt(J.tickLabelPt)}
          fill={C.charcoal}
          transform={`rotate(-90 ${cbarX + cbarW + 24} ${cbarY + cbarH / 2})`}
          {...labels.bindSvgText('pm_cbar', 'Color Bar Unit', signalAxisLabel)}
        >
          {labels.get('pm_cbar', signalAxisLabel)}
        </text>

        {/* Compact well-call legend directly beneath plate */}
        <g transform={`translate(${gx}, ${gy + gridH + 8.5})`}>
          {(
            [
              { key: 'pm_leg_std', fallback: 'Std', col: C.blue, show: analysis.standardLevels.length > 0 },
              { key: 'pm_leg_unk', fallback: 'Unknown', col: C.teal, show: analysis.unknownWells.length > 0 },
              { key: 'pm_leg_pos', fallback: 'Pos Ctrl', col: C.red, show: !!analysis.screeningQc },
              { key: 'pm_leg_neg', fallback: 'Neg Ctrl', col: C.navy, show: !!analysis.screeningQc },
            ] as const
          )
            .filter((item) => item.show)
            .map((item, idx) => (
              <g key={item.key} transform={`translate(${idx * 40}, 0)`}>
                <rect x={0} y={-3.8} width={5.5} height={3.5} fill={item.col} />
                <text
                  x={7.5}
                  y={-0.3}
                  fontSize={pt(J.legendPt)}
                  fill={C.charcoal}
                  {...labels.bindSvgText(item.key, `Legend: ${item.fallback}`, item.fallback)}
                >
                  {labels.get(item.key, item.fallback)}
                </text>
              </g>
            ))}
        </g>
      </g>
    );
  };

  const renderPanelBStandardCurve = () => {
    const { x, y, w, h } = boxB;
    const px = x + 31;
    const py = y + 17;
    const pw = Math.max(40, w - 38);
    const ph = Math.max(40, h - 38);
    const fit = analysis.standardCurve;
    const subFallback = `${model.toUpperCase()} standard curve & projected unknowns`;

    if (!fit) {
      return (
        <g>
          <text data-panel-label="true" x={x} y={y + 8} fontSize={J.panelLabelPt} fontWeight="bold" fill={C.charcoal}>
            {formatPanelLabel(1, J)}
          </text>
          <text x={x + 11} y={y + 8} fontSize={pt(J.annotationPt)} fill={C.muted}>
            {subFallback}
          </text>
          <text x={px + pw / 2} y={py + ph / 2} textAnchor="middle" fontSize={pt(J.annotationPt)} fill={C.muted}>
            Assign standard wells to fit curve
          </text>
        </g>
      );
    }

    const useLogX = model !== 'linear';
    const allX = [
      ...fit.curvePoints.map((p) => p.x),
      ...analysis.standardLevels.map((s) => s.conc),
      ...analysis.unknownGroups
        .map((u) => u.inWellConcMean)
        .filter((v) => Number.isFinite(v) && v > 0 && v >= fit.lloq * 0.25 && v <= fit.uloq * 4),
    ].filter((v) => Number.isFinite(v) && v > 0);
    const allY = [
      ...fit.curvePoints.map((p) => p.y),
      ...analysis.standardLevels.flatMap((s) => s.netSignals),
      ...analysis.unknownGroups.map((u) => u.signalMean).filter(Number.isFinite),
    ].filter(Number.isFinite);

    const minX = Math.min(...allX);
    const maxX = Math.max(...allX);
    const minLogX = Math.floor(Math.log10(Math.max(1e-6, minX)) * 2) / 2;
    const maxLogX = Math.ceil(Math.log10(Math.max(1e-6, maxX)) * 2) / 2;
    const minY = Math.min(0, ...allY);
    const maxY = Math.max(0.1, ...allY) * 1.08;

    const mapX = (val: number) => {
      if (!useLogX) {
        return px + ((val - 0) / Math.max(1e-9, maxX * 1.06)) * pw;
      }
      const lx = Math.log10(Math.max(1e-9, val));
      return px + ((lx - minLogX) / Math.max(0.1, maxLogX - minLogX)) * pw;
    };
    const mapY = (val: number) => py + ph - ((val - minY) / Math.max(1e-9, maxY - minY)) * ph;

    const curvePts = fit.curvePoints
      .filter((p) => Number.isFinite(p.x) && Number.isFinite(p.y) && p.y >= minY && p.y <= maxY)
      .map((p) => `${mapX(p.x).toFixed(1)},${mapY(p.y).toFixed(1)}`)
      .join(' ');

    const logTicks: number[] = [];
    if (useLogX) {
      for (let e = Math.ceil(minLogX); e <= Math.floor(maxLogX); e++) logTicks.push(e);
    }

    const lloqX = mapX(fit.lloq);
    const uloqX = mapX(fit.uloq);

    return (
      <g>
        <text data-panel-label="true" x={x} y={y + 8} fontSize={J.panelLabelPt} fontWeight="bold" fill={C.charcoal}>
          {formatPanelLabel(1, J)}
        </text>
        <text
          x={x + 11}
          y={y + 8}
          fontSize={pt(J.annotationPt)}
          fill={C.muted}
          {...labels.bindSvgText('pm_p1', 'Panel b Subtitle', subFallback)}
        >
          {labels.get('pm_p1', subFallback)}
        </text>

        {/* LLOQ / ULOQ working-range dashed verticals */}
        {lloqX >= px && lloqX <= px + pw && (
          <g>
            <line x1={lloqX} y1={py} x2={lloqX} y2={py + ph} stroke={C.grid} strokeWidth={0.7} strokeDasharray="2,2" />
            <text x={lloqX + 2} y={py + 7} fontSize={pt(5)} fill={C.muted}>
              LLOQ
            </text>
          </g>
        )}
        {uloqX >= px && uloqX <= px + pw && (
          <g>
            <line x1={uloqX} y1={py} x2={uloqX} y2={py + ph} stroke={C.grid} strokeWidth={0.7} strokeDasharray="2,2" />
            <text x={uloqX - 2} y={py + 7} textAnchor="end" fontSize={pt(5)} fill={C.muted}>
              ULOQ
            </text>
          </g>
        )}

        {/* Fitted curve */}
        <polyline points={curvePts} fill="none" stroke={C.navy} strokeWidth={J.dataStrokePt} />

        {/* Projected unknowns onto the standard curve */}
        {analysis.unknownGroups.map((u) => {
          if (!Number.isFinite(u.signalMean)) return null;
          const inRange = u.flag === 'in_range' && Number.isFinite(u.inWellConcMean) && u.inWellConcMean > 0;
          const projX = inRange
            ? Math.max(px, Math.min(px + pw, mapX(u.inWellConcMean)))
            : u.flag === 'below_lloq'
              ? Math.max(px + 2, lloqX - 6)
              : Math.min(px + pw - 2, uloqX + 6);
          const projY = Math.max(py + 2, Math.min(py + ph - 2, mapY(u.signalMean)));
          const col = inRange ? C.red : C.orange;
          return (
            <g key={`proj-${u.sampleName}`}>
              {inRange && (
                <line
                  x1={projX}
                  y1={projY}
                  x2={projX}
                  y2={py + ph}
                  stroke={col}
                  strokeWidth={0.55}
                  strokeDasharray="1.6,1.6"
                  strokeOpacity={0.7}
                />
              )}
              <polygon
                points={`${projX},${projY - 2.6} ${projX + 2.6},${projY} ${projX},${projY + 2.6} ${projX - 2.6},${projY}`}
                fill={col}
                stroke="#FFFFFF"
                strokeWidth={0.45}
              />
            </g>
          );
        })}

        {/* Standard points: mean ± SD error bars + individual replicates */}
        {analysis.standardLevels.map((st) => {
          const sx = mapX(st.conc);
          const syMean = mapY(st.meanSignal);
          const syHi = mapY(st.meanSignal + st.sdSignal);
          const syLo = mapY(st.meanSignal - st.sdSignal);
          return (
            <g key={`std-${st.conc}`}>
              {st.sdSignal > 0 && (
                <line x1={sx} y1={syHi} x2={sx} y2={syLo} stroke={C.charcoal} strokeWidth={0.6} />
              )}
              <circle cx={sx} cy={syMean} r={2.3} fill={C.blue} stroke={C.charcoal} strokeWidth={0.5} />
            </g>
          );
        })}

        {/* Compact curve legend placed in open corner opposite the curve */}
        <g transform={`translate(${fit.increasing ? px + 5 : px + pw - 42}, ${py + 11})`}>
          <circle cx={2.5} cy={-1.5} r={2.0} fill={C.blue} stroke={C.charcoal} strokeWidth={0.45} />
          <text x={7} y={0} fontSize={pt(5)} fill={C.charcoal}>
            Standards
          </text>
          <polygon points="2.5,4.2 5.0,6.7 2.5,9.2 0,6.7" fill={C.red} />
          <text x={7} y={8.2} fontSize={pt(5)} fill={C.charcoal}>
            Unknowns
          </text>
          {analysis.unknownGroups.some((u) => u.flag === 'below_lloq' || u.flag === 'above_uloq') && (
            <>
              <polygon points="2.5,12.4 5.0,14.9 2.5,17.4 0,14.9" fill={C.orange} />
              <text x={7} y={16.4} fontSize={pt(5)} fill={C.charcoal}>
                OOR
              </text>
            </>
          )}
        </g>

        {/* Inline compact fit equation / metric annotation */}
        <text
          x={fit.increasing ? px + pw - 2 : px + 4}
          y={py + ph - 12}
          textAnchor={fit.increasing ? 'end' : 'start'}
          fontSize={pt(J.legendPt)}
          fontWeight="bold"
          fill={C.navy}
        >
          {model.toUpperCase()} · R² = {fit.r2.toFixed(4)}
        </text>
        {Number.isFinite(fit.ec50True) && (
          <text
            x={fit.increasing ? px + pw - 2 : px + 4}
            y={py + ph - 4.5}
            textAnchor={fit.increasing ? 'end' : 'start'}
            fontSize={pt(J.legendPt)}
            fill={C.charcoal}
          >
            EC50 = {fmtNum(fit.ec50True)} ± {fmtNum(fit.ec50Se)} {dataset.concUnit}
          </text>
        )}

        {/* Open L-axes */}
        <line x1={px} y1={py} x2={px} y2={py + ph} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
        <line x1={px} y1={py + ph} x2={px + pw} y2={py + ph} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />

        {/* X ticks */}
        {useLogX
          ? logTicks.map((e) => {
              const tx = mapX(Math.pow(10, e));
              return (
                <g key={`xt-${e}`}>
                  <line x1={tx} y1={py + ph} x2={tx} y2={py + ph + 2} stroke={C.charcoal} strokeWidth={0.5} />
                  <text x={tx} y={py + ph + 8} textAnchor="middle" fontSize={pt(J.tickLabelPt)} fill={C.charcoal}>
                    {fmtLogTick(e)}
                  </text>
                </g>
              );
            })
          : [0, 0.5, 1].map((f) => {
              const v = f * maxX * 1.06;
              const tx = px + f * pw;
              return (
                <g key={`xtl-${f}`}>
                  <line x1={tx} y1={py + ph} x2={tx} y2={py + ph + 2} stroke={C.charcoal} strokeWidth={0.5} />
                  <text x={tx} y={py + ph + 8} textAnchor="middle" fontSize={pt(J.tickLabelPt)} fill={C.charcoal}>
                    {fmtTick(v)}
                  </text>
                </g>
              );
            })}

        {/* Y ticks */}
        {[0, 0.5, 1].map((f) => {
          const v = minY + f * (maxY - minY);
          const ty = py + (1 - f) * ph;
          return (
            <g key={`yt-${f}`}>
              <line x1={px - 2} y1={ty} x2={px} y2={ty} stroke={C.charcoal} strokeWidth={0.5} />
              <text x={px - 4} y={ty + 1.8} textAnchor="end" fontSize={pt(J.tickLabelPt)} fill={C.charcoal}>
                {fmtTick(v)}
              </text>
            </g>
          );
        })}

        {/* Axis labels */}
        <text
          x={px + pw / 2}
          y={py + ph + 16}
          textAnchor="middle"
          fontSize={pt(J.axisTitlePt)}
          fill={C.charcoal}
          {...labels.bindSvgText('pm_b_x', 'Panel b X-Axis', `Concentration (${dataset.concUnit})`)}
        >
          {labels.get('pm_b_x', `Concentration (${dataset.concUnit})`)}
        </text>
        <text
          x={x + 6}
          y={py + ph / 2}
          textAnchor="middle"
          fontSize={pt(J.axisTitlePt)}
          fill={C.charcoal}
          transform={`rotate(-90 ${x + 6} ${py + ph / 2})`}
          {...labels.bindSvgText('pm_b_y', 'Panel b Y-Axis', signalAxisLabel)}
        >
          {labels.get('pm_b_y', signalAxisLabel)}
        </text>
      </g>
    );
  };

  const renderPanelBDoseResponse = () => {
    const { x, y, w, h } = boxB;
    const px = x + 31;
    const py = y + 17;
    const pw = Math.max(40, w - 38);
    const ph = Math.max(40, h - 38);
    const subFallback = `${model === '5pl' ? '5PL' : '4PL'} compound dose-response curves`;

    const fitted = analysis.compoundFits.filter((c) => c.fit);
    const focused = fitted.find((c) => c.name === activeCompoundName) ?? fitted[0];
    // Show focused compound + up to 4 top active peers for crisp comparison
    const peers = fitted
      .filter((c) => c.name !== focused?.name && c.status === 'active')
      .sort((a, b) => a.ic50 - b.ic50)
      .slice(0, 4);
    const shown = focused ? [focused, ...peers] : [];

    if (shown.length === 0) {
      return (
        <g>
          <text data-panel-label="true" x={x} y={y + 8} fontSize={J.panelLabelPt} fontWeight="bold" fill={C.charcoal}>
            {formatPanelLabel(1, J)}
          </text>
          <text x={x + 11} y={y + 8} fontSize={pt(J.annotationPt)} fill={C.muted}>
            {subFallback}
          </text>
          <text x={px + pw / 2} y={py + ph / 2} textAnchor="middle" fontSize={pt(J.annotationPt)} fill={C.muted}>
            Assign compound dose-response concentrations
          </text>
        </g>
      );
    }

    const allX = shown.flatMap((c) => c.concentrations);
    const allY = shown.flatMap((c) => c.points.map((p) => p.signal));
    const minLogX = Math.floor(Math.log10(Math.max(1e-6, Math.min(...allX))));
    const maxLogX = Math.ceil(Math.log10(Math.max(1e-6, Math.max(...allX))));
    const minY = Math.min(0, ...allY);
    const maxY = Math.max(1, ...allY) * 1.08;

    const mapX = (v: number) => px + ((Math.log10(Math.max(1e-9, v)) - minLogX) / Math.max(0.1, maxLogX - minLogX)) * pw;
    const mapY = (v: number) => py + ph - ((v - minY) / Math.max(1e-9, maxY - minY)) * ph;

    const peerColors = [C.blue, C.teal, C.navy, C.orange];
    const logTicks: number[] = [];
    for (let e = minLogX; e <= maxLogX; e++) logTicks.push(e);

    return (
      <g>
        <text data-panel-label="true" x={x} y={y + 8} fontSize={J.panelLabelPt} fontWeight="bold" fill={C.charcoal}>
          {formatPanelLabel(1, J)}
        </text>
        <text
          x={x + 11}
          y={y + 8}
          fontSize={pt(J.annotationPt)}
          fill={C.muted}
          {...labels.bindSvgText('pm_p1', 'Panel b Subtitle', subFallback)}
        >
          {labels.get('pm_p1', subFallback)}
        </text>

        {/* Peer curves first, then focused compound on top */}
        {peers.map((cmpd, idx) => {
          const col = peerColors[idx % peerColors.length];
          const pts = cmpd
            .fit!.curvePoints.filter((p) => p.x >= Math.pow(10, minLogX) && p.x <= Math.pow(10, maxLogX))
            .map((p) => `${mapX(p.x).toFixed(1)},${mapY(p.y).toFixed(1)}`)
            .join(' ');
          return (
            <polyline
              key={cmpd.name}
              points={pts}
              fill="none"
              stroke={col}
              strokeWidth={J.dataStrokePt * 0.85}
              strokeOpacity={0.75}
            />
          );
        })}

        {focused && focused.fit && (
          <g>
            <polyline
              points={focused.fit.curvePoints
                .filter((p) => p.x >= Math.pow(10, minLogX) && p.x <= Math.pow(10, maxLogX))
                .map((p) => `${mapX(p.x).toFixed(1)},${mapY(p.y).toFixed(1)}`)
                .join(' ')}
              fill="none"
              stroke={C.red}
              strokeWidth={J.dataStrokePt * 1.15}
            />
            {focused.status !== 'inactive' && Number.isFinite(focused.ic50) && (
              <line
                x1={mapX(focused.ic50)}
                y1={mapY((focused.top + focused.bottom) / 2)}
                x2={mapX(focused.ic50)}
                y2={py + ph}
                stroke={C.red}
                strokeWidth={0.7}
                strokeDasharray="2,2"
              />
            )}
            {focused.points.map((p) => (
              <circle
                key={p.wellId}
                cx={mapX(p.conc)}
                cy={mapY(p.signal)}
                r={1.85}
                fill={C.red}
                fillOpacity={0.8}
                stroke="#FFFFFF"
                strokeWidth={0.35}
              />
            ))}
          </g>
        )}

        {/* Compact legend in bottom-left */}
        {shown.slice(0, 5).map((cmpd, idx) => {
          const col = idx === 0 ? C.red : peerColors[(idx - 1) % peerColors.length];
          const ly = py + ph - 6 - (Math.min(5, shown.length) - 1 - idx) * 7.2;
          return (
            <g key={`drleg-${cmpd.name}`} transform={`translate(${px + 4}, ${ly})`}>
              <line x1={0} y1={-1.5} x2={7} y2={-1.5} stroke={col} strokeWidth={idx === 0 ? 1.4 : 1.0} />
              <text x={9.5} y={0} fontSize={pt(5)} fontWeight={idx === 0 ? 'bold' : 'normal'} fill={C.charcoal}>
                {cmpd.name} ({cmpd.status === 'inactive' ? '>max' : `${fmtNum(cmpd.ic50)} ${dataset.concUnit}`})
              </text>
            </g>
          );
        })}

        {/* Open L-axes */}
        <line x1={px} y1={py} x2={px} y2={py + ph} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
        <line x1={px} y1={py + ph} x2={px + pw} y2={py + ph} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />

        {logTicks.map((e) => {
          const tx = mapX(Math.pow(10, e));
          return (
            <g key={`drx-${e}`}>
              <line x1={tx} y1={py + ph} x2={tx} y2={py + ph + 2} stroke={C.charcoal} strokeWidth={0.5} />
              <text x={tx} y={py + ph + 8} textAnchor="middle" fontSize={pt(J.tickLabelPt)} fill={C.charcoal}>
                {fmtLogTick(e)}
              </text>
            </g>
          );
        })}
        {[0, 0.5, 1].map((f) => {
          const v = minY + f * (maxY - minY);
          const ty = py + (1 - f) * ph;
          return (
            <g key={`dry-${f}`}>
              <line x1={px - 2} y1={ty} x2={px} y2={ty} stroke={C.charcoal} strokeWidth={0.5} />
              <text x={px - 4} y={ty + 1.8} textAnchor="end" fontSize={pt(J.tickLabelPt)} fill={C.charcoal}>
                {fmtTick(v)}
              </text>
            </g>
          );
        })}

        <text
          x={px + pw / 2}
          y={py + ph + 16}
          textAnchor="middle"
          fontSize={pt(J.axisTitlePt)}
          fill={C.charcoal}
          {...labels.bindSvgText('pm_b_x', 'Panel b X-Axis', `Concentration (${dataset.concUnit})`)}
        >
          {labels.get('pm_b_x', `Concentration (${dataset.concUnit})`)}
        </text>
        <text
          x={x + 6}
          y={py + ph / 2}
          textAnchor="middle"
          fontSize={pt(J.axisTitlePt)}
          fill={C.charcoal}
          transform={`rotate(-90 ${x + 6} ${py + ph / 2})`}
          {...labels.bindSvgText('pm_b_y', 'Panel b Y-Axis', signalAxisLabel)}
        >
          {labels.get('pm_b_y', signalAxisLabel)}
        </text>
      </g>
    );
  };

  const renderPanelCUnknowns = () => {
    const { x, y, w, h } = boxC;
    const px = x + 33;
    const py = y + 17;
    const pw = Math.max(40, w - 42);
    const ph = Math.max(40, h - 44);
    const groups = analysis.unknownGroups;
    const subFallback = 'Interpolated unknowns (points + mean ± SD)';

    if (groups.length === 0 || !analysis.standardCurve) {
      return (
        <g>
          <text data-panel-label="true" x={x} y={y + 8} fontSize={J.panelLabelPt} fontWeight="bold" fill={C.charcoal}>
            {formatPanelLabel(2, J)}
          </text>
          <text x={x + 11} y={y + 8} fontSize={pt(J.annotationPt)} fill={C.muted}>
            {subFallback}
          </text>
          <text x={px + pw / 2} y={py + ph / 2} textAnchor="middle" fontSize={pt(J.annotationPt)} fill={C.muted}>
            Assign unknowns and standards to interpolate concentrations
          </text>
        </g>
      );
    }

    const fit = analysis.standardCurve;
    const allPosConcs = groups
      .flatMap((g) => g.wells.map((wl) => wl.adjustedConc))
      .filter((v) => Number.isFinite(v) && v > 0);
    const minPos = allPosConcs.length ? Math.min(...allPosConcs, fit.lloq) : fit.lloq;
    const maxPos = allPosConcs.length ? Math.max(...allPosConcs, fit.uloq) : fit.uloq;

    const minLogY = Math.floor(Math.log10(Math.max(1e-3, minPos * 0.5)));
    const maxLogY = Math.ceil(Math.log10(Math.max(10, maxPos * 1.4)));
    const maxLinY = maxPos * 1.15;

    const mapY = (val: number) => {
      if (logUnknownY) {
        const ly = Math.log10(Math.max(Math.pow(10, minLogY), val));
        return py + ph - ((ly - minLogY) / Math.max(0.5, maxLogY - minLogY)) * ph;
      }
      return py + ph - (Math.max(0, val) / Math.max(1e-9, maxLinY)) * ph;
    };

    const slotW = pw / groups.length;
    const logSpanCount = maxLogY - minLogY + 1;
    const logStride = logSpanCount > 6 ? 2 : 1;
    const yTicks = logUnknownY
      ? Array.from({ length: logSpanCount }, (_, i) => minLogY + i).filter((_, i) => i % logStride === 0)
      : [0, 0.5, 1];

    return (
      <g>
        <text data-panel-label="true" x={x} y={y + 8} fontSize={J.panelLabelPt} fontWeight="bold" fill={C.charcoal}>
          {formatPanelLabel(2, J)}
        </text>
        <text
          x={x + 11}
          y={y + 8}
          fontSize={pt(J.annotationPt)}
          fill={C.muted}
          {...labels.bindSvgText('pm_p2', 'Panel c Subtitle', subFallback)}
        >
          {labels.get('pm_p2', subFallback)}
        </text>

        {/* Subtle horizontal LLOQ reference baseline */}
        {(() => {
          const ly = mapY(fit.lloq);
          if (ly < py || ly > py + ph) return null;
          return (
            <g>
              <line x1={px} y1={ly} x2={px + pw} y2={ly} stroke={C.grid} strokeWidth={0.7} strokeDasharray="2.5,2" />
              <text x={px + pw - 2} y={ly - 2} textAnchor="end" fontSize={pt(5)} fill={C.muted}>
                1× LLOQ
              </text>
            </g>
          );
        })()}

        {/* Individual replicate points (controlled jitter) + mean horizontal bar + ± SD whiskers */}
        {groups.map((g, gIdx) => {
          const cx = px + (gIdx + 0.5) * slotW;
          const isOk = g.flag === 'in_range';
          const col = isOk ? C.teal : C.orange;
          const validPts = g.wells.filter((wl) => Number.isFinite(wl.adjustedConc) && wl.adjustedConc > 0);
          const halfBar = Math.min(8, slotW * 0.24);

          return (
            <g key={g.sampleName}>
              {/* SD whiskers & mean bar */}
              {Number.isFinite(g.concMean) && g.concMean > 0 && (
                <>
                  {Number.isFinite(g.concSd) && g.concSd > 0 && (
                    <g>
                      <line
                        x1={cx}
                        y1={Math.max(py, mapY(g.concMean + g.concSd))}
                        x2={cx}
                        y2={Math.min(py + ph, mapY(Math.max(1e-6, g.concMean - g.concSd)))}
                        stroke={C.charcoal}
                        strokeWidth={0.75}
                      />
                      <line
                        x1={cx - 2.5}
                        y1={Math.max(py, mapY(g.concMean + g.concSd))}
                        x2={cx + 2.5}
                        y2={Math.max(py, mapY(g.concMean + g.concSd))}
                        stroke={C.charcoal}
                        strokeWidth={0.65}
                      />
                      <line
                        x1={cx - 2.5}
                        y1={Math.min(py + ph, mapY(Math.max(1e-6, g.concMean - g.concSd)))}
                        x2={cx + 2.5}
                        y2={Math.min(py + ph, mapY(Math.max(1e-6, g.concMean - g.concSd)))}
                        stroke={C.charcoal}
                        strokeWidth={0.65}
                      />
                    </g>
                  )}
                  <line
                    x1={cx - halfBar}
                    y1={Math.max(py, Math.min(py + ph, mapY(g.concMean)))}
                    x2={cx + halfBar}
                    y2={Math.max(py, Math.min(py + ph, mapY(g.concMean)))}
                    stroke={C.charcoal}
                    strokeWidth={1.35}
                  />
                </>
              )}

              {/* Individual replicate dots */}
              {validPts.map((wl, pIdx) => {
                const jitter = validPts.length > 1 ? ((pIdx / (validPts.length - 1)) - 0.5) * Math.min(8, slotW * 0.28) : 0;
                const cy = Math.max(py + 2, Math.min(py + ph - 2, mapY(wl.adjustedConc)));
                return (
                  <circle
                    key={wl.wellId}
                    cx={cx + jitter}
                    cy={cy}
                    r={2.0}
                    fill={col}
                    fillOpacity={0.85}
                    stroke={C.charcoal}
                    strokeWidth={0.4}
                  />
                );
              })}

              {/* Out-of-range flag tag + boundary arrow when signal saturated beyond asymptote */}
              {!isOk && (
                <g>
                  {validPts.length === 0 && (
                    <polygon
                      points={
                        g.flag === 'above_uloq'
                          ? `${cx},${py + 10} ${cx - 2.6},${py + 14.5} ${cx + 2.6},${py + 14.5}`
                          : `${cx},${py + ph - 10} ${cx - 2.6},${py + ph - 14.5} ${cx + 2.6},${py + ph - 14.5}`
                      }
                      fill={C.orange}
                      stroke={C.charcoal}
                      strokeWidth={0.45}
                    />
                  )}
                  <text
                    x={cx}
                    y={g.flag === 'above_uloq' ? py + 7.5 : py + ph - 3.5}
                    textAnchor="middle"
                    fontSize={pt(5)}
                    fontWeight="bold"
                    fill={C.red}
                  >
                    {g.flag === 'below_lloq' ? '<LLOQ' : '>ULOQ'}
                  </text>
                </g>
              )}

              {/* Sample label (angled cleanly when crowded) */}
              <text
                x={cx}
                y={py + ph + 7}
                textAnchor={groups.length > 6 ? 'end' : 'middle'}
                fontSize={pt(J.tickLabelPt * 0.92)}
                fill={C.charcoal}
                transform={groups.length > 6 ? `rotate(-28 ${cx} ${py + ph + 7})` : undefined}
              >
                {g.sampleName.length > 12 ? `${g.sampleName.slice(0, 11)}…` : g.sampleName}
              </text>
            </g>
          );
        })}

        {/* Open L-axes */}
        <line x1={px} y1={py} x2={px} y2={py + ph} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
        <line x1={px} y1={py + ph} x2={px + pw} y2={py + ph} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />

        {yTicks.map((t) => {
          const val = logUnknownY ? Math.pow(10, t) : t * maxLinY;
          const ty = mapY(val);
          return (
            <g key={`uy-${t}`}>
              <line x1={px - 2} y1={ty} x2={px} y2={ty} stroke={C.charcoal} strokeWidth={0.5} />
              <text x={px - 4} y={ty + 1.8} textAnchor="end" fontSize={pt(J.tickLabelPt)} fill={C.charcoal}>
                {logUnknownY ? fmtLogTick(t) : fmtTick(val)}
              </text>
            </g>
          );
        })}

        <text
          x={x + 6}
          y={py + ph / 2}
          textAnchor="middle"
          fontSize={pt(J.axisTitlePt)}
          fill={C.charcoal}
          transform={`rotate(-90 ${x + 6} ${py + ph / 2})`}
          {...labels.bindSvgText('pm_c_y', 'Panel c Value Axis', `Concentration (${dataset.concUnit})`)}
        >
          {labels.get('pm_c_y', `Concentration (${dataset.concUnit})`)}
        </text>
      </g>
    );
  };

  const renderPanelCPotency = () => {
    const { x, y, w, h } = boxC;
    const px = x + 48;
    const py = y + 17;
    const pw = Math.max(40, w - 58);
    const ph = Math.max(40, h - 38);
    const subFallback = 'Per-compound potency (IC50 ± 95% CI)';

    const maxRows = Math.min(12, Math.max(6, Math.floor(ph / 7.5)));
    const ranked = [...analysis.compoundFits]
      .sort((a, b) => {
        const av = a.status === 'inactive' || !Number.isFinite(a.ic50) ? Infinity : a.ic50;
        const bv = b.status === 'inactive' || !Number.isFinite(b.ic50) ? Infinity : b.ic50;
        return av - bv;
      })
      .slice(0, maxRows);

    if (ranked.length === 0) {
      return (
        <g>
          <text data-panel-label="true" x={x} y={y + 8} fontSize={J.panelLabelPt} fontWeight="bold" fill={C.charcoal}>
            {formatPanelLabel(2, J)}
          </text>
          <text x={x + 11} y={y + 8} fontSize={pt(J.annotationPt)} fill={C.muted}>
            {subFallback}
          </text>
        </g>
      );
    }

    const minC = Math.min(...ranked.map((r) => r.minConc));
    const maxC = Math.max(...ranked.map((r) => r.maxConc));
    const minLog = Math.floor(Math.log10(Math.max(1e-3, minC)));
    const maxLog = Math.ceil(Math.log10(Math.max(10, maxC * 1.4)));
    const mapX = (v: number) => px + ((Math.log10(Math.max(1e-6, v)) - minLog) / Math.max(0.5, maxLog - minLog)) * pw;
    const stepY = ph / ranked.length;
    const cutoffX = mapX(maxC);

    const logTicks: number[] = [];
    for (let e = minLog; e <= maxLog; e++) logTicks.push(e);

    return (
      <g>
        <text data-panel-label="true" x={x} y={y + 8} fontSize={J.panelLabelPt} fontWeight="bold" fill={C.charcoal}>
          {formatPanelLabel(2, J)}
        </text>
        <text
          x={x + 11}
          y={y + 8}
          fontSize={pt(J.annotationPt)}
          fill={C.muted}
          {...labels.bindSvgText('pm_p2', 'Panel c Subtitle', subFallback)}
        >
          {labels.get('pm_p2', subFallback)}
        </text>

        {/* Max tested concentration cutoff line */}
        <line x1={cutoffX} y1={py} x2={cutoffX} y2={py + ph} stroke={C.grid} strokeWidth={0.75} strokeDasharray="2.5,2" />
        <text x={cutoffX - 2} y={py + 7} textAnchor="end" fontSize={pt(5)} fill={C.muted}>
          Max conc
        </text>

        {ranked.map((cmpd, idx) => {
          const cy = py + (idx + 0.5) * stepY;
          const isFocus = cmpd.name === activeCompoundName;
          const isInactive = cmpd.status === 'inactive' || !Number.isFinite(cmpd.ic50);
          const col = isFocus ? C.red : cmpd.status === 'active' ? C.teal : cmpd.status === 'partial' ? C.orange : C.muted;
          const cx = isInactive ? cutoffX : Math.max(px, Math.min(px + pw, mapX(cmpd.ic50)));
          const ciLo =
            !isInactive && Number.isFinite(cmpd.ic50LogCi95[0])
              ? Math.max(px, Math.min(px + pw, mapX(cmpd.ic50LogCi95[0])))
              : cx;
          const ciHi =
            !isInactive && Number.isFinite(cmpd.ic50LogCi95[1])
              ? Math.max(px, Math.min(px + pw, mapX(cmpd.ic50LogCi95[1])))
              : cx;

          return (
            <g key={cmpd.name} onClick={() => setSelectedCompound(cmpd.name)} style={{ cursor: 'pointer' }}>
              <line x1={px} y1={cy} x2={px + pw} y2={cy} stroke={C.grid} strokeWidth={0.35} />
              <text
                x={px - 3.5}
                y={cy + 1.8}
                textAnchor="end"
                fontSize={pt(5)}
                fontWeight={isFocus ? 'bold' : 'normal'}
                fill={isFocus ? C.red : C.charcoal}
              >
                {cmpd.name.length > 11 ? `${cmpd.name.slice(0, 10)}…` : cmpd.name}
              </text>
              {!isInactive && ciHi > ciLo && (
                <line x1={ciLo} y1={cy} x2={ciHi} y2={cy} stroke={col} strokeWidth={0.9} />
              )}
              {isInactive ? (
                <polygon
                  points={`${cx - 2},${cy - 2} ${cx + 2.5},${cy} ${cx - 2},${cy + 2}`}
                  fill={C.muted}
                />
              ) : (
                <circle cx={cx} cy={cy} r={isFocus ? 2.5 : 2.0} fill={col} stroke="#FFFFFF" strokeWidth={0.4} />
              )}
            </g>
          );
        })}

        {/* Open L-axes */}
        <line x1={px} y1={py} x2={px} y2={py + ph} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
        <line x1={px} y1={py + ph} x2={px + pw} y2={py + ph} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />

        {logTicks.map((e) => {
          const tx = mapX(Math.pow(10, e));
          return (
            <g key={`px-${e}`}>
              <line x1={tx} y1={py + ph} x2={tx} y2={py + ph + 2} stroke={C.charcoal} strokeWidth={0.5} />
              <text x={tx} y={py + ph + 8} textAnchor="middle" fontSize={pt(J.tickLabelPt)} fill={C.charcoal}>
                {fmtLogTick(e)}
              </text>
            </g>
          );
        })}

        <text
          x={px + pw / 2}
          y={py + ph + 16}
          textAnchor="middle"
          fontSize={pt(J.axisTitlePt)}
          fill={C.charcoal}
          {...labels.bindSvgText('pm_c_y', 'Panel c Value Axis', `IC50 (${dataset.concUnit})`)}
        >
          {labels.get('pm_c_y', `IC50 (${dataset.concUnit})`)}
        </text>
      </g>
    );
  };

  const renderPanelDZPrime = () => {
    const qc = analysis.screeningQc;
    if (!qc) return null;
    const { x, y, w, h } = boxD;
    const px = x + 31;
    const py = y + 17;
    const pw = Math.max(40, w - 38);
    const ph = Math.max(40, h - 38);
    const totalWells = dataset.rows * dataset.cols;

    const allVals = [
      ...qc.posWells.map((p) => p.value),
      ...qc.negWells.map((p) => p.value),
      ...qc.otherWells.map((p) => p.value),
      qc.posSummary.mean + 3 * qc.posSummary.sd,
      qc.posSummary.mean - 3 * qc.posSummary.sd,
      qc.negSummary.mean + 3 * qc.negSummary.sd,
      qc.negSummary.mean - 3 * qc.negSummary.sd,
    ].filter(Number.isFinite);

    const minY = Math.min(0, ...allVals);
    const maxY = Math.max(1e-3, ...allVals) * 1.08;
    const mapX = (idx: number) => px + ((idx - 1) / Math.max(1, totalWells - 1)) * pw;
    const mapY = (v: number) => py + ph - ((v - minY) / Math.max(1e-9, maxY - minY)) * ph;

    const posMeanY = mapY(qc.posSummary.mean);
    const negMeanY = mapY(qc.negSummary.mean);
    const posBoundY =
      qc.assayDirection === 'inhibition'
        ? mapY(qc.posSummary.mean + 3 * qc.posSummary.sd)
        : mapY(qc.posSummary.mean - 3 * qc.posSummary.sd);
    const negBoundY =
      qc.assayDirection === 'inhibition'
        ? mapY(qc.negSummary.mean - 3 * qc.negSummary.sd)
        : mapY(qc.negSummary.mean + 3 * qc.negSummary.sd);

    const subFallback = "Screening QC (Z′-factor & controls)";

    return (
      <g>
        <text data-panel-label="true" x={x} y={y + 8} fontSize={J.panelLabelPt} fontWeight="bold" fill={C.charcoal}>
          {formatPanelLabel(3, J)}
        </text>
        <text
          x={x + 11}
          y={y + 8}
          fontSize={pt(J.annotationPt)}
          fill={C.muted}
          {...labels.bindSvgText('pm_p3', 'Panel d Subtitle', subFallback)}
        >
          {labels.get('pm_p3', subFallback)}
        </text>

        {/* ±3σ Z' separation window lines */}
        <line x1={px} y1={posMeanY} x2={px + pw} y2={posMeanY} stroke={C.red} strokeWidth={0.85} />
        <line x1={px} y1={posBoundY} x2={px + pw} y2={posBoundY} stroke={C.red} strokeWidth={0.6} strokeDasharray="2,2" />
        <line x1={px} y1={negMeanY} x2={px + pw} y2={negMeanY} stroke={C.navy} strokeWidth={0.85} />
        <line x1={px} y1={negBoundY} x2={px + pw} y2={negBoundY} stroke={C.navy} strokeWidth={0.6} strokeDasharray="2,2" />

        {/* Subtle test/compound wells in background */}
        {qc.otherWells.map((wl) => (
          <circle
            key={`o-${wl.wellId}`}
            cx={mapX(wl.wellIndex)}
            cy={mapY(wl.value)}
            r={1.1}
            fill={C.muted}
            fillOpacity={0.28}
          />
        ))}

        {/* Positive control scatter */}
        {qc.posWells.map((wl) => (
          <circle
            key={`p-${wl.wellId}`}
            cx={mapX(wl.wellIndex)}
            cy={mapY(wl.value)}
            r={1.75}
            fill={C.red}
            fillOpacity={0.85}
          />
        ))}

        {/* Negative control scatter */}
        {qc.negWells.map((wl) => (
          <circle
            key={`n-${wl.wellId}`}
            cx={mapX(wl.wellIndex)}
            cy={mapY(wl.value)}
            r={1.75}
            fill={C.navy}
            fillOpacity={0.85}
          />
        ))}

        {/* Inline Z' & S/B readout centered inside separation band */}
        {(() => {
          const midY = Math.max(py + 12, Math.min(py + ph - 12, (posBoundY + negBoundY) / 2));
          return (
            <g>
              <text
                x={px + pw / 2}
                y={midY - 1}
                textAnchor="middle"
                fontSize={pt(J.annotationPt)}
                fontWeight="bold"
                fill={qc.tier === 'excellent' ? C.teal : C.red}
                stroke="#FFFFFF"
                strokeWidth={1.8}
                paintOrder="stroke"
              >
                Z′ = {qc.zPrime.toFixed(3)} · S/B = {fmtNum(qc.sbRatio)}×
              </text>
              <text
                x={px + pw / 2}
                y={midY + 7}
                textAnchor="middle"
                fontSize={pt(5)}
                fill={C.muted}
                stroke="#FFFFFF"
                strokeWidth={1.4}
                paintOrder="stroke"
              >
                dashed lines = μ ± 3σ
              </text>
            </g>
          );
        })()}

        {/* Open L-axes */}
        <line x1={px} y1={py} x2={px} y2={py + ph} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
        <line x1={px} y1={py + ph} x2={px + pw} y2={py + ph} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />

        {[1, Math.round(totalWells / 2), totalWells].map((idx) => (
          <g key={`zpx-${idx}`}>
            <line x1={mapX(idx)} y1={py + ph} x2={mapX(idx)} y2={py + ph + 2} stroke={C.charcoal} strokeWidth={0.5} />
            <text x={mapX(idx)} y={py + ph + 8} textAnchor="middle" fontSize={pt(J.tickLabelPt)} fill={C.charcoal}>
              {idx}
            </text>
          </g>
        ))}
        {[0, 0.5, 1].map((f) => {
          const v = minY + f * (maxY - minY);
          const ty = py + (1 - f) * ph;
          return (
            <g key={`zpy-${f}`}>
              <line x1={px - 2} y1={ty} x2={px} y2={ty} stroke={C.charcoal} strokeWidth={0.5} />
              <text x={px - 4} y={ty + 1.8} textAnchor="end" fontSize={pt(J.tickLabelPt)} fill={C.charcoal}>
                {fmtTick(v)}
              </text>
            </g>
          );
        })}

        <text
          x={px + pw / 2}
          y={py + ph + 16}
          textAnchor="middle"
          fontSize={pt(J.axisTitlePt)}
          fill={C.charcoal}
          {...labels.bindSvgText('pm_d_x', 'Panel d X-Axis', 'Well index (column order)')}
        >
          {labels.get('pm_d_x', 'Well index (column order)')}
        </text>
        <text
          x={x + 6}
          y={py + ph / 2}
          textAnchor="middle"
          fontSize={pt(J.axisTitlePt)}
          fill={C.charcoal}
          transform={`rotate(-90 ${x + 6} ${py + ph / 2})`}
          {...labels.bindSvgText('pm_d_y', 'Panel d Y-Axis', dataset.signalUnit)}
        >
          {labels.get('pm_d_y', dataset.signalUnit)}
        </text>
      </g>
    );
  };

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
        baseFilename={`PlateMap_${dataset.format}w_${viewMode}`}
        title={`PlateMap — ${dataset.name}`}
        studioName="PlateMap"
        storageKey={`platemap.${viewMode}`}
        methodsText={methodsText}
        csvExport={csvExport}
        codeExport={codeExport}
        footerExtra={
          editorOpen ? (
            <PlateLayoutEditor
              dataset={dataset}
              layout={activeLayout}
              analysis={analysis}
              colors={C}
              selectedWell={selectedWell}
              onSelectWell={setSelectedWell}
              onChangeLayout={setActiveLayout}
              onResetLayout={resetActiveLayout}
            />
          ) : null
        }
      >
        <svg
          ref={svgRef}
          viewBox={`0 0 ${W} ${H}`}
          className="w-full h-auto block select-none"
          style={{ fontFamily: J.fontFamily }}
        >
          {!config.transparentBg && <rect data-bg="paper" x={0} y={0} width={W} height={H} fill="#FFFFFF" />}
          {renderPanelAHeatmap()}
          {viewMode === 'elisa' ? renderPanelBStandardCurve() : renderPanelBDoseResponse()}
          {viewMode === 'elisa' ? renderPanelCUnknowns() : renderPanelCPotency()}
          {showPanelD && renderPanelDZPrime()}
        </svg>
      </PublicationFrame>
    </StudioWorkbench>
  );
};

export default PlateMapStudio;
