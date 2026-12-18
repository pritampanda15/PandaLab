import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { AlertTriangle, CheckCircle2, Info, Plus, RotateCcw, Trash2 } from 'lucide-react';
import type { StudioProps } from '../types';
import { formatPanelLabel } from '../../lib/journalPresets';
import { usePersistentState } from '../../lib/projectStore';
import { PublicationFrame } from '../../components/shared/PublicationFrame';
import { StudioWorkbench } from '../../components/shared/StudioWorkbench';
import { EditableFieldDef, useFigureLabels } from '../../components/shared/InlineFigureEditor';
import { MagneticDropZone } from '../../components/shared/MagneticDropZone';
import { InspectorSection, MetricRow, SegmentedControl, SliderControl } from '../../components/shared/InspectorPrimitives';
import {
  analyzeGel,
  CalibrationModel,
  createDemoDnaAgaroseGel,
  createDemoProteinSdsPageGel,
  decodeGelImageFile,
  defaultGelOptions,
  DetectedBand,
  evalPchipSpline,
  formatBandSize,
  GelImage,
  GelPolarity,
  LADDER_LIST,
  LADDER_PRESETS,
  LadderPresetId,
  LaneBounds,
  ManualBandEdits,
  renderGelToDataUrl,
} from './gelEngine';
import { generateGelCodeExport } from './codegen';

// ── Geometry & Label Deconfliction Helpers ───────────────────────────────────

interface PlacedLabel<T> {
  item: T;
  anchorY: number;
  labelY: number;
}

/** Iteratively nudge vertically crowded SVG labels apart so vector text never collides */
function placeVerticalLabels<T>(
  items: { item: T; y: number }[],
  minGapPt: number,
  yMin: number,
  yMax: number,
): PlacedLabel<T>[] {
  if (items.length === 0) return [];
  const sorted = [...items].sort((a, b) => a.y - b.y);
  const ys = sorted.map((d) => Math.max(yMin, Math.min(yMax, d.y)));

  for (let iter = 0; iter < 16; iter++) {
    let moved = false;
    for (let i = 1; i < ys.length; i++) {
      const gap = ys[i] - ys[i - 1];
      if (gap < minGapPt) {
        const push = (minGapPt - gap) * 0.52;
        ys[i - 1] -= push;
        ys[i] += push;
        moved = true;
      }
    }
    if (ys[0] < yMin) ys[0] = yMin;
    if (ys[ys.length - 1] > yMax) ys[ys.length - 1] = yMax;
    for (let i = 1; i < ys.length; i++) {
      if (ys[i] < ys[i - 1] + minGapPt) ys[i] = ys[i - 1] + minGapPt;
    }
    for (let i = ys.length - 2; i >= 0; i--) {
      if (ys[i] > ys[i + 1] - minGapPt) ys[i] = ys[i + 1] - minGapPt;
    }
    ys[0] = Math.max(yMin, ys[0]);
    ys[ys.length - 1] = Math.min(yMax, ys[ys.length - 1]);
    if (!moved) break;
  }

  return sorted.map((d, i) => ({
    item: d.item,
    anchorY: d.y,
    labelY: ys[i],
  }));
}

function niceLogTicks(minSize: number, maxSize: number, unit: 'bp' | 'kDa'): number[] {
  const candidates =
    unit === 'bp'
      ? [50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000]
      : [5, 10, 20, 35, 50, 75, 100, 150, 250, 500];
  const inside = candidates.filter((v) => v >= minSize * 0.85 && v <= maxSize * 1.15);
  if (inside.length <= 6) return inside;
  // Thin evenly in log space
  const step = Math.ceil(inside.length / 5);
  const picked = inside.filter((_, idx) => idx % step === 0 || idx === inside.length - 1);
  return picked;
}

function fmtIntensity(v: number): string {
  if (!Number.isFinite(v)) return '0';
  if (v >= 1e6) return `${(v / 1e6).toFixed(1)}M`;
  if (v >= 1e3) return `${(v / 1e3).toFixed(1)}k`;
  return String(Math.round(v));
}

function truncateText(s: string, maxChars: number): string {
  return s.length <= maxChars ? s : `${s.slice(0, Math.max(1, maxChars - 1))}…`;
}

// ── Studio Component ─────────────────────────────────────────────────────────

export const GelMapStudio: React.FC<StudioProps> = ({ config, styleState, onUpdateStyle, externalFile }) => {
  const svgRef = useRef<SVGSVGElement | null>(null);
  const labels = useFigureLabels('gelmap');

  // Persisted JSON-serializable settings (never raw image pixels)
  const [demoPreset, setDemoPreset] = usePersistentState<'dna' | 'protein'>('gelmap.demoPreset', 'dna');
  const [polarityOverride, setPolarityOverride] = usePersistentState<GelPolarity | null>('gelmap.polarity', null);
  const [invertDisplay, setInvertDisplay] = usePersistentState<boolean>('gelmap.invertDisplay', false);
  const [showSatOverlay, setShowSatOverlay] = usePersistentState<boolean>('gelmap.showSatOverlay', true);
  const [ladderIdOverride, setLadderIdOverride] = usePersistentState<LadderPresetId | null>('gelmap.ladderId', null);
  const [ladderLaneIndex, setLadderLaneIndex] = usePersistentState<number>('gelmap.ladderLaneIndex', 0);
  const [calibrationModel, setCalibrationModel] = usePersistentState<CalibrationModel>('gelmap.calModel', 'spline');
  const [laneCountOverride, setLaneCountOverride] = usePersistentState<number | null>('gelmap.laneCount', null);
  const [ballRadiusPx, setBallRadiusPx] = usePersistentState<number>('gelmap.ballRadius', 22);
  const [sensitivity, setSensitivity] = usePersistentState<number>('gelmap.sensitivity', 0.7);
  const [ladderLoadOverride, setLadderLoadOverride] = usePersistentState<number | null>('gelmap.ladderLoadUg', null);
  const [selectedLaneIdx, setSelectedLaneIdx] = usePersistentState<number>('gelmap.selectedLane', 2);
  const [tableScope, setTableScope] = usePersistentState<'all' | 'selected'>('gelmap.tableScope', 'all');
  const [showCallouts, setShowCallouts] = usePersistentState<boolean>('gelmap.showCallouts', true);

  // Ephemeral image + per-image interactive geometry state
  const [uploadedImage, setUploadedImage] = useState<GelImage | null>(null);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [customLanes, setCustomLanes] = useState<LaneBounds[] | null>(null);
  const [manualEdits, setManualEdits] = useState<ManualBandEdits>({ addedYs: {}, removedYs: {} });
  const [bandEditMode, setBandEditMode] = useState<'inspect' | 'add' | 'remove'>('inspect');

  // Preloaded procedurally generated simulated demo gels (memoized once)
  const demoDna = useMemo(() => createDemoDnaAgaroseGel(), []);
  const demoProtein = useMemo(() => createDemoProteinSdsPageGel(), []);
  const activeImage = uploadedImage ?? (demoPreset === 'dna' ? demoDna : demoProtein);

  const handleFiles = useCallback(
    async (files: File[]) => {
      const f = files[0];
      if (!f) return;
      setUploadError(null);
      try {
        const decoded = await decodeGelImageFile(f);
        setUploadedImage(decoded);
        setCustomLanes(null);
        setManualEdits({ addedYs: {}, removedYs: {} });
        setPolarityOverride(decoded.defaultPolarity);
        setLadderIdOverride(decoded.defaultLadderId);
        setLadderLoadOverride(null);
        setLaneCountOverride(null);
        setLadderLaneIndex(0);
        setSelectedLaneIdx(1);
        setBallRadiusPx(Math.max(12, Math.min(48, Math.round(decoded.height * 0.045))));
      } catch (err) {
        setUploadError(err instanceof Error ? err.message : 'Unable to decode gel image.');
      }
    },
    [
      setPolarityOverride,
      setLadderIdOverride,
      setLadderLoadOverride,
      setLaneCountOverride,
      setLadderLaneIndex,
      setSelectedLaneIdx,
      setBallRadiusPx,
    ],
  );

  useEffect(() => {
    if (externalFile) void handleFiles([externalFile]);
  }, [externalFile, handleFiles]);

  const switchDemo = useCallback(
    (kind: 'dna' | 'protein') => {
      setUploadedImage(null);
      setUploadError(null);
      setCustomLanes(null);
      setManualEdits({ addedYs: {}, removedYs: {} });
      setDemoPreset(kind);
      setPolarityOverride(null);
      setLadderIdOverride(null);
      setLadderLoadOverride(null);
      setLaneCountOverride(null);
      setLadderLaneIndex(0);
      setInvertDisplay(false);
      setSelectedLaneIdx(kind === 'dna' ? 2 : 4);
      setBallRadiusPx(kind === 'dna' ? 23 : 21);
    },
    [
      setDemoPreset,
      setPolarityOverride,
      setLadderIdOverride,
      setLadderLoadOverride,
      setLaneCountOverride,
      setLadderLaneIndex,
      setInvertDisplay,
      setSelectedLaneIdx,
      setBallRadiusPx,
    ],
  );

  // Resolve effective analysis options
  const effectivePolarity = polarityOverride ?? activeImage.defaultPolarity;
  const effectiveLadderId = ladderIdOverride ?? activeImage.defaultLadderId;
  const ladderSpec = LADDER_PRESETS[effectiveLadderId] ?? LADDER_PRESETS['neb-1kb-plus'];
  const effectiveLadderLoadUg =
    ladderLoadOverride !== null && Number.isFinite(ladderLoadOverride) && ladderLoadOverride > 0
      ? ladderLoadOverride
      : ladderSpec.defaultLoadUg;

  const analysisOptions = useMemo(() => {
    const base = defaultGelOptions(activeImage);
    return {
      ...base,
      polarity: effectivePolarity,
      ladderId: effectiveLadderId,
      ladderLaneIndex,
      calibrationModel,
      laneCountOverride,
      customLanes,
      ballRadiusPx,
      sensitivity,
      ladderLoadUg: effectiveLadderLoadUg,
      manualEdits,
    };
  }, [
    activeImage,
    effectivePolarity,
    effectiveLadderId,
    ladderLaneIndex,
    calibrationModel,
    laneCountOverride,
    customLanes,
    ballRadiusPx,
    sensitivity,
    effectiveLadderLoadUg,
    manualEdits,
  ]);

  const analysis = useMemo(() => analyzeGel(activeImage, analysisOptions), [activeImage, analysisOptions]);

  const safeSelectedLane = Math.max(0, Math.min(analysis.lanes.length - 1, selectedLaneIdx));
  const selectedLane = analysis.lanes[safeSelectedLane] ?? analysis.lanes[0];

  // Render raster PNG data URL for Panel (a)
  const gelDataUrl = useMemo(
    () =>
      renderGelToDataUrl(activeImage, {
        invertDisplay,
        highlightSaturation: showSatOverlay && analysis.saturation.hasSaturation,
        polarity: effectivePolarity,
      }),
    [activeImage, invertDisplay, showSatOverlay, analysis.saturation.hasSaturation, effectivePolarity],
  );

  // Effective lane names incorporating user inline SVG edits
  const resolvedLaneNames = useMemo(() => {
    const map: Record<number, string> = {};
    for (const l of analysis.lanes) {
      map[l.index] = labels.get(`lane_${l.index}`, l.name);
    }
    return map;
  }, [analysis.lanes, labels]);

  // Manual band edit actions
  const addManualBandAtY = useCallback((laneIdx: number, imgY: number) => {
    setManualEdits((prev) => {
      const existing = prev.addedYs[laneIdx] ?? [];
      const removed = (prev.removedYs[laneIdx] ?? []).filter((ry) => Math.abs(ry - imgY) > 6);
      return {
        addedYs: { ...prev.addedYs, [laneIdx]: [...existing, imgY] },
        removedYs: { ...prev.removedYs, [laneIdx]: removed },
      };
    });
  }, []);

  const removeBandAtY = useCallback((laneIdx: number, band: DetectedBand) => {
    setManualEdits((prev) => {
      if (band.isManual) {
        const nextAdded = (prev.addedYs[laneIdx] ?? []).filter((ay) => Math.abs(ay - band.yPeakIdx) > 5);
        return { ...prev, addedYs: { ...prev.addedYs, [laneIdx]: nextAdded } };
      }
      const nextRemoved = [...(prev.removedYs[laneIdx] ?? []), band.yPeakIdx];
      return { ...prev, removedYs: { ...prev.removedYs, [laneIdx]: nextRemoved } };
    });
  }, []);

  const hasManualEdits = useMemo(
    () =>
      Object.values(manualEdits.addedYs).some((a) => a.length > 0) ||
      Object.values(manualEdits.removedYs).some((a) => a.length > 0),
    [manualEdits],
  );

  // ── Figure Layout Geometry (Points, Nature_Figure_SKILL.md compliant) ──────

  const C = config.colors;
  const J = config.journal;
  const W = config.widthPt;
  const hs = config.heightScale;
  const pad = 12;
  const gap = 14;
  const wide = W >= 355;
  const innerW = W - pad * 2;

  // Compute compact table rows for Panel (d)
  const tableBands = useMemo(() => {
    const maxRows = wide ? 8 : 7;
    if (tableScope === 'selected' && selectedLane) {
      return selectedLane.bands.slice(0, maxRows).map((b) => ({
        laneIdx: selectedLane.index,
        laneName: resolvedLaneNames[selectedLane.index] ?? selectedLane.name,
        band: b,
      }));
    }
    // All sample lanes: collect sample bands sorted by lane order & top-to-bottom
    const all = analysis.lanes
      .filter((l) => !l.isLadder)
      .flatMap((l) =>
        l.bands.map((b) => ({
          laneIdx: l.index,
          laneName: resolvedLaneNames[l.index] ?? l.name,
          band: b,
        })),
      );
    if (all.length <= maxRows) return all;
    // Keep top bands across lanes while ensuring every sample lane is represented
    const byLane = analysis.lanes
      .filter((l) => !l.isLadder)
      .map((l) =>
        [...l.bands]
          .sort((a, b) => b.volume - a.volume)
          .map((b) => ({ laneIdx: l.index, laneName: resolvedLaneNames[l.index] ?? l.name, band: b })),
      );
    const picked: { laneIdx: number; laneName: string; band: DetectedBand }[] = [];
    for (let rank = 0; picked.length < maxRows; rank++) {
      let addedAny = false;
      for (const group of byLane) {
        if (group[rank] && picked.length < maxRows) {
          picked.push(group[rank]);
          addedAny = true;
        }
      }
      if (!addedAny) break;
    }
    return picked.sort((a, b) => (a.laneIdx !== b.laneIdx ? a.laneIdx - b.laneIdx : a.band.yPeak - b.band.yPeak));
  }, [analysis.lanes, resolvedLaneNames, selectedLane, tableScope, wide]);

  // Panel bounding rectangles
  const col1W = wide ? innerW * 0.46 : innerW;
  const col2W = wide ? innerW - col1W - gap : innerW;

  const topRowPlotH = Math.round((wide ? 148 : 110) * hs);
  const botRowPlotH = Math.round((wide ? 92 : 72) * hs);
  const tableRowH = wide ? 9.8 : 9.2;
  const tableNaturalH = 26 + Math.max(2, tableBands.length) * tableRowH + 12;
  const botRowH = Math.max(botRowPlotH + 38, tableNaturalH + 14);
  const topRowH = topRowPlotH + (wide ? 40 : 36);
  const vGap = wide ? gap : 11;

  // Panel coordinates
  const paX0 = pad;
  const paY0 = pad;
  const paW = col1W;

  const pbX0 = wide ? pad + col1W + gap : pad;
  const pbY0 = wide ? pad : paY0 + topRowH + vGap;
  const pbW = col2W;

  const pcX0 = pad;
  const pcY0 = wide ? pad + topRowH + gap : pbY0 + topRowH + vGap;
  const pcW = col1W;

  const pdX0 = wide ? pad + col1W + gap : pad;
  const pdY0 = wide ? pad + topRowH + gap : pcY0 + botRowPlotH + 34 + vGap;
  const pdW = col2W;

  const H = wide ? Math.round(pcY0 + botRowH + pad) : Math.round(pdY0 + tableNaturalH + 12 + pad);

  // Panel (a) gel image box inside SVG
  const ladderMarginPt = 28;
  const gelX = paX0 + ladderMarginPt;
  const gelY = paY0 + 26;
  const gelW = Math.max(60, paW - ladderMarginPt - 4);
  const gelH = topRowPlotH;

  // Drag handler for interactive lane boundaries on Panel (a)
  const startLaneBoundaryDrag = useCallback(
    (laneIdx: number, edge: 'left' | 'right') => (e: React.PointerEvent<SVGElement>) => {
      if (e.button !== 0 || !svgRef.current) return;
      e.stopPropagation();
      e.preventDefault();
      const svg = svgRef.current;
      const ctm = svg.getScreenCTM();
      if (!ctm) return;
      const inv = ctm.inverse();
      const baseLanes: LaneBounds[] = analysis.lanes.map((l) => ({ index: l.index, xStart: l.xStart, xEnd: l.xEnd }));

      const onMove = (ev: PointerEvent) => {
        const pt = new DOMPoint(ev.clientX, ev.clientY).matrixTransform(inv);
        const relX = (pt.x - gelX) / gelW;
        const imgX = Math.max(0, Math.min(activeImage.width - 1, Math.round(relX * activeImage.width)));
        const next = baseLanes.map((l) => ({ ...l }));
        const target = next[laneIdx];
        if (!target) return;
        if (edge === 'left') {
          const minX = laneIdx > 0 ? Math.max(0, next[laneIdx - 1].xStart + 6) : 0;
          const clamped = Math.max(minX, Math.min(target.xEnd - 6, imgX));
          target.xStart = clamped;
          if (laneIdx > 0 && next[laneIdx - 1].xEnd >= clamped - 2) {
            next[laneIdx - 1].xEnd = Math.max(next[laneIdx - 1].xStart + 4, clamped - 2);
          }
        } else {
          const maxX = laneIdx < next.length - 1 ? Math.min(activeImage.width - 1, next[laneIdx + 1].xEnd - 6) : activeImage.width - 1;
          const clamped = Math.min(maxX, Math.max(target.xStart + 6, imgX));
          target.xEnd = clamped;
          if (laneIdx < next.length - 1 && next[laneIdx + 1].xStart <= clamped + 2) {
            next[laneIdx + 1].xStart = Math.min(next[laneIdx + 1].xEnd - 4, clamped + 2);
          }
        }
        setCustomLanes(next);
      };

      const onUp = () => {
        window.removeEventListener('pointermove', onMove);
        window.removeEventListener('pointerup', onUp);
      };
      window.addEventListener('pointermove', onMove);
      window.addEventListener('pointerup', onUp);
    },
    [analysis.lanes, activeImage.width, gelX, gelW],
  );

  // Click handler on Panel (a) gel image (select lane or add band)
  const handleGelClick = useCallback(
    (e: React.MouseEvent<SVGRectElement>) => {
      if (!svgRef.current) return;
      const ctm = svgRef.current.getScreenCTM();
      if (!ctm) return;
      const pt = new DOMPoint(e.clientX, e.clientY).matrixTransform(ctm.inverse());
      const imgX = ((pt.x - gelX) / gelW) * activeImage.width;
      const imgY = ((pt.y - gelY) / gelH) * activeImage.height;
      const hitLane =
        analysis.lanes.find((l) => imgX >= l.xStart && imgX <= l.xEnd) ??
        analysis.lanes.reduce((best, l) => {
          const mid = (l.xStart + l.xEnd) / 2;
          const bMid = (best.xStart + best.xEnd) / 2;
          return Math.abs(imgX - mid) < Math.abs(imgX - bMid) ? l : best;
        }, analysis.lanes[0]);
      if (!hitLane) return;
      setSelectedLaneIdx(hitLane.index);
      if (bandEditMode === 'add') {
        addManualBandAtY(hitLane.index, Math.round(imgY));
      } else if (bandEditMode === 'remove') {
        const closest = hitLane.bands.reduce<DetectedBand | null>(
          (best, b) => (!best || Math.abs(b.yPeak - imgY) < Math.abs(best.yPeak - imgY) ? b : best),
          null,
        );
        if (closest && Math.abs(closest.yPeak - imgY) <= 12) {
          removeBandAtY(hitLane.index, closest);
        }
      }
    },
    [analysis.lanes, activeImage.width, activeImage.height, gelX, gelY, gelW, gelH, bandEditMode, setSelectedLaneIdx, addManualBandAtY, removeBandAtY],
  );

  // ── Methods Text, CSV Export & Code Export ─────────────────────────────────

  const methodsText = useMemo(() => {
    const cal = analysis.calibration;
    const lin = cal.linearRf;
    const demoPrefix = activeImage.isSimulatedDemo
      ? `Simulated demonstration gel (${activeImage.sourceNote}; generated procedurally for workflow validation) `
      : `Gel image ${activeImage.name} (${activeImage.width} × ${activeImage.height} px, ${activeImage.bitDepth}-bit) `;
    const polarityDesc =
      effectivePolarity === 'light-on-dark'
        ? 'light-on-dark fluorescence polarity'
        : 'dark-on-light colorimetric (inverted) polarity';
    const laneDesc = customLanes
      ? `${analysis.lanes.length} user-adjusted lanes`
      : laneCountOverride
        ? `${analysis.lanes.length} lanes (manual lane-count override with valley alignment)`
        : `${analysis.lanes.length} lanes automatically segmented from the Gaussian-smoothed baseline-corrected vertical projection profile`;
    const calDesc = lin
      ? `Molecular size calibration used the ${cal.ladder.name} (${cal.ladder.catalog}; ${cal.matched.length}/${cal.ladder.bands.length} standards matched in Lane ${ladderLaneIndex + 1}) with both a Fritsch–Carlson monotone piecewise cubic Hermite semi-log spline (PCHIP) and ordinary least-squares log-linear regression (log10[${cal.ladder.unit}] = ${lin.intercept.toFixed(3)} ${lin.slope >= 0 ? '+' : '−'} ${Math.abs(lin.slope).toFixed(3)} × Rf, R² = ${lin.r2.toFixed(4)}, 95% CI on slope [${lin.slopeCi95[0].toFixed(3)}, ${lin.slopeCi95[1].toFixed(3)}]); reported band sizes use the ${calibrationModel === 'spline' ? 'piecewise cubic semi-log spline' : 'log-linear OLS fit'}`
      : `Ladder calibration could not be completed (${cal.matched.length} standards matched)`;
    const extrapDesc =
      analysis.extrapolatedBandCount > 0
        ? ` ${analysis.extrapolatedBandCount} sample band${analysis.extrapolatedBandCount === 1 ? '' : 's'} migrated outside the calibrated ladder bounds and ${analysis.extrapolatedBandCount === 1 ? 'is' : 'are'} explicitly flagged as extrapolated (*).`
        : ' All sample bands fell within the interpolated ladder bounds.';
    const massDesc = cal.ladder.massCalibrated
      ? `Band abundance was quantified as 2D background-subtracted integrated intensity (adjusted volume), relative lane volume %, and estimated DNA mass (ng) calibrated by zero-intercept regression against the published ${cal.ladder.shortName} mass standards (${effectiveLadderLoadUg.toFixed(2)} µg total load).`
      : `Band abundance was quantified as 2D background-subtracted integrated intensity (adjusted volume) and relative lane volume %; reported protein masses (ng) are approximate relative estimates against the nominal prestained ${cal.ladder.shortName} load (${effectiveLadderLoadUg.toFixed(2)} µg; use a calibrated BSA standard for absolute mass quantification).`;
    const satDesc = analysis.saturation.hasSaturation
      ? ` Saturation QC WARNING: ${analysis.saturation.laneSaturatedPixels} pixels (${analysis.saturation.laneSaturatedPct.toFixed(2)}%) reached the ${activeImage.bitDepth}-bit detector ceiling across ${analysis.saturation.saturatedBandCount} band(s), indicating potentially non-linear densitometry.`
      : ` Saturation QC passed with zero clipped pixels inside analyzed lanes (${activeImage.bitDepth}-bit linear range).`;

    return `${demoPrefix}was analyzed in PandaLab GelMap using ${polarityDesc}. ${laneDesc} were extracted using inner-80% trimmed row averages, followed by local background subtraction via 1D rolling-minimum/rolling-ball morphological opening (radius = ${ballRadiusPx} px). Bands were called by topographic prominence peak detection (sensitivity = ${Math.round(sensitivity * 100)}%, sub-pixel parabolic apex refinement, valley-partitioned integration boundaries). ${calDesc}.${extrapDesc} ${massDesc}${satDesc}`;
  }, [
    analysis,
    activeImage,
    effectivePolarity,
    customLanes,
    laneCountOverride,
    ladderLaneIndex,
    calibrationModel,
    ballRadiusPx,
    sensitivity,
    effectiveLadderLoadUg,
  ]);

  const csvExport = useMemo(() => {
    const unit = analysis.calibration.ladder.unit;
    return {
      headers: [
        'Lane_Index',
        'Lane_Name',
        'Is_Ladder',
        'Band_Index',
        'Peak_Y_px',
        'Rf',
        `Size_Spline_${unit}`,
        `Size_LogLinear_${unit}`,
        `Size_Active_${unit}`,
        'Extrapolated',
        'Peak_Intensity',
        'Adjusted_Volume',
        'Relative_Volume_Pct',
        'Est_Mass_ng',
        'Saturated',
        'Manual_Band',
      ],
      rows: analysis.lanes.flatMap((l) =>
        l.bands.map((b) => [
          l.index + 1,
          resolvedLaneNames[l.index] ?? l.name,
          l.isLadder ? 'TRUE' : 'FALSE',
          b.bandIndex + 1,
          b.yPeak.toFixed(2),
          b.rf.toFixed(4),
          Number.isFinite(b.sizeSpline) ? b.sizeSpline.toFixed(2) : '',
          Number.isFinite(b.sizeLogLinear) ? b.sizeLogLinear.toFixed(2) : '',
          Number.isFinite(b.sizeActive) ? b.sizeActive.toFixed(2) : '',
          b.extrapolated ? `TRUE (${b.extrapolationDirection})` : 'FALSE',
          b.peakIntensity.toFixed(1),
          b.volume.toFixed(1),
          b.laneVolumePct.toFixed(2),
          Number.isFinite(b.estimatedMassNg) ? b.estimatedMassNg.toFixed(2) : '',
          b.isSaturated ? `TRUE (${b.saturatedPixels} px)` : 'FALSE',
          b.isManual ? 'TRUE' : 'FALSE',
        ]),
      ),
      filename: `GelMap_${activeImage.isSimulatedDemo ? demoPreset + '_demo' : 'quant'}_bands.csv`,
    };
  }, [analysis, resolvedLaneNames, activeImage.isSimulatedDemo, demoPreset]);

  const codeExport = useMemo(
    () => generateGelCodeExport(analysis, resolvedLaneNames),
    [analysis, resolvedLaneNames],
  );

  // Editable SVG labels registry for Style & Legend inspector panel
  const calUnit = analysis.calibration.ladder.unit;
  const defaultP0Sub = activeImage.isSimulatedDemo
    ? `Simulated demo · ${analysis.calibration.ladder.shortName}`
    : truncateText(activeImage.name.replace(/\.[^.]+$/, ''), 34);
  const defaultP1Sub = analysis.calibration.linearRf
    ? `Semi-log calibration · OLS R² = ${analysis.calibration.linearRf.r2.toFixed(4)}`
    : 'Semi-log ladder calibration';
  const defaultP2Sub = selectedLane
    ? `Lane ${selectedLane.index + 1} (${resolvedLaneNames[selectedLane.index]}) profile`
    : 'Lane intensity profile';
  const defaultP3Sub =
    tableScope === 'selected' && selectedLane
      ? `Quantified bands · ${resolvedLaneNames[selectedLane.index]}`
      : 'Band quantification summary';

  const editableFields: EditableFieldDef[] = useMemo(
    () => [
      ...analysis.lanes.map((l) => ({
        key: `lane_${l.index}`,
        label: `Lane ${l.index + 1} Header`,
        group: 'Legend' as const,
        defaultValue: l.name,
      })),
      { key: 'cal_leg_spline', label: 'Spline Legend', group: 'Legend', defaultValue: 'PCHIP spline' },
      { key: 'cal_leg_ols', label: 'OLS Legend', group: 'Legend', defaultValue: 'Log-linear OLS' },
      { key: 'cal_x', label: 'Calibration X-Axis', group: 'Axes', defaultValue: 'Relative migration (Rf)' },
      { key: 'cal_y', label: 'Calibration Y-Axis', group: 'Axes', defaultValue: `Size (${calUnit}, log₁₀)` },
      { key: 'prof_x', label: 'Profile X-Axis', group: 'Axes', defaultValue: 'Relative migration (Rf)' },
      { key: 'prof_y', label: 'Profile Y-Axis', group: 'Axes', defaultValue: 'Intensity (a.u.)' },
      { key: 'gel_p0', label: 'Panel a Subtitle', group: 'Panels', defaultValue: defaultP0Sub },
      { key: 'gel_p1', label: 'Panel b Subtitle', group: 'Panels', defaultValue: defaultP1Sub },
      { key: 'gel_p2', label: 'Panel c Subtitle', group: 'Panels', defaultValue: defaultP2Sub },
      { key: 'gel_p3', label: 'Panel d Subtitle', group: 'Panels', defaultValue: defaultP3Sub },
    ],
    [analysis.lanes, calUnit, defaultP0Sub, defaultP1Sub, defaultP2Sub, defaultP3Sub],
  );

  // ── Left Inspector Controls ────────────────────────────────────────────────

  const analysisControls = (
    <div>
      {/* 1. Gel Image & Demo Presets */}
      <InspectorSection
        title="Gel Image & Polarity"
        right={
          activeImage.isSimulatedDemo ? (
            <span className="text-[10.5px] font-medium px-1.5 py-0.5 rounded bg-[var(--status-warn-soft)] text-[var(--status-warn)]">
              Simulated Demo
            </span>
          ) : (
            <span className="text-[10.5px] font-mono text-[var(--text-tertiary)]">{activeImage.bitDepth}-bit</span>
          )
        }
      >
        <MagneticDropZone
          compact
          accept=".tif,.tiff,.png,.jpg,.jpeg,.webp"
          title="Drop gel image (TIFF, PNG, JPG)"
          subtitle="Supports 16-bit & compressed TIFF via utif2"
          formats={['.tif (16-bit)', '.png', '.jpg']}
          onFiles={handleFiles}
          multiple={false}
        />
        {uploadError && (
          <p className="text-[11.5px] text-[var(--status-err)] bg-[var(--status-err-soft)] px-2.5 py-1.5 rounded-[6px] m-0">
            {uploadError}
          </p>
        )}

        <div className="grid grid-cols-2 gap-1.5">
          {(
            [
              ['dna', 'DNA Agarose (Demo)'],
              ['protein', 'SDS-PAGE (Demo)'],
            ] as const
          ).map(([k, lbl]) => {
            const active = !uploadedImage && demoPreset === k;
            return (
              <button
                key={k}
                type="button"
                onClick={() => switchDemo(k)}
                className={[
                  'text-[11.5px] font-medium py-1.5 px-2 rounded-[6px] border cursor-pointer transition-colors duration-150',
                  active
                    ? 'bg-[var(--accent)] text-white border-transparent'
                    : 'bg-[var(--bg-surface)] text-[var(--text-secondary)] border-[var(--border-hairline)] hover:text-[var(--text-primary)]',
                ].join(' ')}
              >
                {lbl}
              </button>
            );
          })}
        </div>

        <div className="space-y-1 pt-0.5">
          <div className="text-[11.5px] text-[var(--text-secondary)]">Signal polarity</div>
          <SegmentedControl
            layoutGroup="gel-polarity"
            fullWidth
            value={effectivePolarity}
            onChange={(v) => setPolarityOverride(v)}
            options={[
              { value: 'light-on-dark', label: 'Light / Dark (SYBR)' },
              { value: 'dark-on-light', label: 'Dark / Light (Coom.)' },
            ]}
          />
        </div>

        <div className="flex flex-wrap items-center gap-3 pt-0.5 text-[11.5px] text-[var(--text-secondary)]">
          <label className="inline-flex items-center gap-1.5 cursor-pointer select-none">
            <input
              type="checkbox"
              checked={invertDisplay}
              onChange={(e) => setInvertDisplay(e.target.checked)}
              className="accent-[var(--accent)]"
            />
            <span>Invert print display</span>
          </label>
          <label className="inline-flex items-center gap-1.5 cursor-pointer select-none">
            <input
              type="checkbox"
              checked={showCallouts}
              onChange={(e) => setShowCallouts(e.target.checked)}
              className="accent-[var(--accent)]"
            />
            <span>Size callouts</span>
          </label>
        </div>
      </InspectorSection>

      {/* 2. Lane & Band Detection */}
      <InspectorSection
        title="Lane & Band Detection"
        right={
          (customLanes || hasManualEdits) && (
            <button
              type="button"
              onClick={() => {
                setCustomLanes(null);
                setManualEdits({ addedYs: {}, removedYs: {} });
              }}
              className="inline-flex items-center gap-1 text-[11px] font-medium text-[var(--accent)] hover:underline cursor-pointer"
            >
              <RotateCcw className="w-3 h-3" />
              Reset
            </button>
          )
        }
      >
        <div className="flex items-center justify-between gap-2 text-[12px]">
          <span className="text-[var(--text-secondary)]">Lane count</span>
          <div className="inline-flex items-center gap-1">
            <button
              type="button"
              onClick={() => {
                setLaneCountOverride(null);
                setCustomLanes(null);
              }}
              className={[
                'px-2 py-0.5 rounded-[5px] text-[11px] font-medium border cursor-pointer',
                laneCountOverride === null && !customLanes
                  ? 'bg-[var(--accent)] text-white border-transparent'
                  : 'bg-[var(--bg-surface)] text-[var(--text-secondary)] border-[var(--border-hairline)]',
              ].join(' ')}
            >
              Auto ({analysis.lanes.length})
            </button>
            <button
              type="button"
              aria-label="Decrease lane count"
              onClick={() => {
                setCustomLanes(null);
                setLaneCountOverride(Math.max(2, (laneCountOverride ?? analysis.lanes.length) - 1));
              }}
              className="w-6 h-6 rounded-[5px] bg-[var(--bg-surface)] border border-[var(--border-hairline)] text-[var(--text-primary)] cursor-pointer"
            >
              −
            </button>
            <span className="w-5 text-center font-mono text-[11.5px] tabular-nums text-[var(--text-primary)]">
              {analysis.lanes.length}
            </span>
            <button
              type="button"
              aria-label="Increase lane count"
              onClick={() => {
                setCustomLanes(null);
                setLaneCountOverride(Math.min(18, (laneCountOverride ?? analysis.lanes.length) + 1));
              }}
              className="w-6 h-6 rounded-[5px] bg-[var(--bg-surface)] border border-[var(--border-hairline)] text-[var(--text-primary)] cursor-pointer"
            >
              +
            </button>
          </div>
        </div>
        <p className="text-[11px] text-[var(--text-tertiary)] m-0 leading-snug">
          Drag vertical lane edge handles directly on the gel image (stripped on export).
        </p>

        <SliderControl
          label="Rolling-ball radius"
          value={ballRadiusPx}
          min={6}
          max={60}
          step={1}
          displayValue={`${ballRadiusPx} px`}
          onChange={setBallRadiusPx}
        />

        <SliderControl
          label="Peak sensitivity"
          value={sensitivity}
          min={0.1}
          max={0.98}
          step={0.02}
          displayValue={`${Math.round(sensitivity * 100)}%`}
          onChange={setSensitivity}
        />

        <div className="space-y-1 pt-0.5">
          <div className="text-[11.5px] text-[var(--text-secondary)]">Interactive gel / profile tool</div>
          <SegmentedControl
            layoutGroup="gel-band-tool"
            fullWidth
            value={bandEditMode}
            onChange={setBandEditMode}
            options={[
              { value: 'inspect', label: 'Select lane' },
              { value: 'add', label: '+ Add band' },
              { value: 'remove', label: '− Remove' },
            ]}
          />
        </div>
      </InspectorSection>

      {/* 3. Ladder Calibration */}
      <InspectorSection title="Ladder Calibration">
        <div className="space-y-2">
          <div className="space-y-1">
            <label className="text-[11.5px] text-[var(--text-secondary)] block">Published ladder standard</label>
            <select
              value={effectiveLadderId}
              onChange={(e) => {
                const nextId = e.target.value as LadderPresetId;
                setLadderIdOverride(nextId);
                setLadderLoadOverride(null);
              }}
              className="w-full h-8 px-2 rounded-[7px] text-[12px] bg-[var(--bg-surface)] border border-[var(--border-medium)] text-[var(--text-primary)] outline-none focus:border-[var(--accent)]"
            >
              {LADDER_LIST.map((lp) => (
                <option key={lp.id} value={lp.id}>
                  {lp.name} ({lp.bands.length} bands, {lp.unit})
                </option>
              ))}
            </select>
          </div>

          <div className="grid grid-cols-2 gap-2">
            <div className="space-y-1">
              <label className="text-[11.5px] text-[var(--text-secondary)] block">Ladder lane</label>
              <select
                value={Math.min(ladderLaneIndex, analysis.lanes.length - 1)}
                onChange={(e) => setLadderLaneIndex(Number(e.target.value))}
                className="w-full h-8 px-2 rounded-[7px] text-[12px] bg-[var(--bg-surface)] border border-[var(--border-medium)] text-[var(--text-primary)] outline-none"
              >
                {analysis.lanes.map((l) => (
                  <option key={l.index} value={l.index}>
                    L{l.index + 1}: {resolvedLaneNames[l.index]}
                  </option>
                ))}
              </select>
            </div>
            <div className="space-y-1">
              <label className="text-[11.5px] text-[var(--text-secondary)] block">Ladder load (µg)</label>
              <input
                type="number"
                min={0.05}
                max={20}
                step={0.1}
                value={effectiveLadderLoadUg}
                onChange={(e) => {
                  const v = parseFloat(e.target.value);
                  if (Number.isFinite(v) && v > 0) setLadderLoadOverride(v);
                }}
                className="w-full h-8 px-2 rounded-[7px] text-[12px] font-mono tabular-nums bg-[var(--bg-surface)] border border-[var(--border-medium)] text-[var(--text-primary)] outline-none"
              />
            </div>
          </div>

          <SegmentedControl
            layoutGroup="gel-cal-model"
            fullWidth
            value={calibrationModel}
            onChange={setCalibrationModel}
            options={[
              { value: 'spline', label: 'Cubic Spline (PCHIP)' },
              { value: 'log-linear', label: 'Log-Linear OLS' },
            ]}
          />

          <div className="divide-y divide-[var(--border-hairline)] pt-0.5">
            <MetricRow
              label="Matched standards"
              value={`${analysis.calibration.matched.length} / ${ladderSpec.bands.length}`}
              accent={analysis.calibration.matched.length >= 4 ? C.teal : C.red}
            />
            <MetricRow
              label="Log-linear R²"
              value={analysis.calibration.linearRf ? analysis.calibration.linearRf.r2.toFixed(4) : 'n/a'}
              accent={C.navy}
            />
            <MetricRow
              label="OLS slope (log₁₀/Rf)"
              value={analysis.calibration.linearRf ? analysis.calibration.linearRf.slope.toFixed(3) : 'n/a'}
            />
            <MetricRow
              label="Mass standard"
              value={ladderSpec.massCalibrated ? `${effectiveLadderLoadUg.toFixed(2)} µg (cert.)` : `${effectiveLadderLoadUg.toFixed(2)} µg (approx.)`}
              accent={ladderSpec.massCalibrated ? C.blue : C.orange}
            />
          </div>

          {!ladderSpec.massCalibrated && (
            <div className="flex items-start gap-1.5 px-2.5 py-2 rounded-[7px] bg-[var(--bg-surface)] border border-[var(--border-hairline)] text-[11px] text-[var(--text-secondary)]">
              <Info className="w-3.5 h-3.5 text-[var(--accent)] mt-0.5 shrink-0" />
              <span>Prestained protein ladder masses are approximate relative estimates (run a BSA curve for absolute ng).</span>
            </div>
          )}
        </div>
      </InspectorSection>

      {/* 4. Quality Control & Selected Lane Bands */}
      <InspectorSection title="QC & Selected Lane Bands">
        <div className="space-y-1.5">
          {/* Saturation QC Card */}
          <div className="flex items-start gap-2 px-2.5 py-2 rounded-[8px] bg-[var(--bg-surface)] border border-[var(--border-hairline)]">
            {analysis.saturation.hasSaturation ? (
              <AlertTriangle className="w-3.5 h-3.5 text-[var(--status-err)] mt-0.5 shrink-0" />
            ) : (
              <CheckCircle2 className="w-3.5 h-3.5 text-[var(--status-ok)] mt-0.5 shrink-0" />
            )}
            <div className="min-w-0 flex-1">
              <div className="text-[12px] font-medium text-[var(--text-primary)] leading-tight">
                {analysis.saturation.hasSaturation ? 'Pixel saturation detected' : 'Linear dynamic range OK'}
              </div>
              <div className="text-[11px] text-[var(--text-secondary)]">
                {analysis.saturation.hasSaturation
                  ? `${analysis.saturation.laneSaturatedPixels.toLocaleString()} clipped px (${analysis.saturation.laneSaturatedPct.toFixed(2)}%) in ${analysis.saturation.saturatedBandCount} band(s)`
                  : `0 clipped pixels across ${analysis.lanes.length} analyzed lanes (${activeImage.bitDepth}-bit)`}
              </div>
              {analysis.saturation.hasSaturation && (
                <label className="inline-flex items-center gap-1.5 mt-1 text-[11px] text-[var(--text-secondary)] cursor-pointer">
                  <input
                    type="checkbox"
                    checked={showSatOverlay}
                    onChange={(e) => setShowSatOverlay(e.target.checked)}
                    className="accent-[var(--accent)]"
                  />
                  Highlight saturated pixels in red
                </label>
              )}
            </div>
          </div>

          {/* Extrapolation Flag Card */}
          {analysis.extrapolatedBandCount > 0 && (
            <div className="flex items-start gap-2 px-2.5 py-2 rounded-[8px] bg-[var(--status-warn-soft)] border border-transparent">
              <AlertTriangle className="w-3.5 h-3.5 text-[var(--status-warn)] mt-0.5 shrink-0" />
              <div className="text-[11px] text-[var(--text-primary)] leading-snug">
                <strong>{analysis.extrapolatedBandCount}</strong> sample band
                {analysis.extrapolatedBandCount === 1 ? '' : 's'} outside ladder range — flagged with <code>*</code>.
              </div>
            </div>
          )}
        </div>

        {/* Lane Selector Pills */}
        <div className="space-y-1.5 pt-1">
          <div className="flex items-center justify-between text-[11.5px] text-[var(--text-secondary)]">
            <span>Inspect lane (Panel c)</span>
            <span className="font-mono text-[11px]">
              {selectedLane ? `${selectedLane.bands.length} band${selectedLane.bands.length === 1 ? '' : 's'}` : ''}
            </span>
          </div>
          <div className="flex flex-wrap gap-1">
            {analysis.lanes.map((l) => {
              const active = l.index === safeSelectedLane;
              return (
                <button
                  key={l.index}
                  type="button"
                  onClick={() => setSelectedLaneIdx(l.index)}
                  className={[
                    'px-2 py-0.5 rounded-[5px] text-[11px] font-medium border cursor-pointer transition-colors duration-150',
                    active
                      ? 'bg-[var(--accent)] text-white border-transparent'
                      : 'bg-[var(--bg-surface)] text-[var(--text-secondary)] border-[var(--border-hairline)] hover:text-[var(--text-primary)]',
                  ].join(' ')}
                >
                  L{l.index + 1}
                  {l.isLadder ? '★' : ''}
                </button>
              );
            })}
          </div>
        </div>

        {/* Selected Lane Band List with manual remove */}
        {selectedLane && (
          <div className="max-h-[168px] overflow-y-auto rounded-[8px] border border-[var(--border-hairline)] bg-[var(--bg-surface)] divide-y divide-[var(--border-hairline)]">
            {selectedLane.bands.length === 0 ? (
              <div className="px-2.5 py-2 text-[11.5px] text-[var(--text-tertiary)]">
                No bands detected — lower sensitivity or switch to &ldquo;+ Add band&rdquo;.
              </div>
            ) : (
              selectedLane.bands.map((b) => (
                <div key={b.id} className="flex items-center justify-between gap-1.5 px-2.5 py-1.5 text-[11px]">
                  <div className="min-w-0 flex items-center gap-1.5">
                    <span className="font-mono text-[var(--text-tertiary)] w-4">B{b.bandIndex + 1}</span>
                    <span className="font-mono font-semibold text-[var(--text-primary)] tabular-nums">
                      {b.matchedLadderSize !== null
                        ? `${formatBandSize(b.matchedLadderSize, calUnit)}`
                        : `${formatBandSize(b.sizeActive, calUnit)}${b.extrapolated ? '*' : ''}`}
                    </span>
                    <span className="text-[var(--text-secondary)] tabular-nums">{b.laneVolumePct.toFixed(1)}%</span>
                    {Number.isFinite(b.estimatedMassNg) && (
                      <span className="text-[var(--text-tertiary)] tabular-nums">
                        {ladderSpec.massCalibrated ? '' : '~'}
                        {b.estimatedMassNg.toFixed(0)} ng
                      </span>
                    )}
                    {b.isSaturated && (
                      <span className="text-[10px] font-semibold px-1 rounded bg-[var(--status-err-soft)] text-[var(--status-err)]">
                        SAT
                      </span>
                    )}
                    {b.extrapolated && (
                      <span className="text-[10px] font-semibold px-1 rounded bg-[var(--status-warn-soft)] text-[var(--status-warn)]">
                        EXT
                      </span>
                    )}
                  </div>
                  <button
                    type="button"
                    title="Remove band"
                    aria-label={`Remove band ${b.bandIndex + 1}`}
                    onClick={() => removeBandAtY(selectedLane.index, b)}
                    className="w-5 h-5 inline-flex items-center justify-center rounded text-[var(--text-tertiary)] hover:text-[var(--status-err)] hover:bg-[var(--bg-hover)] cursor-pointer shrink-0"
                  >
                    <Trash2 className="w-3 h-3" />
                  </button>
                </div>
              ))
            )}
          </div>
        )}

        <div className="flex items-center justify-between gap-2 pt-1">
          <button
            type="button"
            onClick={() => setBandEditMode((m) => (m === 'add' ? 'inspect' : 'add'))}
            className={[
              'inline-flex items-center gap-1 px-2 py-1 rounded-[6px] text-[11px] font-medium border cursor-pointer',
              bandEditMode === 'add'
                ? 'bg-[var(--accent)] text-white border-transparent'
                : 'bg-[var(--bg-surface)] text-[var(--text-secondary)] border-[var(--border-hairline)] hover:text-[var(--text-primary)]',
            ].join(' ')}
          >
            <Plus className="w-3 h-3" />
            <span>{bandEditMode === 'add' ? 'Click gel/profile…' : 'Add band'}</span>
          </button>
          <SegmentedControl
            layoutGroup="gel-table-scope"
            value={tableScope}
            onChange={setTableScope}
            options={[
              { value: 'all', label: 'All lanes' },
              { value: 'selected', label: 'Selected' },
            ]}
          />
        </div>
      </InspectorSection>
    </div>
  );

  // ── Render Multi-Panel Publication SVG ─────────────────────────────────────

  const cal = analysis.calibration;
  const tickFont = Math.max(5.0, J.tickLabelPt);
  const legFont = Math.max(5.0, J.legendPt);
  const annoFont = Math.max(5.0, J.annotationPt);

  // Panel (a) Ladder margin labels (deconflicted so zero overlapping text)
  const ladderPlaced = useMemo(() => {
    if (!cal.matched.length) return [];
    const maxLabels = Math.max(5, Math.floor(gelH / 8.8));
    let items = cal.matched.map((m) => ({
      item: m,
      y: gelY + (m.yPeak / activeImage.height) * gelH,
    }));
    // Thin dense 19-band ladders while ALWAYS preserving top, bottom, and reference bands
    if (items.length > maxLabels) {
      const keepIdx = new Set<number>([0, items.length - 1]);
      items.forEach((it, idx) => {
        if (it.item.isReference) keepIdx.add(idx);
      });
      // Fill remaining evenly
      const step = Math.max(1, Math.ceil(items.length / maxLabels));
      for (let i = 0; i < items.length && keepIdx.size < maxLabels; i += step) keepIdx.add(i);
      items = items.filter((_, idx) => keepIdx.has(idx));
    }
    return placeVerticalLabels(items, 7.2, gelY + 4, gelY + gelH - 3);
  }, [cal.matched, gelY, gelH, activeImage.height]);

  // Panel (b) Semi-log calibration plot geometry (top aligned with gel image)
  const pbPlotX = pbX0 + 30;
  const pbPlotY = pbY0 + 26;
  const pbPlotW = Math.max(70, pbW - 38);
  const pbPlotH = Math.max(60, topRowPlotH - 16);

  // Calibration curve Y bounds (log10 size)
  const calDataBounds = useMemo(() => {
    const allSizes = [
      ...cal.matched.map((m) => m.size),
      ...(selectedLane ? selectedLane.bands.map((b) => b.sizeActive).filter((s) => Number.isFinite(s) && s > 0) : []),
    ];
    const minS = allSizes.length ? Math.min(...allSizes) : cal.ladder.unit === 'bp' ? 100 : 10;
    const maxS = allSizes.length ? Math.max(...allSizes) : cal.ladder.unit === 'bp' ? 10000 : 250;
    const logLo = Math.log10(minS) - 0.14;
    const logHi = Math.log10(maxS) + 0.14;
    return { minS, maxS, logLo, logHi };
  }, [cal.matched, cal.ladder.unit, selectedLane]);

  const mapCalX = (rf: number) => pbPlotX + Math.max(0, Math.min(1, rf)) * pbPlotW;
  const mapCalY = (logVal: number) =>
    pbPlotY + pbPlotH - ((logVal - calDataBounds.logLo) / Math.max(0.2, calDataBounds.logHi - calDataBounds.logLo)) * pbPlotH;

  // Panel (c) Selected lane intensity profile geometry
  const pcPlotX = pcX0 + 28;
  const pcPlotY = pcY0 + 18;
  const pcPlotW = Math.max(70, pcW - 34);
  const pcPlotH = botRowPlotH;

  const profileStats = useMemo(() => {
    if (!selectedLane) return { maxY: 1, y0: analysis.yRoiStart, y1: analysis.yRoiEnd };
    let mx = 1;
    for (let y = analysis.yRoiStart; y <= analysis.yRoiEnd; y++) {
      if (selectedLane.rawProfile[y] > mx) mx = selectedLane.rawProfile[y];
      if (selectedLane.correctedProfile[y] > mx) mx = selectedLane.correctedProfile[y];
    }
    return { maxY: mx * 1.14, y0: analysis.yRoiStart, y1: analysis.yRoiEnd };
  }, [selectedLane, analysis.yRoiStart, analysis.yRoiEnd]);

  const roiSpan = Math.max(1, profileStats.y1 - profileStats.y0);
  const mapProfX = (yPx: number) => pcPlotX + ((yPx - profileStats.y0) / roiSpan) * pcPlotW;
  const mapProfY = (val: number) => pcPlotY + pcPlotH - (Math.max(0, val) / profileStats.maxY) * pcPlotH;

  const handleProfileClick = useCallback(
    (e: React.MouseEvent<SVGRectElement>) => {
      if (!svgRef.current || !selectedLane) return;
      if (bandEditMode === 'inspect') return;
      const ctm = svgRef.current.getScreenCTM();
      if (!ctm) return;
      const pt = new DOMPoint(e.clientX, e.clientY).matrixTransform(ctm.inverse());
      const rf = Math.max(0, Math.min(1, (pt.x - pcPlotX) / pcPlotW));
      const imgY = Math.round(profileStats.y0 + rf * roiSpan);
      if (bandEditMode === 'add') {
        addManualBandAtY(selectedLane.index, imgY);
      } else if (bandEditMode === 'remove') {
        const closest = selectedLane.bands.reduce<DetectedBand | null>(
          (best, b) => (!best || Math.abs(b.yPeak - imgY) < Math.abs(best.yPeak - imgY) ? b : best),
          null,
        );
        if (closest && Math.abs(closest.yPeak - imgY) <= 14) {
          removeBandAtY(selectedLane.index, closest);
        }
      }
    },
    [selectedLane, bandEditMode, pcPlotX, pcPlotW, profileStats.y0, roiSpan, addManualBandAtY, removeBandAtY],
  );

  // Sample profile trace points (downsampled to ~160 points for lean vector SVG/PDF/EPS)
  const profilePaths = useMemo(() => {
    if (!selectedLane) return { rawPts: '', basePts: '', corrPts: '' };
    const { y0, y1 } = profileStats;
    const step = Math.max(1, Math.floor((y1 - y0) / 160));
    const rawArr: string[] = [];
    const baseArr: string[] = [];
    const corrArr: string[] = [];
    for (let y = y0; y <= y1; y += step) {
      const px = mapProfX(y).toFixed(1);
      rawArr.push(`${px},${mapProfY(selectedLane.rawProfile[y]).toFixed(1)}`);
      baseArr.push(`${px},${mapProfY(selectedLane.baseline[y]).toFixed(1)}`);
      corrArr.push(`${px},${mapProfY(selectedLane.correctedProfile[y]).toFixed(1)}`);
    }
    if ((y1 - y0) % step !== 0) {
      const px = mapProfX(y1).toFixed(1);
      rawArr.push(`${px},${mapProfY(selectedLane.rawProfile[y1]).toFixed(1)}`);
      baseArr.push(`${px},${mapProfY(selectedLane.baseline[y1]).toFixed(1)}`);
      corrArr.push(`${px},${mapProfY(selectedLane.correctedProfile[y1]).toFixed(1)}`);
    }
    return { rawPts: rawArr.join(' '), basePts: baseArr.join(' '), corrPts: corrArr.join(' ') };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectedLane, profileStats, pcPlotX, pcPlotY, pcPlotW, pcPlotH]);

  // Calibration curve polylines (PCHIP spline + Log-linear OLS)
  const calCurves = useMemo(() => {
    if (!cal.isValid || !cal.splineY || !cal.linearY || !cal.validYRange) return { splinePts: '', olsPts: '' };
    const [yMin, yMax] = cal.validYRange;
    const nPts = 64;
    const sp: string[] = [];
    const ol: string[] = [];
    for (let i = 0; i <= nPts; i++) {
      const y = yMin + (i / nPts) * (yMax - yMin);
      const rf = (y - analysis.yRoiStart) / Math.max(1, analysis.yRoiEnd - analysis.yRoiStart);
      const lx = mapCalX(rf).toFixed(1);
      const logSp = evalPchipSpline(cal.splineY, y);
      const logOl = cal.linearY.intercept + cal.linearY.slope * y;
      sp.push(`${lx},${mapCalY(logSp).toFixed(1)}`);
      ol.push(`${lx},${mapCalY(logOl).toFixed(1)}`);
    }
    return { splinePts: sp.join(' '), olsPts: ol.join(' ') };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [cal, analysis.yRoiStart, analysis.yRoiEnd, pbPlotX, pbPlotY, pbPlotW, pbPlotH, calDataBounds]);

  const calLogTicks = useMemo(
    () => niceLogTicks(calDataBounds.minS, calDataBounds.maxS, calUnit),
    [calDataBounds.minS, calDataBounds.maxS, calUnit],
  );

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
        labels={labels}
        onChangeCvdMode={(cvdMode) => onUpdateStyle({ cvdMode })}
        baseFilename={`GelMap_${activeImage.isSimulatedDemo ? demoPreset + '_demo' : 'analysis'}`}
        title={`GelMap — ${activeImage.isSimulatedDemo ? (demoPreset === 'dna' ? 'DNA Agarose (Simulated Demo)' : 'Protein SDS-PAGE (Simulated Demo)') : activeImage.name}`}
        studioName="GelMap"
        storageKey={`gelmap.${activeImage.isSimulatedDemo ? demoPreset : 'custom'}`}
        methodsText={methodsText}
        csvExport={csvExport}
        codeExport={codeExport}
      >
        <svg
          ref={svgRef}
          viewBox={`0 0 ${W} ${H}`}
          className="w-full h-auto block select-none"
          style={{ fontFamily: J.fontFamily }}
        >
          {!config.transparentBg && <rect data-bg="paper" x={0} y={0} width={W} height={H} fill="#FFFFFF" />}

          {/* ── PANEL a: ANNOTATED GEL IMAGE ─────────────────────────────── */}
          <g>
            <text
              data-panel-label="true"
              x={paX0}
              y={paY0 + 8}
              fontSize={J.panelLabelPt}
              fontWeight="bold"
              fill={C.charcoal}
            >
              {formatPanelLabel(0, J)}
            </text>
            <text
              x={paX0 + 11}
              y={paY0 + 8}
              fontSize={annoFont}
              fill={C.muted}
              {...labels.bindSvgText('gel_p0', 'Panel a Subtitle', defaultP0Sub)}
            >
              {labels.get('gel_p0', defaultP0Sub)}
            </text>

            {/* Editable vector lane headers above the gel */}
            {analysis.lanes.map((lane) => {
              const cx = gelX + (((lane.xStart + lane.xEnd) / 2) / activeImage.width) * gelW;
              const laneTxt = resolvedLaneNames[lane.index] ?? lane.name;
              const maxCh = !wide ? 5 : analysis.lanes.length > 7 ? 7 : 11;
              const isSelected = lane.index === safeSelectedLane;
              return (
                <text
                  key={`hdr_${lane.index}`}
                  x={cx}
                  y={gelY - 4}
                  textAnchor="middle"
                  fontSize={tickFont}
                  fontWeight={lane.isLadder || isSelected ? 'bold' : 'normal'}
                  fill={isSelected ? C.red : lane.isLadder ? C.navy : C.charcoal}
                  {...labels.bindSvgText(`lane_${lane.index}`, `Lane ${lane.index + 1} Header`, lane.name)}
                >
                  {truncateText(laneTxt, maxCh)}
                </text>
              );
            })}

            {/* Raster gel photograph (pure image pixels; all text & callouts remain crisp vector) */}
            {gelDataUrl && (
              <image
                href={gelDataUrl}
                x={gelX}
                y={gelY}
                width={gelW}
                height={gelH}
                preserveAspectRatio="none"
              />
            )}
            <rect
              x={gelX}
              y={gelY}
              width={gelW}
              height={gelH}
              fill="none"
              stroke={C.charcoal}
              strokeWidth={J.axisStrokePt}
            />

            {/* Left vector ladder scale ticks & published band sizes */}
            <text
              x={gelX - 4}
              y={gelY - 4}
              textAnchor="end"
              fontSize={tickFont}
              fontWeight="bold"
              fill={C.muted}
            >
              {calUnit}
            </text>
            {ladderPlaced.map((pl) => (
              <g key={`lad_${pl.item.size}`}>
                <polyline
                  points={`${(gelX - 3.5).toFixed(1)},${pl.labelY.toFixed(1)} ${(gelX - 1.5).toFixed(1)},${pl.anchorY.toFixed(1)} ${gelX.toFixed(1)},${pl.anchorY.toFixed(1)}`}
                  fill="none"
                  stroke={pl.item.isReference ? C.red : C.charcoal}
                  strokeWidth={pl.item.isReference ? 0.65 : 0.45}
                />
                <text
                  x={gelX - 4.5}
                  y={pl.labelY + 1.8}
                  textAnchor="end"
                  fontSize={tickFont}
                  fontWeight={pl.item.isReference ? 'bold' : 'normal'}
                  fill={pl.item.isReference ? C.red : C.charcoal}
                >
                  {pl.item.label}
                </text>
              </g>
            ))}

            {/* Vector sample band size callouts on non-ladder lanes */}
            {showCallouts &&
              analysis.lanes
                .filter((l) => !l.isLadder)
                .map((lane) => {
                  const lx0 = gelX + (lane.xStart / activeImage.width) * gelW;
                  const lx1 = gelX + (lane.xEnd / activeImage.width) * gelW;
                  const cx = (lx0 + lx1) / 2;
                  const topBands = [...lane.bands]
                    .sort((a, b) => b.volume - a.volume)
                    .slice(0, 4)
                    .sort((a, b) => a.yPeak - b.yPeak);
                  const placed = placeVerticalLabels(
                    topBands.map((b) => ({ item: b, y: gelY + (b.yPeak / activeImage.height) * gelH })),
                    7.5,
                    gelY + 6,
                    gelY + gelH - 4,
                  );
                  const lightGelBg = (effectivePolarity === 'dark-on-light') !== invertDisplay;
                  const halo = lightGelBg ? '#FFFFFF' : '#111827';
                  const ink = lightGelBg ? C.charcoal : '#F8FAFC';

                  return (
                    <g key={`calls_${lane.index}`}>
                      {placed.map((pl) => {
                        const b = pl.item;
                        const labelCol = b.isSaturated || b.extrapolated ? C.red : ink;
                        const txt = `${formatBandSize(b.sizeActive, calUnit, true)}${b.extrapolated ? '*' : ''}`;
                        return (
                          <g key={b.id}>
                            <line
                              x1={lx0 + 1.5}
                              y1={pl.anchorY}
                              x2={lx0 + 4.5}
                              y2={pl.anchorY}
                              stroke={b.extrapolated || b.isSaturated ? C.red : C.blue}
                              strokeWidth={0.75}
                            />
                            <text
                              x={cx}
                              y={pl.labelY - 2.2}
                              textAnchor="middle"
                              fontSize={5.0}
                              fontWeight={b.extrapolated || b.isSaturated ? 'bold' : 'normal'}
                              fill={labelCol}
                              stroke={halo}
                              strokeWidth={1.6}
                              paintOrder="stroke"
                            >
                              {txt}
                            </text>
                          </g>
                        );
                      })}
                    </g>
                  );
                })}

            {/* Subtle vector underline beneath selected lane indicating Panel c source */}
            {selectedLane && (
              <g>
                <line
                  x1={gelX + (selectedLane.xStart / activeImage.width) * gelW}
                  y1={gelY + gelH + 3.5}
                  x2={gelX + (selectedLane.xEnd / activeImage.width) * gelW}
                  y2={gelY + gelH + 3.5}
                  stroke={C.red}
                  strokeWidth={1.3 * config.lineScale}
                />
                <text
                  x={gelX + gelW}
                  y={gelY + gelH + 9.5}
                  textAnchor="end"
                  fontSize={tickFont}
                  fill={C.muted}
                >
                  {analysis.extrapolatedBandCount > 0 ? '* Extrapolated outside ladder · ' : ''}
                  {analysis.saturation.hasSaturation ? 'SAT: clipped px' : `L${selectedLane.index + 1} highlighted`}
                </text>
              </g>
            )}

            {/* Interactive-only overlays (lane click surface + draggable boundary handles) — stripped on export */}
            <g data-ui="true">
              <rect
                x={gelX}
                y={gelY}
                width={gelW}
                height={gelH}
                fill="transparent"
                style={{ cursor: bandEditMode === 'add' ? 'crosshair' : bandEditMode === 'remove' ? 'not-allowed' : 'pointer' }}
                onClick={handleGelClick}
              />
              {analysis.lanes.map((lane) => {
                const lx0 = gelX + (lane.xStart / activeImage.width) * gelW;
                const lx1 = gelX + (lane.xEnd / activeImage.width) * gelW;
                const isSelected = lane.index === safeSelectedLane;
                return (
                  <g key={`ui_lane_${lane.index}`}>
                    {isSelected && (
                      <rect
                        x={lx0}
                        y={gelY}
                        width={Math.max(2, lx1 - lx0)}
                        height={gelH}
                        fill="none"
                        stroke={C.red}
                        strokeWidth={0.8}
                        strokeDasharray="2.5,2"
                        pointerEvents="none"
                      />
                    )}
                    {/* Left draggable boundary */}
                    <line
                      x1={lx0}
                      y1={gelY}
                      x2={lx0}
                      y2={gelY + gelH}
                      stroke={C.blue}
                      strokeWidth={0.55}
                      strokeOpacity={0.65}
                      strokeDasharray="2,2"
                      pointerEvents="none"
                    />
                    <rect
                      x={lx0 - 2.5}
                      y={gelY}
                      width={5}
                      height={gelH}
                      fill="transparent"
                      style={{ cursor: 'ew-resize' }}
                      onPointerDown={startLaneBoundaryDrag(lane.index, 'left')}
                    />
                    <rect
                      x={lx0 - 1.6}
                      y={gelY + 2}
                      width={3.2}
                      height={6}
                      rx={1}
                      fill={C.blue}
                      fillOpacity={0.85}
                      style={{ cursor: 'ew-resize' }}
                      onPointerDown={startLaneBoundaryDrag(lane.index, 'left')}
                    />
                    {/* Right draggable boundary */}
                    <line
                      x1={lx1}
                      y1={gelY}
                      x2={lx1}
                      y2={gelY + gelH}
                      stroke={C.blue}
                      strokeWidth={0.55}
                      strokeOpacity={0.65}
                      strokeDasharray="2,2"
                      pointerEvents="none"
                    />
                    <rect
                      x={lx1 - 2.5}
                      y={gelY}
                      width={5}
                      height={gelH}
                      fill="transparent"
                      style={{ cursor: 'ew-resize' }}
                      onPointerDown={startLaneBoundaryDrag(lane.index, 'right')}
                    />
                    <rect
                      x={lx1 - 1.6}
                      y={gelY + gelH - 8}
                      width={3.2}
                      height={6}
                      rx={1}
                      fill={C.blue}
                      fillOpacity={0.85}
                      style={{ cursor: 'ew-resize' }}
                      onPointerDown={startLaneBoundaryDrag(lane.index, 'right')}
                    />
                  </g>
                );
              })}
            </g>
          </g>

          {/* ── PANEL b: SEMI-LOG LADDER CALIBRATION CURVE ────────────────── */}
          <g>
            <text
              data-panel-label="true"
              x={pbX0}
              y={pbY0 + 8}
              fontSize={J.panelLabelPt}
              fontWeight="bold"
              fill={C.charcoal}
            >
              {formatPanelLabel(1, J)}
            </text>
            <text
              x={pbX0 + 11}
              y={pbY0 + 8}
              fontSize={annoFont}
              fill={C.muted}
              {...labels.bindSvgText('gel_p1', 'Panel b Subtitle', defaultP1Sub)}
            >
              {labels.get('gel_p1', defaultP1Sub)}
            </text>

            {/* Valid ladder interpolation domain vertical subtle guides */}
            {cal.validRfRange && (
              <g>
                <line
                  x1={mapCalX(cal.validRfRange[0])}
                  y1={pbPlotY}
                  x2={mapCalX(cal.validRfRange[0])}
                  y2={pbPlotY + pbPlotH}
                  stroke={C.grid}
                  strokeWidth={0.6}
                  strokeDasharray="2,2"
                />
                <line
                  x1={mapCalX(cal.validRfRange[1])}
                  y1={pbPlotY}
                  x2={mapCalX(cal.validRfRange[1])}
                  y2={pbPlotY + pbPlotH}
                  stroke={C.grid}
                  strokeWidth={0.6}
                  strokeDasharray="2,2"
                />
              </g>
            )}

            {/* Subtle horizontal log ticks gridlines */}
            {calLogTicks.map((sz) => {
              const py = mapCalY(Math.log10(sz));
              if (py < pbPlotY || py > pbPlotY + pbPlotH) return null;
              return (
                <g key={`cy_${sz}`}>
                  <line x1={pbPlotX} y1={py} x2={pbPlotX + pbPlotW} y2={py} stroke={C.grid} strokeWidth={0.45} />
                  <line x1={pbPlotX - 2} y1={py} x2={pbPlotX} y2={py} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
                  <text x={pbPlotX - 3.5} y={py + 1.8} textAnchor="end" fontSize={tickFont} fill={C.charcoal}>
                    {calUnit === 'bp' && sz >= 1000 ? `${sz / 1000}k` : String(sz)}
                  </text>
                </g>
              );
            })}

            {/* Log-linear OLS regression curve (dashed navy) */}
            {calCurves.olsPts && (
              <polyline
                points={calCurves.olsPts}
                fill="none"
                stroke={C.navy}
                strokeWidth={J.dataStrokePt * 0.85}
                strokeDasharray="3,2"
              />
            )}

            {/* Piecewise cubic semi-log spline (solid blue/teal) */}
            {calCurves.splinePts && (
              <polyline
                points={calCurves.splinePts}
                fill="none"
                stroke={C.blue}
                strokeWidth={J.dataStrokePt}
              />
            )}

            {/* Matched ladder standard points */}
            {cal.matched.map((m) => (
              <circle
                key={`lm_${m.size}`}
                cx={mapCalX(m.rf)}
                cy={mapCalY(m.log10Size)}
                r={m.isReference ? 2.4 : 1.75}
                fill={m.isReference ? C.navy : '#FFFFFF'}
                stroke={C.navy}
                strokeWidth={0.85}
              />
            ))}

            {/* Selected lane sample bands projected onto calibration curve */}
            {selectedLane &&
              !selectedLane.isLadder &&
              selectedLane.bands.map((b) => {
                if (!Number.isFinite(b.sizeActive) || b.sizeActive <= 0) return null;
                const sx = mapCalX(b.rf);
                const sy = mapCalY(Math.log10(b.sizeActive));
                if (sy < pbPlotY - 2 || sy > pbPlotY + pbPlotH + 2) return null;
                if (b.extrapolated) {
                  // Open diamond marker for extrapolated bands outside ladder bounds
                  const r = 2.8;
                  return (
                    <polygon
                      key={`sb_${b.id}`}
                      points={`${sx},${sy - r} ${sx + r},${sy} ${sx},${sy + r} ${sx - r},${sy}`}
                      fill="#FFFFFF"
                      stroke={C.red}
                      strokeWidth={0.95}
                    />
                  );
                }
                return (
                  <circle
                    key={`sb_${b.id}`}
                    cx={sx}
                    cy={sy}
                    r={2.25}
                    fill={C.red}
                    stroke="#FFFFFF"
                    strokeWidth={0.6}
                  />
                );
              })}

            {/* Compact legend top-right of Panel b */}
            <g transform={`translate(${pbPlotX + pbPlotW - 62}, ${pbPlotY + 4})`}>
              <line x1={0} y1={0} x2={10} y2={0} stroke={C.blue} strokeWidth={J.dataStrokePt} />
              <text
                x={13}
                y={1.8}
                fontSize={legFont}
                fill={C.charcoal}
                {...labels.bindSvgText('cal_leg_spline', 'Spline Legend', 'PCHIP spline')}
              >
                {labels.get('cal_leg_spline', 'PCHIP spline')}
              </text>

              <line x1={0} y1={8.5} x2={10} y2={8.5} stroke={C.navy} strokeWidth={J.dataStrokePt * 0.85} strokeDasharray="3,2" />
              <text
                x={13}
                y={10.3}
                fontSize={legFont}
                fill={C.charcoal}
                {...labels.bindSvgText('cal_leg_ols', 'OLS Legend', 'Log-linear OLS')}
              >
                {labels.get('cal_leg_ols', 'Log-linear OLS')}
              </text>

              <circle cx={5} cy={17} r={2} fill={C.red} />
              <text x={13} y={18.8} fontSize={legFont} fill={C.charcoal}>
                {selectedLane && !selectedLane.isLadder ? truncateText(resolvedLaneNames[selectedLane.index], 11) : 'Sample bands'}
              </text>
            </g>

            {/* R^2 & equation compact annotation bottom-left */}
            {cal.linearRf && (
              <text x={pbPlotX + 4} y={pbPlotY + pbPlotH - 5} fontSize={tickFont} fill={C.navy} fontWeight="bold">
                R² = {cal.linearRf.r2.toFixed(4)} (n = {cal.matched.length})
              </text>
            )}

            {/* Open L-axes */}
            <line x1={pbPlotX} y1={pbPlotY} x2={pbPlotX} y2={pbPlotY + pbPlotH} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
            <line x1={pbPlotX} y1={pbPlotY + pbPlotH} x2={pbPlotX + pbPlotW} y2={pbPlotY + pbPlotH} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />

            {[0, 0.25, 0.5, 0.75, 1].map((rf) => (
              <g key={`cx_${rf}`}>
                <line x1={mapCalX(rf)} y1={pbPlotY + pbPlotH} x2={mapCalX(rf)} y2={pbPlotY + pbPlotH + 2} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
                <text x={mapCalX(rf)} y={pbPlotY + pbPlotH + 8} textAnchor="middle" fontSize={tickFont} fill={C.charcoal}>
                  {rf.toFixed(2)}
                </text>
              </g>
            ))}

            <text
              x={pbPlotX + pbPlotW / 2}
              y={pbPlotY + pbPlotH + 17}
              textAnchor="middle"
              fontSize={J.axisTitlePt}
              fill={C.charcoal}
              {...labels.bindSvgText('cal_x', 'Calibration X-Axis', 'Relative migration (Rf)')}
            >
              {labels.get('cal_x', 'Relative migration (Rf)')}
            </text>
            <text
              x={pbX0 + 6}
              y={pbPlotY + pbPlotH / 2}
              textAnchor="middle"
              fontSize={J.axisTitlePt}
              fill={C.charcoal}
              transform={`rotate(-90 ${pbX0 + 6} ${pbPlotY + pbPlotH / 2})`}
              {...labels.bindSvgText('cal_y', 'Calibration Y-Axis', `Size (${calUnit}, log₁₀)`)}
            >
              {labels.get('cal_y', `Size (${calUnit}, log₁₀)`)}
            </text>
          </g>

          {/* ── PANEL c: SELECTED LANE INTENSITY PROFILE ─────────────────── */}
          <g>
            <text
              data-panel-label="true"
              x={pcX0}
              y={pcY0 + 8}
              fontSize={J.panelLabelPt}
              fontWeight="bold"
              fill={C.charcoal}
            >
              {formatPanelLabel(2, J)}
            </text>
            <text
              x={pcX0 + 11}
              y={pcY0 + 8}
              fontSize={annoFont}
              fill={C.muted}
              {...labels.bindSvgText('gel_p2', 'Panel c Subtitle', defaultP2Sub)}
            >
              {labels.get('gel_p2', defaultP2Sub)}
            </text>

            {/* Shaded peak integration regions (flat translucent vector fills, zero gradients) */}
            {selectedLane &&
              selectedLane.bands.map((b) => {
                const pts: string[] = [];
                pts.push(`${mapProfX(b.yStart).toFixed(1)},${mapProfY(0).toFixed(1)}`);
                for (let y = b.yStart; y <= b.yEnd; y++) {
                  pts.push(`${mapProfX(y).toFixed(1)},${mapProfY(selectedLane.correctedProfile[y]).toFixed(1)}`);
                }
                pts.push(`${mapProfX(b.yEnd).toFixed(1)},${mapProfY(0).toFixed(1)}`);
                return (
                  <polygon
                    key={`pfill_${b.id}`}
                    points={pts.join(' ')}
                    fill={b.isSaturated || b.extrapolated ? C.red : C.blue}
                    fillOpacity={0.22}
                  />
                );
              })}

            {/* Raw profile (faint muted), Rolling-ball baseline (dashed orange), Corrected signal (solid navy) */}
            {profilePaths.rawPts && (
              <polyline points={profilePaths.rawPts} fill="none" stroke={C.muted} strokeWidth={0.55} strokeOpacity={0.55} />
            )}
            {profilePaths.basePts && (
              <polyline points={profilePaths.basePts} fill="none" stroke={C.orange} strokeWidth={0.75} strokeDasharray="2.5,1.8" />
            )}
            {profilePaths.corrPts && (
              <polyline points={profilePaths.corrPts} fill="none" stroke={C.navy} strokeWidth={J.dataStrokePt} />
            )}

            {/* Detected peak apex markers and compact size labels (top 6 peaks deconflicted) */}
            {selectedLane &&
              (() => {
                const labelBands = [...selectedLane.bands]
                  .sort((a, b) => b.peakIntensity - a.peakIntensity)
                  .slice(0, 6)
                  .sort((a, b) => a.yPeak - b.yPeak);
                let lastLblX = -Infinity;
                return selectedLane.bands.map((b) => {
                  const px = mapProfX(b.yPeak);
                  const py = mapProfY(selectedLane.correctedProfile[b.yPeakIdx]);
                  const showLbl = labelBands.includes(b) && px - lastLblX >= 22;
                  if (showLbl) lastLblX = px;
                  const txt =
                    b.matchedLadderLabel ?? `${formatBandSize(b.sizeActive, calUnit, true)}${b.extrapolated ? '*' : ''}`;
                  return (
                    <g key={`pmk_${b.id}`}>
                      <polygon
                        points={`${px.toFixed(1)},${(py - 1.5).toFixed(1)} ${(px - 1.8).toFixed(1)},${(py - 4.5).toFixed(1)} ${(px + 1.8).toFixed(1)},${(py - 4.5).toFixed(1)}`}
                        fill={b.isSaturated || b.extrapolated ? C.red : C.teal}
                      />
                      {showLbl && (
                        <text
                          x={Math.max(pcPlotX + 10, Math.min(pcPlotX + pcPlotW - 10, px))}
                          y={Math.max(pcPlotY + 5.5, py - 6)}
                          textAnchor="middle"
                          fontSize={tickFont}
                          fontWeight={b.extrapolated || b.isSaturated ? 'bold' : 'normal'}
                          fill={b.isSaturated || b.extrapolated ? C.red : C.charcoal}
                        >
                          {txt}
                        </text>
                      )}
                    </g>
                  );
                });
              })()}

            {/* Compact legend top-right of Panel c */}
            <g transform={`translate(${pcPlotX + pcPlotW - 64}, ${pcPlotY + 4})`}>
              <line x1={0} y1={0} x2={9} y2={0} stroke={C.navy} strokeWidth={J.dataStrokePt} />
              <text x={11} y={1.8} fontSize={legFont} fill={C.charcoal}>Corrected</text>
              <line x1={0} y1={7.5} x2={9} y2={7.5} stroke={C.orange} strokeWidth={0.75} strokeDasharray="2.5,1.8" />
              <text x={11} y={9.3} fontSize={legFont} fill={C.charcoal}>Rolling-ball</text>
              <line x1={0} y1={15} x2={9} y2={15} stroke={C.muted} strokeWidth={0.55} />
              <text x={11} y={16.8} fontSize={legFont} fill={C.muted}>Raw signal</text>
            </g>

            {/* Open L-axes */}
            <line x1={pcPlotX} y1={pcPlotY} x2={pcPlotX} y2={pcPlotY + pcPlotH} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
            <line x1={pcPlotX} y1={pcPlotY + pcPlotH} x2={pcPlotX + pcPlotW} y2={pcPlotY + pcPlotH} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />

            {[0, 0.5, 1].map((f) => {
              const py = pcPlotY + (1 - f) * pcPlotH;
              return (
                <g key={`py_${f}`}>
                  <line x1={pcPlotX - 2} y1={py} x2={pcPlotX} y2={py} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
                  <text x={pcPlotX - 3.5} y={py + 1.8} textAnchor="end" fontSize={tickFont} fill={C.charcoal}>
                    {fmtIntensity(f * profileStats.maxY)}
                  </text>
                </g>
              );
            })}

            {[0, 0.25, 0.5, 0.75, 1].map((rf) => {
              const px = pcPlotX + rf * pcPlotW;
              return (
                <g key={`px_${rf}`}>
                  <line x1={px} y1={pcPlotY + pcPlotH} x2={px} y2={pcPlotY + pcPlotH + 2} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
                  <text x={px} y={pcPlotY + pcPlotH + 8} textAnchor="middle" fontSize={tickFont} fill={C.charcoal}>
                    {rf.toFixed(2)}
                  </text>
                </g>
              );
            })}

            <text
              x={pcPlotX + pcPlotW / 2}
              y={pcPlotY + pcPlotH + 17}
              textAnchor="middle"
              fontSize={J.axisTitlePt}
              fill={C.charcoal}
              {...labels.bindSvgText('prof_x', 'Profile X-Axis', 'Relative migration (Rf)')}
            >
              {labels.get('prof_x', 'Relative migration (Rf)')}
            </text>
            <text
              x={pcX0 + 6}
              y={pcPlotY + pcPlotH / 2}
              textAnchor="middle"
              fontSize={J.axisTitlePt}
              fill={C.charcoal}
              transform={`rotate(-90 ${pcX0 + 6} ${pcPlotY + pcPlotH / 2})`}
              {...labels.bindSvgText('prof_y', 'Profile Y-Axis', 'Intensity (a.u.)')}
            >
              {labels.get('prof_y', 'Intensity (a.u.)')}
            </text>

            {/* Interactive click hit-target on profile for manual add/remove band */}
            {bandEditMode !== 'inspect' && (
              <rect
                data-ui="true"
                x={pcPlotX}
                y={pcPlotY}
                width={pcPlotW}
                height={pcPlotH}
                fill="transparent"
                style={{ cursor: bandEditMode === 'add' ? 'crosshair' : 'not-allowed' }}
                onClick={handleProfileClick}
              />
            )}
          </g>

          {/* ── PANEL d: COMPACT VECTOR BAND SUMMARY TABLE (Booktabs) ─────── */}
          <g>
            <text
              data-panel-label="true"
              x={pdX0}
              y={pdY0 + 8}
              fontSize={J.panelLabelPt}
              fontWeight="bold"
              fill={C.charcoal}
            >
              {formatPanelLabel(3, J)}
            </text>
            <text
              x={pdX0 + 11}
              y={pdY0 + 8}
              fontSize={annoFont}
              fill={C.muted}
              {...labels.bindSvgText('gel_p3', 'Panel d Subtitle', defaultP3Sub)}
            >
              {labels.get('gel_p3', defaultP3Sub)}
            </text>

            {(() => {
              const tx0 = pdX0 + 2;
              const tw = Math.max(120, pdW - 4);
              const tyTop = pdY0 + 18;
              const headerH = 11.5;

              // Column x positions (proportional so works on both wide 250 pt and narrow single-column widths)
              const cLane = tx0 + 2;
              const cBand = tx0 + tw * 0.27;
              const cRf = tx0 + tw * 0.37;
              const cSize = tx0 + tw * 0.56;
              const cPct = tx0 + tw * 0.72;
              const cMass = tx0 + tw * 0.88;
              const cQc = tx0 + tw - 2;

              const tableBottom = tyTop + headerH + Math.max(1, tableBands.length) * tableRowH + 2;

              return (
                <g>
                  {/* Booktabs top rule */}
                  <line x1={tx0} y1={tyTop} x2={tx0 + tw} y2={tyTop} stroke={C.charcoal} strokeWidth={0.85} />
                  {/* Column headers */}
                  <text x={cLane} y={tyTop + 8} fontSize={tickFont} fontWeight="bold" fill={C.charcoal}>Lane</text>
                  <text x={cBand} y={tyTop + 8} textAnchor="middle" fontSize={tickFont} fontWeight="bold" fill={C.charcoal}>#</text>
                  <text x={cRf} y={tyTop + 8} textAnchor="end" fontSize={tickFont} fontWeight="bold" fill={C.charcoal}>Rf</text>
                  <text x={cSize} y={tyTop + 8} textAnchor="end" fontSize={tickFont} fontWeight="bold" fill={C.charcoal}>
                    Size ({calUnit})
                  </text>
                  <text x={cPct} y={tyTop + 8} textAnchor="end" fontSize={tickFont} fontWeight="bold" fill={C.charcoal}>Rel.%</text>
                  <text x={cMass} y={tyTop + 8} textAnchor="end" fontSize={tickFont} fontWeight="bold" fill={C.charcoal}>
                    {ladderSpec.massCalibrated ? 'Mass (ng)' : '~ng'}
                  </text>
                  <text x={cQc} y={tyTop + 8} textAnchor="end" fontSize={tickFont} fontWeight="bold" fill={C.charcoal}>QC</text>

                  {/* Booktabs mid rule */}
                  <line x1={tx0} y1={tyTop + headerH} x2={tx0 + tw} y2={tyTop + headerH} stroke={C.charcoal} strokeWidth={0.5} />

                  {/* Rows */}
                  {tableBands.length === 0 ? (
                    <text x={tx0 + tw / 2} y={tyTop + headerH + 9} textAnchor="middle" fontSize={tickFont} fill={C.muted}>
                      No sample bands detected
                    </text>
                  ) : (
                    tableBands.map((row, rIdx) => {
                      const ry = tyTop + headerH + (rIdx + 1) * tableRowH - 2;
                      const b = row.band;
                      const qcTxt = b.isSaturated ? 'SAT' : b.extrapolated ? 'EXT*' : 'OK';
                      const qcCol = b.isSaturated ? C.red : b.extrapolated ? C.orange : C.teal;
                      const sizeTxt =
                        b.matchedLadderSize !== null
                          ? formatBandSize(b.matchedLadderSize, calUnit, true)
                          : `${formatBandSize(b.sizeActive, calUnit, true)}${b.extrapolated ? '*' : ''}`;
                      return (
                        <g key={`tr_${row.laneIdx}_${b.id}`}>
                          {rIdx % 2 === 1 && (
                            <rect
                              x={tx0}
                              y={ry - tableRowH + 2.5}
                              width={tw}
                              height={tableRowH}
                              fill={C.grid}
                              fillOpacity={0.35}
                            />
                          )}
                          <text x={cLane} y={ry} fontSize={tickFont} fill={row.laneIdx === safeSelectedLane ? C.red : C.charcoal} fontWeight={row.laneIdx === safeSelectedLane ? 'bold' : 'normal'}>
                            {truncateText(row.laneName, wide ? 11 : 9)}
                          </text>
                          <text x={cBand} y={ry} textAnchor="middle" fontSize={tickFont} fill={C.muted}>
                            B{b.bandIndex + 1}
                          </text>
                          <text x={cRf} y={ry} textAnchor="end" fontSize={tickFont} fill={C.charcoal}>
                            {b.rf.toFixed(2)}
                          </text>
                          <text
                            x={cSize}
                            y={ry}
                            textAnchor="end"
                            fontSize={tickFont}
                            fontWeight="bold"
                            fill={b.extrapolated ? C.red : C.charcoal}
                          >
                            {sizeTxt}
                          </text>
                          <text x={cPct} y={ry} textAnchor="end" fontSize={tickFont} fill={C.charcoal}>
                            {b.laneVolumePct.toFixed(1)}
                          </text>
                          <text x={cMass} y={ry} textAnchor="end" fontSize={tickFont} fill={C.charcoal}>
                            {Number.isFinite(b.estimatedMassNg) ? b.estimatedMassNg.toFixed(0) : '—'}
                          </text>
                          <text x={cQc} y={ry} textAnchor="end" fontSize={tickFont} fontWeight="bold" fill={qcCol}>
                            {qcTxt}
                          </text>
                        </g>
                      );
                    })
                  )}

                  {/* Booktabs bottom rule */}
                  <line x1={tx0} y1={tableBottom} x2={tx0 + tw} y2={tableBottom} stroke={C.charcoal} strokeWidth={0.85} />

                  {/* Compact scientific footnote */}
                  <text x={tx0 + 1} y={tableBottom + 8} fontSize={5.0} fill={C.muted}>
                    Model: {calibrationModel === 'spline' ? 'PCHIP semi-log spline' : 'Log-linear OLS'} ·{' '}
                    {ladderSpec.massCalibrated ? `Ref: ${ladderSpec.shortName}` : 'Approx. prestained ng'}
                    {analysis.extrapolatedBandCount > 0 ? ' · *Extrapolated' : ''}
                  </text>
                </g>
              );
            })()}
          </g>
        </svg>
      </PublicationFrame>
    </StudioWorkbench>
  );
};

export default GelMapStudio;
