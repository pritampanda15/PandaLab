import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  Bookmark,
  Check,
  Circle,
  Download,
  Grid2x2,
  Loader2,
  MousePointer2,
  Pencil,
  Pentagon,
  RefreshCw,
  RotateCcw,
  Square,
  Target,
  Trash2,
  X,
} from 'lucide-react';
import { formatPanelLabel } from '../../lib/journalPresets';
import { exportCsv } from '../../lib/figureExporter';
import { usePersistentState } from '../../lib/projectStore';
import { PublicationFrame } from '../../components/shared/PublicationFrame';
import { StudioWorkbench } from '../../components/shared/StudioWorkbench';
import { EditableFieldDef, useFigureLabels } from '../../components/shared/InlineFigureEditor';
import { MagneticDropZone } from '../../components/shared/MagneticDropZone';
import { InspectorSection, MetricRow, SegmentedControl, SliderControl } from '../../components/shared/InspectorPrimitives';
import type { StudioProps } from '../types';
import {
  applyCompensation,
  cloneMatrix,
  computeHistogram,
  computeMedian,
  createIdentityMatrix,
  FcsDataset,
  generateDemoCohort,
  getChannelAxisTicks,
  parseCytometryCsv,
  parseFcsBuffer,
  renderBiaxialRasterDataUrl,
  renderUmapRasterDataUrl,
  resolveChannel,
  retransformDataset,
} from './fcsParser';
import {
  BiaxialPanelConfig,
  computeSampleMarkerMfiHeatmap,
  createDefaultGateTree,
  createDefaultPanelConfigs,
  deleteGateCascade,
  evaluateBatchGateTree,
  evaluateGateTree,
  GateColorSlot,
  GateNode,
  GateShapeType,
  GateTemplate,
  getGateCentroid,
  makeQuadrantPopId,
  parseQuadrantPopId,
  QuadrantKey,
  renameGateOrQuadrant,
} from './gatingEngine';
import { extractClusteringFeatures, FlowDimRedResult } from './flowClustering';
import type { FlowWorkerRequest, FlowWorkerResponse } from './flowWorker';
import { parseFlowJoWsp, WspImportResult } from './wspParser';
import { generateFlowMapCode } from './codegen';
import { buildClusterPalette, contrastTextOnHex, divergingHeatmapColor, sequentialHeatmapColor } from './heatmapColor';

interface GateBox {
  x: number;
  y: number;
  w: number;
  h: number;
}

type DrawTool = 'select' | GateShapeType;
type LayoutMode = 'full' | 'cascade' | 'umap' | 'batch';

type ActiveDrag =
  | { kind: 'quadrant'; gateId: string; panelIdx: number }
  | { kind: 'poly-vertex'; gateId: string; vertexIdx: number; panelIdx: number }
  | { kind: 'poly-move'; gateId: string; panelIdx: number; startFx: number; startFy: number; origPoints: [number, number][] }
  | { kind: 'rect-corner'; gateId: string; corner: 'tl' | 'tr' | 'br' | 'bl'; panelIdx: number }
  | { kind: 'rect-move'; gateId: string; panelIdx: number; startFx: number; startFy: number; orig: { x1: number; y1: number; x2: number; y2: number } }
  | { kind: 'ellipse-center'; gateId: string; panelIdx: number }
  | { kind: 'ellipse-rx'; gateId: string; panelIdx: number }
  | { kind: 'ellipse-ry'; gateId: string; panelIdx: number }
  | { kind: 'draw-rect'; panelIdx: number; x1: number; y1: number }
  | { kind: 'draw-ellipse'; panelIdx: number; cx: number; cy: number };

const INITIAL_GATES: GateNode[] = createDefaultGateTree();
const INITIAL_PANELS: BiaxialPanelConfig[] = createDefaultPanelConfigs();

function clamp01(v: number, pad = 0.01): number {
  return Math.max(pad, Math.min(1 - pad, v));
}

function slotColor(slot: GateColorSlot, colors: StudioProps['config']['colors']): string {
  return colors[slot] || colors.navy;
}

export const FlowMapStudio: React.FC<StudioProps> = ({ config, styleState, onUpdateStyle, externalFile }) => {
  const svgRef = useRef<SVGSVGElement | null>(null);
  const labels = useFigureLabels('flowmap');

  // ── Persistent gate tree, templates & panel layouts ────────────────────────
  const [rawGates, setGates] = usePersistentState<GateNode[]>('flowmap.gates', INITIAL_GATES);
  const [rawTemplates, setGateTemplates] = usePersistentState<GateTemplate[]>('flowmap.gateTemplates', []);
  const [rawPanels, setPanelConfigs] = usePersistentState<BiaxialPanelConfig[]>('flowmap.panels', INITIAL_PANELS);

  const gates = Array.isArray(rawGates) ? rawGates : INITIAL_GATES;
  const gateTemplates = Array.isArray(rawTemplates) ? rawTemplates : [];
  const panelConfigs = Array.isArray(rawPanels) && rawPanels.length === 4 ? rawPanels : INITIAL_PANELS;

  // ── Samples, batch & compensation state ────────────────────────────────────
  const [cofactor, setCofactor] = useState(150);
  const [uploadedSamples, setUploadedSamples] = useState<FcsDataset[]>([]);
  const [activeSampleId, setActiveSampleId] = useState<string>('demo_tumor');
  const [includedBatchIds, setIncludedBatchIds] = useState<string[]>(['demo_healthy', 'demo_treated', 'demo_tumor']);
  const [compOverrides, setCompOverrides] = useState<Record<string, { matrix: number[][]; enabled: boolean }>>({});
  const [showCompEditor, setShowCompEditor] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [wspImportInfo, setWspImportInfo] = useState<WspImportResult | null>(null);

  // ── Visualization & interaction controls ───────────────────────────────────
  const [renderStyle, setRenderStyle] = useState<'density' | 'contour' | 'dots'>('density');
  const [layoutMode, setLayoutMode] = useState<LayoutMode>('full');
  const [drawTool, setDrawTool] = useState<DrawTool>('select');
  const [selectedPopId, setSelectedPopId] = useState<string>('gate_lymph');
  const [renamingPopId, setRenamingPopId] = useState<string | null>(null);
  const [renameDraft, setRenameDraft] = useState('');
  const [templateName, setTemplateName] = useState('');
  const [activePanelEditIdx, setActivePanelEditIdx] = useState<number>(0);

  // ── UMAP & FlowSOM worker controls ─────────────────────────────────────────
  const [umapParentPopId, setUmapParentPopId] = useState<string>('gate_singlets');
  const [umapMaxEvents, setUmapMaxEvents] = useState<number>(1500);
  const [umapNeighbors, setUmapNeighbors] = useState<number>(15);
  const [umapMinDist, setUmapMinDist] = useState<number>(0.25);
  const [somK, setSomK] = useState<number>(5);
  const [umapNonce, setUmapNonce] = useState<number>(0);
  const [dimRedResult, setDimRedResult] = useState<FlowDimRedResult | null>(null);
  const [workerProgress, setWorkerProgress] = useState<{
    running: boolean;
    phase: 'FlowSOM' | 'UMAP';
    percent: number;
    detail: string;
    error: string | null;
  }>({ running: false, phase: 'FlowSOM', percent: 0, detail: 'Idle', error: null });

  // ── Overlays & MFI heatmap controls ────────────────────────────────────────
  const [overlayPopId, setOverlayPopId] = useState<string>('gate_tcells:UL');
  const [overlayChannel, setOverlayChannel] = useState<string>('PE-A');
  const [overlayStyle, setOverlayStyle] = useState<'ridgeline' | 'overlaid'>('ridgeline');
  const [mfiScale, setMfiScale] = useState<'asinh' | 'zscore'>('asinh');
  const [statsTableMode, setStatsTableMode] = useState<'batch' | 'active'>('batch');

  // ── Draft shape states for live drawing ────────────────────────────────────
  const [polyDraft, setPolyDraft] = useState<{ panelIdx: number; points: [number, number][] } | null>(null);
  const [draftCursor, setDraftCursor] = useState<{ panelIdx: number; x: number; y: number } | null>(null);
  const [rectDraft, setRectDraft] = useState<{ panelIdx: number; x1: number; y1: number; x2: number; y2: number } | null>(null);
  const [ellipseDraft, setEllipseDraft] = useState<{ panelIdx: number; cx: number; cy: number; rx: number; ry: number } | null>(null);

  // ── Demo cohorts + resolved samples with live compensation & cofactor ──────
  const demoCohorts = useMemo(
    () => [
      generateDemoCohort('healthy', 101, cofactor),
      generateDemoCohort('treated', 303, cofactor),
      generateDemoCohort('tumor', 202, cofactor),
    ],
    [cofactor],
  );

  const allSamples: FcsDataset[] = useMemo(() => {
    const rawList = [...demoCohorts, ...uploadedSamples];
    return rawList.map((ds) => {
      const scaled = ds.cofactor === cofactor ? ds : retransformDataset(ds, cofactor);
      const ov = compOverrides[ds.id];
      if (!ov) return scaled;
      return applyCompensation(scaled, ov.matrix, ov.enabled, cofactor);
    });
  }, [demoCohorts, uploadedSamples, cofactor, compOverrides]);

  const activeDataset: FcsDataset = useMemo(() => {
    return allSamples.find((s) => s.id === activeSampleId) || allSamples[2] || allSamples[0];
  }, [allSamples, activeSampleId]);

  const batchSamples: FcsDataset[] = useMemo(() => {
    const picked = allSamples.filter((s) => includedBatchIds.includes(s.id));
    return picked.length > 0 ? picked : [activeDataset];
  }, [allSamples, includedBatchIds, activeDataset]);

  // ── Multi-file upload (.fcs / .csv / .wsp) ─────────────────────────────────
  const handleFiles = useCallback(
    async (files: File[]) => {
      if (!files.length) return;
      setUploadError(null);
      const newlyParsed: FcsDataset[] = [];
      let latestWsp: WspImportResult | null = null;
      const errors: string[] = [];

      for (const f of files) {
        try {
          if (/\.wsp$/i.test(f.name) || /\.xml$/i.test(f.name)) {
            const xmlText = await f.text();
            latestWsp = parseFlowJoWsp(xmlText, activeDataset, cofactor, f.name);
          } else if (/\.fcs$/i.test(f.name)) {
            const buf = await f.arrayBuffer();
            newlyParsed.push(parseFcsBuffer(buf, f.name, cofactor, true));
          } else {
            const txt = await f.text();
            newlyParsed.push(parseCytometryCsv(txt, f.name, cofactor));
          }
        } catch (err) {
          errors.push(err instanceof Error ? err.message : `Failed to parse ${f.name}`);
        }
      }

      if (newlyParsed.length > 0) {
        setUploadedSamples((prev) => [...prev, ...newlyParsed]);
        const newIds = newlyParsed.map((s) => s.id);
        setIncludedBatchIds((prev) => Array.from(new Set([...prev, ...newIds])));
        setActiveSampleId(newlyParsed[0].id);

        // If first uploaded file has different channel names than default panel, map gently
        const first = newlyParsed[0];
        const chCount = first.channels.length;
        const hasDefaultFsc = first.channels.some((c) => c.shortName.toLowerCase() === 'fsc-a');
        if (!hasDefaultFsc && chCount >= 2) {
          const chAt = (i: number) => first.channels[Math.min(i, chCount - 1)].shortName;
          setPanelConfigs([
            { id: 'panel_0', parentId: 'root', xChannel: chAt(0), yChannel: chAt(1) },
            { id: 'panel_1', parentId: 'root', xChannel: chAt(0), yChannel: chAt(Math.min(2, chCount - 1)) },
            { id: 'panel_2', parentId: 'root', xChannel: chAt(Math.min(3, chCount - 1)), yChannel: chAt(Math.min(4, chCount - 1)) },
            { id: 'panel_3', parentId: 'root', xChannel: chAt(Math.min(5, chCount - 1)), yChannel: chAt(Math.min(6, chCount - 1)) },
          ]);
        }
      }

      if (latestWsp) {
        setWspImportInfo(latestWsp);
        if (latestWsp.gates.length > 0) {
          setGates(latestWsp.gates);
          setSelectedPopId(latestWsp.gates[0].id);
          // Map top 4 imported gates onto the 4 biaxial plots so they appear immediately
          const nextPanels: BiaxialPanelConfig[] = [0, 1, 2, 3].map((idx) => {
            const g = latestWsp!.gates[idx];
            if (g) {
              return { id: `panel_${idx}`, parentId: g.parentId, xChannel: g.xChannel, yChannel: g.yChannel };
            }
            return panelConfigs[idx] || INITIAL_PANELS[idx];
          });
          setPanelConfigs(nextPanels);
        }
      }

      if (errors.length > 0) {
        setUploadError(errors.join(' · '));
      }
    },
    [activeDataset, cofactor, panelConfigs, setGates, setPanelConfigs],
  );

  useEffect(() => {
    if (externalFile) void handleFiles([externalFile]);
  }, [externalFile, handleFiles]);

  // Escape key cancels active polygon drawing
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setPolyDraft(null);
        setRectDraft(null);
        setEllipseDraft(null);
        setDraftCursor(null);
        setDrawTool('select');
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, []);

  // ── Evaluate active sample gate tree & batch evaluation ────────────────────
  const evaluation = useMemo(() => evaluateGateTree(activeDataset, gates), [activeDataset, gates]);
  const effectiveOverlayPopId = evaluation.byId[overlayPopId] ? overlayPopId : evaluation.populations[evaluation.populations.length - 1]?.id || 'root';
  const effectiveUmapPopId = evaluation.byId[umapParentPopId] ? umapParentPopId : 'root';

  const batchEval = useMemo(
    () => evaluateBatchGateTree(batchSamples, gates, overlayChannel),
    [batchSamples, gates, overlayChannel],
  );

  const mfiHeatmap = useMemo(
    () => computeSampleMarkerMfiHeatmap(batchSamples, gates, effectiveOverlayPopId),
    [batchSamples, gates, effectiveOverlayPopId],
  );

  // ── Real UMAP + FlowSOM Web Worker execution ───────────────────────────────
  const workerRef = useRef<Worker | null>(null);
  const runIdRef = useRef<number>(0);

  const umapParentIndices = evaluation.byId[effectiveUmapPopId]?.indices || evaluation.byId.root.indices;
  const umapInputsRef = useRef({ activeDataset, umapParentIndices });
  umapInputsRef.current = { activeDataset, umapParentIndices };

  // Stable fingerprint so dragging unrelated downstream gates does not needlessly restart UMAP
  const umapInputKey = useMemo(() => {
    const n = umapParentIndices.length;
    const first = n > 0 ? umapParentIndices[0] : -1;
    const mid = n > 0 ? umapParentIndices[n >> 1] : -1;
    const last = n > 0 ? umapParentIndices[n - 1] : -1;
    const spillSig = activeDataset.activeSpilloverMatrix.flat().map((v) => v.toFixed(3)).join(',');
    return `${activeDataset.id}|${activeDataset.cofactor}|${activeDataset.compensated}|${spillSig}|${effectiveUmapPopId}|${n}|${first}|${mid}|${last}`;
  }, [activeDataset, effectiveUmapPopId, umapParentIndices]);

  useEffect(() => {
    // Skip spinning up a Web Worker in SSR / jsdom environments lacking Worker
    if (typeof Worker === 'undefined') return;

    const timer = window.setTimeout(() => {
      if (workerRef.current) {
        workerRef.current.terminate();
        workerRef.current = null;
      }

      const { activeDataset: dsNow, umapParentIndices: idxNow } = umapInputsRef.current;
      const runId = ++runIdRef.current;
      if (idxNow.length < 10) {
        setDimRedResult(null);
        setWorkerProgress({
          running: false,
          phase: 'FlowSOM',
          percent: 0,
          detail: 'Select a population with ≥ 10 events',
          error: `Selected UMAP parent has only ${idxNow.length} events (minimum 10 required).`,
        });
        return;
      }

      const extracted = extractClusteringFeatures(dsNow, idxNow, umapMaxEvents, 42);
      if (extracted.nDims < 2) {
        setDimRedResult(null);
        setWorkerProgress({
          running: false,
          phase: 'FlowSOM',
          percent: 0,
          detail: 'Insufficient channels',
          error: 'At least 2 fluorescence or data channels are required for UMAP & FlowSOM.',
        });
        return;
      }

      setWorkerProgress({
        running: true,
        phase: 'FlowSOM',
        percent: 4,
        detail: `Starting FlowSOM + UMAP (${extracted.nEvents.toLocaleString()} events)…`,
        error: null,
      });

      const worker = new Worker(new URL('./flowWorker.ts', import.meta.url), { type: 'module' });
      workerRef.current = worker;

      worker.onmessage = (ev: MessageEvent<FlowWorkerResponse>) => {
        const msg = ev.data;
        if (!msg || msg.runId !== runIdRef.current) return;
        if (msg.type === 'progress') {
          setWorkerProgress({
            running: true,
            phase: msg.phase,
            percent: msg.percent,
            detail: msg.detail,
            error: null,
          });
        } else if (msg.type === 'result') {
          setDimRedResult(msg.result);
          setWorkerProgress({
            running: false,
            phase: 'UMAP',
            percent: 100,
            detail: `${msg.result.nEvents.toLocaleString()} events · ${msg.result.k} metaclusters`,
            error: null,
          });
          worker.terminate();
          if (workerRef.current === worker) workerRef.current = null;
        } else if (msg.type === 'error') {
          setWorkerProgress({
            running: false,
            phase: 'UMAP',
            percent: 0,
            detail: 'Error',
            error: msg.message,
          });
          worker.terminate();
          if (workerRef.current === worker) workerRef.current = null;
        }
      };

      worker.onerror = (err) => {
        if (runId !== runIdRef.current) return;
        setWorkerProgress({
          running: false,
          phase: 'UMAP',
          percent: 0,
          detail: 'Worker error',
          error: err.message || 'UMAP Web Worker encountered an error.',
        });
        worker.terminate();
        if (workerRef.current === worker) workerRef.current = null;
      };

      const req: FlowWorkerRequest = {
        runId,
        asinhFlat: extracted.asinhFlat,
        rawFlat: extracted.rawFlat,
        nEvents: extracted.nEvents,
        nDims: extracted.nDims,
        totalGatedEvents: extracted.totalGatedEvents,
        markerNames: extracted.markerNames,
        cofactor: dsNow.cofactor,
        gridX: 8,
        gridY: 8,
        k: somK,
        rlen: 10,
        nNeighbors: umapNeighbors,
        minDist: umapMinDist,
        nEpochs: 180,
        seed: 42,
      };
      worker.postMessage(req, [extracted.asinhFlat.buffer, extracted.rawFlat.buffer]);
    }, 220);

    return () => {
      window.clearTimeout(timer);
      if (workerRef.current) {
        workerRef.current.terminate();
        workerRef.current = null;
      }
    };
  }, [umapInputKey, umapMaxEvents, umapNeighbors, umapMinDist, somK, umapNonce]);

  // ── Biaxial density/contour rasters ────────────────────────────────────────
  const isGray = config.paletteId === 'grayscale-pub';
  const C = config.colors;
  const J = config.journal;

  const panelRasters = useMemo(() => {
    return panelConfigs.map((pc) => {
      const parentPop = evaluation.byId[pc.parentId] || evaluation.byId.root;
      const xCh = resolveChannel(activeDataset, pc.xChannel, 0);
      const yCh = resolveChannel(activeDataset, pc.yChannel, Math.min(1, activeDataset.channels.length - 1));
      return renderBiaxialRasterDataUrl(xCh.norm, yCh.norm, parentPop.indices, renderStyle, isGray);
    });
  }, [panelConfigs, evaluation, activeDataset, renderStyle, isGray]);

  const clusterPalette = useMemo(
    () => buildClusterPalette(C, Math.max(5, dimRedResult?.k ?? somK)),
    [C, dimRedResult?.k, somK],
  );

  const umapRasterUrl = useMemo(() => {
    if (!dimRedResult || dimRedResult.nEvents === 0) return '';
    return renderUmapRasterDataUrl(
      dimRedResult.umap.normX,
      dimRedResult.umap.normY,
      dimRedResult.metaclusters,
      clusterPalette,
      360,
      300,
    );
  }, [dimRedResult, clusterPalette]);

  // ── Multi-sample channel histograms (ridgeline or overlaid) ────────────────
  const overlayChannelObj = resolveChannel(activeDataset, overlayChannel, Math.min(5, activeDataset.channels.length - 1));
  const overlayHistograms = useMemo(() => {
    return batchSamples.map((sample, idx) => {
      const evalS = batchEval.perSample[idx]?.evaluation || evaluateGateTree(sample, gates);
      const pop = evalS.byId[effectiveOverlayPopId] || evalS.byId.root;
      const ch = resolveChannel(sample, overlayChannel, Math.min(5, sample.channels.length - 1));
      const hist = computeHistogram(ch.norm, pop.indices, 48);
      const mfi = computeMedian(ch.raw, pop.indices);
      const color = C.categorical[idx % C.categorical.length];
      return {
        id: sample.id,
        key: `overlay_${idx}`,
        name: sample.name.replace(/\.[^.]+$/, ''),
        color,
        hist,
        mfi,
        count: pop.count,
        active: sample.id === activeDataset.id,
      };
    });
  }, [batchSamples, batchEval, gates, effectiveOverlayPopId, overlayChannel, C.categorical, activeDataset.id]);

  // ── Exact physical SVG layout geometry in pt (scaled by config.heightScale) ─
  const W = config.widthPt;
  const hScale = config.heightScale;
  const margin = 12;
  const gap = 10;
  const plotPad = { l: 25, r: 6, t: 16, b: 20 };

  const showCascade = layoutMode === 'full' || layoutMode === 'cascade';
  const showUmapRow = layoutMode === 'full' || layoutMode === 'umap';
  const showBatchRow = layoutMode === 'full' || layoutMode === 'batch';

  const colsTop = W >= 360 ? 4 : 2;
  const rowsTop = colsTop === 4 ? 1 : 2;
  const topCellW = (W - margin * 2 - gap * (colsTop - 1)) / colsTop;
  const twoCols = W >= 300;
  const halfW = twoCols ? (W - margin * 2 - gap) / 2 : W - margin * 2;
  const rowGap = twoCols ? 14 : 11;

  const baseTopH = twoCols ? Math.max(88, Math.min(128, topCellW * 0.96)) : 84;
  const topCellH = Number((baseTopH * hScale).toFixed(2));
  const topSectionH = showCascade ? rowsTop * topCellH + (rowsTop - 1) * gap : 0;

  const midRowY = margin + (showCascade ? topSectionH + rowGap : 0);
  const baseUmapH = twoCols ? Math.max(112, Math.min(152, halfW * 0.58)) : 98;
  const umapRowH = Number((baseUmapH * hScale).toFixed(2));
  const midSectionH = showUmapRow ? (twoCols ? umapRowH : umapRowH * 2 + gap) : 0;

  const botRowY = midRowY + (showUmapRow ? midSectionH + rowGap : 0);
  const baseBatchH = twoCols ? Math.max(112, Math.min(150, halfW * 0.56)) : 98;
  const batchRowH = Number((baseBatchH * hScale).toFixed(2));
  const botSectionH = showBatchRow ? (twoCols ? batchRowH : batchRowH * 2 + gap) : 0;

  const H = Number(
    (
      margin +
      topSectionH +
      (showCascade && (showUmapRow || showBatchRow) ? rowGap : 0) +
      midSectionH +
      (showUmapRow && showBatchRow ? rowGap : 0) +
      botSectionH +
      margin
    ).toFixed(2),
  );

  // ── SVG coordinate mapping & interactive gate drawing / handle dragging ────
  const panelBoxesRef = useRef<GateBox[]>([
    { x: 0, y: 0, w: 1, h: 1 },
    { x: 0, y: 0, w: 1, h: 1 },
    { x: 0, y: 0, w: 1, h: 1 },
    { x: 0, y: 0, w: 1, h: 1 },
  ]);
  const dragRef = useRef<ActiveDrag | null>(null);

  const clientToPanelNorm = (clientX: number, clientY: number, panelIdx: number): { fx: number; fy: number } | null => {
    const svg = svgRef.current;
    const box = panelBoxesRef.current[panelIdx];
    if (!svg || !box) return null;
    const rect = svg.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return null;
    const sx = ((clientX - rect.left) / rect.width) * W;
    const sy = ((clientY - rect.top) / rect.height) * H;
    return {
      fx: clamp01((sx - box.x) / box.w, 0.01),
      fy: clamp01(1 - (sy - box.y) / box.h, 0.01),
    };
  };

  const commitNewGate = useCallback(
    (panelIdx: number, gatePartial: Omit<GateNode, 'id' | 'parentId' | 'xChannel' | 'yChannel' | 'colorSlot'>) => {
      const pc = panelConfigs[panelIdx];
      if (!pc) return;
      const colorCycle: GateColorSlot[] = ['navy', 'teal', 'blue', 'red', 'orange'];
      const id = `gate_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 5)}`;
      const newGate: GateNode = {
        ...gatePartial,
        id,
        parentId: evaluation.byId[pc.parentId] ? pc.parentId : 'root',
        xChannel: resolveChannel(activeDataset, pc.xChannel, 0).shortName,
        yChannel: resolveChannel(activeDataset, pc.yChannel, Math.min(1, activeDataset.channels.length - 1)).shortName,
        colorSlot: colorCycle[gates.length % colorCycle.length],
      };
      setGates((prev) => [...(Array.isArray(prev) ? prev : INITIAL_GATES), newGate]);
      setSelectedPopId(newGate.type === 'quadrant' ? makeQuadrantPopId(id, 'UR') : id);
      setDrawTool('select');
    },
    [panelConfigs, evaluation.byId, activeDataset, gates.length, setGates],
  );

  const handlePanelPointerDown = (e: React.PointerEvent, panelIdx: number) => {
    if (e.button !== 0) return;
    const pt = clientToPanelNorm(e.clientX, e.clientY, panelIdx);
    if (!pt) return;

    if (drawTool === 'quadrant') {
      const pc = panelConfigs[panelIdx];
      const xLbl = resolveChannel(activeDataset, pc.xChannel, 0).displayLabel.split(/[\s(]/)[0];
      const yLbl = resolveChannel(activeDataset, pc.yChannel, 1).displayLabel.split(/[\s(]/)[0];
      commitNewGate(panelIdx, {
        name: `${xLbl} / ${yLbl} Quad`,
        type: 'quadrant',
        quadrant: {
          x: pt.fx,
          y: pt.fy,
          labels: {
            UL: `${xLbl}⁻ ${yLbl}⁺`,
            UR: `${xLbl}⁺ ${yLbl}⁺`,
            LR: `${xLbl}⁺ ${yLbl}⁻`,
            LL: `${xLbl}⁻ ${yLbl}⁻`,
          },
        },
      });
      return;
    }

    if (drawTool === 'rectangle') {
      dragRef.current = { kind: 'draw-rect', panelIdx, x1: pt.fx, y1: pt.fy };
      setRectDraft({ panelIdx, x1: pt.fx, y1: pt.fy, x2: pt.fx, y2: pt.fy });
      return;
    }

    if (drawTool === 'ellipse') {
      dragRef.current = { kind: 'draw-ellipse', panelIdx, cx: pt.fx, cy: pt.fy };
      setEllipseDraft({ panelIdx, cx: pt.fx, cy: pt.fy, rx: 0.01, ry: 0.01 });
      return;
    }

    if (drawTool === 'polygon') {
      setPolyDraft((prev) => {
        if (prev && prev.panelIdx === panelIdx) {
          // Close polygon if clicking near first vertex with >= 3 points
          const first = prev.points[0];
          if (prev.points.length >= 3 && Math.hypot(pt.fx - first[0], pt.fy - first[1]) < 0.055) {
            commitNewGate(panelIdx, {
              name: `Poly ${gates.length + 1}`,
              type: 'polygon',
              polygon: prev.points,
            });
            setDraftCursor(null);
            return null;
          }
          return { panelIdx, points: [...prev.points, [pt.fx, pt.fy]] };
        }
        return { panelIdx, points: [[pt.fx, pt.fy]] };
      });
    }
  };

  const handlePanelDoubleClick = (panelIdx: number) => {
    if (drawTool === 'polygon' && polyDraft && polyDraft.panelIdx === panelIdx && polyDraft.points.length >= 3) {
      commitNewGate(panelIdx, {
        name: `Poly ${gates.length + 1}`,
        type: 'polygon',
        polygon: polyDraft.points,
      });
      setPolyDraft(null);
      setDraftCursor(null);
    }
  };

  const handleSvgPointerMove = (e: React.PointerEvent<SVGSVGElement>) => {
    if (drawTool === 'polygon' && polyDraft) {
      const pt = clientToPanelNorm(e.clientX, e.clientY, polyDraft.panelIdx);
      if (pt) setDraftCursor({ panelIdx: polyDraft.panelIdx, x: pt.fx, y: pt.fy });
    }

    const drag = dragRef.current;
    if (!drag) return;
    const pt = clientToPanelNorm(e.clientX, e.clientY, drag.panelIdx);
    if (!pt) return;

    if (drag.kind === 'draw-rect') {
      setRectDraft({ panelIdx: drag.panelIdx, x1: drag.x1, y1: drag.y1, x2: pt.fx, y2: pt.fy });
      return;
    }

    if (drag.kind === 'draw-ellipse') {
      setEllipseDraft({
        panelIdx: drag.panelIdx,
        cx: drag.cx,
        cy: drag.cy,
        rx: Math.max(0.015, Math.min(0.48, Math.abs(pt.fx - drag.cx))),
        ry: Math.max(0.015, Math.min(0.48, Math.abs(pt.fy - drag.cy))),
      });
      return;
    }

    setGates((prev) =>
      (Array.isArray(prev) ? prev : INITIAL_GATES).map((g) => {
        if (g.id !== drag.gateId) return g;
        if (drag.kind === 'quadrant' && g.quadrant) {
          return { ...g, quadrant: { ...g.quadrant, x: clamp01(pt.fx, 0.05), y: clamp01(pt.fy, 0.05) } };
        }
        if (drag.kind === 'poly-vertex' && g.polygon) {
          const nextPts = g.polygon.map((p, i) => (i === drag.vertexIdx ? ([pt.fx, pt.fy] as [number, number]) : p));
          return { ...g, polygon: nextPts };
        }
        if (drag.kind === 'poly-move' && g.polygon) {
          const dx = pt.fx - drag.startFx;
          const dy = pt.fy - drag.startFy;
          const nextPts = drag.origPoints.map(([px, py]) => [clamp01(px + dx, 0.01), clamp01(py + dy, 0.01)] as [number, number]);
          return { ...g, polygon: nextPts };
        }
        if (drag.kind === 'rect-corner' && g.rect) {
          const r = { ...g.rect };
          if (drag.corner === 'tl') {
            r.x1 = pt.fx;
            r.y2 = pt.fy;
          } else if (drag.corner === 'tr') {
            r.x2 = pt.fx;
            r.y2 = pt.fy;
          } else if (drag.corner === 'br') {
            r.x2 = pt.fx;
            r.y1 = pt.fy;
          } else {
            r.x1 = pt.fx;
            r.y1 = pt.fy;
          }
          return { ...g, rect: r };
        }
        if (drag.kind === 'rect-move' && g.rect) {
          const dx = pt.fx - drag.startFx;
          const dy = pt.fy - drag.startFy;
          return {
            ...g,
            rect: {
              x1: clamp01(drag.orig.x1 + dx, 0.01),
              y1: clamp01(drag.orig.y1 + dy, 0.01),
              x2: clamp01(drag.orig.x2 + dx, 0.01),
              y2: clamp01(drag.orig.y2 + dy, 0.01),
            },
          };
        }
        if (drag.kind === 'ellipse-center' && g.ellipse) {
          return { ...g, ellipse: { ...g.ellipse, cx: clamp01(pt.fx, 0.04), cy: clamp01(pt.fy, 0.04) } };
        }
        if (drag.kind === 'ellipse-rx' && g.ellipse) {
          const dist = Math.hypot(pt.fx - g.ellipse.cx, pt.fy - g.ellipse.cy);
          return { ...g, ellipse: { ...g.ellipse, rx: Math.max(0.03, Math.min(0.48, dist)) } };
        }
        if (drag.kind === 'ellipse-ry' && g.ellipse) {
          const dist = Math.hypot(pt.fx - g.ellipse.cx, pt.fy - g.ellipse.cy);
          return { ...g, ellipse: { ...g.ellipse, ry: Math.max(0.03, Math.min(0.48, dist)) } };
        }
        return g;
      }),
    );
  };

  const handleSvgPointerUp = () => {
    const drag = dragRef.current;
    dragRef.current = null;
    if (!drag) return;

    if (drag.kind === 'draw-rect' && rectDraft) {
      const w = Math.abs(rectDraft.x2 - rectDraft.x1);
      const h = Math.abs(rectDraft.y2 - rectDraft.y1);
      if (w > 0.025 && h > 0.025) {
        commitNewGate(drag.panelIdx, {
          name: `Rect ${gates.length + 1}`,
          type: 'rectangle',
          rect: {
            x1: Math.min(rectDraft.x1, rectDraft.x2),
            y1: Math.min(rectDraft.y1, rectDraft.y2),
            x2: Math.max(rectDraft.x1, rectDraft.x2),
            y2: Math.max(rectDraft.y1, rectDraft.y2),
          },
        });
      }
      setRectDraft(null);
    } else if (drag.kind === 'draw-ellipse' && ellipseDraft) {
      if (ellipseDraft.rx > 0.02 && ellipseDraft.ry > 0.02) {
        commitNewGate(drag.panelIdx, {
          name: `Ellipse ${gates.length + 1}`,
          type: 'ellipse',
          ellipse: { cx: ellipseDraft.cx, cy: ellipseDraft.cy, rx: ellipseDraft.rx, ry: ellipseDraft.ry, angleRad: 0 },
        });
      }
      setEllipseDraft(null);
    }
  };

  // ── Compensation cell editing helpers ──────────────────────────────────────
  const updateSpilloverCell = (r: number, c: number, val: number) => {
    if (!Number.isFinite(val)) return;
    const base = compOverrides[activeDataset.id]?.matrix || activeDataset.activeSpilloverMatrix;
    const nextMat = cloneMatrix(base);
    if (!nextMat[r]) return;
    nextMat[r][c] = val;
    setCompOverrides((prev) => ({
      ...prev,
      [activeDataset.id]: { matrix: nextMat, enabled: prev[activeDataset.id]?.enabled ?? true },
    }));
  };

  const toggleCompensation = (enabled: boolean) => {
    const base = compOverrides[activeDataset.id]?.matrix || activeDataset.activeSpilloverMatrix;
    setCompOverrides((prev) => ({
      ...prev,
      [activeDataset.id]: { matrix: cloneMatrix(base), enabled },
    }));
  };

  const resetCompensation = (toIdentity: boolean) => {
    const m = activeDataset.spilloverChannels.length;
    const targetMat = toIdentity ? createIdentityMatrix(m) : cloneMatrix(activeDataset.spilloverMatrix);
    setCompOverrides((prev) => ({
      ...prev,
      [activeDataset.id]: { matrix: targetMat, enabled: !toIdentity || activeDataset.compensated },
    }));
  };

  const applyCompensationToBatch = () => {
    const mat = cloneMatrix(activeDataset.activeSpilloverMatrix);
    const enabled = activeCompEnabled;
    const targetKey = activeDataset.spilloverChannels.join('|');
    setCompOverrides((prev) => {
      const next = { ...prev };
      for (const s of batchSamples) {
        if (s.spilloverChannels.join('|') === targetKey) {
          next[s.id] = { matrix: cloneMatrix(mat), enabled };
        }
      }
      return next;
    });
  };

  // ── Gate Template helpers ──────────────────────────────────────────────────
  const handleSaveTemplate = () => {
    const name = templateName.trim() || `Template ${gateTemplates.length + 1}`;
    const tpl: GateTemplate = {
      id: `tpl_${Date.now().toString(36)}`,
      name,
      createdAt: new Date().toISOString().slice(0, 10),
      gates: JSON.parse(JSON.stringify(gates)) as GateNode[],
    };
    setGateTemplates((prev) => [...(Array.isArray(prev) ? prev : []), tpl]);
    setTemplateName('');
  };

  const handleLoadTemplate = (tpl: GateTemplate) => {
    setGates(JSON.parse(JSON.stringify(tpl.gates)) as GateNode[]);
    if (tpl.gates.length > 0) setSelectedPopId(tpl.gates[0].id);
  };

  const handleDeleteGate = (popId: string) => {
    const parsed = parseQuadrantPopId(popId);
    const gateId = parsed ? parsed.gateId : popId;
    if (gateId === 'root') return;
    const next = deleteGateCascade(gates, gateId);
    setGates(next.length > 0 ? next : []);
    if (selectedPopId === popId || selectedPopId.startsWith(`${gateId}:`)) {
      setSelectedPopId('root');
    }
  };

  const handleResetDefaultGates = () => {
    setGates(createDefaultGateTree());
    setPanelConfigs(createDefaultPanelConfigs());
    setSelectedPopId('gate_lymph');
    setWspImportInfo(null);
  };

  // ── Formatting, Methods text, CSV export, and Code export ──────────────────
  const pctStr = (v: number) => `${v.toFixed(1)}%`;

  const selectedGateId = parseQuadrantPopId(selectedPopId)?.gateId || selectedPopId;

  const activeStatsRows = useMemo(
    () =>
      evaluation.populations.map((p) => {
        const mfi = computeMedian(overlayChannelObj.raw, p.indices);
        return [
          p.name,
          p.parentName,
          p.count,
          pctStr(p.pctParent),
          pctStr(p.pctTotal),
          p.type === 'root' ? '—' : mfi.toLocaleString(),
        ];
      }),
    [evaluation.populations, overlayChannelObj.raw],
  );

  const batchCsvExport = useMemo(
    () => ({
      headers: ['Sample', 'Population', 'Parent', 'Events', '% Parent', '% Total', `Median ${overlayChannelObj.displayLabel} (FI)`],
      rows: batchEval.rows.map((r) => [
        r.sampleName,
        r.populationName,
        r.parentName,
        r.count,
        r.pctParent.toFixed(2),
        r.pctTotal.toFixed(2),
        r.medianMfi,
      ]),
      filename: `FlowMap_batch_${batchSamples.length}samples_stats.csv`,
    }),
    [batchEval.rows, batchSamples.length, overlayChannelObj.displayLabel],
  );

  const codeBundle = useMemo(
    () =>
      generateFlowMapCode({
        activeDataset,
        batchSamples,
        gates,
        evaluation,
        cofactor,
        compensationEnabled: compOverrides[activeDataset.id]?.enabled ?? activeDataset.compensated,
        umapParentPopId: effectiveUmapPopId,
        umapMaxEvents,
        umapNeighbors,
        umapMinDist,
        somK,
        dimRedResult,
        overlayPopId: effectiveOverlayPopId,
        overlayChannel: overlayChannelObj.shortName,
        wspNote: wspImportInfo ? `${wspImportInfo.workspaceName}: ${wspImportInfo.transformNote}` : null,
      }),
    [
      activeDataset,
      batchSamples,
      gates,
      evaluation,
      cofactor,
      compOverrides,
      effectiveUmapPopId,
      umapMaxEvents,
      umapNeighbors,
      umapMinDist,
      somK,
      dimRedResult,
      effectiveOverlayPopId,
      overlayChannelObj.shortName,
      wspImportInfo,
    ],
  );

  const methodsText = useMemo(() => {
    const umapPop = evaluation.byId[effectiveUmapPopId]?.name || 'All Events';
    const ovPop = evaluation.byId[effectiveOverlayPopId]?.name || 'All Events';
    const compText = activeDataset.compensated
      ? `fluorescence spillover compensation via Gauss–Jordan matrix inversion (C = U · S⁻¹, ${activeDataset.spilloverChannels.length}×${activeDataset.spilloverChannels.length} spillover matrix) and `
      : 'uncompensated ';
    const umapDesc = dimRedResult
      ? `Unsupervised clustering was performed on a deterministic subsample of n = ${dimRedResult.nEvents.toLocaleString()} gated "${umapPop}" events across ${dimRedResult.markerNames.length} asinh-transformed fluorescence markers using a FlowSOM-style 8×8 Kohonen self-organizing map (rlen = 10, mean quantization error = ${dimRedResult.quantizationError.toFixed(3)}) followed by Ward's minimum-variance hierarchical metaclustering (k = ${dimRedResult.k} metaclusters), paired with 2D UMAP dimensionality reduction (umap-js, n_neighbors = ${dimRedResult.umap.nNeighbors}, min_dist = ${dimRedResult.umap.minDist}, ${dimRedResult.umap.nEpochs} epochs). `
      : '';
    const batchDesc =
      batchSamples.length > 1
        ? `The ${gates.length}-gate hierarchical tree was batch-applied across ${batchSamples.length} samples (${batchSamples.map((s) => s.name).join(', ')}), with normalized ${overlayChannelObj.displayLabel} overlays and sample-by-marker MFI heatmaps quantified within "${ovPop}".`
        : `Channel intensity distributions (${overlayChannelObj.displayLabel}) and marker MFI heatmaps were quantified within "${ovPop}".`;
    const wspDesc = wspImportInfo
      ? ` Gate definitions were imported from FlowJo workspace "${wspImportInfo.workspaceName}" (${wspImportInfo.parsedCount} gates); note that FlowJo logicle/biexponential channel transforms are approximated on PandaLab's unified asinh(x / ${cofactor}) display scale.`
      : '';

    return `Flow cytometry ${activeDataset.version} data (${activeDataset.name}, n = ${activeDataset.eventCount.toLocaleString()} raw events) were processed in PandaLab FlowMap with ${compText}hyperbolic arcsine transformation (asinh(x / c), cofactor c = ${cofactor}) on fluorescence channels and linear scaling on scatter parameters. ${umapDesc}${batchDesc}${wspDesc}`;
  }, [
    activeDataset,
    cofactor,
    dimRedResult,
    evaluation.byId,
    effectiveUmapPopId,
    effectiveOverlayPopId,
    batchSamples,
    gates.length,
    overlayChannelObj.displayLabel,
    wspImportInfo,
  ]);

  // ── Editable figure fields for Style & Legend panel ────────────────────────
  const editableFields: EditableFieldDef[] = useMemo(() => {
    const fields: EditableFieldDef[] = [];
    panelConfigs.forEach((pc, idx) => {
      const xCh = resolveChannel(activeDataset, pc.xChannel, 0);
      const yCh = resolveChannel(activeDataset, pc.yChannel, 1);
      const pPop = evaluation.byId[pc.parentId] || evaluation.byId.root;
      fields.push(
        { key: `p${idx}_sub`, label: `Panel ${formatPanelLabel(idx, J)} Subtitle`, group: 'Panels', defaultValue: `${pPop.name} (${pPop.count.toLocaleString()})` },
        { key: `p${idx}_x`, label: `Panel ${formatPanelLabel(idx, J)} X-Axis`, group: 'Axes', defaultValue: xCh.displayLabel },
        { key: `p${idx}_y`, label: `Panel ${formatPanelLabel(idx, J)} Y-Axis`, group: 'Axes', defaultValue: yCh.displayLabel },
      );
    });
    if (dimRedResult) {
      dimRedResult.clusters.forEach((cl) => {
        fields.push({
          key: `som_c${cl.id}`,
          label: `FlowSOM Cluster ${cl.id + 1}`,
          group: 'Legend',
          defaultValue: cl.label,
        });
      });
    }
    overlayHistograms.forEach((row) => {
      fields.push({
        key: row.key,
        label: `Overlay Sample (${row.name})`,
        group: 'Legend',
        defaultValue: row.name,
      });
    });
    fields.push(
      { key: 'umap_sub', label: 'UMAP Subtitle', group: 'Panels', defaultValue: `Real UMAP + FlowSOM (n = ${dimRedResult?.nEvents.toLocaleString() ?? umapMaxEvents})` },
      { key: 'umap_x', label: 'UMAP X-Axis', group: 'Axes', defaultValue: 'UMAP 1' },
      { key: 'umap_y', label: 'UMAP Y-Axis', group: 'Axes', defaultValue: 'UMAP 2' },
      { key: 'som_heat_sub', label: 'FlowSOM Heatmap Subtitle', group: 'Panels', defaultValue: `FlowSOM 8×8 cluster medians (asinh, c = ${cofactor})` },
      { key: 'som_heat_x', label: 'FlowSOM Heatmap X-Axis', group: 'Axes', defaultValue: 'Fluorescence Markers' },
      { key: 'overlay_sub', label: 'Overlay Subtitle', group: 'Panels', defaultValue: `${evaluation.byId[effectiveOverlayPopId]?.name || 'All'} · ${overlayChannelObj.displayLabel}` },
      { key: 'overlay_x', label: 'Overlay X-Axis', group: 'Axes', defaultValue: `${overlayChannelObj.displayLabel} (asinh)` },
      { key: 'overlay_y', label: 'Overlay Y-Axis', group: 'Axes', defaultValue: 'Norm. density' },
      { key: 'mfi_sub', label: 'MFI Heatmap Subtitle', group: 'Panels', defaultValue: `Sample × marker MFI (${mfiHeatmap.populationName})` },
      { key: 'mfi_x', label: 'MFI Heatmap X-Axis', group: 'Axes', defaultValue: 'Fluorescence Markers' },
    );
    return fields;
  }, [
    panelConfigs,
    activeDataset,
    evaluation.byId,
    J,
    dimRedResult,
    overlayHistograms,
    umapMaxEvents,
    cofactor,
    effectiveOverlayPopId,
    overlayChannelObj.displayLabel,
    mfiHeatmap.populationName,
  ]);

  // ── Render helper for a biaxial gating panel ───────────────────────────────
  const renderBiaxialPanel = (panelIdx: number, col: number, row: number) => {
    const pc = panelConfigs[panelIdx];
    const parentPop = evaluation.byId[pc.parentId] || evaluation.byId.root;
    const xCh = resolveChannel(activeDataset, pc.xChannel, 0);
    const yCh = resolveChannel(activeDataset, pc.yChannel, Math.min(1, activeDataset.channels.length - 1));

    const gx = margin + col * (topCellW + gap);
    const gy = margin + row * (topCellH + gap);
    const box: GateBox = {
      x: gx + plotPad.l,
      y: gy + plotPad.t,
      w: topCellW - plotPad.l - plotPad.r,
      h: topCellH - plotPad.t - plotPad.b,
    };
    panelBoxesRef.current[panelIdx] = box;

    const toSvgX = (nx: number) => box.x + nx * box.w;
    const toSvgY = (ny: number) => box.y + (1 - ny) * box.h;

    const xTicks = getChannelAxisTicks(xCh, cofactor);
    const yTicks = getChannelAxisTicks(yCh, cofactor);

    // Gates belonging to this panel's parent & matching X/Y channels
    const matchingGates = gates.filter((g) => {
      if (g.parentId !== parentPop.id) return false;
      const gxCh = resolveChannel(activeDataset, g.xChannel, 0).shortName;
      const gyCh = resolveChannel(activeDataset, g.yChannel, 1).shortName;
      return gxCh === xCh.shortName && gyCh === yCh.shortName;
    });

    const subtitleFallback = `${parentPop.name} (${parentPop.count.toLocaleString()})`;
    const isDrawing = drawTool !== 'select';

    return (
      <g key={pc.id}>
        {/* Panel letter (Nature: 8 pt bold lowercase) */}
        <text data-panel-label="true" x={gx} y={gy + 8} fontSize={J.panelLabelPt} fontWeight="bold" fill={C.charcoal}>
          {formatPanelLabel(panelIdx, J)}
        </text>
        <text
          x={gx + 11}
          y={gy + 8}
          fontSize={Math.max(5.0, J.annotationPt)}
          fill={C.muted}
          {...labels.bindSvgText(`p${panelIdx}_sub`, `Panel ${formatPanelLabel(panelIdx, J)} Subtitle`, subtitleFallback)}
        >
          {labels.get(`p${panelIdx}_sub`, subtitleFallback)}
        </text>

        {/* Plot background */}
        <rect x={box.x} y={box.y} width={box.w} height={box.h} fill="#FFFFFF" />

        {/* Rasterized density/contour cloud */}
        {panelRasters[panelIdx] && (
          <image
            href={panelRasters[panelIdx]}
            x={box.x}
            y={box.y}
            width={box.w}
            height={box.h}
            preserveAspectRatio="none"
          />
        )}

        {/* Interactive drawing hit capture layer (stripped on export via data-ui="true") */}
        <rect
          data-ui="true"
          x={box.x}
          y={box.y}
          width={box.w}
          height={box.h}
          fill="transparent"
          style={{ cursor: isDrawing ? 'crosshair' : 'default' }}
          onPointerDown={(e) => handlePanelPointerDown(e, panelIdx)}
          onDoubleClick={() => handlePanelDoubleClick(panelIdx)}
        />

        {/* Open L-axes */}
        <line x1={box.x} y1={box.y} x2={box.x} y2={box.y + box.h} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
        <line x1={box.x} y1={box.y + box.h} x2={box.x + box.w} y2={box.y + box.h} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />

        {/* X Ticks */}
        {xTicks.map(([f, lbl], ti) => {
          const px = toSvgX(f);
          return (
            <g key={`x_${ti}_${lbl}`}>
              <line x1={px} y1={box.y + box.h} x2={px} y2={box.y + box.h + 2.2} stroke={C.charcoal} strokeWidth={0.5} />
              <text x={px} y={box.y + box.h + 8.2} textAnchor="middle" fontSize={Math.max(5.0, J.tickLabelPt)} fill={C.charcoal}>
                {lbl}
              </text>
            </g>
          );
        })}

        {/* Y Ticks */}
        {yTicks.map(([f, lbl], ti) => {
          const py = toSvgY(f);
          return (
            <g key={`y_${ti}_${lbl}`}>
              <line x1={box.x - 2.2} y1={py} x2={box.x} y2={py} stroke={C.charcoal} strokeWidth={0.5} />
              <text x={box.x - 3.8} y={py + 1.8} textAnchor="end" fontSize={Math.max(5.0, J.tickLabelPt)} fill={C.charcoal}>
                {lbl}
              </text>
            </g>
          );
        })}

        {/* Axis titles (editable inline) */}
        <text
          x={box.x + box.w / 2}
          y={box.y + box.h + 16.5}
          textAnchor="middle"
          fontSize={J.axisTitlePt}
          fill={C.charcoal}
          {...labels.bindSvgText(`p${panelIdx}_x`, `Panel ${formatPanelLabel(panelIdx, J)} X-Axis`, xCh.displayLabel)}
        >
          {labels.get(`p${panelIdx}_x`, xCh.displayLabel)}
        </text>
        <text
          x={gx + 6}
          y={box.y + box.h / 2}
          textAnchor="middle"
          fontSize={J.axisTitlePt}
          fill={C.charcoal}
          transform={`rotate(-90 ${gx + 6} ${box.y + box.h / 2})`}
          {...labels.bindSvgText(`p${panelIdx}_y`, `Panel ${formatPanelLabel(panelIdx, J)} Y-Axis`, yCh.displayLabel)}
        >
          {labels.get(`p${panelIdx}_y`, yCh.displayLabel)}
        </text>

        {/* Render gates belonging to this plot */}
        {matchingGates.map((gate) => {
          const strokeCol = slotColor(gate.colorSlot, C);
          const isSelected = selectedGateId === gate.id;
          const sw = (isSelected ? 1.35 : 1.05) * config.lineScale;

          if (gate.type === 'ellipse' && gate.ellipse) {
            const el = gate.ellipse;
            const ecx = toSvgX(el.cx);
            const ecy = toSvgY(el.cy);
            const erx = el.rx * box.w;
            const ery = el.ry * box.h;
            const angleDeg = -((el.angleRad || 0) * 180) / Math.PI;
            const pop = evaluation.byId[gate.id];
            const [lcx, lcy] = getGateCentroid(gate);
            const rxHandleX = toSvgX(el.cx + el.rx * Math.cos(el.angleRad || 0));
            const rxHandleY = toSvgY(el.cy + el.rx * Math.sin(el.angleRad || 0));
            const ryHandleX = toSvgX(el.cx - el.ry * Math.sin(el.angleRad || 0));
            const ryHandleY = toSvgY(el.cy + el.ry * Math.cos(el.angleRad || 0));

            return (
              <g key={gate.id}>
                <ellipse
                  cx={ecx}
                  cy={ecy}
                  rx={erx}
                  ry={ery}
                  transform={angleDeg ? `rotate(${angleDeg.toFixed(1)} ${ecx.toFixed(1)} ${ecy.toFixed(1)})` : undefined}
                  fill={strokeCol}
                  fillOpacity={isSelected ? 0.06 : 0.02}
                  stroke={strokeCol}
                  strokeWidth={sw}
                  style={{ cursor: drawTool === 'select' ? 'move' : 'crosshair' }}
                  onPointerDown={(e) => {
                    if (drawTool !== 'select') return;
                    e.stopPropagation();
                    setSelectedPopId(gate.id);
                    dragRef.current = { kind: 'ellipse-center', gateId: gate.id, panelIdx };
                  }}
                />
                <text
                  x={toSvgX(lcx)}
                  y={Math.max(box.y + 7.5, toSvgY(lcy))}
                  textAnchor="middle"
                  fontSize={Math.max(5.0, J.annotationPt)}
                  fontWeight="bold"
                  fill={strokeCol}
                  stroke="#FFFFFF"
                  strokeWidth={1.8}
                  paintOrder="stroke"
                >
                  {gate.name} {pop ? pctStr(pop.pctParent) : ''}
                </text>
                {drawTool === 'select' && (
                  <g data-ui="true">
                    <circle
                      cx={ecx}
                      cy={ecy}
                      r={2.5}
                      fill={strokeCol}
                      stroke="#FFFFFF"
                      strokeWidth={0.8}
                      style={{ cursor: 'move' }}
                      onPointerDown={(e) => {
                        e.stopPropagation();
                        setSelectedPopId(gate.id);
                        dragRef.current = { kind: 'ellipse-center', gateId: gate.id, panelIdx };
                      }}
                    />
                    <circle
                      cx={rxHandleX}
                      cy={rxHandleY}
                      r={2.4}
                      fill="#FFFFFF"
                      stroke={strokeCol}
                      strokeWidth={0.9}
                      style={{ cursor: 'ew-resize' }}
                      onPointerDown={(e) => {
                        e.stopPropagation();
                        setSelectedPopId(gate.id);
                        dragRef.current = { kind: 'ellipse-rx', gateId: gate.id, panelIdx };
                      }}
                    />
                    <circle
                      cx={ryHandleX}
                      cy={ryHandleY}
                      r={2.4}
                      fill="#FFFFFF"
                      stroke={strokeCol}
                      strokeWidth={0.9}
                      style={{ cursor: 'ns-resize' }}
                      onPointerDown={(e) => {
                        e.stopPropagation();
                        setSelectedPopId(gate.id);
                        dragRef.current = { kind: 'ellipse-ry', gateId: gate.id, panelIdx };
                      }}
                    />
                  </g>
                )}
              </g>
            );
          }

          if (gate.type === 'polygon' && gate.polygon && gate.polygon.length >= 3) {
            const ptsStr = gate.polygon.map(([px, py]) => `${toSvgX(px).toFixed(1)},${toSvgY(py).toFixed(1)}`).join(' ');
            const pop = evaluation.byId[gate.id];
            const [lcx, lcy] = getGateCentroid(gate);

            return (
              <g key={gate.id}>
                <polygon
                  points={ptsStr}
                  fill={strokeCol}
                  fillOpacity={isSelected ? 0.06 : 0.02}
                  stroke={strokeCol}
                  strokeWidth={sw}
                  style={{ cursor: drawTool === 'select' ? 'move' : 'crosshair' }}
                  onPointerDown={(e) => {
                    if (drawTool !== 'select') return;
                    e.stopPropagation();
                    const pt = clientToPanelNorm(e.clientX, e.clientY, panelIdx);
                    if (!pt || !gate.polygon) return;
                    setSelectedPopId(gate.id);
                    dragRef.current = {
                      kind: 'poly-move',
                      gateId: gate.id,
                      panelIdx,
                      startFx: pt.fx,
                      startFy: pt.fy,
                      origPoints: gate.polygon.map(([x, y]) => [x, y]),
                    };
                  }}
                />
                <text
                  x={toSvgX(lcx)}
                  y={Math.max(box.y + 7.5, toSvgY(lcy))}
                  textAnchor="middle"
                  fontSize={Math.max(5.0, J.annotationPt)}
                  fontWeight="bold"
                  fill={strokeCol}
                  stroke="#FFFFFF"
                  strokeWidth={1.8}
                  paintOrder="stroke"
                >
                  {gate.name} {pop ? pctStr(pop.pctParent) : ''}
                </text>
                {drawTool === 'select' && (
                  <g data-ui="true">
                    {gate.polygon.map(([vx, vy], vIdx) => (
                      <circle
                        key={vIdx}
                        cx={toSvgX(vx)}
                        cy={toSvgY(vy)}
                        r={isSelected ? 2.8 : 2.1}
                        fill="#FFFFFF"
                        stroke={strokeCol}
                        strokeWidth={0.95}
                        style={{ cursor: 'grab' }}
                        onPointerDown={(e) => {
                          e.stopPropagation();
                          setSelectedPopId(gate.id);
                          dragRef.current = { kind: 'poly-vertex', gateId: gate.id, vertexIdx: vIdx, panelIdx };
                        }}
                      />
                    ))}
                  </g>
                )}
              </g>
            );
          }

          if (gate.type === 'rectangle' && gate.rect) {
            const xMin = Math.min(gate.rect.x1, gate.rect.x2);
            const xMax = Math.max(gate.rect.x1, gate.rect.x2);
            const yMin = Math.min(gate.rect.y1, gate.rect.y2);
            const yMax = Math.max(gate.rect.y1, gate.rect.y2);
            const rx = toSvgX(xMin);
            const ry = toSvgY(yMax);
            const rw = (xMax - xMin) * box.w;
            const rh = (yMax - yMin) * box.h;
            const pop = evaluation.byId[gate.id];

            const corners: { key: 'tl' | 'tr' | 'br' | 'bl'; x: number; y: number }[] = [
              { key: 'tl', x: rx, y: ry },
              { key: 'tr', x: rx + rw, y: ry },
              { key: 'br', x: rx + rw, y: ry + rh },
              { key: 'bl', x: rx, y: ry + rh },
            ];

            return (
              <g key={gate.id}>
                <rect
                  x={rx}
                  y={ry}
                  width={rw}
                  height={rh}
                  fill={strokeCol}
                  fillOpacity={isSelected ? 0.07 : 0.02}
                  stroke={strokeCol}
                  strokeWidth={sw}
                  style={{ cursor: drawTool === 'select' ? 'move' : 'crosshair' }}
                  onPointerDown={(e) => {
                    if (drawTool !== 'select') return;
                    e.stopPropagation();
                    const pt = clientToPanelNorm(e.clientX, e.clientY, panelIdx);
                    if (!pt || !gate.rect) return;
                    setSelectedPopId(gate.id);
                    dragRef.current = {
                      kind: 'rect-move',
                      gateId: gate.id,
                      panelIdx,
                      startFx: pt.fx,
                      startFy: pt.fy,
                      orig: { ...gate.rect },
                    };
                  }}
                />
                <text
                  x={rx + rw / 2}
                  y={Math.max(box.y + 7.5, ry - 2.5)}
                  textAnchor="middle"
                  fontSize={Math.max(5.0, J.annotationPt)}
                  fontWeight="bold"
                  fill={strokeCol}
                  stroke="#FFFFFF"
                  strokeWidth={1.8}
                  paintOrder="stroke"
                >
                  {gate.name} {pop ? pctStr(pop.pctParent) : ''}
                </text>
                {drawTool === 'select' && (
                  <g data-ui="true">
                    {corners.map((cn) => (
                      <rect
                        key={cn.key}
                        x={cn.x - 2.3}
                        y={cn.y - 2.3}
                        width={4.6}
                        height={4.6}
                        fill="#FFFFFF"
                        stroke={strokeCol}
                        strokeWidth={0.9}
                        style={{ cursor: 'nwse-resize' }}
                        onPointerDown={(e) => {
                          e.stopPropagation();
                          setSelectedPopId(gate.id);
                          dragRef.current = { kind: 'rect-corner', gateId: gate.id, corner: cn.key, panelIdx };
                        }}
                      />
                    ))}
                  </g>
                )}
              </g>
            );
          }

          if (gate.type === 'quadrant' && gate.quadrant) {
            const qx = toSvgX(gate.quadrant.x);
            const qy = toSvgY(gate.quadrant.y);
            const qPop = (qk: QuadrantKey) => evaluation.byId[makeQuadrantPopId(gate.id, qk)];
            const ul = qPop('UL');
            const ur = qPop('UR');
            const lr = qPop('LR');
            const ll = qPop('LL');

            return (
              <g key={gate.id}>
                {gate.colorSlot === 'red' && (
                  <rect x={qx} y={box.y} width={box.x + box.w - qx} height={qy - box.y} fill={C.red} fillOpacity={0.07} />
                )}
                <line x1={qx} y1={box.y} x2={qx} y2={box.y + box.h} stroke={strokeCol} strokeWidth={0.85 * config.lineScale} strokeDasharray="3,2" />
                <line x1={box.x} y1={qy} x2={box.x + box.w} y2={qy} stroke={strokeCol} strokeWidth={0.85 * config.lineScale} strokeDasharray="3,2" />

                {/* Quadrant % annotations (compact, >= 5 pt) */}
                {ul && (
                  <text
                    x={box.x + 3}
                    y={box.y + 8}
                    fontSize={Math.max(5.0, J.annotationPt * 0.94)}
                    fontWeight="bold"
                    fill={C.navy}
                    stroke="#FFFFFF"
                    strokeWidth={1.8}
                    paintOrder="stroke"
                  >
                    {ul.name.slice(0, 10)} {pctStr(ul.pctParent)}
                  </text>
                )}
                {ur && (
                  <text
                    x={box.x + box.w - 3}
                    y={box.y + 8}
                    textAnchor="end"
                    fontSize={Math.max(5.0, J.annotationPt * 0.94)}
                    fontWeight="bold"
                    fill={gate.colorSlot === 'red' ? C.red : strokeCol}
                    stroke="#FFFFFF"
                    strokeWidth={1.8}
                    paintOrder="stroke"
                  >
                    {ur.name.slice(0, 10)} {pctStr(ur.pctParent)}
                  </text>
                )}
                {lr && (
                  <text
                    x={box.x + box.w - 3}
                    y={box.y + box.h - 3.5}
                    textAnchor="end"
                    fontSize={Math.max(5.0, J.annotationPt * 0.94)}
                    fill={C.charcoal}
                    stroke="#FFFFFF"
                    strokeWidth={1.8}
                    paintOrder="stroke"
                  >
                    {lr.name.slice(0, 10)} {pctStr(lr.pctParent)}
                  </text>
                )}
                {ll && (
                  <text
                    x={box.x + 3}
                    y={box.y + box.h - 3.5}
                    fontSize={Math.max(5.0, J.annotationPt * 0.94)}
                    fill={C.teal}
                    stroke="#FFFFFF"
                    strokeWidth={1.8}
                    paintOrder="stroke"
                  >
                    {ll.name.slice(0, 10)} {pctStr(ll.pctParent)}
                  </text>
                )}

                {drawTool === 'select' && (
                  <g data-ui="true">
                    <circle
                      cx={qx}
                      cy={qy}
                      r={4.2}
                      fill="transparent"
                      style={{ cursor: 'move' }}
                      onPointerDown={(e) => {
                        e.stopPropagation();
                        setSelectedPopId(makeQuadrantPopId(gate.id, 'UR'));
                        dragRef.current = { kind: 'quadrant', gateId: gate.id, panelIdx };
                      }}
                    />
                    <circle
                      cx={qx}
                      cy={qy}
                      r={2.8}
                      fill={strokeCol}
                      stroke="#FFFFFF"
                      strokeWidth={0.85}
                      style={{ cursor: 'move' }}
                      onPointerDown={(e) => {
                        e.stopPropagation();
                        setSelectedPopId(makeQuadrantPopId(gate.id, 'UR'));
                        dragRef.current = { kind: 'quadrant', gateId: gate.id, panelIdx };
                      }}
                    />
                  </g>
                )}
              </g>
            );
          }

          return null;
        })}

        {/* Interactive draft overlays while drawing (all stripped on export via data-ui="true") */}
        {polyDraft && polyDraft.panelIdx === panelIdx && (
          <g data-ui="true" pointerEvents="none">
            <polyline
              points={[
                ...polyDraft.points,
                ...(draftCursor && draftCursor.panelIdx === panelIdx ? [[draftCursor.x, draftCursor.y] as [number, number]] : []),
              ]
                .map(([px, py]) => `${toSvgX(px).toFixed(1)},${toSvgY(py).toFixed(1)}`)
                .join(' ')}
              fill="none"
              stroke={C.red}
              strokeWidth={1.1}
              strokeDasharray="3,2"
            />
            {polyDraft.points.map(([px, py], i) => (
              <circle
                key={i}
                cx={toSvgX(px)}
                cy={toSvgY(py)}
                r={i === 0 ? 3.2 : 2.2}
                fill={i === 0 ? C.red : '#FFFFFF'}
                stroke={C.red}
                strokeWidth={0.9}
              />
            ))}
          </g>
        )}

        {rectDraft && rectDraft.panelIdx === panelIdx && (
          <rect
            data-ui="true"
            pointerEvents="none"
            x={toSvgX(Math.min(rectDraft.x1, rectDraft.x2))}
            y={toSvgY(Math.max(rectDraft.y1, rectDraft.y2))}
            width={Math.abs(rectDraft.x2 - rectDraft.x1) * box.w}
            height={Math.abs(rectDraft.y2 - rectDraft.y1) * box.h}
            fill={C.blue}
            fillOpacity={0.12}
            stroke={C.blue}
            strokeWidth={1.1}
            strokeDasharray="3,2"
          />
        )}

        {ellipseDraft && ellipseDraft.panelIdx === panelIdx && (
          <ellipse
            data-ui="true"
            pointerEvents="none"
            cx={toSvgX(ellipseDraft.cx)}
            cy={toSvgY(ellipseDraft.cy)}
            rx={ellipseDraft.rx * box.w}
            ry={ellipseDraft.ry * box.h}
            fill={C.teal}
            fillOpacity={0.12}
            stroke={C.teal}
            strokeWidth={1.1}
            strokeDasharray="3,2"
          />
        )}
      </g>
    );
  };

  // ── Left Inspector Controls ────────────────────────────────────────────────
  const activeCompEnabled = compOverrides[activeDataset.id]?.enabled ?? activeDataset.compensated;
  const activeSpillMatrix = activeDataset.activeSpilloverMatrix;

  const analysisControls = (
    <div>
      {/* 1. Multi-sample data input & FlowJo .wsp import */}
      <InspectorSection
        title="Samples & FlowJo (.fcs / .csv / .wsp)"
        right={<span className="text-[11px] text-[var(--text-tertiary)] tabular-nums">{batchSamples.length} in batch</span>}
      >
        <MagneticDropZone
          compact
          accept=".fcs,.csv,.tsv,.txt,.wsp,.xml"
          title="Drop FCS 3.1, CSV, or FlowJo .wsp"
          subtitle="Multi-file batch supported · 100% local"
          formats={['.fcs', '.csv', '.wsp']}
          onFiles={handleFiles}
          multiple={true}
        />
        {uploadError && (
          <p className="text-[11.5px] text-[var(--status-err)] bg-[var(--status-err-soft)] px-2.5 py-1.5 rounded-[6px] m-0">
            {uploadError}
          </p>
        )}

        {wspImportInfo && (
          <div className="rounded-[8px] bg-[var(--bg-surface)] border border-[var(--border-hairline)] p-2 space-y-1 text-[11px]">
            <div className="flex items-center justify-between gap-1 font-medium text-[var(--text-primary)]">
              <span className="truncate">WSP: {wspImportInfo.workspaceName}</span>
              <button
                type="button"
                onClick={() => setWspImportInfo(null)}
                className="text-[var(--text-tertiary)] hover:text-[var(--text-primary)] cursor-pointer"
                aria-label="Dismiss WSP notice"
              >
                <X className="w-3 h-3" />
              </button>
            </div>
            <div className="text-[var(--text-secondary)]">
              Imported {wspImportInfo.parsedCount} gate{wspImportInfo.parsedCount === 1 ? '' : 's'}
              {wspImportInfo.skippedCount > 0 ? ` (${wspImportInfo.skippedCount} skipped)` : ''}.
            </div>
            <div className="text-[10.5px] text-[var(--text-tertiary)] leading-snug">{wspImportInfo.transformNote}</div>
            {wspImportInfo.warnings.slice(0, 2).map((w, i) => (
              <div key={i} className="text-[10.5px] text-[var(--status-warn)] leading-snug">
                • {w}
              </div>
            ))}
          </div>
        )}

        {/* Batch Sample List */}
        <div className="space-y-1 pt-0.5">
          <div className="flex items-center justify-between text-[11px] text-[var(--text-secondary)]">
            <span>Loaded samples (check for batch)</span>
            <button
              type="button"
              onClick={() => setIncludedBatchIds(allSamples.map((s) => s.id))}
              className="text-[10.5px] text-[var(--accent)] hover:underline cursor-pointer"
            >
              All ({allSamples.length})
            </button>
          </div>
          <div className="space-y-1 max-h-[144px] overflow-y-auto pr-0.5">
            {allSamples.map((s) => {
              const isActive = s.id === activeDataset.id;
              const inBatch = includedBatchIds.includes(s.id);
              return (
                <div
                  key={s.id}
                  className={[
                    'flex items-center gap-1.5 px-2 py-1 rounded-[6px] border text-[11.5px] transition-colors',
                    isActive
                      ? 'bg-[var(--accent-soft)] border-[var(--accent)] text-[var(--text-primary)]'
                      : 'bg-[var(--bg-surface)] border-[var(--border-hairline)] text-[var(--text-secondary)]',
                  ].join(' ')}
                >
                  <input
                    type="checkbox"
                    checked={inBatch}
                    aria-label={`Include ${s.name} in batch`}
                    onChange={(e) => {
                      setIncludedBatchIds((prev) =>
                        e.target.checked ? Array.from(new Set([...prev, s.id])) : prev.filter((id) => id !== s.id),
                      );
                    }}
                    className="accent-[var(--accent)] cursor-pointer shrink-0"
                  />
                  <button
                    type="button"
                    onClick={() => setActiveSampleId(s.id)}
                    className="flex-1 text-left truncate font-medium cursor-pointer"
                    title={`${s.name} (${s.eventCount.toLocaleString()} events)`}
                  >
                    {s.name.replace(/\.[^.]+$/, '')}
                  </button>
                  <span className="text-[10px] font-mono text-[var(--text-tertiary)] shrink-0">
                    {(s.eventCount / 1000).toFixed(s.eventCount >= 1000 ? 0 : 1)}k
                  </span>
                  {s.source === 'uploaded' && (
                    <button
                      type="button"
                      aria-label={`Remove ${s.name}`}
                      onClick={() => {
                        setUploadedSamples((prev) => prev.filter((u) => u.id !== s.id));
                        setIncludedBatchIds((prev) => prev.filter((id) => id !== s.id));
                        if (activeSampleId === s.id) setActiveSampleId('demo_tumor');
                      }}
                      className="text-[var(--text-tertiary)] hover:text-[var(--status-err)] cursor-pointer shrink-0"
                    >
                      <X className="w-3 h-3" />
                    </button>
                  )}
                </div>
              );
            })}
          </div>
        </div>
      </InspectorSection>

      {/* 2. Drawable Gate Tools, Hierarchical Gate Tree & Named Templates */}
      <InspectorSection
        title="Drawable Gates & Gate Tree"
        right={
          <button
            type="button"
            onClick={handleResetDefaultGates}
            title="Reset default 4-step gate tree"
            className="inline-flex items-center gap-1 text-[11px] text-[var(--text-secondary)] hover:text-[var(--text-primary)] cursor-pointer"
          >
            <RotateCcw className="w-3 h-3" />
            Reset
          </button>
        }
      >
        <div className="grid grid-cols-5 gap-1">
          {(
            [
              ['select', 'Edit', MousePointer2],
              ['polygon', 'Poly', Pentagon],
              ['rectangle', 'Rect', Square],
              ['ellipse', 'Ellip', Circle],
              ['quadrant', 'Quad', Grid2x2],
            ] as const
          ).map(([tool, lbl, Icon]) => (
            <button
              key={tool}
              type="button"
              onClick={() => {
                setDrawTool(tool);
                setPolyDraft(null);
                setRectDraft(null);
                setEllipseDraft(null);
              }}
              className={[
                'flex flex-col items-center justify-center gap-0.5 py-1.5 px-1 rounded-[6px] border text-[10.5px] font-medium cursor-pointer transition-colors',
                drawTool === tool
                  ? 'bg-[var(--accent)] text-white border-transparent'
                  : 'bg-[var(--bg-surface)] text-[var(--text-secondary)] border-[var(--border-hairline)] hover:text-[var(--text-primary)]',
              ].join(' ')}
            >
              <Icon className="w-3.5 h-3.5" strokeWidth={1.8} />
              <span>{lbl}</span>
            </button>
          ))}
        </div>

        <p className="text-[10.5px] text-[var(--text-tertiary)] m-0 leading-snug">
          {drawTool === 'select'
            ? 'Drag vertices, corners, ellipse handles, or quadrant crosshairs directly on any biaxial plot.'
            : drawTool === 'polygon'
              ? 'Click vertices on any biaxial plot; double-click or click first vertex to close (Esc cancels).'
              : drawTool === 'quadrant'
                ? 'Click anywhere on a biaxial plot to place a new 4-way quadrant gate.'
                : `Drag on any biaxial plot to draw a ${drawTool} gate (Esc cancels).`}
        </p>

        {polyDraft && (
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              disabled={polyDraft.points.length < 3}
              onClick={() => {
                if (polyDraft.points.length >= 3) {
                  commitNewGate(polyDraft.panelIdx, {
                    name: `Poly ${gates.length + 1}`,
                    type: 'polygon',
                    polygon: polyDraft.points,
                  });
                  setPolyDraft(null);
                  setDraftCursor(null);
                }
              }}
              className="flex-1 text-[11px] font-medium py-1 px-2 rounded-[6px] bg-[var(--accent)] text-white disabled:opacity-45 cursor-pointer"
            >
              Finish polygon ({polyDraft.points.length} pts)
            </button>
            <button
              type="button"
              onClick={() => {
                setPolyDraft(null);
                setDraftCursor(null);
              }}
              className="text-[11px] py-1 px-2 rounded-[6px] bg-[var(--bg-surface)] border border-[var(--border-hairline)] text-[var(--text-secondary)] cursor-pointer"
            >
              Cancel
            </button>
          </div>
        )}

        {/* Hierarchical Gate Tree (Events, % Parent, % Total) */}
        <div className="rounded-[8px] border border-[var(--border-hairline)] bg-[var(--bg-surface)] divide-y divide-[var(--border-hairline)] max-h-[210px] overflow-y-auto">
          <div className="flex items-center justify-between px-2 py-1 text-[9.5px] font-medium uppercase tracking-wider text-[var(--text-tertiary)] bg-[var(--bg-subtle)]">
            <span>Population</span>
            <span>n · %P · %T</span>
          </div>
          {evaluation.populations.map((pop) => {
            const isSel = selectedPopId === pop.id;
            const isRenaming = renamingPopId === pop.id;
            return (
              <div
                key={pop.id}
                className={[
                  'flex items-center gap-1 px-2 py-1 text-[10.5px] transition-colors',
                  isSel ? 'bg-[var(--accent-soft)]' : 'hover:bg-[var(--bg-hover)]',
                ].join(' ')}
                style={{ paddingLeft: `${7 + Math.min(4, pop.depth) * 9}px` }}
              >
                <span
                  className="w-1.5 h-1.5 rounded-full shrink-0"
                  style={{ backgroundColor: pop.type === 'root' ? C.charcoal : slotColor(pop.colorSlot, C) }}
                />
                {isRenaming ? (
                  <form
                    className="flex-1 flex items-center gap-1 min-w-0"
                    onSubmit={(e) => {
                      e.preventDefault();
                      setGates((prev) => renameGateOrQuadrant(Array.isArray(prev) ? prev : INITIAL_GATES, pop.id, renameDraft));
                      setRenamingPopId(null);
                    }}
                  >
                    <input
                      autoFocus
                      type="text"
                      value={renameDraft}
                      onChange={(e) => setRenameDraft(e.target.value)}
                      onBlur={() => {
                        setGates((prev) => renameGateOrQuadrant(Array.isArray(prev) ? prev : INITIAL_GATES, pop.id, renameDraft));
                        setRenamingPopId(null);
                      }}
                      className="flex-1 min-w-0 px-1 py-0.5 text-[10.5px] rounded bg-[var(--bg-app)] border border-[var(--accent)] text-[var(--text-primary)] outline-none"
                    />
                  </form>
                ) : (
                  <button
                    type="button"
                    onClick={() => setSelectedPopId(pop.id)}
                    className="flex-1 text-left truncate font-medium text-[var(--text-primary)] cursor-pointer"
                    title={`${pop.name}: ${pop.count.toLocaleString()} events (${pctStr(pop.pctParent)} of ${pop.parentName}, ${pctStr(pop.pctTotal)} of total)`}
                  >
                    {pop.name}
                  </button>
                )}

                <span
                  className="font-mono text-[9.5px] text-[var(--text-secondary)] tabular-nums shrink-0"
                  title={`Count: ${pop.count.toLocaleString()} | % Parent: ${pctStr(pop.pctParent)} | % Total: ${pctStr(pop.pctTotal)}`}
                >
                  {pop.count.toLocaleString()} · {pop.pctParent.toFixed(0)}% · {pop.pctTotal.toFixed(0)}%
                </span>

                {!isRenaming && (
                  <div className="flex items-center gap-0.5 shrink-0">
                    <button
                      type="button"
                      title={`Plot "${pop.name}" as parent in Panel ${formatPanelLabel(activePanelEditIdx, J)}`}
                      aria-label={`Inspect ${pop.name} in biaxial plot`}
                      onClick={() => {
                        setPanelConfigs((prev) =>
                          (Array.isArray(prev) && prev.length === 4 ? prev : INITIAL_PANELS).map((item, i) =>
                            i === activePanelEditIdx ? { ...item, parentId: pop.id } : item,
                          ),
                        );
                      }}
                      className="p-0.5 text-[var(--text-tertiary)] hover:text-[var(--accent)] cursor-pointer"
                    >
                      <Target className="w-2.5 h-2.5" />
                    </button>
                    {pop.type !== 'root' && (
                      <>
                        <button
                          type="button"
                          aria-label={`Rename ${pop.name}`}
                          onClick={() => {
                            setRenamingPopId(pop.id);
                            setRenameDraft(pop.name);
                          }}
                          className="p-0.5 text-[var(--text-tertiary)] hover:text-[var(--text-primary)] cursor-pointer"
                        >
                          <Pencil className="w-2.5 h-2.5" />
                        </button>
                        <button
                          type="button"
                          aria-label={`Delete ${pop.name}`}
                          onClick={() => handleDeleteGate(pop.id)}
                          className="p-0.5 text-[var(--text-tertiary)] hover:text-[var(--status-err)] cursor-pointer"
                        >
                          <Trash2 className="w-2.5 h-2.5" />
                        </button>
                      </>
                    )}
                  </div>
                )}
              </div>
            );
          })}
        </div>

        {/* Named Gate Templates */}
        <div className="space-y-1.5 pt-1">
          <div className="flex items-center gap-1">
            <input
              type="text"
              value={templateName}
              onChange={(e) => setTemplateName(e.target.value)}
              placeholder="Save gate template name…"
              className="flex-1 min-w-0 h-7 px-2 rounded-[6px] text-[11.5px] bg-[var(--bg-surface)] border border-[var(--border-medium)] text-[var(--text-primary)] outline-none focus:border-[var(--accent)]"
            />
            <button
              type="button"
              onClick={handleSaveTemplate}
              className="inline-flex items-center gap-1 h-7 px-2 rounded-[6px] bg-[var(--bg-surface)] border border-[var(--border-medium)] text-[11px] font-medium text-[var(--text-primary)] hover:bg-[var(--bg-hover)] cursor-pointer shrink-0"
            >
              <Bookmark className="w-3 h-3" />
              Save
            </button>
          </div>
          {gateTemplates.length > 0 && (
            <div className="flex flex-wrap gap-1">
              {gateTemplates.map((tpl) => (
                <span
                  key={tpl.id}
                  className="inline-flex items-center gap-1 pl-2 pr-1 py-0.5 rounded-full text-[10.5px] bg-[var(--bg-subtle)] text-[var(--text-primary)] border border-[var(--border-hairline)]"
                >
                  <button
                    type="button"
                    onClick={() => handleLoadTemplate(tpl)}
                    className="hover:text-[var(--accent)] font-medium cursor-pointer"
                    title={`Load "${tpl.name}" (${tpl.gates.length} gates)`}
                  >
                    {tpl.name}
                  </button>
                  <button
                    type="button"
                    aria-label={`Delete template ${tpl.name}`}
                    onClick={() => setGateTemplates((prev) => (Array.isArray(prev) ? prev : []).filter((x) => x.id !== tpl.id))}
                    className="text-[var(--text-tertiary)] hover:text-[var(--status-err)] cursor-pointer"
                  >
                    <X className="w-2.5 h-2.5" />
                  </button>
                </span>
              ))}
            </div>
          )}
        </div>
      </InspectorSection>

      {/* 3. Plot Layout, Render Style & Per-Plot Channel Selectors */}
      <InspectorSection title="Layout, Scaling & Plot Channels">
        <div className="space-y-2">
          <SegmentedControl
            layoutGroup="flow-layout"
            fullWidth
            value={layoutMode}
            onChange={setLayoutMode}
            options={[
              { value: 'full', label: 'Full' },
              { value: 'cascade', label: 'Gates' },
              { value: 'umap', label: 'UMAP' },
              { value: 'batch', label: 'Batch' },
            ]}
          />
          <SegmentedControl
            layoutGroup="flow-style"
            fullWidth
            value={renderStyle}
            onChange={setRenderStyle}
            options={[
              { value: 'density', label: 'Density' },
              { value: 'contour', label: '5% Contour' },
              { value: 'dots', label: 'Scatter' },
            ]}
          />
          <SliderControl
            label="asinh cofactor"
            value={cofactor}
            min={50}
            max={500}
            step={10}
            displayValue={`c = ${cofactor}`}
            onChange={setCofactor}
          />

          {/* Compact per-plot X/Y & Parent selector */}
          <div className="rounded-[8px] bg-[var(--bg-surface)] border border-[var(--border-hairline)] p-2 space-y-1.5">
            <div className="flex items-center justify-between gap-1">
              <span className="text-[11px] font-medium text-[var(--text-secondary)]">Configure Biaxial Plot</span>
              <div className="inline-flex items-center gap-0.5">
                {[0, 1, 2, 3].map((pi) => (
                  <button
                    key={pi}
                    type="button"
                    onClick={() => setActivePanelEditIdx(pi)}
                    className={[
                      'w-5 h-5 rounded text-[10.5px] font-bold cursor-pointer',
                      activePanelEditIdx === pi
                        ? 'bg-[var(--accent)] text-white'
                        : 'bg-[var(--bg-subtle)] text-[var(--text-secondary)]',
                    ].join(' ')}
                  >
                    {formatPanelLabel(pi, J)}
                  </button>
                ))}
              </div>
            </div>
            {(() => {
              const pc = panelConfigs[activePanelEditIdx] || panelConfigs[0];
              const updatePanel = (patch: Partial<BiaxialPanelConfig>) => {
                setPanelConfigs((prev) =>
                  (Array.isArray(prev) && prev.length === 4 ? prev : INITIAL_PANELS).map((item, i) =>
                    i === activePanelEditIdx ? { ...item, ...patch } : item,
                  ),
                );
              };
              return (
                <div className="space-y-1.5 text-[11px]">
                  <label className="block space-y-0.5">
                    <span className="text-[var(--text-tertiary)]">Parent Population</span>
                    <select
                      value={evaluation.byId[pc.parentId] ? pc.parentId : 'root'}
                      onChange={(e) => updatePanel({ parentId: e.target.value })}
                      className="w-full rounded-[6px] bg-[var(--bg-app)] border border-[var(--border-medium)] px-1.5 py-1 text-[11px] text-[var(--text-primary)]"
                    >
                      {evaluation.populations.map((pop) => (
                        <option key={pop.id} value={pop.id}>
                          {'\u00A0'.repeat(pop.depth * 2)}
                          {pop.name} ({pop.count.toLocaleString()})
                        </option>
                      ))}
                    </select>
                  </label>
                  <div className="grid grid-cols-2 gap-1.5">
                    <label className="space-y-0.5">
                      <span className="text-[var(--text-tertiary)]">X Channel</span>
                      <select
                        value={resolveChannel(activeDataset, pc.xChannel, 0).shortName}
                        onChange={(e) => updatePanel({ xChannel: e.target.value })}
                        className="w-full rounded-[6px] bg-[var(--bg-app)] border border-[var(--border-medium)] px-1.5 py-1 text-[11px] text-[var(--text-primary)]"
                      >
                        {activeDataset.channels.map((ch) => (
                          <option key={ch.index} value={ch.shortName}>
                            {ch.displayLabel}
                          </option>
                        ))}
                      </select>
                    </label>
                    <label className="space-y-0.5">
                      <span className="text-[var(--text-tertiary)]">Y Channel</span>
                      <select
                        value={resolveChannel(activeDataset, pc.yChannel, 1).shortName}
                        onChange={(e) => updatePanel({ yChannel: e.target.value })}
                        className="w-full rounded-[6px] bg-[var(--bg-app)] border border-[var(--border-medium)] px-1.5 py-1 text-[11px] text-[var(--text-primary)]"
                      >
                        {activeDataset.channels.map((ch) => (
                          <option key={ch.index} value={ch.shortName}>
                            {ch.displayLabel}
                          </option>
                        ))}
                      </select>
                    </label>
                  </div>
                </div>
              );
            })()}
          </div>
        </div>
      </InspectorSection>

      {/* 4. Live Spillover Compensation Matrix Editor */}
      <InspectorSection
        title="Compensation Matrix"
        right={
          <label className="inline-flex items-center gap-1.5 text-[11px] text-[var(--text-secondary)] cursor-pointer">
            <input
              type="checkbox"
              checked={activeCompEnabled}
              onChange={(e) => toggleCompensation(e.target.checked)}
              className="accent-[var(--accent)] cursor-pointer"
            />
            Active
          </label>
        }
      >
        <div className="space-y-2">
          <div className="flex items-center justify-between gap-1 text-[11px]">
            <span className="text-[var(--text-secondary)]">
              {activeDataset.hasSpillover ? '$SPILLOVER loaded' : 'Identity spillover matrix'} ({activeDataset.spilloverChannels.length}×{activeDataset.spilloverChannels.length})
            </span>
            <button
              type="button"
              onClick={() => setShowCompEditor((v) => !v)}
              className="text-[var(--accent)] font-medium hover:underline cursor-pointer"
            >
              {showCompEditor ? 'Hide grid' : 'Edit cells'}
            </button>
          </div>

          {activeDataset.compensationError && (
            <div className="flex items-start gap-1.5 text-[11px] text-[var(--status-err)] bg-[var(--status-err-soft)] px-2 py-1.5 rounded-[6px]">
              <AlertTriangle className="w-3.5 h-3.5 shrink-0 mt-0.5" />
              <span>{activeDataset.compensationError}</span>
            </div>
          )}

          {showCompEditor && activeDataset.spilloverChannels.length > 0 && (
            <div className="space-y-1.5">
              <div className="overflow-x-auto rounded-[6px] border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-1.5">
                <table className="w-full text-[10px] border-collapse">
                  <thead>
                    <tr>
                      <th className="p-0.5 text-left text-[var(--text-tertiary)] font-normal">Fl \ Det</th>
                      {activeDataset.spilloverChannels.map((ch) => (
                        <th key={ch} className="p-0.5 text-center font-mono text-[var(--text-secondary)] font-medium">
                          {ch.replace(/-A$/i, '').slice(0, 5)}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {activeSpillMatrix.map((row, r) => (
                      <tr key={r}>
                        <td className="p-0.5 font-mono text-[var(--text-secondary)] whitespace-nowrap">
                          {(activeDataset.spilloverChannels[r] || '').replace(/-A$/i, '').slice(0, 5)}
                        </td>
                        {row.map((val, c) => (
                          <td key={c} className="p-0.5">
                            <input
                              type="number"
                              step="0.01"
                              min="-0.5"
                              max="2"
                              value={Number(val.toFixed(3))}
                              aria-label={`Spillover ${activeDataset.spilloverChannels[r]} into ${activeDataset.spilloverChannels[c]}`}
                              onChange={(e) => updateSpilloverCell(r, c, parseFloat(e.target.value))}
                              className={[
                                'w-11 px-1 py-0.5 text-right font-mono rounded border text-[10px] tabular-nums',
                                r === c
                                  ? 'bg-[var(--bg-subtle)] border-[var(--border-hairline)] font-semibold text-[var(--text-primary)]'
                                  : 'bg-[var(--bg-app)] border-[var(--border-medium)] text-[var(--text-primary)]',
                              ].join(' ')}
                            />
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <div className="flex items-center gap-1">
                <button
                  type="button"
                  onClick={() => resetCompensation(false)}
                  className="flex-1 text-[10.5px] py-1 px-1.5 rounded-[6px] bg-[var(--bg-surface)] border border-[var(--border-hairline)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] cursor-pointer"
                >
                  Reset $SPILL
                </button>
                <button
                  type="button"
                  onClick={() => resetCompensation(true)}
                  className="flex-1 text-[10.5px] py-1 px-1.5 rounded-[6px] bg-[var(--bg-surface)] border border-[var(--border-hairline)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] cursor-pointer"
                >
                  Identity
                </button>
                <button
                  type="button"
                  onClick={applyCompensationToBatch}
                  className="flex-1 text-[10.5px] py-1 px-1.5 rounded-[6px] bg-[var(--accent-soft)] border border-[var(--accent)] text-[var(--accent)] font-medium cursor-pointer"
                >
                  Batch
                </button>
              </div>
            </div>
          )}
        </div>
      </InspectorSection>

      {/* 5. Real UMAP + FlowSOM Clustering Controls */}
      <InspectorSection
        title="UMAP & FlowSOM (Web Worker)"
        right={
          <button
            type="button"
            onClick={() => setUmapNonce((n) => n + 1)}
            className="inline-flex items-center gap-1 text-[11px] text-[var(--accent)] hover:underline cursor-pointer"
          >
            <RefreshCw className={['w-3 h-3', workerProgress.running ? 'animate-spin' : ''].join(' ')} />
            Re-run
          </button>
        }
      >
        <div className="space-y-2">
          {/* Progress status bar */}
          <div className="rounded-[7px] bg-[var(--bg-surface)] border border-[var(--border-hairline)] px-2.5 py-1.5 space-y-1">
            <div className="flex items-center justify-between gap-1.5 text-[11px]">
              <span className="inline-flex items-center gap-1 font-medium text-[var(--text-primary)] truncate">
                {workerProgress.running ? (
                  <Loader2 className="w-3 h-3 animate-spin text-[var(--accent)] shrink-0" />
                ) : (
                  <Check className="w-3 h-3 text-[var(--status-ok)] shrink-0" />
                )}
                <span className="truncate">{workerProgress.detail}</span>
              </span>
              <span className="font-mono text-[10.5px] text-[var(--text-tertiary)] tabular-nums">
                {workerProgress.percent}%
              </span>
            </div>
            <div className="w-full h-1 rounded-full bg-[var(--bg-subtle)] overflow-hidden">
              <div
                className="h-full bg-[var(--accent)] transition-[width] duration-150"
                style={{ width: `${workerProgress.percent}%` }}
              />
            </div>
            {workerProgress.error && (
              <div className="text-[10.5px] text-[var(--status-err)]">{workerProgress.error}</div>
            )}
          </div>

          <label className="block space-y-0.5 text-[11px]">
            <span className="text-[var(--text-secondary)]">Input Gated Population</span>
            <select
              value={effectiveUmapPopId}
              onChange={(e) => setUmapParentPopId(e.target.value)}
              className="w-full rounded-[6px] bg-[var(--bg-surface)] border border-[var(--border-medium)] px-2 py-1 text-[11.5px] text-[var(--text-primary)]"
            >
              {evaluation.populations.map((pop) => (
                <option key={pop.id} value={pop.id}>
                  {'\u00A0'.repeat(pop.depth * 2)}
                  {pop.name} ({pop.count.toLocaleString()})
                </option>
              ))}
            </select>
          </label>

          <SliderControl
            label="Subsample events"
            value={umapMaxEvents}
            min={300}
            max={3000}
            step={100}
            displayValue={umapMaxEvents.toLocaleString()}
            onChange={setUmapMaxEvents}
          />
          <SliderControl
            label="FlowSOM metaclusters (k)"
            value={somK}
            min={2}
            max={10}
            step={1}
            displayValue={`k = ${somK}`}
            onChange={setSomK}
          />
          <div className="grid grid-cols-2 gap-2">
            <SliderControl
              label="n_neighbors"
              value={umapNeighbors}
              min={5}
              max={40}
              step={1}
              displayValue={`${umapNeighbors}`}
              onChange={setUmapNeighbors}
            />
            <SliderControl
              label="min_dist"
              value={umapMinDist}
              min={0.05}
              max={0.6}
              step={0.05}
              displayValue={umapMinDist.toFixed(2)}
              onChange={setUmapMinDist}
            />
          </div>
        </div>
      </InspectorSection>

      {/* 6. Multi-Sample Overlays & MFI Heatmap Controls */}
      <InspectorSection title="Overlays & MFI Heatmap">
        <div className="space-y-2 text-[11px]">
          <label className="block space-y-0.5">
            <span className="text-[var(--text-secondary)]">Population for Overlays &amp; MFI</span>
            <select
              value={effectiveOverlayPopId}
              onChange={(e) => setOverlayPopId(e.target.value)}
              className="w-full rounded-[6px] bg-[var(--bg-surface)] border border-[var(--border-medium)] px-2 py-1 text-[11.5px] text-[var(--text-primary)]"
            >
              {evaluation.populations.map((pop) => (
                <option key={pop.id} value={pop.id}>
                  {'\u00A0'.repeat(pop.depth * 2)}
                  {pop.name}
                </option>
              ))}
            </select>
          </label>

          <label className="block space-y-0.5">
            <span className="text-[var(--text-secondary)]">Overlay Channel</span>
            <select
              value={overlayChannelObj.shortName}
              onChange={(e) => setOverlayChannel(e.target.value)}
              className="w-full rounded-[6px] bg-[var(--bg-surface)] border border-[var(--border-medium)] px-2 py-1 text-[11.5px] text-[var(--text-primary)]"
            >
              {activeDataset.channels.map((ch) => (
                <option key={ch.index} value={ch.shortName}>
                  {ch.displayLabel}
                </option>
              ))}
            </select>
          </label>

          <SegmentedControl
            layoutGroup="flow-overlay-mode"
            fullWidth
            value={overlayStyle}
            onChange={setOverlayStyle}
            options={[
              { value: 'ridgeline', label: 'Offset Ridge' },
              { value: 'overlaid', label: 'Overlaid' },
            ]}
          />

          <SegmentedControl
            layoutGroup="flow-mfi-scale"
            fullWidth
            value={mfiScale}
            onChange={setMfiScale}
            options={[
              { value: 'asinh', label: 'MFI (asinh)' },
              { value: 'zscore', label: 'Marker Z-score' },
            ]}
          />
        </div>
      </InspectorSection>

      {/* 7. Quick Readout Summary */}
      <InspectorSection title="Active Sample Summary">
        <div className="divide-y divide-[var(--border-hairline)]">
          <MetricRow label="Raw events" value={activeDataset.eventCount.toLocaleString()} />
          <MetricRow label="Active gates" value={`${gates.length}`} />
          <MetricRow
            label="Selected pop"
            value={
              evaluation.byId[selectedPopId]
                ? `${pctStr(evaluation.byId[selectedPopId].pctParent)} (${evaluation.byId[selectedPopId].count.toLocaleString()})`
                : '100.0%'
            }
          />
          <MetricRow
            label="Overlay MFI"
            value={`${computeMedian(overlayChannelObj.raw, evaluation.byId[effectiveOverlayPopId]?.indices || []).toLocaleString()} FI`}
            accent={C.red}
          />
        </div>
      </InspectorSection>
    </div>
  );

  let panelCursor = showCascade ? 4 : 0;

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
        baseFilename={`FlowMap_${activeDataset.name.replace(/\.[^.]+$/, '')}`}
        title={`FlowMap — ${activeDataset.name}`}
        studioName="FlowMap"
        storageKey={`flowmap.${layoutMode}`}
        methodsText={methodsText}
        csvExport={batchCsvExport}
        codeExport={codeBundle}
        footerExtra={
          <div className="rounded-[var(--radius-md)] bg-[var(--bg-surface)] border border-[var(--border-hairline)] overflow-hidden">
            <div className="flex flex-wrap items-center justify-between gap-2 px-3.5 py-2 border-b border-[var(--border-hairline)]">
              <span className="text-[12.5px] font-semibold text-[var(--text-primary)]">
                {statsTableMode === 'batch'
                  ? `Batch Population Statistics (${batchSamples.length} sample${batchSamples.length === 1 ? '' : 's'})`
                  : `Population Statistics (${activeDataset.name})`}
              </span>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => exportCsv(batchCsvExport.headers, batchCsvExport.rows, batchCsvExport.filename)}
                  className="inline-flex items-center gap-1 text-[11.5px] font-medium px-2 py-1 rounded-[6px] bg-[var(--bg-subtle)] text-[var(--text-primary)] hover:bg-[var(--bg-control)] cursor-pointer"
                >
                  <Download className="w-3 h-3" />
                  Export CSV
                </button>
                <SegmentedControl
                  layoutGroup="flow-stats-tab"
                  value={statsTableMode}
                  onChange={setStatsTableMode}
                  options={[
                    { value: 'batch', label: `Batch (${batchSamples.length})` },
                    { value: 'active', label: 'Active Sample' },
                  ]}
                />
              </div>
            </div>

            <div className="overflow-x-auto max-h-[260px] overflow-y-auto">
              {statsTableMode === 'active' ? (
                <table className="w-full text-[12px] border-collapse">
                  <thead>
                    <tr className="border-b border-[var(--border-hairline)] text-left text-[var(--text-secondary)]">
                      <th className="py-2 px-3.5 font-medium">Population</th>
                      <th className="py-2 px-3 font-medium">Parent</th>
                      <th className="py-2 px-3 text-right font-medium">Events</th>
                      <th className="py-2 px-3 text-right font-medium">% Parent</th>
                      <th className="py-2 px-3 text-right font-medium">% Total</th>
                      <th className="py-2 px-3.5 text-right font-medium">Median {overlayChannelObj.displayLabel}</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[var(--border-hairline)] tabular-nums">
                    {activeStatsRows.map((row, idx) => (
                      <tr key={idx} className="hover:bg-[var(--bg-hover)]">
                        <td className="py-1.5 px-3.5 font-medium text-[var(--text-primary)]">{row[0]}</td>
                        <td className="py-1.5 px-3 text-[var(--text-secondary)]">{row[1]}</td>
                        <td className="py-1.5 px-3 text-right font-mono">{Number(row[2]).toLocaleString()}</td>
                        <td className="py-1.5 px-3 text-right font-mono">{row[3]}</td>
                        <td className="py-1.5 px-3 text-right font-mono">{row[4]}</td>
                        <td className="py-1.5 px-3.5 text-right font-mono">{row[5]}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              ) : (
                <table className="w-full text-[12px] border-collapse">
                  <thead>
                    <tr className="border-b border-[var(--border-hairline)] text-left text-[var(--text-secondary)]">
                      <th className="py-2 px-3.5 font-medium">Sample</th>
                      <th className="py-2 px-3 font-medium">Population</th>
                      <th className="py-2 px-3 font-medium">Parent</th>
                      <th className="py-2 px-3 text-right font-medium">Events</th>
                      <th className="py-2 px-3 text-right font-medium">% Parent</th>
                      <th className="py-2 px-3 text-right font-medium">% Total</th>
                      <th className="py-2 px-3.5 text-right font-medium">Median {overlayChannelObj.displayLabel}</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[var(--border-hairline)] tabular-nums">
                    {batchEval.rows.map((row, idx) => (
                      <tr key={idx} className="hover:bg-[var(--bg-hover)]">
                        <td className="py-1.5 px-3.5 font-medium text-[var(--text-primary)] whitespace-nowrap">
                          {row.sampleName.replace(/\.[^.]+$/, '')}
                        </td>
                        <td className="py-1.5 px-3 text-[var(--text-primary)]">{row.populationName}</td>
                        <td className="py-1.5 px-3 text-[var(--text-secondary)]">{row.parentName}</td>
                        <td className="py-1.5 px-3 text-right font-mono">{row.count.toLocaleString()}</td>
                        <td className="py-1.5 px-3 text-right font-mono">{pctStr(row.pctParent)}</td>
                        <td className="py-1.5 px-3 text-right font-mono">{pctStr(row.pctTotal)}</td>
                        <td className="py-1.5 px-3.5 text-right font-mono">{row.medianMfi.toLocaleString()}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}
            </div>
          </div>
        }
      >
        <svg
          ref={svgRef}
          viewBox={`0 0 ${W} ${H}`}
          className="w-full h-auto block select-none"
          style={{ fontFamily: J.fontFamily }}
          onPointerMove={handleSvgPointerMove}
          onPointerUp={handleSvgPointerUp}
          onPointerLeave={() => {
            if (dragRef.current && dragRef.current.kind !== 'draw-rect' && dragRef.current.kind !== 'draw-ellipse') {
              dragRef.current = null;
            }
          }}
        >
          {!config.transparentBg && <rect data-bg="paper" x={0} y={0} width={W} height={H} fill="#FFFFFF" />}

          {/* ── ROW 1: 4 Interactive Biaxial Gating Panels ────────────────── */}
          {showCascade && (
            <>
              {renderBiaxialPanel(0, 0, 0)}
              {renderBiaxialPanel(1, 1, 0)}
              {renderBiaxialPanel(2, colsTop === 4 ? 2 : 0, colsTop === 4 ? 0 : 1)}
              {renderBiaxialPanel(3, colsTop === 4 ? 3 : 1, colsTop === 4 ? 0 : 1)}
            </>
          )}

          {/* ── ROW 2: Real UMAP + FlowSOM Cluster×Marker Median Heatmap ──── */}
          {showUmapRow && (
            <>
              {/* Panel: Real UMAP Embedding colored by FlowSOM metacluster */}
              {(() => {
                const pIdx = panelCursor++;
                const gx = margin;
                const gy = midRowY;
                const bx = gx + 24;
                const by = gy + 16;
                const bw = halfW - 30;
                const bh = umapRowH - 36;
                const umapSubDefault = dimRedResult
                  ? `UMAP + FlowSOM (n = ${dimRedResult.nEvents.toLocaleString()}, k = ${dimRedResult.k})`
                  : `UMAP + FlowSOM (${activeDataset.name})`;

                return (
                  <g>
                    <text data-panel-label="true" x={gx} y={gy + 8} fontSize={J.panelLabelPt} fontWeight="bold" fill={C.charcoal}>
                      {formatPanelLabel(pIdx, J)}
                    </text>
                    <text
                      x={gx + 11}
                      y={gy + 8}
                      fontSize={Math.max(5.0, J.annotationPt)}
                      fill={C.muted}
                      {...labels.bindSvgText('umap_sub', 'UMAP Subtitle', umapSubDefault)}
                    >
                      {labels.get('umap_sub', umapSubDefault)}
                    </text>

                    <rect x={bx} y={by} width={bw} height={bh} fill="#FFFFFF" />

                    {/* Rasterized real UMAP point cloud */}
                    {umapRasterUrl && (
                      <image href={umapRasterUrl} x={bx} y={by} width={bw} height={bh} preserveAspectRatio="none" />
                    )}

                    {/* Direct median-centroid vector labels for each FlowSOM metacluster */}
                    {dimRedResult &&
                      dimRedResult.clusters.map((cl) => {
                        const col = clusterPalette[cl.id % clusterPalette.length];
                        const lx = bx + Math.max(0.08, Math.min(0.92, cl.umapCx)) * bw;
                        const ly = by + (1 - Math.max(0.08, Math.min(0.92, cl.umapCy))) * bh;
                        const shortTag = labels.get(`som_c${cl.id}`, cl.label);
                        return (
                          <text
                            key={cl.id}
                            x={lx}
                            y={ly}
                            textAnchor="middle"
                            fontSize={Math.max(5.0, J.annotationPt * 0.92)}
                            fontWeight="bold"
                            fill={col}
                            stroke="#FFFFFF"
                            strokeWidth={2.2}
                            paintOrder="stroke"
                            {...labels.bindSvgText(`som_c${cl.id}`, `FlowSOM Cluster ${cl.id + 1}`, cl.label)}
                          >
                            {shortTag}
                          </text>
                        );
                      })}

                    {/* Interactive-only computing overlay (stripped from exports) */}
                    {workerProgress.running && (
                      <g data-ui="true">
                        <rect
                          x={bx + bw / 2 - 58}
                          y={by + bh / 2 - 11}
                          width={116}
                          height={22}
                          rx={4}
                          fill="#FFFFFF"
                          fillOpacity={0.92}
                          stroke={C.grid}
                          strokeWidth={0.7}
                        />
                        <text x={bx + bw / 2} y={by + bh / 2 + 2} textAnchor="middle" fontSize={5.8} fill={C.charcoal}>
                          {workerProgress.phase}: {workerProgress.percent}%
                        </text>
                      </g>
                    )}

                    {/* Open L-axes + numeric UMAP bounds */}
                    <line x1={bx} y1={by} x2={bx} y2={by + bh} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
                    <line x1={bx} y1={by + bh} x2={bx + bw} y2={by + bh} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />

                    {dimRedResult && (
                      <>
                        {[
                          [0.05, dimRedResult.umap.xMin.toFixed(1)],
                          [0.5, ((dimRedResult.umap.xMin + dimRedResult.umap.xMax) / 2).toFixed(1)],
                          [0.95, dimRedResult.umap.xMax.toFixed(1)],
                        ].map(([f, lbl], i) => (
                          <g key={`ux_${i}`}>
                            <line x1={bx + Number(f) * bw} y1={by + bh} x2={bx + Number(f) * bw} y2={by + bh + 2} stroke={C.charcoal} strokeWidth={0.5} />
                            <text x={bx + Number(f) * bw} y={by + bh + 8} textAnchor="middle" fontSize={Math.max(5.0, J.tickLabelPt)} fill={C.charcoal}>
                              {lbl}
                            </text>
                          </g>
                        ))}
                        {[
                          [0.05, dimRedResult.umap.yMin.toFixed(1)],
                          [0.95, dimRedResult.umap.yMax.toFixed(1)],
                        ].map(([f, lbl], i) => (
                          <g key={`uy_${i}`}>
                            <line x1={bx - 2} y1={by + (1 - Number(f)) * bh} x2={bx} y2={by + (1 - Number(f)) * bh} stroke={C.charcoal} strokeWidth={0.5} />
                            <text x={bx - 3.5} y={by + (1 - Number(f)) * bh + 1.8} textAnchor="end" fontSize={Math.max(5.0, J.tickLabelPt)} fill={C.charcoal}>
                              {lbl}
                            </text>
                          </g>
                        ))}
                      </>
                    )}

                    <text
                      x={bx + bw / 2}
                      y={by + bh + 16.5}
                      textAnchor="middle"
                      fontSize={J.axisTitlePt}
                      fill={C.charcoal}
                      {...labels.bindSvgText('umap_x', 'UMAP X-Axis', 'UMAP 1')}
                    >
                      {labels.get('umap_x', 'UMAP 1')}
                    </text>
                    <text
                      x={gx + 6.5}
                      y={by + bh / 2}
                      textAnchor="middle"
                      fontSize={J.axisTitlePt}
                      fill={C.charcoal}
                      transform={`rotate(-90 ${gx + 6.5} ${by + bh / 2})`}
                      {...labels.bindSvgText('umap_y', 'UMAP Y-Axis', 'UMAP 2')}
                    >
                      {labels.get('umap_y', 'UMAP 2')}
                    </text>
                  </g>
                );
              })()}

              {/* Panel: FlowSOM Cluster × Marker Median Heatmap + Sequential Color Bar */}
              {(() => {
                const pIdx = panelCursor++;
                const gx = twoCols ? margin + halfW + gap : margin;
                const gy = twoCols ? midRowY : midRowY + umapRowH + gap;
                const clusters = dimRedResult?.clusters || [];
                const markers = dimRedResult?.markerNames || activeDataset.channels.filter((c) => !c.isScatter).map((c) => c.stainName || c.shortName);
                const padL = 62;
                const padR = 30;
                const bx = gx + padL;
                const by = gy + 16;
                const bw = Math.max(40, halfW - padL - padR);
                const bh = umapRowH - 38;
                const nRows = Math.max(1, clusters.length);
                const nCols = Math.max(1, markers.length);
                const cellW = bw / nCols;
                const cellH = bh / nRows;

                const subFallback = `FlowSOM 8×8 cluster medians (asinh, c = ${cofactor})`;
                const cbX = bx + bw + 6;
                const cbW = 6;
                const cbSteps = 18;
                const minA = dimRedResult?.minAsinh ?? 0;
                const maxA = dimRedResult?.maxAsinh ?? 4;

                return (
                  <g>
                    <text data-panel-label="true" x={gx} y={gy + 8} fontSize={J.panelLabelPt} fontWeight="bold" fill={C.charcoal}>
                      {formatPanelLabel(pIdx, J)}
                    </text>
                    <text
                      x={gx + 11}
                      y={gy + 8}
                      fontSize={Math.max(5.0, J.annotationPt)}
                      fill={C.muted}
                      {...labels.bindSvgText('som_heat_sub', 'FlowSOM Heatmap Subtitle', subFallback)}
                    >
                      {labels.get('som_heat_sub', subFallback)}
                    </text>

                    {clusters.length === 0 ? (
                      <text x={bx + bw / 2} y={by + bh / 2} textAnchor="middle" fontSize={J.annotationPt} fill={C.muted}>
                        {workerProgress.running ? 'Computing FlowSOM 8×8 grid…' : 'No clusters computed'}
                      </text>
                    ) : (
                      <>
                        {clusters.map((cl, r) => {
                          const ry = by + r * cellH;
                          const colDot = clusterPalette[cl.id % clusterPalette.length];
                          const rowLabel = `${labels.get(`som_c${cl.id}`, cl.label).split(' ')[0]} (${(cl.fraction * 100).toFixed(0)}%)`;
                          return (
                            <g key={cl.id}>
                              <rect x={gx + 2} y={ry + cellH / 2 - 2.5} width={4.5} height={5} fill={colDot} />
                              <text
                                x={bx - 3.5}
                                y={ry + cellH / 2 + 1.8}
                                textAnchor="end"
                                fontSize={Math.max(5.0, J.tickLabelPt)}
                                fill={C.charcoal}
                              >
                                {rowLabel}
                              </text>
                              {markers.map((_, c) => {
                                const val = cl.medianAsinh[c] ?? 0;
                                const t = cl.scaledMedian[c] ?? 0;
                                const fill = sequentialHeatmapColor(t, C, config.paletteId);
                                const txtFill = contrastTextOnHex(fill, C.charcoal);
                                return (
                                  <g key={c}>
                                    <rect
                                      x={bx + c * cellW}
                                      y={ry}
                                      width={cellW}
                                      height={cellH}
                                      fill={fill}
                                      stroke="#FFFFFF"
                                      strokeWidth={0.5}
                                    />
                                    {cellW >= 20 && cellH >= 11 && (
                                      <text
                                        x={bx + c * cellW + cellW / 2}
                                        y={ry + cellH / 2 + 1.8}
                                        textAnchor="middle"
                                        fontSize={Math.max(5.0, J.tickLabelPt * 0.92)}
                                        fill={txtFill}
                                      >
                                        {val.toFixed(1)}
                                      </text>
                                    )}
                                  </g>
                                );
                              })}
                            </g>
                          );
                        })}

                        {/* Marker column labels */}
                        {markers.map((m, c) => (
                          <text
                            key={m + c}
                            x={bx + c * cellW + cellW / 2}
                            y={by + bh + 9}
                            textAnchor="middle"
                            fontSize={Math.max(5.0, J.tickLabelPt)}
                            fill={C.charcoal}
                          >
                            {m.split(/[-_ ]/)[0].slice(0, 7)}
                          </text>
                        ))}
                        <text
                          x={bx + bw / 2}
                          y={by + bh + 18}
                          textAnchor="middle"
                          fontSize={J.axisTitlePt}
                          fill={C.charcoal}
                          {...labels.bindSvgText('som_heat_x', 'FlowSOM Heatmap X-Axis', 'Fluorescence Markers')}
                        >
                          {labels.get('som_heat_x', 'Fluorescence Markers')}
                        </text>

                        {/* Sequential Color Bar (flat discrete steps — zero SVG gradients) */}
                        {Array.from({ length: cbSteps }, (_, k) => {
                          const frac = 1 - k / (cbSteps - 1);
                          const segH = bh / cbSteps;
                          return (
                            <rect
                              key={k}
                              x={cbX}
                              y={by + k * segH}
                              width={cbW}
                              height={segH + 0.3}
                              fill={sequentialHeatmapColor(frac, C, config.paletteId)}
                            />
                          );
                        })}
                        <rect x={cbX} y={by} width={cbW} height={bh} fill="none" stroke={C.charcoal} strokeWidth={0.45} />
                        <text x={cbX + cbW + 2.5} y={by + 4.5} fontSize={Math.max(5.0, J.tickLabelPt * 0.92)} fill={C.charcoal}>
                          {maxA.toFixed(1)}
                        </text>
                        <text x={cbX + cbW + 2.5} y={by + bh / 2 + 1.5} fontSize={Math.max(5.0, J.tickLabelPt * 0.92)} fill={C.muted}>
                          {((minA + maxA) / 2).toFixed(1)}
                        </text>
                        <text x={cbX + cbW + 2.5} y={by + bh} fontSize={Math.max(5.0, J.tickLabelPt * 0.92)} fill={C.charcoal}>
                          {minA.toFixed(1)}
                        </text>
                        <text
                          x={cbX + cbW + 14}
                          y={by + bh / 2}
                          textAnchor="middle"
                          fontSize={Math.max(5.0, J.tickLabelPt)}
                          fill={C.muted}
                          transform={`rotate(-90 ${cbX + cbW + 14} ${by + bh / 2})`}
                        >
                          asinh
                        </text>
                      </>
                    )}
                  </g>
                );
              })()}
            </>
          )}

          {/* ── ROW 3: Multi-Sample Overlays & Sample × Marker MFI Heatmap ── */}
          {showBatchRow && (
            <>
              {/* Panel: Overlaid / Ridgeline Multi-Sample Histograms */}
              {(() => {
                const pIdx = panelCursor++;
                const gx = margin;
                const gy = botRowY;
                const padL = overlayStyle === 'ridgeline' ? 62 : 24;
                const bx = gx + padL;
                const by = gy + 16;
                const bw = halfW - padL - 8;
                const bh = batchRowH - 36;
                const ticks = getChannelAxisTicks(overlayChannelObj, cofactor);
                const ovPopName = evaluation.byId[effectiveOverlayPopId]?.name || 'All Events';
                const subFallback = `${ovPopName} · ${overlayChannelObj.displayLabel} (${overlayStyle === 'ridgeline' ? 'offset' : 'overlaid'})`;

                return (
                  <g>
                    <text data-panel-label="true" x={gx} y={gy + 8} fontSize={J.panelLabelPt} fontWeight="bold" fill={C.charcoal}>
                      {formatPanelLabel(pIdx, J)}
                    </text>
                    <text
                      x={gx + 11}
                      y={gy + 8}
                      fontSize={Math.max(5.0, J.annotationPt)}
                      fill={C.muted}
                      {...labels.bindSvgText('overlay_sub', 'Overlay Subtitle', subFallback)}
                    >
                      {labels.get('overlay_sub', subFallback)}
                    </text>

                    {overlayStyle === 'ridgeline' ? (
                      <>
                        {overlayHistograms.map((row, rIdx) => {
                          const rowH = bh / Math.max(1, overlayHistograms.length);
                          const baseY = by + (rIdx + 0.92) * rowH;
                          const pts = row.hist
                            .map((v, b) => `${(bx + (b / (row.hist.length - 1)) * bw).toFixed(1)},${(baseY - v * rowH * 0.82).toFixed(1)}`)
                            .join(' ');
                          const polyPts = `${bx.toFixed(1)},${baseY.toFixed(1)} ${pts} ${(bx + bw).toFixed(1)},${baseY.toFixed(1)}`;
                          const lbl = labels.get(row.key, row.name.slice(0, 15));
                          return (
                            <g key={row.id}>
                              <polygon points={polyPts} fill={row.color} fillOpacity={row.active ? 0.34 : 0.17} />
                              <polyline
                                points={pts}
                                fill="none"
                                stroke={row.color}
                                strokeWidth={(row.active ? 1.3 : 0.9) * config.lineScale}
                              />
                              <line x1={bx} y1={baseY} x2={bx + bw} y2={baseY} stroke={C.grid} strokeWidth={0.5} />
                              <text
                                x={bx - 4.5}
                                y={baseY - rowH * 0.18}
                                textAnchor="end"
                                fontSize={Math.max(5.0, J.legendPt)}
                                fontWeight={row.active ? 'bold' : 'normal'}
                                fill={row.active ? row.color : C.charcoal}
                                {...labels.bindSvgText(row.key, `Sample Legend (${row.name})`, row.name.slice(0, 15))}
                              >
                                {lbl}
                              </text>
                            </g>
                          );
                        })}
                      </>
                    ) : (
                      <>
                        {/* Normalized overlaid curves sharing common baseline */}
                        {overlayHistograms.map((row) => {
                          const baseY = by + bh;
                          const pts = row.hist
                            .map((v, b) => `${(bx + (b / (row.hist.length - 1)) * bw).toFixed(1)},${(baseY - v * bh * 0.9).toFixed(1)}`)
                            .join(' ');
                          const polyPts = `${bx.toFixed(1)},${baseY.toFixed(1)} ${pts} ${(bx + bw).toFixed(1)},${baseY.toFixed(1)}`;
                          return (
                            <g key={row.id}>
                              <polygon points={polyPts} fill={row.color} fillOpacity={row.active ? 0.18 : 0.09} />
                              <polyline
                                points={pts}
                                fill="none"
                                stroke={row.color}
                                strokeWidth={(row.active ? 1.35 : 0.95) * config.lineScale}
                              />
                            </g>
                          );
                        })}
                        {/* Compact top-right legend */}
                        {overlayHistograms.slice(0, 6).map((row, idx) => (
                          <g key={row.id} transform={`translate(${bx + bw - 54}, ${by + 6 + idx * 7.8})`}>
                            <line x1={0} y1={0} x2={7} y2={0} stroke={row.color} strokeWidth={1.3 * config.lineScale} />
                            <text
                              x={10}
                              y={2}
                              fontSize={Math.max(5.0, J.legendPt * 0.92)}
                              fill={C.charcoal}
                              {...labels.bindSvgText(row.key, `Sample Legend (${row.name})`, row.name.slice(0, 12))}
                            >
                              {labels.get(row.key, row.name.slice(0, 12))}
                            </text>
                          </g>
                        ))}
                        <line x1={bx} y1={by} x2={bx} y2={by + bh} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
                        <text
                          x={gx + 7}
                          y={by + bh / 2}
                          textAnchor="middle"
                          fontSize={J.axisTitlePt}
                          fill={C.charcoal}
                          transform={`rotate(-90 ${gx + 7} ${by + bh / 2})`}
                          {...labels.bindSvgText('overlay_y', 'Overlay Y-Axis', 'Norm. density')}
                        >
                          {labels.get('overlay_y', 'Norm. density')}
                        </text>
                      </>
                    )}

                    <line x1={bx} y1={by + bh} x2={bx + bw} y2={by + bh} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
                    {ticks.map(([f, lbl], ti) => (
                      <g key={`ov_${ti}_${lbl}`}>
                        <line x1={bx + f * bw} y1={by + bh} x2={bx + f * bw} y2={by + bh + 2.2} stroke={C.charcoal} strokeWidth={0.5} />
                        <text x={bx + f * bw} y={by + bh + 8.5} textAnchor="middle" fontSize={Math.max(5.0, J.tickLabelPt)} fill={C.charcoal}>
                          {lbl}
                        </text>
                      </g>
                    ))}
                    <text
                      x={bx + bw / 2}
                      y={by + bh + 16.5}
                      textAnchor="middle"
                      fontSize={J.axisTitlePt}
                      fill={C.charcoal}
                      {...labels.bindSvgText('overlay_x', 'Overlay X-Axis', `${overlayChannelObj.displayLabel} (asinh)`)}
                    >
                      {labels.get('overlay_x', `${overlayChannelObj.displayLabel} (asinh)`)}
                    </text>
                  </g>
                );
              })()}

              {/* Panel: Sample × Marker MFI Heatmap with Sequential / Diverging Color Bar */}
              {(() => {
                const pIdx = panelCursor++;
                const gx = twoCols ? margin + halfW + gap : margin;
                const gy = twoCols ? botRowY : botRowY + batchRowH + gap;
                const padL = 62;
                const padR = 30;
                const bx = gx + padL;
                const by = gy + 16;
                const bw = Math.max(40, halfW - padL - padR);
                const bh = batchRowH - 38;
                const nRows = Math.max(1, mfiHeatmap.sampleNames.length);
                const nCols = Math.max(1, mfiHeatmap.markerLabels.length);
                const cellW = bw / nCols;
                const cellH = bh / nRows;
                const cbX = bx + bw + 6;
                const cbW = 6;
                const cbSteps = 18;

                const subFallback = `Sample × marker MFI (${mfiHeatmap.populationName})`;
                const spanA = Math.max(1e-6, mfiHeatmap.maxAsinh - mfiHeatmap.minAsinh);

                return (
                  <g>
                    <text data-panel-label="true" x={gx} y={gy + 8} fontSize={J.panelLabelPt} fontWeight="bold" fill={C.charcoal}>
                      {formatPanelLabel(pIdx, J)}
                    </text>
                    <text
                      x={gx + 11}
                      y={gy + 8}
                      fontSize={Math.max(5.0, J.annotationPt)}
                      fill={C.muted}
                      {...labels.bindSvgText('mfi_sub', 'MFI Heatmap Subtitle', subFallback)}
                    >
                      {labels.get('mfi_sub', subFallback)}
                    </text>

                    {mfiHeatmap.sampleNames.map((sName, r) => {
                      const ry = by + r * cellH;
                      const isAct = mfiHeatmap.sampleIds[r] === activeDataset.id;
                      return (
                        <g key={mfiHeatmap.sampleIds[r]}>
                          <text
                            x={bx - 4}
                            y={ry + cellH / 2 + 1.8}
                            textAnchor="end"
                            fontSize={Math.max(5.0, J.tickLabelPt)}
                            fontWeight={isAct ? 'bold' : 'normal'}
                            fill={C.charcoal}
                          >
                            {sName.slice(0, 14)}
                          </text>
                          {mfiHeatmap.markerLabels.map((_, c) => {
                            const asinhVal = mfiHeatmap.asinhMedians[r][c];
                            const zVal = mfiHeatmap.zScores[r][c];
                            const fill =
                              mfiScale === 'asinh'
                                ? sequentialHeatmapColor((asinhVal - mfiHeatmap.minAsinh) / spanA, C, config.paletteId)
                                : divergingHeatmapColor(zVal / Math.max(1, mfiHeatmap.maxAbsZ), C, config.paletteId);
                            const txtFill = contrastTextOnHex(fill, C.charcoal);
                            const cellText = mfiScale === 'asinh' ? asinhVal.toFixed(1) : `${zVal >= 0 ? '+' : ''}${zVal.toFixed(1)}`;
                            return (
                              <g key={c}>
                                <rect
                                  x={bx + c * cellW}
                                  y={ry}
                                  width={cellW}
                                  height={cellH}
                                  fill={fill}
                                  stroke="#FFFFFF"
                                  strokeWidth={0.5}
                                />
                                {cellW >= 20 && cellH >= 11 && (
                                  <text
                                    x={bx + c * cellW + cellW / 2}
                                    y={ry + cellH / 2 + 1.8}
                                    textAnchor="middle"
                                    fontSize={Math.max(5.0, J.tickLabelPt * 0.92)}
                                    fill={txtFill}
                                  >
                                    {cellText}
                                  </text>
                                )}
                              </g>
                            );
                          })}
                        </g>
                      );
                    })}

                    {/* Marker column labels */}
                    {mfiHeatmap.markerLabels.map((m, c) => (
                      <text
                        key={m + c}
                        x={bx + c * cellW + cellW / 2}
                        y={by + bh + 9}
                        textAnchor="middle"
                        fontSize={Math.max(5.0, J.tickLabelPt)}
                        fill={C.charcoal}
                      >
                        {m.split(/[-_ ]/)[0].slice(0, 7)}
                      </text>
                    ))}
                    <text
                      x={bx + bw / 2}
                      y={by + bh + 18}
                      textAnchor="middle"
                      fontSize={J.axisTitlePt}
                      fill={C.charcoal}
                      {...labels.bindSvgText('mfi_x', 'MFI Heatmap X-Axis', 'Fluorescence Markers')}
                    >
                      {labels.get('mfi_x', 'Fluorescence Markers')}
                    </text>

                    {/* Sequential (asinh) or Diverging (Z-score, centered at 0) Color Bar */}
                    {Array.from({ length: cbSteps }, (_, k) => {
                      const frac = 1 - k / (cbSteps - 1); // 1 top -> 0 bottom
                      const segH = bh / cbSteps;
                      const fill =
                        mfiScale === 'asinh'
                          ? sequentialHeatmapColor(frac, C, config.paletteId)
                          : divergingHeatmapColor(frac * 2 - 1, C, config.paletteId);
                      return <rect key={k} x={cbX} y={by + k * segH} width={cbW} height={segH + 0.3} fill={fill} />;
                    })}
                    <rect x={cbX} y={by} width={cbW} height={bh} fill="none" stroke={C.charcoal} strokeWidth={0.45} />
                    <text x={cbX + cbW + 2.5} y={by + 4.5} fontSize={Math.max(5.0, J.tickLabelPt * 0.92)} fill={C.charcoal}>
                      {mfiScale === 'asinh' ? mfiHeatmap.maxAsinh.toFixed(1) : `+${mfiHeatmap.maxAbsZ.toFixed(1)}`}
                    </text>
                    <text x={cbX + cbW + 2.5} y={by + bh / 2 + 1.5} fontSize={Math.max(5.0, J.tickLabelPt * 0.92)} fill={C.muted}>
                      {mfiScale === 'asinh' ? ((mfiHeatmap.minAsinh + mfiHeatmap.maxAsinh) / 2).toFixed(1) : '0.0'}
                    </text>
                    <text x={cbX + cbW + 2.5} y={by + bh} fontSize={Math.max(5.0, J.tickLabelPt * 0.92)} fill={C.charcoal}>
                      {mfiScale === 'asinh' ? mfiHeatmap.minAsinh.toFixed(1) : `-${mfiHeatmap.maxAbsZ.toFixed(1)}`}
                    </text>
                    <text
                      x={cbX + cbW + 14}
                      y={by + bh / 2}
                      textAnchor="middle"
                      fontSize={Math.max(5.0, J.tickLabelPt)}
                      fill={C.muted}
                      transform={`rotate(-90 ${cbX + cbW + 14} ${by + bh / 2})`}
                    >
                      {mfiScale === 'asinh' ? 'asinh' : 'Z-score'}
                    </text>
                  </g>
                );
              })()}
            </>
          )}
        </svg>
      </PublicationFrame>
    </StudioWorkbench>
  );
};
