import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { AlertTriangle, CheckCircle2, Download, Info, RotateCcw, Sparkles } from 'lucide-react';
import { formatPanelLabel } from '../../lib/journalPresets';
import { usePersistentState } from '../../lib/projectStore';
import { exportCsv } from '../../lib/figureExporter';
import type { StudioProps } from '../types';
import { PublicationFrame } from '../../components/shared/PublicationFrame';
import { StudioWorkbench } from '../../components/shared/StudioWorkbench';
import { EditableFieldDef, useFigureLabels } from '../../components/shared/InlineFigureEditor';
import { MagneticDropZone } from '../../components/shared/MagneticDropZone';
import { InspectorSection, MetricRow, SegmentedControl, SliderControl } from '../../components/shared/InspectorPrimitives';
import {
  analyzeBlotMembrane,
  analyzeFluoroStack,
  BackgroundMethod,
  BandRoi,
  BlotAssayMode,
  BlotSourceInput,
  ChannelDisplaySettings,
  ColocThresholdMethod,
  createDemoBlotRgba,
  createDemoFluoroStack,
  createDemoMultiplexBlot,
  DEFAULT_CHANNEL_DISPLAY,
  DEFAULT_SEGMENTATION_OPTIONS,
  FluoroStack,
  LaneRoi,
  loadScientificImageFile,
  MultiplexNormMode,
  organizeStackChannels,
  renderMultiplexRgba,
  SegChannelChoice,
  SegmentationOptions,
  UnsupportedVendorFormatError,
  ZProjectionMode,
} from './imagingEngine';
import { buildBlotCodeExport, buildFluoroCodeExport } from './codegen';

type DragHandleState =
  | { kind: 'lane-left'; laneIdx: number }
  | { kind: 'lane-right'; laneIdx: number }
  | { kind: 'lane-move'; laneIdx: number; startX: number; origX0: number; origX1: number }
  | { kind: 'band-move'; which: 'target' | 'house'; laneIdx: number | 'all'; startY: number; origBands: BandRoi[] }
  | { kind: 'band-top'; which: 'target' | 'house'; origBands: BandRoi[] }
  | { kind: 'band-bot'; which: 'target' | 'house'; origBands: BandRoi[] };

export const BlotMapStudio: React.FC<StudioProps> = ({ config, styleState, onUpdateStyle, externalFile }) => {
  const svgRef = useRef<SVGSVGElement | null>(null);
  const labels = useFigureLabels('blotmap');

  // Persistent serializable settings (never raw image pixels)
  const [mode, setMode] = usePersistentState<'blot' | 'fluoro'>('blotmap.mode', 'blot');
  const [blotAssayMode, setBlotAssayMode] = usePersistentState<BlotAssayMode>('blotmap.assayMode', 'chemi');
  const [backgroundMethod, setBackgroundMethod] = usePersistentState<BackgroundMethod>('blotmap.bgMethod', 'rolling-ball');
  const [rollingBallRadius, setRollingBallRadius] = usePersistentState<number>('blotmap.rbRadius', 32);
  const [multiplexNormMode, setMultiplexNormMode] = usePersistentState<MultiplexNormMode>('blotmap.multiplexNorm', 'total-protein');
  const [excludeLeftLadder, setExcludeLeftLadder] = usePersistentState<boolean>('blotmap.excludeLadder', true);
  const [laneCountOverride, setLaneCountOverride] = usePersistentState<number | null>('blotmap.laneOverride', null);

  // FluoroMap persistent settings
  const [zMode, setZMode] = usePersistentState<ZProjectionMode>('blotmap.fluoro.zMode', 'mip');
  const [zSlice, setZSlice] = usePersistentState<number>('blotmap.fluoro.zSlice', 2);
  const [channelDisplay, setChannelDisplay] = usePersistentState<
    [ChannelDisplaySettings, ChannelDisplaySettings, ChannelDisplaySettings]
  >('blotmap.fluoro.lut', DEFAULT_CHANNEL_DISPLAY);
  const [activeLutCh, setActiveLutCh] = useState<0 | 1 | 2>(0);
  const [segmentation, setSegmentation] = usePersistentState<SegmentationOptions>(
    'blotmap.fluoro.seg',
    DEFAULT_SEGMENTATION_OPTIONS,
  );
  const [colocMethod, setColocMethod] = usePersistentState<ColocThresholdMethod>('blotmap.fluoro.colocMethod', 'costes');
  const [withinCellsOnly, setWithinCellsOnly] = usePersistentState<boolean>('blotmap.fluoro.withinCells', false);
  const [manualThreshold, setManualThreshold] = usePersistentState<number>('blotmap.fluoro.manualThresh', 35);
  const [scaleUm, setScaleUm] = usePersistentState<number>('blotmap.fluoro.scaleUm', 20);
  const [umPerPx, setUmPerPx] = usePersistentState<number>('blotmap.fluoro.umPerPx', 0.22);
  const [stackLayoutOverride, setStackLayoutOverride] = useState<'auto' | 'z-stack' | 'channels'>('auto');

  // Upload & notice state
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [vendorNotice, setVendorNotice] = useState<{ format: 'czi' | 'nd2'; message: string } | null>(null);

  // Raw image state (in memory only, never persisted to localStorage)
  const demoChemi = useMemo<BlotSourceInput>(() => {
    const raw = createDemoBlotRgba();
    return {
      name: 'pAKT_Ser473_FullMembrane.tif',
      width: raw.width,
      height: raw.height,
      rgba: raw.rgba,
      bitDepth: 8,
      maxVal: 255,
      assayMode: 'chemi',
    };
  }, []);

  const demoMultiplex = useMemo(() => createDemoMultiplexBlot(), []);
  const demoFluoroStack = useMemo(() => createDemoFluoroStack(), []);

  const [customBlotSource, setCustomBlotSource] = useState<BlotSourceInput | null>(null);
  const [customFluoroPayload, setCustomFluoroPayload] = useState<{
    name: string;
    stack: FluoroStack;
    rawTiff?: Awaited<ReturnType<typeof loadScientificImageFile>>['tiff'];
  } | null>(null);

  const blotSource: BlotSourceInput =
    customBlotSource ?? (blotAssayMode === 'multiplex' ? demoMultiplex : demoChemi);

  const fluoroStack: FluoroStack = useMemo(() => {
    if (!customFluoroPayload) return demoFluoroStack;
    if (customFluoroPayload.rawTiff) {
      const org = organizeStackChannels(customFluoroPayload.rawTiff, stackLayoutOverride);
      return {
        name: customFluoroPayload.name,
        width: org.width,
        height: org.height,
        sizeZ: org.sizeZ,
        sizeC: org.sizeC,
        bitDepth: org.bitDepth,
        maxVal: org.maxVal,
        channelNames: [
          org.channelNames[0] || 'Ch1',
          org.channelNames[1] || 'Ch2',
          org.channelNames[2] || 'Ch3',
        ],
        physicalSizeXUm: org.physicalSizeXUm,
        physicalSizeYUm: org.physicalSizeYUm,
        physicalSizeZUm: org.physicalSizeZUm,
        channels: org.channels,
        metadataSource: org.metadataSource,
      };
    }
    return customFluoroPayload.stack;
  }, [customFluoroPayload, demoFluoroStack, stackLayoutOverride]);

  // Interactive editable ROIs & per-lane group assignments (null = auto-detect)
  const [customLanes, setCustomLanes] = useState<LaneRoi[] | null>(null);
  const [customTargetBands, setCustomTargetBands] = useState<BandRoi[] | null>(null);
  const [customHouseBands, setCustomHouseBands] = useState<BandRoi[] | null>(null);
  const [laneMetaOverrides, setLaneMetaOverrides] = useState<{ label: string; group: string }[] | null>(null);
  const [controlGroup, setControlGroup] = useState<string>('');
  const [targetYHint, setTargetYHint] = useState<number | null>(null);
  const [houseYHint, setHouseYHint] = useState<number | null>(null);

  const resetBlotRois = useCallback(() => {
    setCustomLanes(null);
    setCustomTargetBands(null);
    setCustomHouseBands(null);
    setTargetYHint(null);
    setHouseYHint(null);
  }, []);

  const activeLaneMeta = useMemo(() => {
    if (laneMetaOverrides) return laneMetaOverrides;
    if (!customBlotSource && blotAssayMode === 'multiplex') return demoMultiplex.defaultLaneMetadata;
    return undefined;
  }, [laneMetaOverrides, customBlotSource, blotAssayMode, demoMultiplex]);

  // Run Western Blot analysis engine
  const blot = useMemo(
    () =>
      analyzeBlotMembrane(blotSource.name, blotSource.width, blotSource.height, blotSource.rgba, {
        assayMode: blotAssayMode,
        backgroundMethod,
        rollingBallRadius,
        multiplexNormMode,
        laneCountOverride,
        excludeLeftLadder,
        customLanes,
        customTargetBands,
        customHouseBands,
        targetBandYFrac: targetYHint,
        houseBandYFrac: houseYHint,
        laneMetadata: activeLaneMeta,
        controlGroup: controlGroup || undefined,
        bitDepth: blotSource.bitDepth ?? 8,
        maxVal: blotSource.maxVal ?? (blotSource.bitDepth === 16 ? 65535 : 255),
        rawGray: blotSource.rawGray,
        raw700: blotSource.raw700,
        raw800: blotSource.raw800,
      }),
    [
      blotSource,
      blotAssayMode,
      backgroundMethod,
      rollingBallRadius,
      multiplexNormMode,
      laneCountOverride,
      excludeLeftLadder,
      customLanes,
      customTargetBands,
      customHouseBands,
      targetYHint,
      houseYHint,
      activeLaneMeta,
      controlGroup,
    ],
  );

  // Run FluoroMap analysis engine
  const fluoro = useMemo(
    () =>
      analyzeFluoroStack(fluoroStack, {
        zMode,
        zSlice: Math.min(zSlice, Math.max(0, fluoroStack.sizeZ - 1)),
        umPerPx,
        channelDisplay,
        segmentation,
        colocMethod,
        withinCellsOnly,
        manualThreshold: manualThreshold * (fluoroStack.maxVal / 255),
      }),
    [fluoroStack, zMode, zSlice, umPerPx, channelDisplay, segmentation, colocMethod, withinCellsOnly, manualThreshold],
  );

  // Unified scientific file upload handler
  const handleFiles = useCallback(
    async (files: File[]) => {
      const f = files[0];
      if (!f) return;
      setUploadError(null);
      setVendorNotice(null);
      try {
        const loaded = await loadScientificImageFile(f, stackLayoutOverride);
        if (mode === 'blot') {
          const is2PageOrMultiplex =
            (loaded.stack.sizeC >= 2 && loaded.tiff && loaded.tiff.pages.length >= 2) ||
            (blotAssayMode === 'multiplex' && loaded.stack.sizeC >= 2);
          if (is2PageOrMultiplex && loaded.stack.channels.length >= 2) {
            // Check emission wavelengths from OME-XML to assign 700 nm vs 800 nm accurately
            const em = loaded.stack.emissionWavelengths;
            let idx700 = 0;
            let idx800 = 1;
            if (em[0] && em[1] && em[0] > em[1]) {
              idx700 = 1;
              idx800 = 0;
            }
            const raw700 = loaded.stack.channels[idx700][0];
            const raw800 = loaded.stack.channels[idx800][0];
            setBlotAssayMode('multiplex');
            setCustomBlotSource({
              name: loaded.name,
              width: loaded.width,
              height: loaded.height,
              rgba: renderMultiplexRgba(raw700, raw800, loaded.width, loaded.height, loaded.maxVal),
              raw700,
              raw800,
              bitDepth: loaded.bitDepth,
              maxVal: loaded.maxVal,
              assayMode: 'multiplex',
              channelLabels: [
                loaded.stack.channelNames[idx700] || '700 nm Loading',
                loaded.stack.channelNames[idx800] || '800 nm Target',
              ],
            });
          } else {
            const rawGray =
              loaded.tiff?.pages[0]?.channels.length === 1 ? loaded.tiff.pages[0].channels[0] : undefined;
            setCustomBlotSource({
              name: loaded.name,
              width: loaded.width,
              height: loaded.height,
              rgba: loaded.rgba,
              rawGray,
              bitDepth: loaded.bitDepth,
              maxVal: loaded.maxVal,
              assayMode: blotAssayMode,
            });
          }
          setLaneMetaOverrides(null);
          setControlGroup('');
          resetBlotRois();
        } else {
          const stack: FluoroStack = {
            name: loaded.name,
            width: loaded.stack.width,
            height: loaded.stack.height,
            sizeZ: loaded.stack.sizeZ,
            sizeC: loaded.stack.sizeC,
            bitDepth: loaded.stack.bitDepth,
            maxVal: loaded.stack.maxVal,
            channelNames: [
              loaded.stack.channelNames[0] || 'Ch1',
              loaded.stack.channelNames[1] || 'Ch2',
              loaded.stack.channelNames[2] || 'Ch3',
            ],
            physicalSizeXUm: loaded.stack.physicalSizeXUm,
            physicalSizeYUm: loaded.stack.physicalSizeYUm,
            physicalSizeZUm: loaded.stack.physicalSizeZUm,
            channels: loaded.stack.channels,
            metadataSource: loaded.stack.metadataSource,
          };
          setCustomFluoroPayload({ name: loaded.name, stack, rawTiff: loaded.tiff });
          // Auto-calibrate scale bar from OME-XML / ImageJ / TIFF PhysicalSizeX
          if (stack.physicalSizeXUm && stack.physicalSizeXUm > 0) {
            setUmPerPx(Number(stack.physicalSizeXUm.toFixed(4)));
            const fovUm = stack.width * stack.physicalSizeXUm;
            const niceBars = [2, 5, 10, 20, 25, 50, 100, 200];
            const ideal = fovUm * 0.2;
            const best = niceBars.reduce((a, b) => (Math.abs(b - ideal) < Math.abs(a - ideal) ? b : a), 20);
            setScaleUm(best);
          }
          setZSlice(Math.floor(stack.sizeZ / 2));
        }
      } catch (err) {
        if (err instanceof UnsupportedVendorFormatError) {
          setVendorNotice({ format: err.format, message: err.message });
        } else {
          setUploadError(err instanceof Error ? err.message : 'Unable to decode image file.');
        }
      }
    },
    [mode, blotAssayMode, stackLayoutOverride, resetBlotRois, setBlotAssayMode, setUmPerPx, setScaleUm, setZSlice],
  );

  // Separate channel upload helper for 2-channel 700 nm / 800 nm multiplex blots
  const handleMultiplexChannelFile = useCallback(
    async (channel: '700' | '800', files: File[]) => {
      const f = files[0];
      if (!f) return;
      setUploadError(null);
      setVendorNotice(null);
      try {
        const loaded = await loadScientificImageFile(f);
        const rawPlane = loaded.stack.channels[0]?.[0];
        if (!rawPlane) throw new Error('Could not extract intensity channel from file.');
        const cur = customBlotSource ?? demoMultiplex;
        const sameDims = cur.width === loaded.width && cur.height === loaded.height;
        const base700 = channel === '700' ? rawPlane : sameDims && cur.raw700 ? cur.raw700 : new Float32Array(rawPlane.length);
        const base800 = channel === '800' ? rawPlane : sameDims && cur.raw800 ? cur.raw800 : new Float32Array(rawPlane.length);
        const maxVal = Math.max(loaded.maxVal, sameDims ? cur.maxVal ?? 255 : 255);
        const bitDepth: 8 | 16 = maxVal > 255 ? 16 : 8;
        setBlotAssayMode('multiplex');
        setCustomBlotSource({
          name: `${f.name} (${channel} nm multiplex)`,
          width: loaded.width,
          height: loaded.height,
          rgba: renderMultiplexRgba(base700, base800, loaded.width, loaded.height, maxVal),
          raw700: base700,
          raw800: base800,
          bitDepth,
          maxVal,
          assayMode: 'multiplex',
        });
        resetBlotRois();
      } catch (err) {
        if (err instanceof UnsupportedVendorFormatError) {
          setVendorNotice({ format: err.format, message: err.message });
        } else {
          setUploadError(err instanceof Error ? err.message : 'Unable to decode channel file.');
        }
      }
    },
    [customBlotSource, demoMultiplex, resetBlotRois, setBlotAssayMode],
  );

  useEffect(() => {
    if (externalFile) void handleFiles([externalFile]);
  }, [externalFile, handleFiles]);

  // Update per-lane label or group name
  const updateLaneMeta = useCallback(
    (laneIdx: number, patch: Partial<{ label: string; group: string }>) => {
      const baseLanes = blot.laneRois.map((l, i) => (i === laneIdx ? { ...l, ...patch } : l));
      setLaneMetaOverrides(baseLanes.map((l) => ({ label: l.label, group: l.group })));
      if (customLanes) {
        setCustomLanes(baseLanes);
      }
    },
    [blot.laneRois, customLanes],
  );

  // Interactive SVG drag handler for lane & band ROI handles on Panel c
  const startRoiDrag = useCallback(
    (
      e: React.PointerEvent<SVGElement>,
      handle: DragHandleState,
      imgX: number,
      imgY: number,
      imgW: number,
      imgH: number,
    ) => {
      if (e.button !== 0 || !svgRef.current) return;
      e.stopPropagation();
      e.preventDefault();
      const ctm = svgRef.current.getScreenCTM();
      if (!ctm) return;
      const inv = ctm.inverse();
      const toSvg = (cx: number, cy: number) => {
        const pt = new DOMPoint(cx, cy).matrixTransform(inv);
        return { x: pt.x, y: pt.y };
      };
      const toPxX = (sx: number) => ((sx - imgX) / imgW) * blot.width;
      const toPxY = (sy: number) => ((sy - imgY) / imgH) * blot.height;

      const startSvg = toSvg(e.clientX, e.clientY);
      const startPxX = toPxX(startSvg.x);
      const startPxY = toPxY(startSvg.y);

      const snapshotLanes = blot.laneRois.map((l) => ({ ...l }));

      const onMove = (ev: PointerEvent) => {
        const curSvg = toSvg(ev.clientX, ev.clientY);
        const curPxX = toPxX(curSvg.x);
        const curPxY = toPxY(curSvg.y);

        if (handle.kind === 'lane-left' || handle.kind === 'lane-right' || handle.kind === 'lane-move') {
          const next = snapshotLanes.map((l) => ({ ...l }));
          const target = next[handle.laneIdx];
          if (!target) return;
          if (handle.kind === 'lane-left') {
            target.x0 = Math.max(0, Math.min(target.x1 - 6, Math.round(curPxX)));
          } else if (handle.kind === 'lane-right') {
            target.x1 = Math.min(blot.width, Math.max(target.x0 + 6, Math.round(curPxX)));
          } else {
            const dx = Math.round(curPxX - startPxX);
            const w = handle.origX1 - handle.origX0;
            const nx0 = Math.max(0, Math.min(blot.width - w, handle.origX0 + dx));
            target.x0 = nx0;
            target.x1 = nx0 + w;
          }
          target.centerX = Math.round((target.x0 + target.x1) / 2);
          setCustomLanes(next);
          return;
        }

        const dy = Math.round(curPxY - startPxY);
        const setter = handle.which === 'target' ? setCustomTargetBands : setCustomHouseBands;
        if (handle.kind === 'band-move') {
          const next = handle.origBands.map((b, idx) => {
            if (handle.laneIdx !== 'all' && idx !== handle.laneIdx) return { ...b };
            const bh = b.y1 - b.y0;
            const ny0 = Math.max(0, Math.min(blot.height - 1 - bh, b.y0 + dy));
            return { laneIndex: idx, y0: ny0, y1: ny0 + bh, yCenter: Math.round(ny0 + bh / 2) };
          });
          setter(next);
        } else if (handle.kind === 'band-top') {
          const next = handle.origBands.map((b, idx) => {
            const ny0 = Math.max(0, Math.min(b.y1 - 4, b.y0 + dy));
            return { laneIndex: idx, y0: ny0, y1: b.y1, yCenter: Math.round((ny0 + b.y1) / 2) };
          });
          setter(next);
        } else if (handle.kind === 'band-bot') {
          const next = handle.origBands.map((b, idx) => {
            const ny1 = Math.min(blot.height - 1, Math.max(b.y0 + 4, b.y1 + dy));
            return { laneIndex: idx, y0: b.y0, y1: ny1, yCenter: Math.round((b.y0 + ny1) / 2) };
          });
          setter(next);
        }
      };

      const onUp = () => {
        window.removeEventListener('pointermove', onMove);
        window.removeEventListener('pointerup', onUp);
      };
      window.addEventListener('pointermove', onMove);
      window.addEventListener('pointerup', onUp);
    },
    [blot.width, blot.height, blot.laneRois],
  );

  // Derived figure dimensions honoring config.heightScale
  const C = config.colors;
  const J = config.journal;
  const W = config.widthPt;
  const hs = config.heightScale;
  const pad = 12;
  const gap = 12;
  const wide = W >= 360;

  const hasFluoroSegPanel = mode === 'fluoro' && fluoro.segmentation.enabled && fluoro.segmentation.cellCount > 0;
  const blotPlotH = Math.round(122 * hs);
  const stripH = Math.round(32 * Math.min(1.25, hs));
  const houseStripH =
    blot.assayMode === 'multiplex' && blot.multiplexNormMode === 'total-protein'
      ? Math.round(46 * Math.min(1.25, hs))
      : stripH;
  const blotPanelABottom = pad + 56 + stripH + houseStripH;

  const fluoroTileGap = 6;
  const fluoroCytoW = wide ? (hasFluoroSegPanel ? 98 : 116) : W - pad * 2;
  const fluoroSegW = wide && hasFluoroSegPanel ? 98 : W - pad * 2;
  const fluoroImgAreaW = wide
    ? W - pad * 2 - fluoroCytoW - gap - (hasFluoroSegPanel ? fluoroSegW + gap : 0)
    : W - pad * 2;
  const fluoroTileW = (fluoroImgAreaW - fluoroTileGap * 3) / 4;
  const fluoroTileH = Math.min(Math.round(112 * hs), fluoroTileW * Math.min(1.3, hs));

  const H =
    mode === 'blot'
      ? wide
        ? Math.round(Math.max(blotPanelABottom + 6, pad + 24 + blotPlotH + 18) + pad)
        : Math.round(blotPanelABottom + 12 + 24 + blotPlotH + 22 + pad)
      : wide
        ? Math.round(pad + 20 + fluoroTileH + 20 + pad)
        : Math.round(
            pad +
              20 +
              fluoroTileH +
              24 +
              20 +
              fluoroTileH +
              (hasFluoroSegPanel ? 26 + 20 + fluoroTileH + 18 : 16) +
              pad,
          );

  // Editable label fallbacks
  const defaultTargetLabel = blot.assayMode === 'multiplex' ? 'p-AKT (800)' : 'p-AKT';
  const defaultHouseLabel =
    blot.assayMode === 'multiplex'
      ? blot.multiplexNormMode === 'total-protein'
        ? 'Total Prot. (700)'
        : 'Loading (700)'
      : 'β-Actin';

  const targetLabelText = labels.get('wb_target', defaultTargetLabel);
  const houseLabelText = labels.get('wb_house', defaultHouseLabel);

  // Publication-ready Materials & Methods text (naming exact algorithms!)
  const methodsText = useMemo(() => {
    if (mode === 'blot') {
      const bgDesc =
        blot.backgroundMethod === 'rolling-ball'
          ? `Sternberg (1983) rolling-ball background subtraction (radius = ${blot.rollingBallRadius} px)`
          : 'local-edge ROI border background subtraction';
      const assayDesc =
        blot.assayMode === 'multiplex'
          ? `Two-channel fluorescent multiplex immunoblots (${blot.name}, ${blot.bitDepth}-bit, 800 nm ${targetLabelText} vs 700 nm ${houseLabelText}${blot.multiplexNormMode === 'total-protein' ? ' total-protein lane normalization' : ''})`
          : `Western blot chemiluminescence scans (${blot.name}, ${blot.bitDepth}-bit)`;
      const grpSummary = blot.stats.groups
        .map((g) => `${g.group} (n = ${g.n}): ${g.mean.toFixed(2)} ± ${g.sd.toFixed(2)}`)
        .join('; ');
      let statDesc = 'Statistical comparison was omitted due to insufficient replicates.';
      if (blot.stats.kind === 'welch-2group' && blot.stats.welch) {
        statDesc = `Two-tailed Welch's unequal-variance t-test yielded t = ${blot.stats.welch.t.toFixed(2)} (df = ${blot.stats.welch.df.toFixed(1)}, ${blot.stats.pText}).`;
      } else if (blot.stats.kind === 'anova-holm' && blot.stats.anova) {
        const pw = blot.stats.pairwise.map((p) => `${p.groupA} vs ${p.groupB} ${p.pAdjText}`).join('; ');
        statDesc = `One-way ANOVA yielded F(${blot.stats.anova.dfBetween}, ${blot.stats.anova.dfWithin}) = ${blot.stats.anova.f.toFixed(2)} (${blot.stats.pText}, η² = ${blot.stats.anova.etaSquared.toFixed(2)}), with Holm-adjusted pairwise two-tailed Welch t-tests (${pw}).`;
      }
      const satNote = blot.saturation.hasSaturation
        ? ` Quality control flagged ${blot.saturation.saturatedInBands} saturated pixel(s) in band ROIs (${blot.saturation.saturatedAtMaxTotal} total at bit-depth ceiling ${blot.saturation.maxValue}); affected lanes may exhibit nonlinear signal compression.`
        : ` Pixel saturation QC confirmed zero clipped pixels at bit-depth maximum (${blot.saturation.maxValue}).`;
      return `${assayDesc} were quantified in PandaLab BlotMap using automatic column/row profile lane and band detection with ${bgDesc}. Integrated optical densities were normalized to ${houseLabelText} and expressed relative to ${blot.stats.controlGroup} (${grpSummary}). ${statDesc}${satNote} Uncropped full-membrane source scans with molecular weight markers and ROI boxes are provided alongside cropped strips.`;
    }

    const zDesc =
      fluoro.sizeZ > 1
        ? `${fluoro.sizeZ}-slice Z-stack (${fluoro.zMode === 'mip' ? 'maximum-intensity projection' : fluoro.zMode === 'mean' ? 'mean-intensity projection' : `single focal plane z = ${fluoro.zSlice + 1}`})`
        : 'single-plane image';
    const calDesc =
      fluoro.metadataSource === 'ome-xml'
        ? `OME-XML calibrated pixel size ${fluoro.umPerPx.toFixed(3)} µm px⁻¹`
        : `pixel calibration ${fluoro.umPerPx.toFixed(3)} µm px⁻¹`;
    const segDesc = fluoro.segmentation.enabled
      ? ` Cell/nucleus segmentation on ${fluoro.segmentation.channel === 'merged' ? 'combined channels' : fluoro.channelNames[fluoro.segmentation.channel]} used separable Gaussian smoothing (σ = ${segmentation.blurSigma.toFixed(1)} px), Otsu global thresholding, ${segmentation.useWatershed ? 'Euclidean distance-transform marker-controlled Meyer watershed splitting' : '8-connected component labeling'}, and a ${segmentation.minAreaUm2.toFixed(0)} µm² minimum-area filter (n = ${fluoro.segmentation.cellCount} segmented objects).`
      : '';
    const colocDesc =
      fluoro.coloc.method === 'costes'
        ? `Costes (2004) orthogonal-regression automatic thresholding${fluoro.coloc.costesConverged === false ? ' (Otsu fallback)' : ''}`
        : fluoro.coloc.method === 'otsu'
          ? 'Otsu per-channel automatic thresholding'
          : `fixed intensity threshold (${fluoro.coloc.threshold1.toFixed(0)})`;
    return `Multichannel fluorescence microscopy (${fluoro.name}, ${zDesc}, ${fluoro.bitDepth}-bit, ${calDesc}) was processed in PandaLab FluoroMap with colorblind-safe Cyan/Magenta/Gray-Blue display LUTs (display min/max and gamma applied to visualization only; all measurements computed on raw linear intensities).${segDesc} Colocalization between ${fluoro.channelNames[0]} and ${fluoro.channelNames[1]} (${fluoro.coloc.withinCellsOnly ? `restricted to segmented cells, n = ${fluoro.coloc.pixelCount} px` : 'whole field of view'}) using ${colocDesc} yielded Pearson's r = ${fluoro.pearsonR.toFixed(3)} and Manders' split coefficients M1 = ${fluoro.mandersM1.toFixed(2)} and M2 = ${fluoro.mandersM2.toFixed(2)} (scale bar = ${scaleUm} µm).`;
  }, [mode, blot, fluoro, segmentation, targetLabelText, houseLabelText, scaleUm]);

  // Code export bundle (Python scikit-image/tifffile/scipy, R, ImageJ/Fiji macro in cli, SI parameter log)
  const codeExport = useMemo(
    () =>
      mode === 'blot'
        ? buildBlotCodeExport({ blot, targetName: targetLabelText, houseName: houseLabelText })
        : buildFluoroCodeExport({ fluoro, channelDisplay, segmentation, scaleUm }),
    [mode, blot, fluoro, targetLabelText, houseLabelText, channelDisplay, segmentation, scaleUm],
  );

  // Editable figure fields registry (every legend, axis, and panel subtitle editable)
  const editableFields: EditableFieldDef[] = useMemo(() => {
    if (mode === 'blot') {
      return [
        ...blot.stats.groups.map((g, i) => ({
          key: `wb_grp_${i}`,
          label: `Group ${i + 1} Label`,
          group: 'Legend' as const,
          defaultValue: g.group,
        })),
        { key: 'wb_target', label: 'Target Band Label', group: 'Legend', defaultValue: defaultTargetLabel },
        { key: 'wb_house', label: 'Loading / Norm Label', group: 'Legend', defaultValue: defaultHouseLabel },
        { key: 'wb_y', label: 'Quantification Y-Axis', group: 'Axes', defaultValue: 'Relative signal (norm.)' },
        {
          key: 'wb_p0',
          label: 'Panel a Subtitle',
          group: 'Panels',
          defaultValue:
            blot.assayMode === 'multiplex'
              ? `Multiplex 700/800 nm (${blot.lanes.length} lanes)`
              : `Cropped immunoblot (${blot.lanes.length} lanes)`,
        },
        { key: 'wb_p1', label: 'Panel b Subtitle', group: 'Panels', defaultValue: `${targetLabelText} / ${houseLabelText}` },
        { key: 'wb_p2', label: 'Panel c Subtitle', group: 'Panels', defaultValue: 'Uncropped source membrane (SI plate)' },
      ];
    }
    const base: EditableFieldDef[] = [
      { key: 'fl_c1', label: 'Channel 1 Legend', group: 'Legend', defaultValue: `${fluoro.channelNames[0]} (Cyan)` },
      { key: 'fl_c2', label: 'Channel 2 Legend', group: 'Legend', defaultValue: `${fluoro.channelNames[1]} (Magenta)` },
      { key: 'fl_c3', label: 'Channel 3 Legend', group: 'Legend', defaultValue: `${fluoro.channelNames[2]} (Nuclei)` },
      { key: 'fl_merge', label: 'Merge Legend', group: 'Legend', defaultValue: 'Merge (CB-safe)' },
      { key: 'fl_x', label: 'Cytofluorogram X-Axis', group: 'Axes', defaultValue: `${fluoro.channelNames[0]} (Cyan)` },
      { key: 'fl_y', label: 'Cytofluorogram Y-Axis', group: 'Axes', defaultValue: `${fluoro.channelNames[1]} (Magenta)` },
      {
        key: 'fl_p0',
        label: 'Panel a Subtitle',
        group: 'Panels',
        defaultValue: `${fluoro.sizeZ > 1 ? `${fluoro.zMode.toUpperCase()} Z=${fluoro.sizeZ} · ` : ''}Colorblind-safe split channels (${scaleUm} µm)`,
      },
      {
        key: 'fl_p1',
        label: 'Panel b Subtitle',
        group: 'Panels',
        defaultValue: `${fluoro.coloc.withinCellsOnly ? 'Cell-masked' : 'Field'} colocalization`,
      },
    ];
    if (hasFluoroSegPanel) {
      base.push(
        { key: 'fl_p2', label: 'Panel c Subtitle', group: 'Panels', defaultValue: `Segmented cells (n = ${fluoro.segmentation.cellCount})` },
        { key: 'fl_c_x', label: 'Cell Plot X-Axis', group: 'Axes', defaultValue: 'Cell area (µm²)' },
        { key: 'fl_c_y', label: 'Cell Plot Y-Axis', group: 'Axes', defaultValue: `Mean ${fluoro.channelNames[0]} / ${fluoro.channelNames[1]}` },
      );
    }
    return base;
  }, [mode, blot, fluoro, defaultTargetLabel, defaultHouseLabel, targetLabelText, houseLabelText, scaleUm, hasFluoroSegPanel]);

  const updateChannelLut = (ch: 0 | 1 | 2, patch: Partial<ChannelDisplaySettings>) => {
    setChannelDisplay((prev) => {
      const next: [ChannelDisplaySettings, ChannelDisplaySettings, ChannelDisplaySettings] = [
        { ...prev[0] },
        { ...prev[1] },
        { ...prev[2] },
      ];
      next[ch] = { ...next[ch], ...patch };
      if (next[ch].max <= next[ch].min + 0.02) {
        if ('min' in patch) next[ch].max = Math.min(1, next[ch].min + 0.05);
        else next[ch].min = Math.max(0, next[ch].max - 0.05);
      }
      return next;
    });
  };

  // ── Left Inspector Controls ─────────────────────────────────────────────────
  const analysisControls = (
    <div>
      <InspectorSection title="Imaging Modality">
        <SegmentedControl
          layoutGroup="blot-mode"
          fullWidth
          value={mode}
          onChange={(m) => {
            setMode(m);
            setUploadError(null);
            setVendorNotice(null);
          }}
          options={[
            { value: 'blot', label: 'Western Blot' },
            { value: 'fluoro', label: 'Microscopy' },
          ]}
        />

        <MagneticDropZone
          compact
          accept=".tif,.tiff,.ome.tif,.ome.tiff,.png,.jpg,.jpeg,.czi,.nd2"
          title={mode === 'blot' ? 'Drop blot scan (.tif, .ome.tif, .png)' : 'Drop microscopy stack (.ome.tif, .tif, .png)'}
          subtitle="utif2 8/16-bit LZW/Deflate/PackBits & OME-XML"
          formats={['.ome.tif', '.tif', '.png', '.jpg']}
          onFiles={handleFiles}
          multiple={false}
        />

        {vendorNotice && (
          <div className="flex items-start gap-2 text-[11.5px] leading-snug text-[var(--status-warn)] bg-[var(--status-warn-soft)] border border-[var(--status-warn)]/25 px-2.5 py-2 rounded-[8px]">
            <Info className="w-3.5 h-3.5 mt-0.5 shrink-0" />
            <div>
              <div className="font-semibold">
                {vendorNotice.format === 'czi' ? 'Zeiss .czi requires Bio-Formats export' : 'Nikon .nd2 requires Bio-Formats export'}
              </div>
              <p className="m-0 mt-0.5 opacity-90">{vendorNotice.message}</p>
            </div>
          </div>
        )}

        {uploadError && (
          <p className="text-[11.5px] text-[var(--status-err)] bg-[var(--status-err-soft)] px-2.5 py-1.5 rounded-[6px] m-0">
            {uploadError}
          </p>
        )}
      </InspectorSection>

      {mode === 'blot' ? (
        <>
          <InspectorSection title="Blot Mode & Background">
            <SegmentedControl
              layoutGroup="blot-assay-mode"
              fullWidth
              value={blotAssayMode}
              onChange={(m) => {
                setBlotAssayMode(m);
                setCustomBlotSource(null);
                setLaneMetaOverrides(null);
                setControlGroup('');
                resetBlotRois();
              }}
              options={[
                { value: 'chemi', label: 'Chemiluminescent' },
                { value: 'multiplex', label: '700/800 Multiplex' },
              ]}
            />

            {blotAssayMode === 'multiplex' && (
              <div className="space-y-2 pt-1">
                <SegmentedControl
                  layoutGroup="blot-mux-norm"
                  fullWidth
                  value={multiplexNormMode}
                  onChange={(m) => {
                    setMultiplexNormMode(m);
                    setCustomHouseBands(null);
                  }}
                  options={[
                    { value: 'total-protein', label: 'Total Protein (700)' },
                    { value: 'band', label: 'Control Band (700)' },
                  ]}
                />
                <div className="grid grid-cols-2 gap-1.5">
                  <label className="text-center text-[11px] font-medium py-1 px-2 rounded-[6px] border border-[var(--border-medium)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] cursor-pointer">
                    Load 700 nm
                    <input
                      type="file"
                      accept=".tif,.tiff,.ome.tif,.png,.jpg,.czi,.nd2"
                      className="hidden"
                      onChange={(e) => {
                        if (e.target.files?.length) void handleMultiplexChannelFile('700', Array.from(e.target.files));
                        e.target.value = '';
                      }}
                    />
                  </label>
                  <label className="text-center text-[11px] font-medium py-1 px-2 rounded-[6px] border border-[var(--border-medium)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] cursor-pointer">
                    Load 800 nm
                    <input
                      type="file"
                      accept=".tif,.tiff,.ome.tif,.png,.jpg,.czi,.nd2"
                      className="hidden"
                      onChange={(e) => {
                        if (e.target.files?.length) void handleMultiplexChannelFile('800', Array.from(e.target.files));
                        e.target.value = '';
                      }}
                    />
                  </label>
                </div>
              </div>
            )}

            <SegmentedControl
              layoutGroup="blot-bg-method"
              fullWidth
              value={backgroundMethod}
              onChange={setBackgroundMethod}
              options={[
                { value: 'rolling-ball', label: 'Rolling-Ball (1983)' },
                { value: 'local-edge', label: 'Local-Edge' },
              ]}
            />

            {backgroundMethod === 'rolling-ball' && (
              <SliderControl
                label="Rolling-ball radius"
                value={rollingBallRadius}
                min={8}
                max={80}
                step={2}
                displayValue={`${rollingBallRadius} px`}
                onChange={setRollingBallRadius}
              />
            )}
          </InspectorSection>

          <InspectorSection
            title="Lane & Band Detection"
            right={
              <button
                type="button"
                onClick={resetBlotRois}
                className="inline-flex items-center gap-1 text-[11px] font-medium text-[var(--accent)] hover:underline cursor-pointer bg-transparent border-0 p-0"
              >
                <Sparkles className="w-3 h-3" />
                Auto-detect
              </button>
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
                    laneCountOverride === null
                      ? 'bg-[var(--accent)] text-white border-transparent'
                      : 'bg-[var(--bg-surface)] text-[var(--text-secondary)] border-[var(--border-hairline)]',
                  ].join(' ')}
                >
                  Auto ({blot.lanes.length})
                </button>
                <input
                  type="number"
                  min={2}
                  max={16}
                  aria-label="Manual lane count override"
                  placeholder="N"
                  value={laneCountOverride ?? ''}
                  onChange={(e) => {
                    const v = parseInt(e.target.value, 10);
                    setLaneCountOverride(Number.isFinite(v) && v >= 2 ? Math.min(16, v) : null);
                    setCustomLanes(null);
                    setCustomTargetBands(null);
                    setCustomHouseBands(null);
                  }}
                  className="w-12 h-6 px-1.5 text-[11.5px] font-mono text-center rounded-[5px] bg-[var(--bg-surface)] border border-[var(--border-medium)] text-[var(--text-primary)]"
                />
              </div>
            </div>

            <label className="flex items-center justify-between text-[12px] text-[var(--text-secondary)] cursor-pointer">
              <span>Exclude left MW ladder</span>
              <input
                type="checkbox"
                checked={excludeLeftLadder}
                onChange={(e) => {
                  setExcludeLeftLadder(e.target.checked);
                  resetBlotRois();
                }}
              />
            </label>

            <SliderControl
              label={`Target Y (${targetLabelText})`}
              value={targetYHint ?? blot.targetBandYFrac}
              min={0.1}
              max={0.85}
              step={0.01}
              displayValue={`${Math.round((targetYHint ?? blot.targetBandYFrac) * 100)}%`}
              onChange={(v) => {
                setTargetYHint(v);
                setCustomTargetBands(null);
              }}
            />

            {!(blotAssayMode === 'multiplex' && multiplexNormMode === 'total-protein') && (
              <SliderControl
                label={`Loading Y (${houseLabelText})`}
                value={houseYHint ?? blot.houseBandYFrac}
                min={0.15}
                max={0.9}
                step={0.01}
                displayValue={`${Math.round((houseYHint ?? blot.houseBandYFrac) * 100)}%`}
                onChange={(v) => {
                  setHouseYHint(v);
                  setCustomHouseBands(null);
                }}
              />
            )}

            <p className="text-[11px] text-[var(--text-tertiary)] m-0 leading-snug">
              Drag lane edges or band ROI handles directly on Panel {formatPanelLabel(2, J)} (uncropped membrane).
            </p>
          </InspectorSection>

          <InspectorSection title="Saturation QC">
            {blot.saturation.hasSaturation ? (
              <div className="flex items-start gap-2 px-2.5 py-2 rounded-[8px] bg-[var(--status-err-soft)] border border-[var(--status-err)]/30 text-[11.5px] text-[var(--status-err)]">
                <AlertTriangle className="w-3.5 h-3.5 mt-0.5 shrink-0" />
                <div>
                  <div className="font-semibold">Pixel saturation detected ({blot.bitDepth}-bit)</div>
                  <div className="opacity-90 mt-0.5">
                    {blot.saturation.saturatedInBands} band px / {blot.saturation.saturatedAtMaxTotal} total px at max (
                    {blot.saturation.maxValue}).
                    {blot.saturation.saturatedLanes.length > 0 && ` Lanes: ${blot.saturation.saturatedLanes.join(', ')}.`}
                  </div>
                </div>
              </div>
            ) : (
              <div className="flex items-center gap-2 px-2.5 py-1.5 rounded-[8px] bg-[var(--status-ok-soft)] text-[11.5px] text-[var(--status-ok)]">
                <CheckCircle2 className="w-3.5 h-3.5 shrink-0" />
                <span>
                  Linear range OK · 0 px at {blot.saturation.maxValue} ({blot.bitDepth}-bit)
                </span>
              </div>
            )}
          </InspectorSection>

          <InspectorSection
            title="Lanes & Group Labels"
            right={
              <select
                aria-label="Control reference group"
                value={blot.stats.controlGroup}
                onChange={(e) => setControlGroup(e.target.value)}
                className="text-[11px] px-1.5 py-0.5 rounded-[5px] bg-[var(--bg-surface)] border border-[var(--border-hairline)] text-[var(--text-primary)]"
              >
                {blot.stats.groups.map((g) => (
                  <option key={g.group} value={g.group}>
                    Ref: {g.group}
                  </option>
                ))}
              </select>
            }
          >
            <div className="space-y-1 max-h-44 overflow-y-auto pr-0.5">
              {blot.lanes.map((l, idx) => (
                <div key={l.lane} className="grid grid-cols-[20px_1fr_1fr_38px] items-center gap-1 text-[11px]">
                  <span className="font-mono text-[var(--text-tertiary)] text-center">{l.lane}</span>
                  <input
                    type="text"
                    aria-label={`Lane ${l.lane} sample label`}
                    value={l.label}
                    onChange={(e) => updateLaneMeta(idx, { label: e.target.value })}
                    className="h-6 px-1.5 rounded-[5px] bg-[var(--bg-surface)] border border-[var(--border-hairline)] text-[var(--text-primary)] min-w-0"
                  />
                  <input
                    type="text"
                    aria-label={`Lane ${l.lane} group`}
                    value={l.group}
                    onChange={(e) => updateLaneMeta(idx, { group: e.target.value })}
                    className="h-6 px-1.5 rounded-[5px] bg-[var(--bg-surface)] border border-[var(--border-hairline)] text-[var(--text-primary)] min-w-0"
                  />
                  <span
                    className="font-mono text-right tabular-nums"
                    style={{ color: l.saturatedPixels > 0 ? C.red : 'var(--text-secondary)' }}
                  >
                    {l.foldChange.toFixed(2)}×
                  </span>
                </div>
              ))}
            </div>
          </InspectorSection>

          <InspectorSection title="Exact Statistics (stats.ts)">
            <div className="divide-y divide-[var(--border-hairline)]">
              {blot.stats.groups.map((g, idx) => (
                <MetricRow
                  key={g.group}
                  label={`${g.group} (n=${g.n})`}
                  value={`${g.mean.toFixed(2)} ± ${g.sd.toFixed(2)}`}
                  accent={C.categorical[idx % C.categorical.length]}
                />
              ))}
              {blot.stats.kind === 'welch-2group' && blot.stats.welch && (
                <>
                  <MetricRow label="Welch t (df)" value={`${blot.stats.welch.t.toFixed(2)} (${blot.stats.welch.df.toFixed(1)})`} />
                  <MetricRow label="Exact Welch P" value={blot.stats.pText} accent={C.red} />
                </>
              )}
              {blot.stats.kind === 'anova-holm' && blot.stats.anova && (
                <>
                  <MetricRow
                    label={`ANOVA F(${blot.stats.anova.dfBetween},${blot.stats.anova.dfWithin})`}
                    value={`${blot.stats.anova.f.toFixed(2)} · ${blot.stats.pText}`}
                    accent={C.red}
                  />
                  {blot.stats.pairwise.map((pw) => (
                    <MetricRow
                      key={`${pw.groupA}-${pw.groupB}`}
                      label={`${pw.groupA} vs ${pw.groupB} (Holm)`}
                      value={pw.pAdjText}
                    />
                  ))}
                </>
              )}
              {blot.stats.kind === 'insufficient' && (
                <MetricRow label="Significance" value="Need ≥2 replicates/group" />
              )}
            </div>
          </InspectorSection>
        </>
      ) : (
        <>
          <InspectorSection
            title="Z-Stack & Calibration"
            right={
              <span className="text-[10.5px] font-mono px-1.5 py-0.5 rounded bg-[var(--bg-subtle)] text-[var(--text-secondary)]">
                {fluoro.bitDepth}-bit · C={fluoro.sizeC} Z={fluoro.sizeZ}
              </span>
            }
          >
            {fluoro.metadataSource === 'ome-xml' && (
              <div className="flex items-center gap-1.5 text-[11px] px-2 py-1 rounded-[6px] bg-[var(--status-ok-soft)] text-[var(--status-ok)]">
                <CheckCircle2 className="w-3.5 h-3.5 shrink-0" />
                <span>OME-XML calibrated ({fluoro.umPerPx.toFixed(3)} µm/px)</span>
              </div>
            )}

            {customFluoroPayload?.rawTiff && customFluoroPayload.rawTiff.pages.length > 1 && fluoro.metadataSource === 'none' && (
              <SegmentedControl
                layoutGroup="fluoro-stack-layout"
                fullWidth
                value={stackLayoutOverride}
                onChange={setStackLayoutOverride}
                options={[
                  { value: 'auto', label: 'Auto' },
                  { value: 'z-stack', label: 'Z-Stack' },
                  { value: 'channels', label: 'Channels' },
                ]}
              />
            )}

            {fluoro.sizeZ > 1 && (
              <div className="space-y-2">
                <SegmentedControl
                  layoutGroup="fluoro-zmode"
                  fullWidth
                  value={zMode}
                  onChange={setZMode}
                  options={[
                    { value: 'mip', label: 'Max (MIP)' },
                    { value: 'mean', label: 'Mean Proj.' },
                    { value: 'slice', label: 'Z-Slice' },
                  ]}
                />
                {zMode === 'slice' && (
                  <SliderControl
                    label="Focal plane (Z)"
                    value={Math.min(zSlice, fluoro.sizeZ - 1)}
                    min={0}
                    max={Math.max(0, fluoro.sizeZ - 1)}
                    step={1}
                    displayValue={`${Math.min(zSlice, fluoro.sizeZ - 1) + 1} / ${fluoro.sizeZ}`}
                    onChange={setZSlice}
                  />
                )}
              </div>
            )}

            <SliderControl
              label="Scale bar length"
              value={scaleUm}
              min={2}
              max={100}
              step={2}
              displayValue={`${scaleUm} µm`}
              onChange={setScaleUm}
            />
            <SliderControl
              label="Pixel size (PhysicalSizeX)"
              value={umPerPx}
              min={0.04}
              max={1.2}
              step={0.01}
              displayValue={`${umPerPx.toFixed(2)} µm/px`}
              onChange={setUmPerPx}
            />
          </InspectorSection>

          <InspectorSection
            title="Channel Display Range & Gamma"
            right={
              <button
                type="button"
                onClick={() => setChannelDisplay(DEFAULT_CHANNEL_DISPLAY)}
                className="inline-flex items-center gap-1 text-[11px] font-medium text-[var(--text-secondary)] hover:text-[var(--text-primary)] cursor-pointer bg-transparent border-0 p-0"
              >
                <RotateCcw className="w-3 h-3" />
                Reset
              </button>
            }
          >
            <SegmentedControl
              layoutGroup="fluoro-lut-ch"
              fullWidth
              value={String(activeLutCh)}
              onChange={(v) => setActiveLutCh(Number(v) as 0 | 1 | 2)}
              options={[
                { value: '0', label: fluoro.channelNames[0] },
                { value: '1', label: fluoro.channelNames[1] },
                { value: '2', label: fluoro.channelNames[2] },
              ]}
            />
            <SliderControl
              label="Min display"
              value={channelDisplay[activeLutCh].min}
              min={0}
              max={0.9}
              step={0.01}
              displayValue={`${Math.round(channelDisplay[activeLutCh].min * 100)}%`}
              onChange={(v) => updateChannelLut(activeLutCh, { min: v })}
            />
            <SliderControl
              label="Max display"
              value={channelDisplay[activeLutCh].max}
              min={0.1}
              max={1.0}
              step={0.01}
              displayValue={`${Math.round(channelDisplay[activeLutCh].max * 100)}%`}
              onChange={(v) => updateChannelLut(activeLutCh, { max: v })}
            />
            <SliderControl
              label="Gamma (display only)"
              value={channelDisplay[activeLutCh].gamma}
              min={0.3}
              max={2.4}
              step={0.05}
              displayValue={channelDisplay[activeLutCh].gamma.toFixed(2)}
              onChange={(v) => updateChannelLut(activeLutCh, { gamma: v })}
            />
            <p className="text-[10.5px] text-[var(--text-tertiary)] m-0 leading-snug">
              Visual LUT only — Pearson, Manders &amp; cell intensities always use raw linear values.
            </p>
          </InspectorSection>

          <InspectorSection
            title="Cell / Nucleus Segmentation"
            right={
              <label className="inline-flex items-center gap-1.5 text-[11.5px] text-[var(--text-primary)] cursor-pointer">
                <input
                  type="checkbox"
                  checked={segmentation.enabled}
                  onChange={(e) => setSegmentation((s) => ({ ...s, enabled: e.target.checked }))}
                />
                Enable
              </label>
            }
          >
            {segmentation.enabled && (
              <div className="space-y-2">
                <SegmentedControl
                  layoutGroup="fluoro-seg-ch"
                  fullWidth
                  value={String(segmentation.channel)}
                  onChange={(v) =>
                    setSegmentation((s) => ({
                      ...s,
                      channel: (v === 'merged' ? 'merged' : Number(v)) as SegChannelChoice,
                    }))
                  }
                  options={[
                    { value: '0', label: 'Ch1' },
                    { value: '1', label: 'Ch2' },
                    { value: '2', label: 'Ch3' },
                    { value: 'merged', label: 'All' },
                  ]}
                />
                <SliderControl
                  label="Gaussian blur σ"
                  value={segmentation.blurSigma}
                  min={0.5}
                  max={4.5}
                  step={0.1}
                  displayValue={`${segmentation.blurSigma.toFixed(1)} px`}
                  onChange={(v) => setSegmentation((s) => ({ ...s, blurSigma: v }))}
                />
                <SliderControl
                  label="Otsu threshold scale"
                  value={segmentation.thresholdScale}
                  min={0.5}
                  max={1.8}
                  step={0.05}
                  displayValue={`${segmentation.thresholdScale.toFixed(2)}×`}
                  onChange={(v) => setSegmentation((s) => ({ ...s, thresholdScale: v }))}
                />
                <SliderControl
                  label="Min cell area"
                  value={segmentation.minAreaUm2}
                  min={2}
                  max={80}
                  step={2}
                  displayValue={`${segmentation.minAreaUm2} µm²`}
                  onChange={(v) => setSegmentation((s) => ({ ...s, minAreaUm2: v }))}
                />
                <div className="flex items-center justify-between text-[11.5px] text-[var(--text-secondary)]">
                  <label className="inline-flex items-center gap-1.5 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={segmentation.useWatershed}
                      onChange={(e) => setSegmentation((s) => ({ ...s, useWatershed: e.target.checked }))}
                    />
                    Watershed split
                  </label>
                  <label className="inline-flex items-center gap-1.5 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={segmentation.showOutlines}
                      onChange={(e) => setSegmentation((s) => ({ ...s, showOutlines: e.target.checked }))}
                    />
                    Show outlines
                  </label>
                </div>
                <MetricRow label="Segmented objects" value={`${fluoro.segmentation.cellCount} cells`} accent={C.teal} />
              </div>
            )}
          </InspectorSection>

          <InspectorSection title="Colocalization Metrics">
            <SegmentedControl
              layoutGroup="fluoro-coloc-method"
              fullWidth
              value={colocMethod}
              onChange={setColocMethod}
              options={[
                { value: 'costes', label: 'Costes' },
                { value: 'otsu', label: 'Otsu' },
                { value: 'manual', label: 'Manual' },
              ]}
            />
            {colocMethod === 'manual' && (
              <SliderControl
                label="Manual threshold"
                value={manualThreshold}
                min={5}
                max={200}
                step={5}
                displayValue={`${manualThreshold} / 255`}
                onChange={setManualThreshold}
              />
            )}
            <label className="flex items-center justify-between text-[12px] text-[var(--text-secondary)] cursor-pointer">
              <span>Inside segmented cells only</span>
              <input
                type="checkbox"
                disabled={!segmentation.enabled || fluoro.segmentation.cellCount === 0}
                checked={withinCellsOnly && segmentation.enabled && fluoro.segmentation.cellCount > 0}
                onChange={(e) => setWithinCellsOnly(e.target.checked)}
              />
            </label>
            <div className="divide-y divide-[var(--border-hairline)]">
              <MetricRow label="Pearson's r" value={fluoro.pearsonR.toFixed(3)} accent={C.red} />
              <MetricRow label="Manders' M1 (Ch1→Ch2)" value={fluoro.mandersM1.toFixed(3)} accent={C.blue} />
              <MetricRow label="Manders' M2 (Ch2→Ch1)" value={fluoro.mandersM2.toFixed(3)} accent={C.teal} />
              <MetricRow
                label="Thresholds (T1 / T2)"
                value={`${fluoro.coloc.threshold1.toFixed(1)} / ${fluoro.coloc.threshold2.toFixed(1)}`}
              />
            </div>
          </InspectorSection>
        </>
      )}
    </div>
  );

  // Per-cell table footer below the publication figure in Microscopy mode
  const fluoroFooterTable =
    mode === 'fluoro' && fluoro.segmentation.enabled && fluoro.segmentation.cells.length > 0 ? (
      <div className="rounded-[var(--radius-md)] bg-[var(--bg-surface)] border border-[var(--border-hairline)] px-4 py-3">
        <div className="flex items-center justify-between gap-2 mb-2">
          <span className="text-[12.5px] font-semibold text-[var(--text-primary)]">
            Segmented Per-Cell Table ({fluoro.segmentation.cellCount} cells · raw linear intensities)
          </span>
          <button
            type="button"
            onClick={() =>
              exportCsv(
                [
                  'Cell_ID',
                  'Area_um2',
                  'Area_px',
                  'Circularity',
                  'Centroid_X_px',
                  'Centroid_Y_px',
                  `Mean_${fluoro.channelNames[0]}`,
                  `Mean_${fluoro.channelNames[1]}`,
                  `Mean_${fluoro.channelNames[2]}`,
                ],
                fluoro.segmentation.cells.map((c) => [
                  c.id,
                  c.areaUm2.toFixed(2),
                  c.areaPx,
                  c.circularity.toFixed(3),
                  c.centroidX.toFixed(1),
                  c.centroidY.toFixed(1),
                  c.meanCh1.toFixed(2),
                  c.meanCh2.toFixed(2),
                  c.meanCh3.toFixed(2),
                ]),
                'FluoroMap_segmented_cells.csv',
              )
            }
            className="inline-flex items-center gap-1.5 text-[11.5px] font-medium px-2.5 py-1 rounded-[var(--radius-sm)] bg-[var(--bg-subtle)] text-[var(--text-primary)] hover:bg-[var(--bg-control)] cursor-pointer"
          >
            <Download className="w-3.5 h-3.5" />
            Export cells CSV
          </button>
        </div>
        <div className="overflow-x-auto max-h-44 overflow-y-auto">
          <table className="w-full text-[11.5px] border-collapse tabular-nums">
            <thead>
              <tr className="border-b border-[var(--border-hairline)] text-[var(--text-secondary)] text-left">
                <th className="py-1 pr-3 font-medium">Cell</th>
                <th className="py-1 pr-3 font-medium">Area (µm²)</th>
                <th className="py-1 pr-3 font-medium">Circ.</th>
                <th className="py-1 pr-3 font-medium">Mean {fluoro.channelNames[0]}</th>
                <th className="py-1 pr-3 font-medium">Mean {fluoro.channelNames[1]}</th>
                <th className="py-1 font-medium">Mean {fluoro.channelNames[2]}</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--border-hairline)]">
              {fluoro.segmentation.cells.slice(0, 60).map((cell) => (
                <tr key={cell.id} className="text-[var(--text-primary)]">
                  <td className="py-1 pr-3 font-mono">#{cell.id}</td>
                  <td className="py-1 pr-3 font-mono">{cell.areaUm2.toFixed(1)}</td>
                  <td className="py-1 pr-3 font-mono">{cell.circularity.toFixed(2)}</td>
                  <td className="py-1 pr-3 font-mono">{cell.meanCh1.toFixed(1)}</td>
                  <td className="py-1 pr-3 font-mono">{cell.meanCh2.toFixed(1)}</td>
                  <td className="py-1 font-mono">{cell.meanCh3.toFixed(1)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    ) : null;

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
        baseFilename={mode === 'blot' ? 'BlotMap_Densitometry' : 'FluoroMap_Colocalization'}
        title={mode === 'blot' ? `BlotMap — ${blot.name}` : `FluoroMap — ${fluoro.name}`}
        studioName={mode === 'blot' ? 'BlotMap' : 'FluoroMap'}
        storageKey={`blotmap.${mode}`}
        methodsText={methodsText}
        codeExport={codeExport}
        footerExtra={fluoroFooterTable}
        csvExport={
          mode === 'blot'
            ? {
                headers: [
                  'Lane',
                  'Sample',
                  'Group',
                  'Target_IOD',
                  'Loading_IOD',
                  'Normalized',
                  'FoldChange',
                  'Saturated_Px',
                ],
                rows: blot.lanes.map((l) => [
                  l.lane,
                  l.label,
                  l.group,
                  Math.round(l.targetIod),
                  Math.round(l.housekeepingIod),
                  l.normalized.toFixed(4),
                  l.foldChange.toFixed(4),
                  l.saturatedPixels,
                ]),
                filename: 'BlotMap_densitometry.csv',
              }
            : {
                headers: ['Metric', 'Value'],
                rows: [
                  ['Z_Projection', fluoro.zMode],
                  ['Pixel_Size_um', fluoro.umPerPx.toFixed(4)],
                  ['Coloc_Method', fluoro.coloc.method],
                  ['Coloc_Scope', fluoro.coloc.withinCellsOnly ? 'Segmented_Cells' : 'Whole_Image'],
                  ['Pearson_r', fluoro.pearsonR.toFixed(4)],
                  ['Manders_M1', fluoro.mandersM1.toFixed(4)],
                  ['Manders_M2', fluoro.mandersM2.toFixed(4)],
                  ['Threshold_Ch1', fluoro.coloc.threshold1.toFixed(2)],
                  ['Threshold_Ch2', fluoro.coloc.threshold2.toFixed(2)],
                  ['Segmented_Cells', fluoro.segmentation.cellCount],
                ],
                filename: 'FluoroMap_colocalization.csv',
              }
        }
      >
        <svg
          ref={svgRef}
          viewBox={`0 0 ${W} ${H}`}
          className="w-full h-auto block select-none"
          style={{ fontFamily: J.fontFamily }}
        >
          {!config.transparentBg && <rect data-bg="paper" x={0} y={0} width={W} height={H} fill="#FFFFFF" />}

          {/* ── WESTERN BLOT DENSITOMETRY + UNCROPPED SI PLATE ──────────────── */}
          {mode === 'blot' &&
            (() => {
              const col1W = wide ? (W - pad * 2 - gap * 2) * 0.34 : W - pad * 2;
              const col2W = wide ? (W - pad * 2 - gap * 2) * 0.28 : (W - pad * 2 - gap) / 2;
              const col3W = wide ? (W - pad * 2 - gap * 2) * 0.38 : (W - pad * 2 - gap) / 2;

              // Panel a: Publication Cropped Blot Strips
              const stripX = pad + 32;
              const stripW = Math.max(40, col1W - 50);

              // Contiguous group spans for Panel a brackets
              const groupRuns: { group: string; groupIdx: number; start: number; end: number }[] = [];
              const groupIndexMap = new Map(blot.stats.groups.map((g, i) => [g.group, i]));
              blot.lanes.forEach((l, idx) => {
                const last = groupRuns[groupRuns.length - 1];
                if (last && last.group === l.group) {
                  last.end = idx;
                } else {
                  groupRuns.push({
                    group: l.group,
                    groupIdx: groupIndexMap.get(l.group) ?? 0,
                    start: idx,
                    end: idx,
                  });
                }
              });

              // Panel b: Multi-group Raw Points + Mean ± SD Distribution Chart
              const bx0 = wide ? pad + col1W + gap : pad;
              const by0 = wide ? pad : blotPanelABottom + 10;
              const bx = bx0 + 26;
              const by = by0 + 24;
              const bw = Math.max(45, col2W - 32);
              const bh = blotPlotH;

              const bracketExtraHeadroom =
                blot.stats.kind === 'anova-holm'
                  ? Math.min(3, blot.stats.pairwise.length) * 0.16 + 0.22
                  : 0.25;
              const maxDataY = Math.max(
                1.2,
                ...blot.lanes.map((l) => l.foldChange),
                ...blot.stats.groups.map((g) => g.mean + g.sd),
              );
              const maxFc = maxDataY * (1.12 + bracketExtraHeadroom);
              const mapY = (v: number) => by + bh - (Math.max(0, v) / maxFc) * bh;
              const yTicks = [0, 0.5, 1.0, 1.5, 2.0].filter((v) => v <= maxFc * 0.96);

              // Panel c: Journal-Mandated Uncropped Full Membrane SI Plate
              const cx0 = wide ? bx0 + col2W + gap : pad + col2W + gap;
              const cy0 = wide ? pad : blotPanelABottom + 10;
              const imgX = cx0 + 22;
              const imgY = cy0 + 22;
              const imgW = Math.max(60, col3W - 26);
              const imgH = Math.min(blotPlotH + 6, imgW * (blot.height / blot.width));

              const pxToSvgX = (px: number) => imgX + (px / blot.width) * imgW;
              const pxToSvgY = (py: number) => imgY + (py / blot.height) * imgH;

              // Select top brackets to display for >2 groups (prioritize comparisons vs controlGroup)
              const displayPairs =
                blot.stats.kind === 'anova-holm'
                  ? [...blot.stats.pairwise]
                      .sort((a, b) => {
                        const aCtrl = a.groupA === blot.stats.controlGroup || a.groupB === blot.stats.controlGroup ? 0 : 1;
                        const bCtrl = b.groupA === blot.stats.controlGroup || b.groupB === blot.stats.controlGroup ? 0 : 1;
                        return aCtrl - bCtrl || a.pAdj - b.pAdj;
                      })
                      .slice(0, 3)
                  : blot.stats.pairwise.slice(0, 1);

              const p0Default =
                blot.assayMode === 'multiplex'
                  ? `Multiplex 700/800 nm (${blot.lanes.length} lanes)`
                  : `Cropped immunoblot (${blot.lanes.length} lanes)`;

              return (
                <>
                  {/* PANEL a: Cropped Immunoblot Panels */}
                  <g>
                    <text data-panel-label="true" x={pad} y={pad + 8} fontSize={J.panelLabelPt} fontWeight="bold" fill={C.charcoal}>
                      {formatPanelLabel(0, J)}
                    </text>
                    <text
                      x={pad + 11}
                      y={pad + 8}
                      fontSize={J.annotationPt}
                      fill={C.muted}
                      {...labels.bindSvgText('wb_p0', 'Panel a Subtitle', p0Default)}
                    >
                      {labels.get('wb_p0', p0Default)}
                    </text>

                    {/* Dynamic group brackets above cropped lanes */}
                    {groupRuns.map((run, rIdx) => {
                      const gx0 = stripX + (run.start / blot.lanes.length) * stripW + 1.5;
                      const gx1 = stripX + ((run.end + 1) / blot.lanes.length) * stripW - 1.5;
                      const col = C.categorical[run.groupIdx % C.categorical.length];
                      const gKey = `wb_grp_${run.groupIdx}`;
                      return (
                        <g key={`${run.group}-${rIdx}`}>
                          <line x1={gx0} y1={pad + 26} x2={gx1} y2={pad + 26} stroke={col} strokeWidth={0.85} />
                          <text
                            x={(gx0 + gx1) / 2}
                            y={pad + 22}
                            textAnchor="middle"
                            fontSize={Math.max(5.0, J.legendPt * 0.96)}
                            fontWeight="bold"
                            fill={col}
                            {...labels.bindSvgText(gKey, `Group ${run.groupIdx + 1}`, run.group)}
                          >
                            {labels.get(gKey, run.group)}
                          </text>
                        </g>
                      );
                    })}

                    {/* Target Band Strip */}
                    <image href={blot.croppedTargetUrl} x={stripX} y={pad + 33} width={stripW} height={stripH} preserveAspectRatio="none" />
                    <rect x={stripX} y={pad + 33} width={stripW} height={stripH} fill="none" stroke={C.charcoal} strokeWidth={0.65} />
                    <text
                      x={stripX - 3}
                      y={pad + 33 + stripH / 2 + 2}
                      textAnchor="end"
                      fontSize={Math.max(5.2, J.tickLabelPt)}
                      fontWeight="bold"
                      fill={C.charcoal}
                      {...labels.bindSvgText('wb_target', 'Target Band', defaultTargetLabel)}
                    >
                      {targetLabelText}
                    </text>
                    <text x={stripX + stripW + 3} y={pad + 33 + stripH / 2 + 2} fontSize={5} fill={C.muted}>
                      60 kDa
                    </text>

                    {/* Loading / Total Protein Strip */}
                    <image
                      href={blot.croppedHousekeepingUrl}
                      x={stripX}
                      y={pad + 43 + stripH}
                      width={stripW}
                      height={houseStripH}
                      preserveAspectRatio="none"
                    />
                    <rect
                      x={stripX}
                      y={pad + 43 + stripH}
                      width={stripW}
                      height={houseStripH}
                      fill="none"
                      stroke={C.charcoal}
                      strokeWidth={0.65}
                    />
                    <text
                      x={stripX - 3}
                      y={pad + 43 + stripH + houseStripH / 2 + 2}
                      textAnchor="end"
                      fontSize={Math.max(5.2, J.tickLabelPt)}
                      fontWeight="bold"
                      fill={C.charcoal}
                      {...labels.bindSvgText('wb_house', 'Loading / Norm Label', defaultHouseLabel)}
                    >
                      {houseLabelText}
                    </text>
                    <text x={stripX + stripW + 3} y={pad + 43 + stripH + houseStripH / 2 + 2} fontSize={5} fill={C.muted}>
                      {blot.assayMode === 'multiplex' && blot.multiplexNormMode === 'total-protein' ? 'TPN' : '42 kDa'}
                    </text>

                    {/* Per-lane labels (compact when >7 lanes so text never overlaps) */}
                    {blot.lanes.map((l, idx) => (
                      <text
                        key={l.lane}
                        x={stripX + ((idx + 0.5) / blot.lanes.length) * stripW}
                        y={pad + 53 + stripH + houseStripH}
                        textAnchor="middle"
                        fontSize={5}
                        fill={C.charcoal}
                      >
                        {blot.lanes.length > 7 ? String(l.lane) : l.label}
                      </text>
                    ))}
                  </g>

                  {/* PANEL b: Normalized Raw Points + Mean ± SD (Arbitrary Groups & Replicates) */}
                  <g>
                    <text data-panel-label="true" x={bx0} y={by0 + 8} fontSize={J.panelLabelPt} fontWeight="bold" fill={C.charcoal}>
                      {formatPanelLabel(1, J)}
                    </text>
                    <text
                      x={bx0 + 11}
                      y={by0 + 8}
                      fontSize={J.annotationPt}
                      fill={C.muted}
                      {...labels.bindSvgText('wb_p1', 'Panel b Subtitle', `${targetLabelText} / ${houseLabelText}`)}
                    >
                      {labels.get('wb_p1', `${targetLabelText} / ${houseLabelText}`)}
                    </text>

                    {blot.stats.kind === 'anova-holm' && blot.stats.anova && (
                      <text x={bx + bw} y={by0 + 17} textAnchor="end" fontSize={5} fill={C.muted}>
                        ANOVA {blot.stats.pText}
                      </text>
                    )}

                    {blot.stats.groups.map((g, gIdx) => {
                      const nGroups = Math.max(1, blot.stats.groups.length);
                      const slotW = bw / nGroups;
                      const cx = bx + (gIdx + 0.5) * slotW;
                      const barW = Math.min(slotW * 0.56, 26);
                      const col = C.categorical[gIdx % C.categorical.length];
                      const yTop = mapY(g.mean);
                      const yHi = mapY(g.mean + g.sd);
                      const yLo = mapY(Math.max(0, g.mean - g.sd));
                      const gKey = `wb_grp_${gIdx}`;
                      return (
                        <g key={g.group}>
                          <rect
                            x={cx - barW / 2}
                            y={yTop}
                            width={barW}
                            height={Math.max(0, by + bh - yTop)}
                            fill={col}
                            fillOpacity={0.22}
                            stroke={col}
                            strokeWidth={0.85 * config.lineScale}
                          />
                          {g.n > 1 && (
                            <>
                              <line x1={cx} y1={yHi} x2={cx} y2={yLo} stroke={C.charcoal} strokeWidth={0.75 * config.lineScale} />
                              <line x1={cx - 3} y1={yHi} x2={cx + 3} y2={yHi} stroke={C.charcoal} strokeWidth={0.75 * config.lineScale} />
                              <line x1={cx - 3} y1={yLo} x2={cx + 3} y2={yLo} stroke={C.charcoal} strokeWidth={0.75 * config.lineScale} />
                            </>
                          )}
                          {g.values.map((val, k) => {
                            const spread = Math.min(barW * 0.65, 11);
                            const offset = g.values.length > 1 ? ((k / (g.values.length - 1)) - 0.5) * spread : 0;
                            return (
                              <circle
                                key={k}
                                cx={cx + offset}
                                cy={mapY(val)}
                                r={2.0}
                                fill={col}
                                stroke="#FFFFFF"
                                strokeWidth={0.55}
                              />
                            );
                          })}
                          <text
                            x={cx}
                            y={by + bh + 9}
                            textAnchor="middle"
                            fontSize={J.tickLabelPt}
                            fill={C.charcoal}
                            {...labels.bindSvgText(gKey, `Group ${gIdx + 1}`, g.group)}
                          >
                            {labels.get(gKey, g.group)}
                          </text>
                        </g>
                      );
                    })}

                    {/* Exact P-value brackets (Welch for 2 groups; Holm-adjusted pairwise for >2 groups) */}
                    {displayPairs.map((pw, pIdx) => {
                      const nGroups = Math.max(1, blot.stats.groups.length);
                      const slotW = bw / nGroups;
                      const iA = blot.stats.groups.findIndex((g) => g.group === pw.groupA);
                      const iB = blot.stats.groups.findIndex((g) => g.group === pw.groupB);
                      if (iA < 0 || iB < 0) return null;
                      const xA = bx + (iA + 0.5) * slotW;
                      const xB = bx + (iB + 0.5) * slotW;
                      const yBr = by + 6 + pIdx * 11;
                      return (
                        <g key={`${pw.groupA}-${pw.groupB}`}>
                          <polyline
                            points={`${xA},${yBr + 3} ${xA},${yBr} ${xB},${yBr} ${xB},${yBr + 3}`}
                            fill="none"
                            stroke={C.charcoal}
                            strokeWidth={0.58}
                          />
                          <text x={(xA + xB) / 2} y={yBr - 1.5} textAnchor="middle" fontSize={5.1} fill={C.charcoal}>
                            {pw.pAdjText}
                          </text>
                        </g>
                      );
                    })}

                    <line x1={bx} y1={by} x2={bx} y2={by + bh} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
                    <line x1={bx} y1={by + bh} x2={bx + bw} y2={by + bh} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
                    {yTicks.map((v) => (
                      <g key={v}>
                        <line x1={bx - 2} y1={mapY(v)} x2={bx} y2={mapY(v)} stroke={C.charcoal} strokeWidth={0.5} />
                        <text x={bx - 3.5} y={mapY(v) + 1.8} textAnchor="end" fontSize={J.tickLabelPt} fill={C.charcoal}>
                          {v.toFixed(1)}
                        </text>
                      </g>
                    ))}
                    <text
                      x={bx0 + 6}
                      y={by + bh / 2}
                      textAnchor="middle"
                      fontSize={J.axisTitlePt}
                      fill={C.charcoal}
                      transform={`rotate(-90 ${bx0 + 6} ${by + bh / 2})`}
                      {...labels.bindSvgText('wb_y', 'Quantification Y-Axis', 'Relative signal (norm.)')}
                    >
                      {labels.get('wb_y', 'Relative signal (norm.)')}
                    </text>
                  </g>

                  {/* PANEL c: Journal-Mandated Uncropped Full Membrane SI Plate + Interactive ROI Handles */}
                  <g>
                    <text data-panel-label="true" x={cx0} y={cy0 + 8} fontSize={J.panelLabelPt} fontWeight="bold" fill={C.charcoal}>
                      {formatPanelLabel(2, J)}
                    </text>
                    <text
                      x={cx0 + 11}
                      y={cy0 + 8}
                      fontSize={J.annotationPt}
                      fill={C.muted}
                      {...labels.bindSvgText('wb_p2', 'Panel c Subtitle', 'Uncropped source membrane (SI plate)')}
                    >
                      {labels.get('wb_p2', 'Uncropped source membrane (SI plate)')}
                    </text>

                    <image href={blot.fullMembraneUrl} x={imgX} y={imgY} width={imgW} height={imgH} preserveAspectRatio="none" />
                    <rect x={imgX} y={imgY} width={imgW} height={imgH} fill="none" stroke={C.charcoal} strokeWidth={0.65} />

                    {/* Publication crop indicator outlines (consensus bounding boxes across lanes) */}
                    {blot.laneRois.length > 0 &&
                      (() => {
                        const lxMin = Math.min(...blot.laneRois.map((l) => l.x0));
                        const lxMax = Math.max(...blot.laneRois.map((l) => l.x1));
                        const tyMin = Math.min(...blot.targetBands.map((b) => b.y0));
                        const tyMax = Math.max(...blot.targetBands.map((b) => b.y1));
                        const hyMin = Math.min(...blot.houseBands.map((b) => b.y0));
                        const hyMax = Math.max(...blot.houseBands.map((b) => b.y1));
                        return (
                          <g>
                            <rect
                              x={pxToSvgX(lxMin)}
                              y={pxToSvgY(tyMin)}
                              width={pxToSvgX(lxMax) - pxToSvgX(lxMin)}
                              height={Math.max(2, pxToSvgY(tyMax) - pxToSvgY(tyMin))}
                              fill="none"
                              stroke={C.red}
                              strokeWidth={0.8}
                              strokeDasharray="2.5,1.5"
                            />
                            <rect
                              x={pxToSvgX(lxMin)}
                              y={pxToSvgY(hyMin)}
                              width={pxToSvgX(lxMax) - pxToSvgX(lxMin)}
                              height={Math.max(2, pxToSvgY(hyMax) - pxToSvgY(hyMin))}
                              fill="none"
                              stroke={C.blue}
                              strokeWidth={0.8}
                              strokeDasharray="2.5,1.5"
                            />
                          </g>
                        );
                      })()}

                    {/* Visible vector saturation warning badge & markers on figure when saturated pixels exist */}
                    {blot.saturation.hasSaturation && (
                      <g>
                        {blot.saturation.saturatedCoords.slice(0, 120).map((pt, k) => (
                          <circle key={k} cx={pxToSvgX(pt.x)} cy={pxToSvgY(pt.y)} r={0.85} fill={C.red} fillOpacity={0.8} />
                        ))}
                        <rect
                          x={imgX + 2}
                          y={imgY + imgH + 3}
                          width={imgW - 4}
                          height={10.5}
                          fill="#FFFFFF"
                          stroke={C.red}
                          strokeWidth={0.65}
                        />
                        <text
                          x={imgX + imgW / 2}
                          y={imgY + imgH + 10.2}
                          textAnchor="middle"
                          fontSize={5.1}
                          fontWeight="bold"
                          fill={C.red}
                        >
                          ! Saturated: {blot.saturation.saturatedInBands} band px at max ({blot.saturation.maxValue})
                        </text>
                      </g>
                    )}

                    {/* Interactive draggable/resizable lane & band ROI handles (stripped cleanly on export via data-ui="true") */}
                    <g data-ui="true">
                      {blot.laneRois.map((l, idx) => {
                        const x0 = pxToSvgX(l.x0);
                        const x1 = pxToSvgX(l.x1);
                        const lw = Math.max(2, x1 - x0);
                        const tb = blot.targetBands[idx];
                        const hb = blot.houseBands[idx];
                        return (
                          <g key={l.lane}>
                            {/* Subtle lane column boundary */}
                            <rect
                              x={x0}
                              y={imgY + 1}
                              width={lw}
                              height={imgH - 2}
                              fill={C.teal}
                              fillOpacity={0.04}
                              stroke={C.teal}
                              strokeOpacity={0.45}
                              strokeWidth={0.45}
                              strokeDasharray="1.5,1.5"
                            />
                            {/* Lane top move handle */}
                            <rect
                              x={x0 + lw * 0.2}
                              y={imgY - 5.5}
                              width={Math.max(6, lw * 0.6)}
                              height={5}
                              rx={1}
                              fill={C.navy}
                              fillOpacity={0.82}
                              style={{ cursor: 'grab' }}
                              onPointerDown={(e) =>
                                startRoiDrag(
                                  e,
                                  { kind: 'lane-move', laneIdx: idx, startX: l.x0, origX0: l.x0, origX1: l.x1 },
                                  imgX,
                                  imgY,
                                  imgW,
                                  imgH,
                                )
                              }
                            />
                            <text
                              x={x0 + lw / 2}
                              y={imgY - 1.7}
                              textAnchor="middle"
                              fontSize={4}
                              fill="#FFFFFF"
                              pointerEvents="none"
                            >
                              {l.lane}
                            </text>
                            {/* Lane left & right resize handles */}
                            <line
                              x1={x0}
                              y1={imgY}
                              x2={x0}
                              y2={imgY + imgH}
                              stroke="transparent"
                              strokeWidth={3.2}
                              style={{ cursor: 'ew-resize' }}
                              onPointerDown={(e) => startRoiDrag(e, { kind: 'lane-left', laneIdx: idx }, imgX, imgY, imgW, imgH)}
                            />
                            <line
                              x1={x1}
                              y1={imgY}
                              x2={x1}
                              y2={imgY + imgH}
                              stroke="transparent"
                              strokeWidth={3.2}
                              style={{ cursor: 'ew-resize' }}
                              onPointerDown={(e) => startRoiDrag(e, { kind: 'lane-right', laneIdx: idx }, imgX, imgY, imgW, imgH)}
                            />
                            {/* Per-lane target band vertical drag center handle */}
                            {tb && (
                              <circle
                                cx={(x0 + x1) / 2}
                                cy={pxToSvgY(tb.yCenter)}
                                r={2.2}
                                fill={C.red}
                                stroke="#FFFFFF"
                                strokeWidth={0.5}
                                style={{ cursor: 'ns-resize' }}
                                onPointerDown={(e) =>
                                  startRoiDrag(
                                    e,
                                    { kind: 'band-move', which: 'target', laneIdx: idx, startY: tb.yCenter, origBands: blot.targetBands },
                                    imgX,
                                    imgY,
                                    imgW,
                                    imgH,
                                  )
                                }
                              />
                            )}
                            {/* Per-lane loading band vertical drag center handle */}
                            {hb && !(blot.assayMode === 'multiplex' && blot.multiplexNormMode === 'total-protein') && (
                              <circle
                                cx={(x0 + x1) / 2}
                                cy={pxToSvgY(hb.yCenter)}
                                r={2.2}
                                fill={C.blue}
                                stroke="#FFFFFF"
                                strokeWidth={0.5}
                                style={{ cursor: 'ns-resize' }}
                                onPointerDown={(e) =>
                                  startRoiDrag(
                                    e,
                                    { kind: 'band-move', which: 'house', laneIdx: idx, startY: hb.yCenter, origBands: blot.houseBands },
                                    imgX,
                                    imgY,
                                    imgW,
                                    imgH,
                                  )
                                }
                              />
                            )}
                          </g>
                        );
                      })}

                      {/* Consensus target & loading top/bottom resize rails */}
                      {blot.laneRois.length > 0 &&
                        (() => {
                          const lxMin = pxToSvgX(Math.min(...blot.laneRois.map((l) => l.x0)));
                          const lxMax = pxToSvgX(Math.max(...blot.laneRois.map((l) => l.x1)));
                          const tY0 = pxToSvgY(Math.min(...blot.targetBands.map((b) => b.y0)));
                          const tY1 = pxToSvgY(Math.max(...blot.targetBands.map((b) => b.y1)));
                          const hY0 = pxToSvgY(Math.min(...blot.houseBands.map((b) => b.y0)));
                          const hY1 = pxToSvgY(Math.max(...blot.houseBands.map((b) => b.y1)));
                          return (
                            <>
                              <line
                                x1={lxMin}
                                y1={tY0}
                                x2={lxMax}
                                y2={tY0}
                                stroke="transparent"
                                strokeWidth={3.5}
                                style={{ cursor: 'ns-resize' }}
                                onPointerDown={(e) =>
                                  startRoiDrag(e, { kind: 'band-top', which: 'target', origBands: blot.targetBands }, imgX, imgY, imgW, imgH)
                                }
                              />
                              <line
                                x1={lxMin}
                                y1={tY1}
                                x2={lxMax}
                                y2={tY1}
                                stroke="transparent"
                                strokeWidth={3.5}
                                style={{ cursor: 'ns-resize' }}
                                onPointerDown={(e) =>
                                  startRoiDrag(e, { kind: 'band-bot', which: 'target', origBands: blot.targetBands }, imgX, imgY, imgW, imgH)
                                }
                              />
                              <rect
                                x={lxMax + 1}
                                y={(tY0 + tY1) / 2 - 2.5}
                                width={4}
                                height={5}
                                rx={1}
                                fill={C.red}
                                style={{ cursor: 'ns-resize' }}
                                onPointerDown={(e) =>
                                  startRoiDrag(
                                    e,
                                    { kind: 'band-move', which: 'target', laneIdx: 'all', startY: 0, origBands: blot.targetBands },
                                    imgX,
                                    imgY,
                                    imgW,
                                    imgH,
                                  )
                                }
                              />
                              <line
                                x1={lxMin}
                                y1={hY0}
                                x2={lxMax}
                                y2={hY0}
                                stroke="transparent"
                                strokeWidth={3.5}
                                style={{ cursor: 'ns-resize' }}
                                onPointerDown={(e) =>
                                  startRoiDrag(e, { kind: 'band-top', which: 'house', origBands: blot.houseBands }, imgX, imgY, imgW, imgH)
                                }
                              />
                              <line
                                x1={lxMin}
                                y1={hY1}
                                x2={lxMax}
                                y2={hY1}
                                stroke="transparent"
                                strokeWidth={3.5}
                                style={{ cursor: 'ns-resize' }}
                                onPointerDown={(e) =>
                                  startRoiDrag(e, { kind: 'band-bot', which: 'house', origBands: blot.houseBands }, imgX, imgY, imgW, imgH)
                                }
                              />
                              <rect
                                x={lxMax + 1}
                                y={(hY0 + hY1) / 2 - 2.5}
                                width={4}
                                height={5}
                                rx={1}
                                fill={C.blue}
                                style={{ cursor: 'ns-resize' }}
                                onPointerDown={(e) =>
                                  startRoiDrag(
                                    e,
                                    { kind: 'band-move', which: 'house', laneIdx: 'all', startY: 0, origBands: blot.houseBands },
                                    imgX,
                                    imgY,
                                    imgW,
                                    imgH,
                                  )
                                }
                              />
                            </>
                          );
                        })()}
                    </g>

                    {/* Molecular weight ladder ticks */}
                    {[
                      [0.2, '75'],
                      [0.33, '60'],
                      [0.49, '50'],
                      [0.72, '37'],
                    ].map(([f, kda]) => (
                      <text key={String(kda)} x={imgX - 3} y={imgY + Number(f) * imgH + 2} textAnchor="end" fontSize={5} fill={C.charcoal}>
                        {kda}
                      </text>
                    ))}
                    <text x={imgX - 3} y={imgY - 2} textAnchor="end" fontSize={5} fill={C.muted}>
                      kDa
                    </text>
                  </g>
                </>
              );
            })()}

          {/* ── MULTICHANNEL FLUORESCENCE MICROSCOPY + SEGMENTATION + COLOC ─── */}
          {mode === 'fluoro' &&
            (() => {
              const tileGap = fluoroTileGap;
              const cytoW = fluoroCytoW;
              const segW = fluoroSegW;
              const imgAreaW = fluoroImgAreaW;
              const tileW = fluoroTileW;
              const tileH = fluoroTileH;
              const imgY = pad + 20;

              const tiles = [
                { key: 'fl_c1', lbl: `${fluoro.channelNames[0]} (Cyan)`, url: fluoro.ch1Url, col: C.blue },
                { key: 'fl_c2', lbl: `${fluoro.channelNames[1]} (Magenta)`, url: fluoro.ch2Url, col: C.red },
                { key: 'fl_c3', lbl: `${fluoro.channelNames[2]} (Nuclei)`, url: fluoro.ch3Url, col: C.navy },
                { key: 'fl_merge', lbl: 'Merge (CB-safe)', url: fluoro.mergeUrl, col: C.charcoal },
              ];

              const barPxFraction = Math.min(0.45, Math.max(0.08, scaleUm / fluoro.umPerPx / fluoro.width));
              const barPtW = barPxFraction * tileW;

              const cx0 = wide ? pad + imgAreaW + gap : pad;
              const cy0 = wide ? pad : imgY + tileH + 24;
              const cx = cx0 + 24;
              const cy = cy0 + 20;
              const cw = Math.max(40, cytoW - 28);
              const ch = Math.min(Math.round(112 * hs), tileH);

              const t1Frac = Math.max(0, Math.min(1, fluoro.coloc.threshold1 / Math.max(1, fluoro.maxVal)));
              const t2Frac = Math.max(0, Math.min(1, fluoro.coloc.threshold2 / Math.max(1, fluoro.maxVal)));

              // Panel c: Per-cell area vs mean intensity scatter (when segmentation enabled)
              const sx0 = wide ? cx0 + cytoW + gap : pad;
              const sy0 = wide ? pad : cy + ch + 26;
              const sx = sx0 + 24;
              const sy = sy0 + 20;
              const sw = Math.max(40, segW - 28);
              const sh = ch;

              const p0Fallback = `${fluoro.sizeZ > 1 ? `${fluoro.zMode.toUpperCase()} Z=${fluoro.sizeZ} · ` : ''}Colorblind-safe split channels (${scaleUm} µm)`;
              const p1Fallback = `${fluoro.coloc.withinCellsOnly ? 'Cell-masked' : 'Field'} colocalization`;

              return (
                <>
                  {/* Panel a: Split channels + Merge + Scale bar + Outlines */}
                  <g>
                    <text data-panel-label="true" x={pad} y={pad + 8} fontSize={J.panelLabelPt} fontWeight="bold" fill={C.charcoal}>
                      {formatPanelLabel(0, J)}
                    </text>
                    <text
                      x={pad + 11}
                      y={pad + 8}
                      fontSize={J.annotationPt}
                      fill={C.muted}
                      {...labels.bindSvgText('fl_p0', 'Panel a Subtitle', p0Fallback)}
                    >
                      {labels.get('fl_p0', p0Fallback)}
                    </text>

                    {tiles.map((t, idx) => {
                      const tx = pad + idx * (tileW + tileGap);
                      return (
                        <g key={t.key}>
                          <image href={t.url} x={tx} y={imgY} width={tileW} height={tileH} preserveAspectRatio="xMidYMid slice" />
                          <rect x={tx} y={imgY} width={tileW} height={tileH} fill="none" stroke={C.charcoal} strokeWidth={0.55} />
                          <text
                            x={tx + tileW / 2}
                            y={imgY + tileH + 9}
                            textAnchor="middle"
                            fontSize={5.2}
                            fontWeight="bold"
                            fill={t.col}
                            {...labels.bindSvgText(t.key, `Channel ${idx + 1} Legend`, t.lbl)}
                          >
                            {labels.get(t.key, t.lbl)}
                          </text>
                          {idx === 3 && (
                            <g>
                              <rect x={tx + tileW - barPtW - 4.5} y={imgY + tileH - 7.5} width={barPtW} height={2.1} fill="#FFFFFF" />
                              <text
                                x={tx + tileW - barPtW / 2 - 4.5}
                                y={imgY + tileH - 10}
                                textAnchor="middle"
                                fontSize={5}
                                fontWeight="bold"
                                fill="#FFFFFF"
                              >
                                {scaleUm} µm
                              </text>
                            </g>
                          )}
                        </g>
                      );
                    })}
                  </g>

                  {/* Panel b: Cytofluorogram + Costes/Otsu thresholds + Pearson/Manders readout */}
                  <g>
                    <text data-panel-label="true" x={cx0} y={cy0 + 8} fontSize={J.panelLabelPt} fontWeight="bold" fill={C.charcoal}>
                      {formatPanelLabel(1, J)}
                    </text>
                    <text
                      x={cx0 + 11}
                      y={cy0 + 8}
                      fontSize={J.annotationPt}
                      fill={C.muted}
                      {...labels.bindSvgText('fl_p1', 'Panel b Subtitle', p1Fallback)}
                    >
                      {labels.get('fl_p1', p1Fallback)}
                    </text>

                    {/* Diagonal y = x reference */}
                    <line x1={cx} y1={cy + ch} x2={cx + cw} y2={cy} stroke={C.grid} strokeWidth={0.55} strokeDasharray="2,2" />

                    {/* Costes / Otsu threshold crosshairs */}
                    <line
                      x1={cx + t1Frac * cw}
                      y1={cy}
                      x2={cx + t1Frac * cw}
                      y2={cy + ch}
                      stroke={C.blue}
                      strokeWidth={0.6}
                      strokeDasharray="2,1.5"
                    />
                    <line
                      x1={cx}
                      y1={cy + (1 - t2Frac) * ch}
                      x2={cx + cw}
                      y2={cy + (1 - t2Frac) * ch}
                      stroke={C.red}
                      strokeWidth={0.6}
                      strokeDasharray="2,1.5"
                    />

                    {fluoro.scatterPts.map((p, i) => (
                      <circle key={i} cx={cx + p.x * cw} cy={cy + (1 - p.y) * ch} r={0.95} fill={C.navy} fillOpacity={0.42} />
                    ))}

                    <text x={cx + 3} y={cy + 7.5} fontSize={5.2} fontWeight="bold" fill={C.red}>
                      r = {fluoro.pearsonR.toFixed(3)}
                    </text>
                    <text x={cx + 3} y={cy + 14.5} fontSize={5} fill={C.charcoal}>
                      M1 = {fluoro.mandersM1.toFixed(2)} · M2 = {fluoro.mandersM2.toFixed(2)}
                    </text>

                    <line x1={cx} y1={cy} x2={cx} y2={cy + ch} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
                    <line x1={cx} y1={cy + ch} x2={cx + cw} y2={cy + ch} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
                    <text
                      x={cx + cw / 2}
                      y={cy + ch + 10.5}
                      textAnchor="middle"
                      fontSize={Math.max(5, J.axisTitlePt * 0.9)}
                      fill={C.charcoal}
                      {...labels.bindSvgText('fl_x', 'Cytofluorogram X-Axis', `${fluoro.channelNames[0]} (Cyan)`)}
                    >
                      {labels.get('fl_x', `${fluoro.channelNames[0]} (Cyan)`)}
                    </text>
                    <text
                      x={cx0 + 6}
                      y={cy + ch / 2}
                      textAnchor="middle"
                      fontSize={Math.max(5, J.axisTitlePt * 0.9)}
                      fill={C.charcoal}
                      transform={`rotate(-90 ${cx0 + 6} ${cy + ch / 2})`}
                      {...labels.bindSvgText('fl_y', 'Cytofluorogram Y-Axis', `${fluoro.channelNames[1]} (Magenta)`)}
                    >
                      {labels.get('fl_y', `${fluoro.channelNames[1]} (Magenta)`)}
                    </text>
                  </g>

                  {/* Panel c: Per-Cell Area vs Channel Mean Intensity (when segmentation is active) */}
                  {hasFluoroSegPanel &&
                    (() => {
                      const cells = fluoro.segmentation.cells;
                      const maxArea = Math.max(20, ...cells.map((c) => c.areaUm2)) * 1.15;
                      const maxInt = Math.max(10, ...cells.map((c) => Math.max(c.meanCh1, c.meanCh2))) * 1.18;
                      const mapSX = (a: number) => sx + (a / maxArea) * sw;
                      const mapSY = (v: number) => sy + sh - (v / maxInt) * sh;
                      const p2Fallback = `Segmented cells (n = ${cells.length})`;
                      return (
                        <g>
                          <text data-panel-label="true" x={sx0} y={sy0 + 8} fontSize={J.panelLabelPt} fontWeight="bold" fill={C.charcoal}>
                            {formatPanelLabel(2, J)}
                          </text>
                          <text
                            x={sx0 + 11}
                            y={sy0 + 8}
                            fontSize={J.annotationPt}
                            fill={C.muted}
                            {...labels.bindSvgText('fl_p2', 'Panel c Subtitle', p2Fallback)}
                          >
                            {labels.get('fl_p2', p2Fallback)}
                          </text>

                          {cells.map((cell) => (
                            <g key={cell.id}>
                              <circle
                                cx={mapSX(cell.areaUm2)}
                                cy={mapSY(cell.meanCh1)}
                                r={2.2}
                                fill={C.blue}
                                stroke="#FFFFFF"
                                strokeWidth={0.5}
                              />
                              <circle
                                cx={mapSX(cell.areaUm2)}
                                cy={mapSY(cell.meanCh2)}
                                r={2.0}
                                fill={C.red}
                                stroke="#FFFFFF"
                                strokeWidth={0.5}
                              />
                            </g>
                          ))}

                          {/* Compact inline legend */}
                          <circle cx={sx + sw - 32} cy={sy + 5} r={1.8} fill={C.blue} />
                          <text x={sx + sw - 28} y={sy + 6.8} fontSize={5} fill={C.charcoal}>
                            {fluoro.channelNames[0]}
                          </text>
                          <circle cx={sx + sw - 32} cy={sy + 12} r={1.8} fill={C.red} />
                          <text x={sx + sw - 28} y={sy + 13.8} fontSize={5} fill={C.charcoal}>
                            {fluoro.channelNames[1]}
                          </text>

                          <line x1={sx} y1={sy} x2={sx} y2={sy + sh} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
                          <line x1={sx} y1={sy + sh} x2={sx + sw} y2={sy + sh} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
                          {[0, 0.5, 1].map((f) => (
                            <g key={f}>
                              <text x={sx + f * sw} y={sy + sh + 6.5} textAnchor="middle" fontSize={5} fill={C.charcoal}>
                                {Math.round(f * maxArea)}
                              </text>
                              <text x={sx - 3} y={sy + (1 - f) * sh + 1.5} textAnchor="end" fontSize={5} fill={C.charcoal}>
                                {Math.round(f * maxInt)}
                              </text>
                            </g>
                          ))}
                          <text
                            x={sx + sw / 2}
                            y={sy + sh + 13}
                            textAnchor="middle"
                            fontSize={Math.max(5, J.axisTitlePt * 0.9)}
                            fill={C.charcoal}
                            {...labels.bindSvgText('fl_c_x', 'Cell Plot X-Axis', 'Cell area (µm²)')}
                          >
                            {labels.get('fl_c_x', 'Cell area (µm²)')}
                          </text>
                          <text
                            x={sx0 + 6}
                            y={sy + sh / 2}
                            textAnchor="middle"
                            fontSize={Math.max(5, J.axisTitlePt * 0.9)}
                            fill={C.charcoal}
                            transform={`rotate(-90 ${sx0 + 6} ${sy + sh / 2})`}
                            {...labels.bindSvgText('fl_c_y', 'Cell Plot Y-Axis', `Mean ${fluoro.channelNames[0]} / ${fluoro.channelNames[1]}`)}
                          >
                            {labels.get('fl_c_y', `Mean ${fluoro.channelNames[0]} / ${fluoro.channelNames[1]}`)}
                          </text>
                        </g>
                      );
                    })()}
                </>
              );
            })()}
        </svg>
      </PublicationFrame>
    </StudioWorkbench>
  );
};
