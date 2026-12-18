import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { CheckCircle2, RotateCcw, Sparkles, Target } from 'lucide-react';
import { FigureConfig, formatPanelLabel } from '../../lib/journalPresets';
import { usePersistentState } from '../../lib/projectStore';
import { PublicationFrame } from '../../components/shared/PublicationFrame';
import { StudioWorkbench } from '../../components/shared/StudioWorkbench';
import { EditableFieldDef, useFigureLabels } from '../../components/shared/InlineFigureEditor';
import { MagneticDropZone } from '../../components/shared/MagneticDropZone';
import { InspectorSection, MetricRow, SegmentedControl, SliderControl } from '../../components/shared/InspectorPrimitives';
import type { StudioProps } from '../types';
import {
  BrukerParams,
  computeMarchingSquaresContours,
  computeSolventReferenceOffset,
  generateDemo13C,
  generateDemo2D,
  generateDemoNmr,
  getSolventReference,
  isJcamp2D,
  Nmr2DSpectrum,
  NmrExperiment2D,
  NmrSpectrum,
  parse2DNmrCsv,
  parseBruker2D,
  parseBrukerBinary,
  parseBrukerParams,
  parseJcamp2D,
  parseJcampDx,
  parseNmrCsv,
  processNmrSpectrum,
  SOLVENT_REFERENCES,
} from './nmrEngine';
import { analyzeSmiles, AnalyzedStructure, EstimatedShiftGroup, suggestPeakAssignments } from './chemEngine';
import { extractXic, generateDemoLcMs, LcMsDataset, matchAdductsToScan, parseLcMsCsv, parseMzML } from './lcmsEngine';
import { buildLcMsCodeExport, buildNmr1DCodeExport, buildNmr2DCodeExport } from './codegen';

type StudioView = '1h' | '13c' | '2d' | 'lcms';

interface StructurePanelProps {
  structure: AnalyzedStructure;
  x: number;
  y: number;
  w: number;
  h: number;
  config: FigureConfig;
  groups?: EstimatedShiftGroup[];
  assignments?: Record<string, string>;
  selectedPeakId?: string;
  onClickGroup?: (groupId: string) => void;
  showShiftHint?: boolean;
}

/**
 * Pure flat vector 2D chemical structure renderer inside the publication SVG.
 * Uses OpenChemLib 2D coordinates; all exported text >= 5 pt for journal QC compliance.
 */
const StructureVectorPanel: React.FC<StructurePanelProps> = ({
  structure,
  x,
  y,
  w,
  h,
  config,
  groups,
  assignments,
  selectedPeakId,
  onClickGroup,
  showShiftHint = true,
}) => {
  const C = config.colors;
  const J = config.journal;
  const { drawing } = structure;
  const footerH = showShiftHint ? 18 : 11;
  const innerPad = 6;
  const availW = Math.max(20, w - innerPad * 2);
  const availH = Math.max(20, h - footerH - innerPad * 2);
  const scale = Math.min(availW / Math.max(1, drawing.width), availH / Math.max(1, drawing.height));
  const offX = x + innerPad + (availW - drawing.width * scale) / 2;
  const offY = y + innerPad + (availH - drawing.height * scale) / 2;

  const mapX = (vx: number) => offX + vx * scale;
  const mapY = (vy: number) => offY + vy * scale;

  const coordByAtom = useMemo(() => {
    const m = new Map<number, { x: number; y: number }>();
    for (const ac of drawing.atomCoords) m.set(ac.atomIdx, { x: mapX(ac.x), y: mapY(ac.y) });
    return m;
  }, [drawing.atomCoords, offX, offY, scale]);

  // Reverse map: groupId -> peakId(s) assigned to it
  const groupToPeak = useMemo(() => {
    const m = new Map<string, string>();
    if (assignments) {
      for (const [peakId, gid] of Object.entries(assignments)) {
        if (gid) m.set(gid, peakId);
      }
    }
    return m;
  }, [assignments]);

  const atomFontPt = Math.max(5.2, Math.min(J.annotationPt, 6.2));
  const bondStroke = Math.max(0.65, 0.88 * config.lineScale);

  const elemColor = (el: string) => {
    if (el === 'O') return C.red;
    if (el === 'N') return C.navy;
    if (el === 'S') return C.orange;
    if (el === 'F' || el === 'Cl' || el === 'Br') return C.teal;
    return C.charcoal;
  };

  return (
    <g>
      {/* Bonds */}
      {drawing.lines.map((ln, idx) => (
        <line
          key={`b-${idx}`}
          x1={mapX(ln.x1)}
          y1={mapY(ln.y1)}
          x2={mapX(ln.x2)}
          y2={mapY(ln.y2)}
          stroke={C.charcoal}
          strokeWidth={bondStroke}
          strokeLinecap="round"
        />
      ))}

      {/* Stereo wedges */}
      {drawing.polygons.map((pg, idx) => {
        const coords = pg.points
          .trim()
          .split(/[\s,]+/)
          .map(Number);
        const mapped: string[] = [];
        for (let k = 0; k + 1 < coords.length; k += 2) {
          mapped.push(`${mapX(coords[k]).toFixed(1)},${mapY(coords[k + 1]).toFixed(1)}`);
        }
        return <polygon key={`p-${idx}`} points={mapped.join(' ')} fill={C.charcoal} />;
      })}

      {/* Heteroatom symbols (white halo mask behind letter for clean bond junctions) */}
      {drawing.texts.map((t, idx) => (
        <g key={`t-${idx}`}>
          <text
            x={mapX(t.x)}
            y={mapY(t.y)}
            fontSize={atomFontPt}
            fontWeight="bold"
            fill={elemColor(t.element)}
            stroke="#FFFFFF"
            strokeWidth={2.0}
            paintOrder="stroke"
          >
            {t.text}
          </text>
        </g>
      ))}

      {/* Interactive / Assigned Atom Group Badges */}
      {groups &&
        groups.map((grp) => {
          const anchor = coordByAtom.get(grp.anchorAtomIdx);
          if (!anchor) return null;
          const assignedPeak = groupToPeak.get(grp.id);
          const isSelected = Boolean(assignedPeak && selectedPeakId && assignedPeak === selectedPeakId);
          const isAssigned = Boolean(assignedPeak);

          return (
            <g key={grp.id}>
              {/* Exported crisp badge for assigned atoms */}
              {isAssigned && (
                <g
                  style={{ cursor: onClickGroup ? 'pointer' : 'default' }}
                  onClick={() => onClickGroup?.(grp.id)}
                >
                  <circle
                    cx={anchor.x}
                    cy={anchor.y - 5.5}
                    r={4.2}
                    fill={isSelected ? C.red : C.teal}
                    stroke="#FFFFFF"
                    strokeWidth={0.6}
                  />
                  <text
                    x={anchor.x}
                    y={anchor.y - 3.8}
                    textAnchor="middle"
                    fontSize={5.0}
                    fontWeight="bold"
                    fill="#FFFFFF"
                  >
                    {grp.id}
                  </text>
                </g>
              )}

              {/* Interactive-only hit circle for unassigned atoms (stripped on SVG/PDF/EPS export) */}
              {!isAssigned && onClickGroup && (
                <g
                  data-ui="true"
                  style={{ cursor: 'pointer' }}
                  onClick={() => onClickGroup(grp.id)}
                >
                  <title>{`Click to assign ${grp.id} (${grp.environment}, est. ${grp.estimatedPpm} ppm) to selected peak`}</title>
                  <circle
                    cx={anchor.x}
                    cy={anchor.y}
                    r={4.4}
                    fill={C.blue}
                    fillOpacity={0.18}
                    stroke={C.blue}
                    strokeWidth={0.5}
                    strokeDasharray="1.5,1"
                  />
                </g>
              )}
            </g>
          );
        })}

      {/* Formula & Exact Mass caption */}
      <text
        x={x + w / 2}
        y={y + h - (showShiftHint ? 9.5 : 3)}
        textAnchor="middle"
        fontSize={Math.max(5.2, J.tickLabelPt)}
        fill={C.charcoal}
      >
        {structure.formula} · Exact mass {structure.exactMass.toFixed(4)} Da (MW {structure.molecularWeight.toFixed(2)})
      </text>
      {showShiftHint && (
        <text
          x={x + w / 2}
          y={y + h - 2.5}
          textAnchor="middle"
          fontSize={5.0}
          fill={C.muted}
        >
          Click highlighted atoms to assign · shift hints are empirical estimates
        </text>
      )}
    </g>
  );
};

/** Helper to format marching-squares normalized polylines into one compact SVG path string */
function polylinesToPathD(
  polylines: [number, number][][],
  x0: number,
  y0: number,
  w: number,
  h: number,
): string {
  const chunks: string[] = [];
  for (const poly of polylines) {
    if (poly.length < 2) continue;
    const first = poly[0];
    chunks.push(`M${(x0 + first[0] * w).toFixed(1)},${(y0 + first[1] * h).toFixed(1)}`);
    for (let i = 1; i < poly.length; i++) {
      chunks.push(`L${(x0 + poly[i][0] * w).toFixed(1)},${(y0 + poly[i][1] * h).toFixed(1)}`);
    }
  }
  return chunks.join('');
}

/** Generate clean descending chemical-shift ticks inside [minPpm, maxPpm] */
function buildPpmTicks(minPpm: number, maxPpm: number, targetCount = 9): number[] {
  const span = Math.max(0.1, maxPpm - minPpm);
  const rawStep = span / Math.max(2, targetCount);
  const candidates = [0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 25, 50];
  const step = candidates.find((c) => c >= rawStep) ?? 50;
  const start = Math.ceil(minPpm / step) * step;
  const ticks: number[] = [];
  for (let v = start; v <= maxPpm + 1e-6; v += step) {
    ticks.push(Number(v.toFixed(2)));
  }
  return ticks;
}

export const NmrMapStudio: React.FC<StudioProps> = ({ config, styleState, onUpdateStyle, externalFile }) => {
  const svgRef = useRef<SVGSVGElement | null>(null);
  const labels = useFigureLabels('nmrmap');

  // Persistent settings (JSON-serializable only — never raw spectra!)
  const [view, setView] = usePersistentState<StudioView>('nmrmap.view', '1h');
  const [c13Mode, setC13Mode] = usePersistentState<'13C' | 'DEPT-135'>('nmrmap.c13Mode', '13C');
  const [exp2DMode, setExp2DMode] = usePersistentState<NmrExperiment2D>('nmrmap.exp2DMode', 'COSY');
  const [preset, setPreset] = usePersistentState<'ibuprofen_ester' | 'aspirin'>('nmrmap.preset', 'ibuprofen_ester');

  const [phase0, setPhase0] = usePersistentState<number>('nmrmap.phase0', 0);
  const [phase1, setPhase1] = usePersistentState<number>('nmrmap.phase1', 0);
  const [baselineOn, setBaselineOn] = usePersistentState<boolean>('nmrmap.baselineOn', true);
  const [thresholdPct, setThresholdPct] = usePersistentState<number>('nmrmap.thresholdPct', 11);
  const [showCosy, setShowCosy] = usePersistentState<boolean>('nmrmap.showCosy', true);
  const [showStructure, setShowStructure] = usePersistentState<boolean>('nmrmap.showStructure', true);

  // 2D contour settings
  const [contourBasePct, setContourBasePct] = usePersistentState<number>('nmrmap.contourBasePct', 10);
  const [contourLevelsCount, setContourLevelsCount] = usePersistentState<number>('nmrmap.contourLevels', 5);

  // LC-MS settings
  const [showBpc, setShowBpc] = usePersistentState<boolean>('nmrmap.lcms.showBpc', false);
  const [xicTolDa, setXicTolDa] = usePersistentState<number>('nmrmap.lcms.xicTolDa', 0.05);
  const [adductPpmTol, setAdductPpmTol] = usePersistentState<number>('nmrmap.lcms.adductPpmTol', 15);

  // Assignments persisted by modality + preset/spectrum
  const [assignments1H, setAssignments1H] = usePersistentState<Record<string, string>>('nmrmap.assign1H', {});
  const [assignments13C, setAssignments13C] = usePersistentState<Record<string, string>>('nmrmap.assign13C', {});

  // Ephemeral loaded datasets & overrides
  const [customSpec1H, setCustomSpec1H] = useState<NmrSpectrum | null>(null);
  const [customSpec13C, setCustomSpec13C] = useState<NmrSpectrum | null>(null);
  const [customSpec2D, setCustomSpec2D] = useState<Nmr2DSpectrum | null>(null);
  const [customLcMs, setCustomLcMs] = useState<LcMsDataset | null>(null);
  const [brukerParamCache, setBrukerParamCache] = useState<{ acqus?: BrukerParams; procs?: BrukerParams; proc2s?: BrukerParams }>({});

  const [freqOverride, setFreqOverride] = useState<string>('');
  const [solventOverride, setSolventOverride] = useState<string>('');
  const [ppmOffset, setPpmOffset] = useState<number>(0);
  const [refNotice, setRefNotice] = useState<string | null>(null);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [uploadNotice, setUploadNotice] = useState<string | null>(null);

  const [selectedMultIdx, setSelectedMultIdx] = useState(0);
  const [smilesInput, setSmilesInput] = useState<string>('');

  // LC-MS runtime controls
  const [xicTargetInput, setXicTargetInput] = useState<string>('');
  const [selectedScanIdx, setSelectedScanIdx] = useState<number | null>(null);

  // Demo generators
  const demo1H = useMemo(() => generateDemoNmr(preset), [preset]);
  const demo13C = useMemo(() => generateDemo13C(preset, c13Mode), [preset, c13Mode]);
  const demo2D = useMemo(() => generateDemo2D(preset, exp2DMode), [preset, exp2DMode]);
  const demoCosyMini = useMemo(() => generateDemo2D(preset, 'COSY'), [preset]);
  const demoLcMs = useMemo(() => generateDemoLcMs(preset), [preset]);

  const activeSpec1D: NmrSpectrum =
    view === '13c' ? (customSpec13C ?? demo13C) : (customSpec1H ?? demo1H);

  const activeSpec2D: Nmr2DSpectrum = customSpec2D ?? demo2D;
  const activeLcMs: LcMsDataset = customLcMs ?? demoLcMs;

  // Resolve active SMILES (user override -> spectrum's SMILES -> demo SMILES)
  const effectiveSmiles = smilesInput.trim() || activeSpec1D.smiles || demo1H.smiles;
  const { structure, smilesError } = useMemo(() => {
    if (!effectiveSmiles) return { structure: null, smilesError: null };
    try {
      return { structure: analyzeSmiles(effectiveSmiles), smilesError: null };
    } catch (err) {
      return { structure: null, smilesError: err instanceof Error ? err.message : 'Invalid SMILES' };
    }
  }, [effectiveSmiles]);

  const parsedFreqOverride = freqOverride.trim() ? parseFloat(freqOverride) : undefined;
  const activeAssignments = view === '13c' ? assignments13C : assignments1H;
  const setActiveAssignments = view === '13c' ? setAssignments13C : setAssignments1H;

  const processed = useMemo(
    () =>
      processNmrSpectrum(activeSpec1D, phase0, phase1, baselineOn, thresholdPct, 1, {
        ppmOffset,
        freqMHzOverride: parsedFreqOverride && parsedFreqOverride > 0 ? parsedFreqOverride : undefined,
        solventOverride: solventOverride || undefined,
        assignments: activeAssignments,
      }),
    [activeSpec1D, phase0, phase1, baselineOn, thresholdPct, ppmOffset, parsedFreqOverride, solventOverride, activeAssignments],
  );

  // Marching squares contours for active 2D spectrum (and mini COSY in 1H view)
  const contours2D = useMemo(
    () =>
      computeMarchingSquaresContours(activeSpec2D.matrix, activeSpec2D.rows, activeSpec2D.cols, {
        nLevels: contourLevelsCount,
        baseFraction: contourBasePct / 100,
        levelFactor: 1.55,
        includeNegative: true,
      }),
    [activeSpec2D, contourBasePct, contourLevelsCount],
  );

  const miniCosySpec = customSpec2D && customSpec2D.experiment === 'COSY' ? customSpec2D : demoCosyMini;
  const miniCosyContours = useMemo(
    () =>
      showCosy && view === '1h'
        ? computeMarchingSquaresContours(miniCosySpec.matrix, miniCosySpec.rows, miniCosySpec.cols, {
            nLevels: 4,
            baseFraction: 0.14,
            levelFactor: 1.65,
            includeNegative: false,
          })
        : [],
    [showCosy, view, miniCosySpec],
  );

  // LC-MS XIC & Adduct matching
  const effectiveXicMz = useMemo(() => {
    const parsed = parseFloat(xicTargetInput);
    if (Number.isFinite(parsed) && parsed > 0) return parsed;
    if (structure) return structure.adducts[0]?.mz ?? activeLcMs.defaultTargetMz;
    return activeLcMs.defaultTargetMz;
  }, [xicTargetInput, structure, activeLcMs.defaultTargetMz]);

  const xicResult = useMemo(
    () => extractXic(activeLcMs, effectiveXicMz, xicTolDa),
    [activeLcMs, effectiveXicMz, xicTolDa],
  );

  const resolvedScanIdx = Math.max(
    0,
    Math.min(activeLcMs.scans.length - 1, selectedScanIdx ?? activeLcMs.defaultSelectedScanIdx),
  );
  const currentScan = activeLcMs.scans[resolvedScanIdx];

  const adductMatches = useMemo(
    () => (structure ? matchAdductsToScan(currentScan, structure.exactMass, adductPpmTol) : []),
    [structure, currentScan, adductPpmTol],
  );

  // Multi-file drop handler (supports Bruker acqus/procs/proc2s + fid/1r/2rr together, JCAMP 1D/2D, mzML, CSV)
  const handleFiles = useCallback(
    async (files: File[]) => {
      if (!files.length) return;
      setUploadError(null);
      setUploadNotice(null);
      setRefNotice(null);

      try {
        // 1. First pass: extract any Bruker parameter files dropped in the batch
        let nextAcqus = brukerParamCache.acqus;
        let nextProcs = brukerParamCache.procs;
        let nextProc2s = brukerParamCache.proc2s;
        const paramNotes: string[] = [];

        for (const f of files) {
          const base = f.name.toLowerCase();
          if (base === 'acqus' || base === 'acqu' || /\.acqus$/i.test(base)) {
            nextAcqus = parseBrukerParams(await f.text());
            paramNotes.push('acqus');
          } else if (base === 'procs' || base === 'proc' || /\.procs$/i.test(base)) {
            nextProcs = parseBrukerParams(await f.text());
            paramNotes.push('procs');
          } else if (base === 'proc2s' || base === 'proc2' || /\.proc2s$/i.test(base)) {
            nextProc2s = parseBrukerParams(await f.text());
            paramNotes.push('proc2s');
          }
        }
        if (paramNotes.length > 0) {
          setBrukerParamCache({ acqus: nextAcqus, procs: nextProcs, proc2s: nextProc2s });
        }

        // 2. Find primary data file (non-param)
        const dataFiles = files.filter((f) => {
          const b = f.name.toLowerCase();
          return !/^(acqus?|procs?|proc2s?)$/.test(b) && !/\.(acqus|procs|proc2s)$/.test(b);
        });

        if (dataFiles.length === 0) {
          if (paramNotes.length > 0) {
            setUploadNotice(`Loaded Bruker parameter file(s): ${paramNotes.join(', ')}. Now drop fid, 1r, or 2rr (or drop all together).`);
          }
          return;
        }

        const primary = dataFiles[0];
        const lower = primary.name.toLowerCase();

        if (/\.mzml$/i.test(lower)) {
          const ds = parseMzML(await primary.text(), primary.name);
          setCustomLcMs(ds);
          setSelectedScanIdx(ds.defaultSelectedScanIdx);
          setXicTargetInput('');
          setView('lcms');
          setUploadNotice(`Parsed ${ds.scans.length} MS1 scans from ${primary.name}.`);
          return;
        }

        if (/(^2rr$|\.2rr$)/i.test(lower)) {
          const spec2d = parseBruker2D(await primary.arrayBuffer(), primary.name, nextProcs, nextProc2s);
          setCustomSpec2D(spec2d);
          setExp2DMode(spec2d.experiment);
          setView('2d');
          setUploadNotice(
            `Loaded Bruker 2rr (${spec2d.rows}×${spec2d.cols}, ${spec2d.experiment})${
              nextProcs || nextProc2s ? ' with procs/proc2s axes' : ''
            }.`,
          );
          return;
        }

        if (/\.(jdx|dx)$/i.test(lower)) {
          const text = await primary.text();
          if (isJcamp2D(text)) {
            const spec2d = parseJcamp2D(text, primary.name);
            setCustomSpec2D(spec2d);
            setExp2DMode(spec2d.experiment);
            setView('2d');
            setUploadNotice(`Loaded 2D JCAMP-DX NTUPLES (${spec2d.rows}×${spec2d.cols}, ${spec2d.experiment}).`);
          } else {
            const spec = parseJcampDx(text, primary.name);
            setFreqOverride('');
            setSolventOverride('');
            setPpmOffset(0);
            setSelectedMultIdx(0);
            if (spec.nucleus === '13C') {
              setCustomSpec13C(spec);
              setC13Mode(spec.experiment === 'DEPT-135' ? 'DEPT-135' : '13C');
              setView('13c');
            } else {
              setCustomSpec1H(spec);
              setView('1h');
            }
            setUploadNotice(`Parsed JCAMP-DX: ${spec.freqMHz} MHz ${spec.nucleus} in ${spec.solvent}.`);
          }
          return;
        }

        if (/(^1r$|^fid$|\.1r$|\.fid$)/i.test(lower)) {
          const spec = parseBrukerBinary(await primary.arrayBuffer(), primary.name, nextAcqus, nextProcs);
          setFreqOverride('');
          setSolventOverride('');
          setPpmOffset(0);
          setSelectedMultIdx(0);
          if (spec.nucleus === '13C') {
            setCustomSpec13C(spec);
            setC13Mode(spec.experiment === 'DEPT-135' ? 'DEPT-135' : '13C');
            setView('13c');
          } else {
            setCustomSpec1H(spec);
            setView('1h');
          }
          setUploadNotice(
            `Parsed Bruker ${primary.name} (${spec.freqMHz} MHz ${spec.nucleus}, ${spec.solvent}${
              spec.grpdlyApplied ? `, GRPDLY ${spec.grpdlyApplied} corrected` : ''
            }).`,
          );
          return;
        }

        // CSV / TSV / TXT routing
        const text = await primary.text();
        const firstLine = (text.trim().split(/\r?\n/)[0] || '').toLowerCase();
        const colCount = firstLine.split(/[,\t;]+/).length;

        if (view === 'lcms' || /lcms|ms|xic|tic|chrom/.test(lower) || /m\/?z|rt|time|tic/.test(firstLine)) {
          const ds = parseLcMsCsv(text, primary.name);
          setCustomLcMs(ds);
          setSelectedScanIdx(ds.defaultSelectedScanIdx);
          setXicTargetInput('');
          setView('lcms');
          setUploadNotice(`Loaded LC-MS CSV (${ds.scans.length} scan${ds.scans.length === 1 ? '' : 's'}).`);
        } else if (view === '2d' || colCount >= 5) {
          const spec2d = parse2DNmrCsv(text, primary.name, exp2DMode);
          setCustomSpec2D(spec2d);
          setExp2DMode(spec2d.experiment);
          setView('2d');
          setUploadNotice(`Loaded 2D NMR CSV matrix (${spec2d.rows}×${spec2d.cols}).`);
        } else {
          const spec = parseNmrCsv(text, primary.name);
          setFreqOverride('');
          setSolventOverride('');
          setPpmOffset(0);
          setSelectedMultIdx(0);
          if (spec.nucleus === '13C') {
            setCustomSpec13C(spec);
            setC13Mode(spec.experiment === 'DEPT-135' ? 'DEPT-135' : '13C');
            setView('13c');
          } else {
            setCustomSpec1H(spec);
            setView('1h');
          }
          setUploadNotice(`Loaded 1D NMR CSV (${spec.ppm.length} points, ${spec.nucleus}).`);
        }
      } catch (err) {
        setUploadError(err instanceof Error ? err.message : 'Unable to parse uploaded file.');
      }
    },
    [brukerParamCache, view, exp2DMode, setView, setC13Mode, setExp2DMode],
  );

  useEffect(() => {
    if (externalFile) void handleFiles([externalFile]);
  }, [externalFile, handleFiles]);

  // 1-click chemical-shift solvent referencing handler
  const handleSolventReference = useCallback(() => {
    const focused = processed.multiplets[Math.min(selectedMultIdx, Math.max(0, processed.multiplets.length - 1))];
    const res = computeSolventReferenceOffset(
      processed.ppm,
      processed.intensity,
      processed.solvent,
      activeSpec1D.nucleus,
      focused?.centerPpm,
    );
    setRefNotice(res.message);
    if (res.ok) {
      setPpmOffset((prev) => Number((prev + res.deltaPpm).toFixed(4)));
    }
  }, [processed, selectedMultIdx, activeSpec1D.nucleus]);

  // Interactive structure-to-peak assignment handler
  const handleAssignGroupToSelected = useCallback(
    (groupId: string) => {
      const focused = processed.multiplets[Math.min(selectedMultIdx, Math.max(0, processed.multiplets.length - 1))];
      if (!focused) return;
      setActiveAssignments((prev) => {
        const next = { ...prev };
        // Toggle off if already assigned to this peak
        if (next[focused.id] === groupId) {
          delete next[focused.id];
          return next;
        }
        // Clear any other peak currently pointing to this groupId
        for (const k of Object.keys(next)) {
          if (next[k] === groupId) delete next[k];
        }
        next[focused.id] = groupId;
        return next;
      });
    },
    [processed.multiplets, selectedMultIdx, setActiveAssignments],
  );

  const handleAutoSuggestAssignments = useCallback(() => {
    if (!structure) return;
    const groups = view === '13c' ? structure.carbonGroups : structure.protonGroups;
    const suggested = suggestPeakAssignments(processed.multiplets, groups, view === '13c' ? '13C' : '1H');
    setActiveAssignments(suggested);
  }, [structure, view, processed.multiplets, setActiveAssignments]);

  // ── Figure Geometry (points, scaled by config.heightScale) ─────────────────
  const C = config.colors;
  const J = config.journal;
  const W = config.widthPt;
  const hs = config.heightScale;
  const pad = 12;
  const gap = 10;
  const wide = W >= 340;

  const maxPpm = processed.ppm[0] ?? (view === '13c' ? 220 : 8.5);
  const minPpm = processed.ppm[processed.ppm.length - 1] ?? 0;
  const spanPpm = Math.max(0.5, maxPpm - minPpm);

  const focusedMult = processed.multiplets[Math.min(selectedMultIdx, Math.max(0, processed.multiplets.length - 1))];
  const isDept = view === '13c' && processed.experiment === 'DEPT-135';
  const activeGroups = structure ? (view === '13c' ? structure.carbonGroups : structure.protonGroups) : [];

  // Layout heights per view (all scaled by config.heightScale)
  const mainH = Math.round(126 * hs);
  const botH = Math.round(112 * hs);
  const botY = pad + mainH + 14;

  const show1HStruct = Boolean(showStructure && structure);
  const show1HCosy = showCosy;

  const view2DH = Math.round((wide ? 216 : 335) * hs);
  const viewLcmsH = Math.round((wide ? 252 : 380) * hs);
  const view1DH = (() => {
    if (view === '1h') {
      const bottomPanels = 1 + (show1HStruct ? 1 : 0) + (show1HCosy ? 1 : 0);
      if (wide) return Number((botY + botH + pad).toFixed(2));
      return Number((botY + bottomPanels * (botH + 10) + pad).toFixed(2));
    }
    // 13C / DEPT
    const bottomPanels = 1 + (show1HStruct ? 1 : 0);
    if (wide) return Number((botY + botH + pad).toFixed(2));
    return Number((botY + bottomPanels * (botH + 10) + pad).toFixed(2));
  })();

  const H = view === '2d' ? view2DH : view === 'lcms' ? viewLcmsH : view1DH;

  // 1D spectrum Panel a coordinates
  const ax = pad + 18;
  const ay = pad + 18;
  const aw = W - pad * 2 - 22;
  const ah = mainH - 36;
  const mapPpmX = (p: number) => ax + ((maxPpm - p) / spanPpm) * aw;
  const deptZeroY = ay + ah * 0.52;
  const mapIntY = (v: number) =>
    isDept
      ? deptZeroY - Math.max(-1.05, Math.min(1.05, v)) * (ah * 0.43)
      : ay + ah - Math.max(-0.08, Math.min(1.05, v)) * (ah - 14);

  const mainPolyline = useMemo(() => {
    const n = processed.ppm.length;
    const step = Math.max(1, Math.floor(n / 900));
    const pts: string[] = [];
    for (let i = 0; i < n; i += step) {
      pts.push(`${mapPpmX(processed.ppm[i]).toFixed(1)},${mapIntY(processed.intensity[i]).toFixed(1)}`);
    }
    return pts.join(' ');
  }, [processed, ax, aw, ay, ah, maxPpm, spanPpm, isDept, deptZeroY]);

  const zoomCenter = focusedMult ? focusedMult.centerPpm : (maxPpm + minPpm) / 2;
  const zoomHalf = view === '13c' ? 7.5 : 0.24;
  const zMax = zoomCenter + zoomHalf;
  const zMin = zoomCenter - zoomHalf;

  // ── Dynamic Editable Fields, Methods Text, CSV & Code Export ──────────────
  const defaultP0Subtitle =
    view === '13c'
      ? `${isDept ? 'DEPT-135 (CH/CH₃ up, CH₂ down)' : '¹³C{¹H} decoupled'} NMR (${processed.freqMHz} MHz, ${processed.solvent})${activeSpec1D.simulated ? ' · simulated demo' : ''}`
      : `¹H NMR (${processed.freqMHz} MHz, ${processed.solvent})${activeSpec1D.simulated ? ' · simulated demo' : ' — auto-picked & integrated'}`;

  const default2DSubtitle = `2D ${activeSpec2D.experiment} (${activeSpec2D.f2Nucleus}–${activeSpec2D.f1Nucleus}) marching-squares contours${activeSpec2D.simulated ? ' · simulated demo' : ''}`;
  const defaultLcmsChromSubtitle = `LC-MS TIC${showBpc ? '/BPC' : ''} & XIC (m/z ${effectiveXicMz.toFixed(2)} ± ${xicTolDa.toFixed(2)} Da)${activeLcMs.simulated ? ' · simulated demo' : ''}`;

  const editableFields: EditableFieldDef[] =
    view === '2d'
      ? [
          { key: 'nmr2d_p0', label: '2D Contour Subtitle', group: 'Panels', defaultValue: default2DSubtitle },
          { key: 'nmr2d_p1', label: '2D Structure Subtitle', group: 'Panels', defaultValue: 'Structure & correlation summary' },
          { key: 'nmr2d_f2', label: 'F2 Axis Title', group: 'Axes', defaultValue: `F2 (${activeSpec2D.f2Nucleus}) δ (ppm)` },
          { key: 'nmr2d_f1', label: 'F1 Axis Title', group: 'Axes', defaultValue: `F1 (${activeSpec2D.f1Nucleus}) δ (ppm)` },
          { key: 'nmr2d_leg_pos', label: 'Positive Contour Legend', group: 'Legend', defaultValue: activeSpec2D.experiment === 'HSQC' ? '+ CH / CH₃' : '+ Contour' },
          { key: 'nmr2d_leg_neg', label: 'Negative Contour Legend', group: 'Legend', defaultValue: activeSpec2D.experiment === 'HSQC' ? '− CH₂' : '− Contour' },
        ]
      : view === 'lcms'
        ? [
            { key: 'lcms_p0', label: 'Chromatogram Subtitle', group: 'Panels', defaultValue: defaultLcmsChromSubtitle },
            { key: 'lcms_p1', label: 'Mass Spectrum Subtitle', group: 'Panels', defaultValue: `MS1 spectrum @ RT ${currentScan?.rtMin.toFixed(2) ?? '0.00'} min` },
            { key: 'lcms_p2', label: 'Adduct Panel Subtitle', group: 'Panels', defaultValue: 'Structure & exact-mass adduct verification' },
            { key: 'lcms_rt_x', label: 'Chromatogram X-Axis', group: 'Axes', defaultValue: 'Retention Time (min)' },
            { key: 'lcms_ms_x', label: 'Mass Spectrum X-Axis', group: 'Axes', defaultValue: 'm/z' },
            { key: 'lcms_leg_tic', label: 'TIC Legend', group: 'Legend', defaultValue: 'TIC' },
            { key: 'lcms_leg_xic', label: 'XIC Legend', group: 'Legend', defaultValue: `XIC ${effectiveXicMz.toFixed(2)}` },
          ]
        : [
            { key: 'nmr_p0', label: 'Panel a Subtitle', group: 'Panels', defaultValue: defaultP0Subtitle },
            { key: 'nmr_p1', label: 'Expansion Subtitle', group: 'Panels', defaultValue: view === '13c' ? 'Expanded ¹³C singlet region' : 'High-res multiplet expansion' },
            { key: 'nmr_p_struct', label: 'Structure Subtitle', group: 'Panels', defaultValue: '2D structure & assignments (est. shifts)' },
            { key: 'nmr_p2', label: 'COSY Subtitle', group: 'Panels', defaultValue: `2D COSY contours${miniCosySpec.simulated ? ' (simulated demo)' : ''}` },
            { key: 'nmr_x', label: '1D Spectrum X-Axis', group: 'Axes', defaultValue: 'Chemical Shift δ (ppm)' },
            { key: 'nmr_zx', label: 'Expansion X-Axis', group: 'Axes', defaultValue: 'Expanded δ (ppm)' },
            ...(isDept
              ? [
                  { key: 'dept_up', label: 'DEPT Positive Legend', group: 'Legend' as const, defaultValue: 'CH / CH₃ (+)' },
                  { key: 'dept_dn', label: 'DEPT Negative Legend', group: 'Legend' as const, defaultValue: 'CH₂ (−)' },
                ]
              : []),
          ];

  const methodsText = useMemo(() => {
    if (view === '2d') {
      return `2D ${activeSpec2D.experiment} NMR data (${activeSpec2D.name}, ${activeSpec2D.rows} × ${activeSpec2D.cols} points, F2 ${activeSpec2D.f2Nucleus} at ${activeSpec2D.freqMHzF2} MHz × F1 ${activeSpec2D.f1Nucleus} at ${activeSpec2D.freqMHzF1} MHz, ${activeSpec2D.solvent}${activeSpec2D.simulated ? '; simulated demonstration 2D matrix' : ''}) were contoured in PandaLab NMRMap via 16-case marching squares with linear edge interpolation and saddle-point disambiguation across ${contourLevelsCount} geometric levels starting at ${contourBasePct}% of max(|Z|) (×1.55 step), displaying positive and negative contours alongside 1D F1/F2 sky projections.${structure ? ` Molecular structure (${structure.formula}, exact mass ${structure.exactMass.toFixed(5)} Da) was depicted from SMILES using OpenChemLib.` : ''}`;
    }
    if (view === 'lcms') {
      const matchedStr = adductMatches
        .filter((m) => m.matched)
        .map((m) => `${m.adduct.name} calc. ${m.adduct.mz.toFixed(4)}, obs. ${m.observedMz?.toFixed(4)} (${m.ppmError !== null && m.ppmError >= 0 ? '+' : ''}${m.ppmError?.toFixed(1)} ppm)`)
        .join('; ');
      return `LC-MS data (${activeLcMs.name}, ${activeLcMs.scans.length} MS1 scans, ${activeLcMs.polarity} mode${activeLcMs.simulated ? '; simulated demonstration dataset' : ''}) were processed in PandaLab NMRMap (HUPO-PSI mzML IEEE-754/zlib decoding). Extracted-ion chromatogram (XIC) was integrated at m/z ${effectiveXicMz.toFixed(4)} ± ${xicTolDa.toFixed(4)} Da (apex RT ${xicResult.apexRtMin.toFixed(2)} min). Inspection of the MS1 scan at RT ${currentScan?.rtMin.toFixed(2) ?? '0.00'} min${structure ? ` against ${structure.formula} (exact monoisotopic mass ${structure.exactMass.toFixed(5)} Da, OpenChemLib)` : ''}${matchedStr ? ` confirmed: ${matchedStr} (tolerance ±${adductPpmTol} ppm)` : ''}.`;
    }
    const baseMethod =
      activeSpec1D.grpdlyApplied
        ? `Bruker FID digital-filter group delay (GRPDLY = ${activeSpec1D.grpdlyApplied} pts) was removed prior to exponential apodization and radix-2 Cooley–Tukey FFT; `
        : '';
    const refPart = ppmOffset !== 0 ? ` Chemical-shift axis was referenced by Δδ = ${ppmOffset >= 0 ? '+' : ''}${ppmOffset.toFixed(3)} ppm to ${processed.solvent} residual signal (Fulmer et al., Organometallics 2010).` : '';
    const structPart = structure
      ? ` Molecular formula (${structure.formula}, exact mass ${structure.exactMass.toFixed(5)} Da) and 2D depiction were generated from SMILES via OpenChemLib; shift reference hints use empirical additive Shoolery/Pretsch rules (estimated).`
      : '';
    return `${processed.acsText}  [Processed in PandaLab NMRMap: ${baseMethod}φ₀ = ${phase0}°, φ₁ = ${phase1}°, ${baselineOn ? (isDept ? 'rolling median' : 'rolling 15th-percentile') : 'no'} baseline correction, ${thresholdPct}% peak threshold.${refPart}${structPart}${activeSpec1D.simulated ? ' Preloaded dataset is simulated.' : ''}]`;
  }, [
    view, activeSpec2D, contourLevelsCount, contourBasePct, structure, activeLcMs, effectiveXicMz, xicTolDa,
    xicResult.apexRtMin, currentScan, adductMatches, adductPpmTol, activeSpec1D, processed, phase0, phase1,
    baselineOn, isDept, thresholdPct, ppmOffset,
  ]);

  const codeExport = useMemo(() => {
    if (view === '2d') {
      return buildNmr2DCodeExport({
        spec2D: activeSpec2D,
        baseLevelPct: contourBasePct,
        nLevels: contourLevelsCount,
        levelFactor: 1.55,
        structure,
      });
    }
    if (view === 'lcms') {
      return buildLcMsCodeExport({
        dataset: activeLcMs,
        xic: xicResult,
        selectedScanIdx: resolvedScanIdx,
        ppmTolerance: adductPpmTol,
        structure,
        adductMatches,
      });
    }
    return buildNmr1DCodeExport({
      spectrum: activeSpec1D,
      processed,
      experiment: processed.experiment,
      phase0,
      phase1,
      baselineOn,
      thresholdPct,
      ppmOffset,
      structure,
      assignments: activeAssignments,
    });
  }, [
    view, activeSpec2D, contourBasePct, contourLevelsCount, structure, activeLcMs, xicResult,
    resolvedScanIdx, adductPpmTol, adductMatches, activeSpec1D, processed, phase0, phase1,
    baselineOn, thresholdPct, ppmOffset, activeAssignments,
  ]);

  const csvExport = useMemo(() => {
    if (view === '2d') {
      return {
        headers: ['F1_ppm\\F2_ppm', ...Array.from(activeSpec2D.f2Ppm, (v) => v.toFixed(3))],
        rows: Array.from({ length: activeSpec2D.rows }, (_, r) => [
          activeSpec2D.f1Ppm[r].toFixed(3),
          ...Array.from({ length: activeSpec2D.cols }, (_, c) => activeSpec2D.matrix[r * activeSpec2D.cols + c].toFixed(4)),
        ]),
        filename: `NMRMap_2D_${activeSpec2D.experiment}.csv`,
      };
    }
    if (view === 'lcms') {
      return {
        headers: ['RT_min', 'TIC', 'BPC', `XIC_${effectiveXicMz.toFixed(2)}`],
        rows: activeLcMs.scans.map((s, i) => [s.rtMin.toFixed(3), s.tic.toFixed(1), s.basePeakIntensity.toFixed(1), (xicResult.intensity[i] ?? 0).toFixed(1)]),
        filename: `NMRMap_LCMS_chromatogram.csv`,
      };
    }
    if (view === '13c') {
      return {
        headers: ['Shift (ppm)', 'Mode', 'DEPT Phase', 'Norm Intensity', 'Assignment'],
        rows: processed.multiplets.map((m) => [
          m.centerPpm.toFixed(1),
          processed.experiment,
          m.deptPhase === 'down' ? 'CH2 (-)' : m.deptPhase === 'up' ? 'CH/CH3 (+)' : 'decoupled',
          m.maxIntensity.toFixed(3),
          m.assignment || '',
        ]),
        filename: `NMRMap_${processed.experiment}_peaks.csv`,
      };
    }
    return {
      headers: ['Shift (ppm)', 'Pattern', 'J (Hz)', 'Protons (H)', 'Assignment'],
      rows: processed.multiplets.map((m) => [m.centerPpm.toFixed(2), m.pattern, m.jHz.join('; '), m.protons, m.assignment || '']),
      filename: `NMRMap_1H_multiplets.csv`,
    };
  }, [view, activeSpec2D, activeLcMs, effectiveXicMz, xicResult, processed]);

  const totalH = processed.multiplets.reduce((s, m) => s + m.protons, 0);
  const currentSolventRef = getSolventReference(processed.solvent);
  const solventTargetPpm = currentSolventRef
    ? activeSpec1D.nucleus === '1H'
      ? currentSolventRef.h1Ppm
      : currentSolventRef.c13Ppm
    : null;

  // ── Inspector Sidebar Controls ────────────────────────────────────────────
  const analysisControls = (
    <div>
      <InspectorSection title="Modality & Data Input">
        <SegmentedControl
          layoutGroup="nmr-view"
          fullWidth
          value={view}
          onChange={(v) => {
            setView(v);
            setSelectedMultIdx(0);
            setUploadError(null);
          }}
          options={[
            { value: '1h', label: '¹H' },
            { value: '13c', label: '¹³C/DEPT' },
            { value: '2d', label: '2D' },
            { value: 'lcms', label: 'LC-MS' },
          ]}
        />

        {view === '13c' && (
          <SegmentedControl
            layoutGroup="nmr-c13-mode"
            fullWidth
            value={c13Mode}
            onChange={(m) => {
              setC13Mode(m);
              if (customSpec13C) {
                setCustomSpec13C({ ...customSpec13C, experiment: m });
              }
              setSelectedMultIdx(0);
            }}
            options={[
              { value: '13C', label: '¹³C{¹H} Decoupled' },
              { value: 'DEPT-135', label: 'DEPT-135 Phased' },
            ]}
          />
        )}

        {view === '2d' && (
          <SegmentedControl
            layoutGroup="nmr-2d-mode"
            fullWidth
            value={exp2DMode}
            onChange={(m) => {
              setExp2DMode(m);
              setCustomSpec2D(null);
            }}
            options={[
              { value: 'COSY', label: '2D COSY (¹H–¹H)' },
              { value: 'HSQC', label: '2D HSQC (¹H–¹³C)' },
            ]}
          />
        )}

        <MagneticDropZone
          compact
          accept=".jdx,.dx,.csv,.tsv,.txt,.1r,.fid,.2rr,.mzml,.mzML"
          title="Drop JCAMP-DX, Bruker (fid/1r/2rr + acqus/procs), .mzML, or CSV"
          subtitle="Multi-file drop supported for Bruker parameter pairs"
          formats={['.jdx', 'Bruker + acqus/procs', '2rr', '.mzML', '.csv']}
          onFiles={handleFiles}
          multiple
        />
        {uploadError && (
          <p className="text-[11.5px] text-[var(--status-err)] bg-[var(--status-err-soft)] px-2.5 py-1.5 rounded-[6px] m-0">
            {uploadError}
          </p>
        )}
        {uploadNotice && (
          <p className="text-[11.5px] text-[var(--status-ok)] bg-[var(--status-ok-soft)] px-2.5 py-1.5 rounded-[6px] m-0">
            {uploadNotice}
          </p>
        )}

        <div className="grid grid-cols-2 gap-1.5 pt-1">
          {(
            [
              ['ibuprofen_ester', 'Ibuprofen Ester'],
              ['aspirin', 'Aspirin (DMSO)'],
            ] as const
          ).map(([k, lbl]) => {
            const isCustom =
              view === '1h' ? Boolean(customSpec1H) : view === '13c' ? Boolean(customSpec13C) : view === '2d' ? Boolean(customSpec2D) : Boolean(customLcMs);
            return (
              <button
                key={k}
                type="button"
                onClick={() => {
                  setCustomSpec1H(null);
                  setCustomSpec13C(null);
                  setCustomSpec2D(null);
                  setCustomLcMs(null);
                  setPreset(k);
                  setSmilesInput('');
                  setFreqOverride('');
                  setSolventOverride('');
                  setPpmOffset(0);
                  setRefNotice(null);
                  setXicTargetInput('');
                  setSelectedScanIdx(null);
                  setSelectedMultIdx(0);
                }}
                className={[
                  'text-[11.5px] font-medium py-1.5 px-2 rounded-[6px] border cursor-pointer transition-colors duration-150',
                  !isCustom && preset === k
                    ? 'bg-[var(--accent)] text-white border-transparent'
                    : 'bg-[var(--bg-surface)] text-[var(--text-secondary)] border-[var(--border-hairline)] hover:text-[var(--text-primary)]',
                ].join(' ')}
              >
                {lbl}
              </button>
            );
          })}
        </div>
      </InspectorSection>

      {/* Spectrometer Metadata & Solvent Referencing (1D modes) */}
      {(view === '1h' || view === '13c') && (
        <InspectorSection
          title="Metadata & Referencing"
          right={
            <span className="text-[10.5px] font-mono px-1.5 py-0.5 rounded bg-[var(--bg-subtle)] text-[var(--text-secondary)]">
              {activeSpec1D.metadataSource === 'bruker'
                ? 'Bruker'
                : activeSpec1D.metadataSource === 'jcamp'
                  ? 'JCAMP'
                  : activeSpec1D.simulated
                    ? 'Simulated'
                    : 'Default'}
            </span>
          }
        >
          <div className="grid grid-cols-2 gap-2">
            <div>
              <label className="block text-[11px] text-[var(--text-secondary)] mb-1">Freq (MHz)</label>
              <input
                type="number"
                step="0.1"
                value={freqOverride || String(activeSpec1D.freqMHz)}
                onChange={(e) => setFreqOverride(e.target.value)}
                className="w-full rounded-[6px] bg-[var(--bg-surface)] border border-[var(--border-medium)] px-2 py-1 text-[12px] font-mono text-[var(--text-primary)]"
              />
            </div>
            <div>
              <label className="block text-[11px] text-[var(--text-secondary)] mb-1">Solvent</label>
              <select
                value={solventOverride || activeSpec1D.solvent}
                onChange={(e) => setSolventOverride(e.target.value)}
                className="w-full rounded-[6px] bg-[var(--bg-surface)] border border-[var(--border-medium)] px-1.5 py-1 text-[12px] text-[var(--text-primary)]"
              >
                {SOLVENT_REFERENCES.map((s) => (
                  <option key={s.id} value={s.id}>
                    {s.label}
                  </option>
                ))}
              </select>
            </div>
          </div>

          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={handleSolventReference}
              disabled={solventTargetPpm === null}
              className="flex-1 inline-flex items-center justify-center gap-1.5 text-[11.5px] font-medium py-1.5 px-2 rounded-[6px] bg-[var(--bg-surface)] border border-[var(--border-medium)] text-[var(--text-primary)] hover:bg-[var(--bg-hover)] disabled:opacity-45 cursor-pointer"
            >
              <Target className="w-3.5 h-3.5 text-[var(--accent)]" />
              <span>
                Ref {currentSolventRef?.label ?? processed.solvent}
                {solventTargetPpm !== null ? ` (${solventTargetPpm} ppm)` : ' (n/a)'}
              </span>
            </button>
            {ppmOffset !== 0 && (
              <button
                type="button"
                title="Reset chemical-shift offset to 0 ppm"
                onClick={() => {
                  setPpmOffset(0);
                  setRefNotice(null);
                }}
                className="inline-flex items-center justify-center px-2 py-1.5 rounded-[6px] bg-[var(--bg-subtle)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] cursor-pointer"
              >
                <RotateCcw className="w-3.5 h-3.5" />
              </button>
            )}
          </div>
          {refNotice && (
            <p className="text-[11px] text-[var(--text-secondary)] bg-[var(--bg-subtle)] px-2 py-1 rounded-[6px] m-0">
              {refNotice}
            </p>
          )}
          {activeSpec1D.grpdlyApplied !== undefined && (
            <MetricRow label="Bruker GRPDLY" value={`${activeSpec1D.grpdlyApplied} pts (corrected)`} accent={C.teal} />
          )}
        </InspectorSection>
      )}

      {/* 1D Processing & Phase Controls */}
      {(view === '1h' || view === '13c') && (
        <InspectorSection title="Processing & Phase">
          <div className="space-y-2.5">
            <SliderControl
              label="0th-order phase (φ₀)"
              value={phase0}
              min={-90}
              max={90}
              step={1}
              displayValue={`${phase0}°`}
              onChange={setPhase0}
            />
            <SliderControl
              label="1st-order phase (φ₁)"
              value={phase1}
              min={-60}
              max={60}
              step={1}
              displayValue={`${phase1}°`}
              onChange={setPhase1}
            />
            <SliderControl
              label="Peak threshold"
              value={thresholdPct}
              min={4}
              max={45}
              step={1}
              displayValue={`${thresholdPct}%`}
              onChange={setThresholdPct}
            />
            <div className="flex items-center justify-between">
              <span className="text-[12px] text-[var(--text-secondary)]">Baseline flatten</span>
              <SegmentedControl
                layoutGroup="nmr-base"
                value={baselineOn ? 'on' : 'off'}
                onChange={(v) => setBaselineOn(v === 'on')}
                options={[
                  { value: 'on', label: isDept ? 'Median' : 'Auto' },
                  { value: 'off', label: 'Raw' },
                ]}
              />
            </div>
            <div className="flex items-center justify-between">
              <span className="text-[12px] text-[var(--text-secondary)]">2D structure panel</span>
              <SegmentedControl
                layoutGroup="nmr-struct-vis"
                value={showStructure ? 'on' : 'off'}
                onChange={(v) => setShowStructure(v === 'on')}
                options={[
                  { value: 'on', label: 'Show' },
                  { value: 'off', label: 'Hide' },
                ]}
              />
            </div>
            {view === '1h' && (
              <div className="flex items-center justify-between">
                <span className="text-[12px] text-[var(--text-secondary)]">2D COSY panel</span>
                <SegmentedControl
                  layoutGroup="nmr-cosy"
                  value={showCosy ? 'on' : 'off'}
                  onChange={(v) => setShowCosy(v === 'on')}
                  options={[
                    { value: 'on', label: 'Show' },
                    { value: 'off', label: 'Hide' },
                  ]}
                />
              </div>
            )}
          </div>
        </InspectorSection>
      )}

      {/* 2D Contour Controls */}
      {view === '2d' && (
        <InspectorSection title="2D Marching-Squares Contours">
          <div className="space-y-2.5">
            <SliderControl
              label="Base contour floor"
              value={contourBasePct}
              min={4}
              max={40}
              step={1}
              displayValue={`${contourBasePct}%`}
              onChange={setContourBasePct}
            />
            <SliderControl
              label="Contour levels"
              value={contourLevelsCount}
              min={2}
              max={8}
              step={1}
              displayValue={`${contourLevelsCount}`}
              onChange={setContourLevelsCount}
            />
            <div className="divide-y divide-[var(--border-hairline)] pt-1">
              <MetricRow label="Matrix grid" value={`${activeSpec2D.rows} × ${activeSpec2D.cols}`} />
              <MetricRow label="F2 / F1 nuclei" value={`${activeSpec2D.f2Nucleus} / ${activeSpec2D.f1Nucleus}`} />
              <MetricRow label="Active contour rings" value={String(contours2D.reduce((s, l) => s + l.polylines.length, 0))} accent={C.navy} />
              <MetricRow
                label="Provenance"
                value={activeSpec2D.simulated ? 'Simulated demo' : 'Uploaded data'}
                accent={activeSpec2D.simulated ? C.orange : C.teal}
              />
            </div>
          </div>
        </InspectorSection>
      )}

      {/* LC-MS Controls */}
      {view === 'lcms' && (
        <InspectorSection title="LC-MS Chromatogram & XIC">
          <div className="space-y-2.5">
            <div>
              <label className="block text-[11px] text-[var(--text-secondary)] mb-1">XIC Target m/z</label>
              <div className="flex items-center gap-1.5">
                <input
                  type="number"
                  step="0.001"
                  value={xicTargetInput || effectiveXicMz.toFixed(4)}
                  onChange={(e) => setXicTargetInput(e.target.value)}
                  className="flex-1 rounded-[6px] bg-[var(--bg-surface)] border border-[var(--border-medium)] px-2 py-1 text-[12px] font-mono text-[var(--text-primary)]"
                />
                {structure && (
                  <button
                    type="button"
                    onClick={() => setXicTargetInput(structure.adducts[0]?.mz.toFixed(4) ?? '')}
                    className="text-[11px] font-medium px-2 py-1 rounded-[6px] bg-[var(--bg-subtle)] text-[var(--text-primary)] hover:bg-[var(--bg-control)] cursor-pointer"
                  >
                    [M+H]+
                  </button>
                )}
              </div>
            </div>
            <SliderControl
              label="XIC window (±Da)"
              value={xicTolDa}
              min={0.005}
              max={0.5}
              step={0.005}
              displayValue={`±${xicTolDa.toFixed(3)} Da`}
              onChange={setXicTolDa}
            />
            <SliderControl
              label="Adduct tolerance"
              value={adductPpmTol}
              min={2}
              max={50}
              step={1}
              displayValue={`±${adductPpmTol} ppm`}
              onChange={setAdductPpmTol}
            />
            <div className="flex items-center justify-between">
              <span className="text-[12px] text-[var(--text-secondary)]">Overlay BPC trace</span>
              <SegmentedControl
                layoutGroup="lcms-bpc"
                value={showBpc ? 'on' : 'off'}
                onChange={(v) => setShowBpc(v === 'on')}
                options={[
                  { value: 'on', label: 'Show' },
                  { value: 'off', label: 'Hide' },
                ]}
              />
            </div>
            <div className="divide-y divide-[var(--border-hairline)] pt-1">
              <MetricRow label="Selected RT" value={`${currentScan?.rtMin.toFixed(2) ?? '0.00'} min`} accent={C.navy} />
              <MetricRow label="Scan Base Peak" value={currentScan?.basePeakMz ? `m/z ${currentScan.basePeakMz.toFixed(4)}` : '—'} />
              <MetricRow label="XIC Apex RT" value={`${xicResult.apexRtMin.toFixed(2)} min`} accent={C.red} />
              <MetricRow label="Total MS1 Scans" value={String(activeLcMs.scans.length)} />
            </div>
          </div>
        </InspectorSection>
      )}

      {/* Structure & SMILES Integration (available in ALL modes!) */}
      <InspectorSection title="Structure (SMILES · OpenChemLib)">
        <div>
          <input
            type="text"
            value={smilesInput}
            placeholder={activeSpec1D.smiles || demo1H.smiles}
            onChange={(e) => setSmilesInput(e.target.value)}
            aria-label="Compound SMILES"
            className="w-full rounded-[6px] bg-[var(--bg-surface)] border border-[var(--border-medium)] px-2 py-1.5 text-[11.5px] font-mono text-[var(--text-primary)]"
          />
          {smilesError && (
            <p className="text-[11px] text-[var(--status-err)] mt-1 m-0">{smilesError}</p>
          )}
        </div>
        {structure && (
          <div className="divide-y divide-[var(--border-hairline)]">
            <MetricRow label="Formula" value={structure.formula} />
            <MetricRow label="Exact mass (mono)" value={`${structure.exactMass.toFixed(5)} Da`} accent={C.navy} />
            <MetricRow label="[M+H]+ / [M+Na]+" value={`${structure.adducts[0].mz.toFixed(2)} / ${structure.adducts[1].mz.toFixed(2)}`} accent={C.teal} />
            <MetricRow label="[M−H]−" value={`${structure.adducts[4].mz.toFixed(2)}`} />
          </div>
        )}
      </InspectorSection>

      {/* Peak Selection & Interactive Atom Assignment (1D modes) */}
      {(view === '1h' || view === '13c') && (
        <InspectorSection title={view === '13c' ? 'Carbon Peak & Assignment' : 'Multiplet & Atom Assignment'}>
          <select
            value={Math.min(selectedMultIdx, Math.max(0, processed.multiplets.length - 1))}
            onChange={(e) => setSelectedMultIdx(Number(e.target.value))}
            className="w-full rounded-[6px] bg-[var(--bg-surface)] border border-[var(--border-medium)] px-2 py-1.5 text-[12px] text-[var(--text-primary)]"
          >
            {processed.multiplets.map((m, idx) => (
              <option key={m.id} value={idx}>
                {view === '13c'
                  ? `δ ${m.centerPpm.toFixed(1)} ppm${m.deptPhase ? ` (${m.deptPhase === 'down' ? 'CH₂ −' : 'CH/CH₃ +'})` : ''}${m.assignment ? ` → ${m.assignment}` : ''}`
                  : `δ ${m.centerPpm.toFixed(2)} ppm (${m.pattern}, ${m.protons}H${m.jHz.length ? `, J=${m.jHz.join('/')} Hz` : ''})${m.assignment ? ` → ${m.assignment}` : ''}`}
              </option>
            ))}
          </select>

          {structure && focusedMult && (
            <div className="space-y-1.5 pt-1">
              <div className="flex items-center gap-1.5">
                <select
                  value={activeAssignments[focusedMult.id] || ''}
                  onChange={(e) => {
                    const val = e.target.value;
                    setActiveAssignments((prev) => {
                      const next = { ...prev };
                      if (!val) delete next[focusedMult.id];
                      else {
                        for (const k of Object.keys(next)) if (next[k] === val) delete next[k];
                        next[focusedMult.id] = val;
                      }
                      return next;
                    });
                  }}
                  className="flex-1 rounded-[6px] bg-[var(--bg-surface)] border border-[var(--border-medium)] px-2 py-1 text-[11.5px] text-[var(--text-primary)]"
                >
                  <option value="">Unassigned atom group…</option>
                  {activeGroups.map((g) => (
                    <option key={g.id} value={g.id}>
                      {g.id} · {g.environment} (est. {g.estimatedPpm} ppm, {g.count}{view === '13c' ? 'C' : 'H'})
                    </option>
                  ))}
                </select>
                <button
                  type="button"
                  title="Auto-suggest assignments from empirical shift estimates"
                  onClick={handleAutoSuggestAssignments}
                  className="inline-flex items-center gap-1 px-2 py-1 rounded-[6px] bg-[var(--bg-surface)] border border-[var(--border-medium)] text-[11px] font-medium text-[var(--text-primary)] hover:bg-[var(--bg-hover)] cursor-pointer shrink-0"
                >
                  <Sparkles className="w-3 h-3 text-[var(--accent)]" />
                  <span>Est.</span>
                </button>
              </div>
              <p className="text-[10.5px] text-[var(--text-tertiary)] m-0 leading-snug">
                Shift hints are empirical additive estimates (Shoolery/Pretsch) — click atoms on the structure or pick above to assign.
              </p>
              <div className="max-h-[104px] overflow-y-auto rounded-[6px] border border-[var(--border-hairline)] bg-[var(--bg-surface)] divide-y divide-[var(--border-hairline)]">
                {activeGroups.map((g) => {
                  const assignedToSel = activeAssignments[focusedMult.id] === g.id;
                  return (
                    <button
                      key={g.id}
                      type="button"
                      onClick={() => handleAssignGroupToSelected(g.id)}
                      className={[
                        'w-full flex items-center justify-between gap-2 px-2 py-1 text-[11px] text-left cursor-pointer transition-colors',
                        assignedToSel
                          ? 'bg-[var(--accent-soft)] text-[var(--text-primary)] font-semibold'
                          : 'hover:bg-[var(--bg-hover)] text-[var(--text-secondary)]',
                      ].join(' ')}
                    >
                      <span className="font-mono text-[var(--text-primary)]">
                        {g.id} <span className="text-[var(--text-tertiary)]">{g.environment}</span>
                      </span>
                      <span className="font-mono tabular-nums">
                        est. {g.estimatedPpm.toFixed(view === '13c' ? 1 : 2)} ppm · {g.count}{view === '13c' ? 'C' : 'H'}
                      </span>
                    </button>
                  );
                })}
              </div>
            </div>
          )}

          <div className="divide-y divide-[var(--border-hairline)] pt-1">
            <MetricRow label="Spectrometer" value={`${processed.freqMHz} MHz (${processed.solvent})`} />
            <MetricRow label={view === '13c' ? 'Detected ¹³C signals' : 'Detected multiplets'} value={String(processed.multiplets.length)} />
            {view === '1h' && <MetricRow label="Integrated ¹H count" value={`${totalH}H`} accent={C.teal} />}
            {isDept && (
              <MetricRow
                label="CH/CH₃ (+) vs CH₂ (−)"
                value={`${processed.multiplets.filter((m) => m.deptPhase === 'up').length} / ${processed.multiplets.filter((m) => m.deptPhase === 'down').length}`}
                accent={C.red}
              />
            )}
          </div>
        </InspectorSection>
      )}

      {/* LC-MS Adduct Matches Summary */}
      {view === 'lcms' && structure && (
        <InspectorSection title="Adduct Verification (@ Selected RT)">
          <div className="space-y-1">
            {adductMatches.slice(0, 5).map((m) => (
              <div
                key={m.adduct.name}
                className="flex items-center justify-between gap-2 px-2 py-1 rounded-[6px] bg-[var(--bg-surface)] border border-[var(--border-hairline)] text-[11px]"
              >
                <span className="font-mono font-semibold text-[var(--text-primary)]">{m.adduct.name}</span>
                <span className="font-mono tabular-nums text-[var(--text-secondary)]">{m.adduct.mz.toFixed(4)}</span>
                <span
                  className="inline-flex items-center gap-1 font-mono tabular-nums font-medium"
                  style={{ color: m.matched ? C.teal : 'var(--text-tertiary)' }}
                >
                  {m.matched && <CheckCircle2 className="w-3 h-3" />}
                  {m.ppmError !== null ? `${m.ppmError >= 0 ? '+' : ''}${m.ppmError.toFixed(1)} ppm` : '—'}
                </span>
              </div>
            ))}
          </div>
        </InspectorSection>
      )}
    </div>
  );

  const activeTitle =
    view === '2d'
      ? `NMRMap 2D — ${activeSpec2D.name}`
      : view === 'lcms'
        ? `NMRMap LC-MS — ${activeLcMs.name}`
        : `NMRMap ${processed.experiment} — ${activeSpec1D.name}`;

  const baseFile =
    view === '2d'
      ? `NMRMap_2D_${activeSpec2D.experiment}`
      : view === 'lcms'
        ? `NMRMap_LCMS`
        : `NMRMap_${processed.experiment}_${activeSpec1D.name.replace(/\.[^.]+$/, '')}`;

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
        baseFilename={baseFile}
        title={activeTitle}
        studioName="NMRMap"
        storageKey={`nmrmap.${view}`}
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

          {/* ════════════════════════════════════════════════════════════════ */}
          {/* VIEW 1 & 2: 1D ¹H NMR, ¹³C{¹H} DECOUPLED, AND DEPT-135         */}
          {/* ════════════════════════════════════════════════════════════════ */}
          {(view === '1h' || view === '13c') &&
            (() => {
              const xTicks = buildPpmTicks(minPpm, maxPpm, view === '13c' ? 11 : 9);

              // Compute bottom row panels dynamically based on toggles & column width
              const botPanels: ('zoom' | 'struct' | 'cosy')[] = ['zoom'];
              if (show1HStruct) botPanels.push('struct');
              if (view === '1h' && show1HCosy) botPanels.push('cosy');

              const panelRects = botPanels.map((kind, idx) => {
                if (!wide) {
                  return { kind, x0: pad, y0: botY + idx * (botH + 10), w: W - pad * 2, h: botH, panelIdx: idx + 1 };
                }
                const totalW = W - pad * 2 - gap * (botPanels.length - 1);
                const weights =
                  botPanels.length === 3
                    ? [0.36, 0.32, 0.32]
                    : botPanels.length === 2
                      ? [0.54, 0.46]
                      : [1.0];
                let cx0 = pad;
                for (let k = 0; k < idx; k++) cx0 += totalW * weights[k] + gap;
                return { kind, x0: cx0, y0: botY, w: totalW * weights[idx], h: botH, panelIdx: idx + 1 };
              });

              return (
                <>
                  {/* PANEL a: Full 1D NMR Spectrum */}
                  <g>
                    <text data-panel-label="true" x={pad} y={pad + 8} fontSize={J.panelLabelPt} fontWeight="bold" fill={C.charcoal}>
                      {formatPanelLabel(0, J)}
                    </text>
                    <text
                      x={pad + 11}
                      y={pad + 8}
                      fontSize={J.annotationPt}
                      fill={C.muted}
                      {...labels.bindSvgText('nmr_p0', 'Panel a Subtitle', defaultP0Subtitle)}
                    >
                      {labels.get('nmr_p0', defaultP0Subtitle)}
                    </text>

                    {/* DEPT-135 Phase Legend in upper right */}
                    {isDept && (
                      <g transform={`translate(${ax + aw - 110}, ${ay + 4})`}>
                        <line x1={0} y1={0} x2={8} y2={0} stroke={C.navy} strokeWidth={1.2} />
                        <text
                          x={11}
                          y={2}
                          fontSize={J.legendPt}
                          fill={C.navy}
                          {...labels.bindSvgText('dept_up', 'DEPT Positive Legend', 'CH / CH₃ (+)')}
                        >
                          {labels.get('dept_up', 'CH / CH₃ (+)')}
                        </text>
                        <line x1={62} y1={0} x2={70} y2={0} stroke={C.red} strokeWidth={1.2} />
                        <text
                          x={73}
                          y={2}
                          fontSize={J.legendPt}
                          fill={C.red}
                          {...labels.bindSvgText('dept_dn', 'DEPT Negative Legend', 'CH₂ (−)')}
                        >
                          {labels.get('dept_dn', 'CH₂ (−)')}
                        </text>
                      </g>
                    )}

                    {/* Expansion Highlight Band */}
                    {focusedMult && (
                      <rect
                        x={Math.max(ax, mapPpmX(zMax))}
                        y={ay}
                        width={Math.max(4, Math.min(ax + aw, mapPpmX(zMin)) - Math.max(ax, mapPpmX(zMax)))}
                        height={ah}
                        fill={C.blue}
                        fillOpacity={0.12}
                      />
                    )}

                    {/* DEPT-135 Zero Baseline */}
                    {isDept && (
                      <line
                        x1={ax}
                        y1={deptZeroY}
                        x2={ax + aw}
                        y2={deptZeroY}
                        stroke={C.grid}
                        strokeWidth={0.6}
                        strokeDasharray="2.5,2"
                      />
                    )}

                    {/* Spectrum Trace */}
                    <polyline
                      points={mainPolyline}
                      fill="none"
                      stroke={C.charcoal}
                      strokeWidth={Math.max(0.75, 0.85 * config.lineScale)}
                    />

                    {/* Peak Shift Flags, Assignments & (for 1H) Integral Bars */}
                    {(() => {
                      let prevLx = -999;
                      let staggerTop = 0;
                      let staggerBot = 0;
                      return processed.multiplets.map((m, idx) => {
                        const mx = mapPpmX(m.centerPpm);
                        const my = mapIntY(m.maxIntensity);
                        const isFocus = focusedMult && m.id === focusedMult.id;
                        const isDown = m.deptPhase === 'down';
                        const tooClose = Math.abs(mx - prevLx) < 18;
                        staggerTop = tooClose ? (staggerTop === 0 ? 1 : 0) : 0;
                        staggerBot = tooClose ? (staggerBot === 0 ? 1 : 0) : 0;
                        prevLx = mx;
                        const shiftLabelX = tooClose ? mx + (staggerTop ? 4.5 : -4.5) : mx;
                        const shiftLabelY = isDown
                          ? my + 9.5 + staggerTop * 6.5
                          : my - 8.0 - staggerTop * 6.5;
                        const flagColor = isFocus ? C.red : isDown ? C.red : C.navy;
                        const labelStr = `${m.centerPpm.toFixed(view === '13c' ? 1 : 2)}${m.assignment ? ` (${m.assignment})` : ''}`;

                        return (
                          <g key={m.id} style={{ cursor: 'pointer' }} onClick={() => setSelectedMultIdx(idx)}>
                            <line
                              x1={mx}
                              y1={isDown ? my + 2 : my - 2}
                              x2={shiftLabelX}
                              y2={isDown ? shiftLabelY - 5 : shiftLabelY + 1.5}
                              stroke={flagColor}
                              strokeWidth={0.5}
                            />
                            <text
                              x={shiftLabelX}
                              y={shiftLabelY}
                              textAnchor="middle"
                              fontSize={5.0}
                              fontWeight={isFocus || m.assignment ? 'bold' : 'normal'}
                              fill={flagColor}
                            >
                              {labelStr}
                            </text>
                            {view === '1h' && (
                              <>
                                <line
                                  x1={mapPpmX(m.startPpm)}
                                  y1={ay + ah + 3}
                                  x2={mapPpmX(m.endPpm)}
                                  y2={ay + ah + 3}
                                  stroke={C.teal}
                                  strokeWidth={1.1}
                                />
                                <text
                                  x={tooClose ? mx + (staggerBot ? 4 : -4) : mx}
                                  y={ay + ah + 10}
                                  textAnchor="middle"
                                  fontSize={5.0}
                                  fontWeight="bold"
                                  fill={C.teal}
                                >
                                  {m.protons}H
                                </text>
                              </>
                            )}
                          </g>
                        );
                      });
                    })()}

                    {/* Bottom Reversed IUPAC δ Axis */}
                    <line x1={ax} y1={ay + ah} x2={ax + aw} y2={ay + ah} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
                    {xTicks.map((p) => (
                      <g key={p}>
                        <line x1={mapPpmX(p)} y1={ay + ah} x2={mapPpmX(p)} y2={ay + ah + 2.2} stroke={C.charcoal} strokeWidth={0.5} />
                        <text
                          x={mapPpmX(p)}
                          y={ay + ah + (view === '1h' ? 17.5 : 10)}
                          textAnchor="middle"
                          fontSize={J.tickLabelPt}
                          fill={C.charcoal}
                        >
                          {p}
                        </text>
                      </g>
                    ))}
                    <text
                      x={ax + aw / 2}
                      y={ay + ah + (view === '1h' ? 25 : 18.5)}
                      textAnchor="middle"
                      fontSize={J.axisTitlePt}
                      fill={C.charcoal}
                      {...labels.bindSvgText('nmr_x', 'Spectrum X-Axis', 'Chemical Shift δ (ppm)')}
                    >
                      {labels.get('nmr_x', 'Chemical Shift δ (ppm)')}
                    </text>
                  </g>

                  {/* BOTTOM ROW PANELS (Expansion, Structure, optional 2D COSY) */}
                  {panelRects.map((rect) => {
                    if (rect.kind === 'zoom') {
                      const bx = rect.x0 + 14;
                      const by = rect.y0 + 18;
                      const bw = rect.w - 20;
                      const bh = rect.h - 36;
                      const zZeroY = by + bh * 0.52;

                      let localMax = 0.05;
                      for (let i = 0; i < processed.ppm.length; i++) {
                        const p = processed.ppm[i];
                        if (p <= zMax && p >= zMin) {
                          const mag = isDept ? Math.abs(processed.intensity[i]) : processed.intensity[i];
                          if (mag > localMax) localMax = mag;
                        }
                      }
                      const zPts: string[] = [];
                      for (let i = 0; i < processed.ppm.length; i++) {
                        const p = processed.ppm[i];
                        if (p <= zMax && p >= zMin) {
                          const px = bx + ((zMax - p) / (zMax - zMin)) * bw;
                          const normV = processed.intensity[i] / localMax;
                          const py = isDept
                            ? zZeroY - Math.max(-1.05, Math.min(1.05, normV)) * (bh * 0.42)
                            : by + bh - Math.max(-0.06, normV) * (bh - 14);
                          zPts.push(`${px.toFixed(1)},${py.toFixed(1)}`);
                        }
                      }
                      const zoomSubDefault = focusedMult
                        ? view === '13c'
                          ? `δ ${focusedMult.centerPpm.toFixed(1)} ppm${focusedMult.deptPhase ? ` (${focusedMult.deptPhase === 'down' ? 'CH₂ −' : 'CH/CH₃ +'})` : ' (decoupled)'}${focusedMult.assignment ? ` · ${focusedMult.assignment}` : ''}`
                          : `δ ${focusedMult.centerPpm.toFixed(2)} (${focusedMult.pattern}${focusedMult.jHz.length ? `, J=${focusedMult.jHz.join(',')} Hz` : ''}, ${focusedMult.protons}H${focusedMult.assignment ? `, ${focusedMult.assignment}` : ''})`
                        : 'Expansion';

                      return (
                        <g key="zoom">
                          <text data-panel-label="true" x={rect.x0} y={rect.y0 + 8} fontSize={J.panelLabelPt} fontWeight="bold" fill={C.charcoal}>
                            {formatPanelLabel(rect.panelIdx, J)}
                          </text>
                          <text
                            x={rect.x0 + 11}
                            y={rect.y0 + 8}
                            fontSize={J.annotationPt}
                            fill={C.muted}
                            {...labels.bindSvgText('nmr_p1', 'Expansion Subtitle', zoomSubDefault)}
                          >
                            {labels.get('nmr_p1', zoomSubDefault)}
                          </text>

                          {isDept && (
                            <line x1={bx} y1={zZeroY} x2={bx + bw} y2={zZeroY} stroke={C.grid} strokeWidth={0.55} strokeDasharray="2,2" />
                          )}
                          <polyline
                            points={zPts.join(' ')}
                            fill="none"
                            stroke={focusedMult?.deptPhase === 'down' ? C.red : C.navy}
                            strokeWidth={Math.max(0.85, 1.0 * config.lineScale)}
                          />

                          {/* J-coupling bracket in 1H mode */}
                          {view === '1h' && focusedMult && focusedMult.peakPpms.length >= 2 && (() => {
                            const p0 = focusedMult.peakPpms[0];
                            const p1 = focusedMult.peakPpms[1];
                            const x0 = bx + ((zMax - p0) / (zMax - zMin)) * bw;
                            const x1 = bx + ((zMax - p1) / (zMax - zMin)) * bw;
                            return (
                              <g>
                                <line x1={x0} y1={by + 9} x2={x1} y2={by + 9} stroke={C.red} strokeWidth={0.85} />
                                <line x1={x0} y1={by + 7} x2={x0} y2={by + 12} stroke={C.red} strokeWidth={0.75} />
                                <line x1={x1} y1={by + 7} x2={x1} y2={by + 12} stroke={C.red} strokeWidth={0.75} />
                                <text x={(x0 + x1) / 2} y={by + 5} textAnchor="middle" fontSize={5.5} fontWeight="bold" fill={C.red}>
                                  J = {focusedMult.jHz[0]?.toFixed(1)} Hz
                                </text>
                              </g>
                            );
                          })()}

                          <line x1={bx} y1={by + bh} x2={bx + bw} y2={by + bh} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
                          {[zMax, zoomCenter, zMin].map((p, k) => (
                            <text key={k} x={bx + ((zMax - p) / (zMax - zMin)) * bw} y={by + bh + 8.5} textAnchor="middle" fontSize={J.tickLabelPt} fill={C.charcoal}>
                              {p.toFixed(view === '13c' ? 1 : 2)}
                            </text>
                          ))}
                          <text
                            x={bx + bw / 2}
                            y={by + bh + 16.5}
                            textAnchor="middle"
                            fontSize={J.axisTitlePt}
                            fill={C.charcoal}
                            {...labels.bindSvgText('nmr_zx', 'Expansion X-Axis', 'Expanded δ (ppm)')}
                          >
                            {labels.get('nmr_zx', 'Expanded δ (ppm)')}
                          </text>
                        </g>
                      );
                    }

                    if (rect.kind === 'struct' && structure) {
                      return (
                        <g key="struct">
                          <text data-panel-label="true" x={rect.x0} y={rect.y0 + 8} fontSize={J.panelLabelPt} fontWeight="bold" fill={C.charcoal}>
                            {formatPanelLabel(rect.panelIdx, J)}
                          </text>
                          <text
                            x={rect.x0 + 11}
                            y={rect.y0 + 8}
                            fontSize={J.annotationPt}
                            fill={C.muted}
                            {...labels.bindSvgText('nmr_p_struct', 'Structure Subtitle', '2D structure & assignments')}
                          >
                            {labels.get('nmr_p_struct', '2D structure & assignments')}
                          </text>
                          <StructureVectorPanel
                            structure={structure}
                            x={rect.x0 + 2}
                            y={rect.y0 + 13}
                            w={rect.w - 4}
                            h={rect.h - 14}
                            config={config}
                            groups={activeGroups}
                            assignments={activeAssignments}
                            selectedPeakId={focusedMult?.id}
                            onClickGroup={handleAssignGroupToSelected}
                          />
                        </g>
                      );
                    }

                    // Mini 2D COSY marching-squares panel inside 1H view
                    const cx = rect.x0 + 20;
                    const cy = rect.y0 + 18;
                    const cw = rect.w - 26;
                    const ch = rect.h - 34;
                    const cMax = miniCosySpec.f2Ppm[0] ?? 8.5;
                    const cMin = miniCosySpec.f2Ppm[miniCosySpec.cols - 1] ?? 0;
                    const cTicks = buildPpmTicks(cMin, cMax, 4);

                    return (
                      <g key="cosy-mini">
                        <text data-panel-label="true" x={rect.x0} y={rect.y0 + 8} fontSize={J.panelLabelPt} fontWeight="bold" fill={C.charcoal}>
                          {formatPanelLabel(rect.panelIdx, J)}
                        </text>
                        <text
                          x={rect.x0 + 11}
                          y={rect.y0 + 8}
                          fontSize={J.annotationPt}
                          fill={C.muted}
                          {...labels.bindSvgText('nmr_p2', 'COSY Subtitle', `2D COSY${miniCosySpec.simulated ? ' (simulated demo)' : ''}`)}
                        >
                          {labels.get('nmr_p2', `2D COSY${miniCosySpec.simulated ? ' (simulated demo)' : ''}`)}
                        </text>

                        {/* Diagonal */}
                        <line x1={cx} y1={cy} x2={cx + cw} y2={cy + ch} stroke={C.grid} strokeWidth={0.55} strokeDasharray="2,2" />

                        {/* Real Marching-Squares Contours */}
                        {miniCosyContours.map((lvl) => (
                          <path
                            key={`mc-${lvl.sign}-${lvl.levelIdx}`}
                            d={polylinesToPathD(lvl.polylines, cx, cy, cw, ch)}
                            fill="none"
                            stroke={lvl.sign > 0 ? (lvl.levelIdx >= 2 ? C.navy : C.blue) : C.red}
                            strokeWidth={0.5 + lvl.levelIdx * 0.08}
                            strokeOpacity={0.55 + lvl.levelIdx * 0.1}
                          />
                        ))}

                        <rect x={cx} y={cy} width={cw} height={ch} fill="none" stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
                        {cTicks.map((t) => {
                          const frac = (cMax - t) / Math.max(0.1, cMax - cMin);
                          return (
                            <g key={t}>
                              <text x={cx + frac * cw} y={cy + ch + 7.5} textAnchor="middle" fontSize={5.0} fill={C.charcoal}>
                                {t}
                              </text>
                              <text x={cx - 3} y={cy + frac * ch + 1.5} textAnchor="end" fontSize={5.0} fill={C.charcoal}>
                                {t}
                              </text>
                            </g>
                          );
                        })}
                        <text x={cx + cw / 2} y={cy + ch + 14.5} textAnchor="middle" fontSize={J.tickLabelPt} fill={C.charcoal}>
                          F2 (ppm)
                        </text>
                      </g>
                    );
                  })}
                </>
              );
            })()}

          {/* ════════════════════════════════════════════════════════════════ */}
          {/* VIEW 3: DEDICATED 2D NMR (COSY / HSQC) WITH 1D F1/F2 PROJECTIONS */}
          {/* ════════════════════════════════════════════════════════════════ */}
          {view === '2d' &&
            (() => {
              const leftW = wide ? (W - pad * 2 - gap) * 0.62 : W - pad * 2;
              const rightX = wide ? pad + leftW + gap : pad;
              const rightW = wide ? W - rightX - pad : W - pad * 2;

              const projF1W = 24;
              const projF2H = 22;
              const mapX0 = pad + projF1W + 18;
              const mapY0 = pad + 18 + projF2H + 4;
              const mapW = Math.max(80, leftW - projF1W - 24);
              const mapH = Math.max(80, (wide ? H : H * 0.56) - mapY0 - 26);

              const f2Hi = activeSpec2D.f2Ppm[0] ?? 9;
              const f2Lo = activeSpec2D.f2Ppm[activeSpec2D.cols - 1] ?? 0;
              const f1Hi = activeSpec2D.f1Ppm[0] ?? 9;
              const f1Lo = activeSpec2D.f1Ppm[activeSpec2D.rows - 1] ?? 0;
              const f2Span = Math.max(0.1, f2Hi - f2Lo);
              const f1Span = Math.max(0.1, f1Hi - f1Lo);

              // Top F2 1D projection polyline
              const f2MaxAbs = Math.max(1e-6, ...Array.from(activeSpec2D.f2Proj, Math.abs));
              const f2ProjPts = Array.from(activeSpec2D.f2Proj, (v, c) => {
                const px = mapX0 + (c / Math.max(1, activeSpec2D.cols - 1)) * mapW;
                const py = mapY0 - 4 - (Math.abs(v) / f2MaxAbs) * (projF2H - 3);
                return `${px.toFixed(1)},${py.toFixed(1)}`;
              }).join(' ');

              // Left F1 1D projection polyline (projected leftward from mapX0 - 4)
              const f1MaxAbs = Math.max(1e-6, ...Array.from(activeSpec2D.f1Proj, Math.abs));
              const f1ProjPts = Array.from(activeSpec2D.f1Proj, (v, r) => {
                const px = mapX0 - 4 - (Math.abs(v) / f1MaxAbs) * (projF1W - 3);
                const py = mapY0 + (r / Math.max(1, activeSpec2D.rows - 1)) * mapH;
                return `${px.toFixed(1)},${py.toFixed(1)}`;
              }).join(' ');

              const f2Ticks = buildPpmTicks(f2Lo, f2Hi, 7);
              const f1Ticks = buildPpmTicks(f1Lo, f1Hi, 7);

              const p1Y0 = wide ? pad : mapY0 + mapH + 30;
              const p1H = wide ? H - pad * 2 : H - p1Y0 - pad;
              const hasNeg = contours2D.some((l) => l.sign < 0);

              return (
                <>
                  {/* PANEL a: 2D Contour Plot + F1/F2 Projections */}
                  <g>
                    <text data-panel-label="true" x={pad} y={pad + 8} fontSize={J.panelLabelPt} fontWeight="bold" fill={C.charcoal}>
                      {formatPanelLabel(0, J)}
                    </text>
                    <text
                      x={pad + 11}
                      y={pad + 8}
                      fontSize={J.annotationPt}
                      fill={C.muted}
                      {...labels.bindSvgText('nmr2d_p0', '2D Contour Subtitle', default2DSubtitle)}
                    >
                      {labels.get('nmr2d_p0', default2DSubtitle)}
                    </text>

                    {/* Top 1D F2 Edge Projection */}
                    <polyline points={f2ProjPts} fill="none" stroke={C.charcoal} strokeWidth={0.7} />
                    <line x1={mapX0} y1={mapY0 - 4} x2={mapX0 + mapW} y2={mapY0 - 4} stroke={C.grid} strokeWidth={0.45} />

                    {/* Left 1D F1 Edge Projection */}
                    <polyline points={f1ProjPts} fill="none" stroke={C.charcoal} strokeWidth={0.7} />
                    <line x1={mapX0 - 4} y1={mapY0} x2={mapX0 - 4} y2={mapY0 + mapH} stroke={C.grid} strokeWidth={0.45} />

                    {/* COSY Diagonal Reference Line */}
                    {activeSpec2D.experiment === 'COSY' && (
                      <line x1={mapX0} y1={mapY0} x2={mapX0 + mapW} y2={mapY0 + mapH} stroke={C.grid} strokeWidth={0.6} strokeDasharray="2.5,2" />
                    )}

                    {/* Real Marching-Squares Multi-Level Contours (Positive & Negative Colors) */}
                    {contours2D.map((lvl) => (
                      <path
                        key={`c2d-${lvl.sign}-${lvl.levelIdx}`}
                        d={polylinesToPathD(lvl.polylines, mapX0, mapY0, mapW, mapH)}
                        fill="none"
                        stroke={lvl.sign > 0 ? (lvl.levelIdx >= 2 ? C.navy : C.blue) : C.red}
                        strokeWidth={0.48 + lvl.levelIdx * 0.09}
                        strokeOpacity={0.55 + Math.min(0.45, lvl.levelIdx * 0.1)}
                      />
                    ))}

                    {/* Compact Contour Polarity Legend inside upper-right corner */}
                    <g transform={`translate(${mapX0 + mapW - (hasNeg ? 88 : 48)}, ${mapY0 + 8})`}>
                      <line x1={0} y1={0} x2={8} y2={0} stroke={C.navy} strokeWidth={1.1} />
                      <text
                        x={11}
                        y={2}
                        fontSize={5.0}
                        fill={C.navy}
                        {...labels.bindSvgText('nmr2d_leg_pos', 'Positive Contour Legend', activeSpec2D.experiment === 'HSQC' ? '+ CH/CH₃' : '+ Peak')}
                      >
                        {labels.get('nmr2d_leg_pos', activeSpec2D.experiment === 'HSQC' ? '+ CH/CH₃' : '+ Peak')}
                      </text>
                      {hasNeg && (
                        <>
                          <line x1={50} y1={0} x2={58} y2={0} stroke={C.red} strokeWidth={1.1} />
                          <text
                            x={61}
                            y={2}
                            fontSize={5.0}
                            fill={C.red}
                            {...labels.bindSvgText('nmr2d_leg_neg', 'Negative Contour Legend', activeSpec2D.experiment === 'HSQC' ? '− CH₂' : '− Peak')}
                          >
                            {labels.get('nmr2d_leg_neg', activeSpec2D.experiment === 'HSQC' ? '− CH₂' : '− Peak')}
                          </text>
                        </>
                      )}
                    </g>

                    {/* 2D Frame & Axes */}
                    <rect x={mapX0} y={mapY0} width={mapW} height={mapH} fill="none" stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
                    {f2Ticks.map((t) => {
                      const px = mapX0 + ((f2Hi - t) / f2Span) * mapW;
                      return (
                        <g key={`f2-${t}`}>
                          <line x1={px} y1={mapY0 + mapH} x2={px} y2={mapY0 + mapH + 2.2} stroke={C.charcoal} strokeWidth={0.5} />
                          <text x={px} y={mapY0 + mapH + 8.5} textAnchor="middle" fontSize={J.tickLabelPt} fill={C.charcoal}>
                            {t}
                          </text>
                        </g>
                      );
                    })}
                    {f1Ticks.map((t) => {
                      const py = mapY0 + ((f1Hi - t) / f1Span) * mapH;
                      return (
                        <g key={`f1-${t}`}>
                          <line x1={mapX0 + mapW} y1={py} x2={mapX0 + mapW + 2.2} y2={py} stroke={C.charcoal} strokeWidth={0.5} />
                          <text x={mapX0 + mapW + 4} y={py + 1.8} textAnchor="start" fontSize={5.0} fill={C.charcoal}>
                            {t}
                          </text>
                        </g>
                      );
                    })}
                    <text
                      x={mapX0 + mapW / 2}
                      y={mapY0 + mapH + 17}
                      textAnchor="middle"
                      fontSize={J.axisTitlePt}
                      fill={C.charcoal}
                      {...labels.bindSvgText('nmr2d_f2', 'F2 Axis Title', `F2 (${activeSpec2D.f2Nucleus}) δ (ppm)`)}
                    >
                      {labels.get('nmr2d_f2', `F2 (${activeSpec2D.f2Nucleus}) δ (ppm)`)}
                    </text>
                    <text
                      x={pad + 6}
                      y={mapY0 + mapH / 2}
                      textAnchor="middle"
                      fontSize={J.axisTitlePt}
                      fill={C.charcoal}
                      transform={`rotate(-90 ${pad + 6} ${mapY0 + mapH / 2})`}
                      {...labels.bindSvgText('nmr2d_f1', 'F1 Axis Title', `F1 (${activeSpec2D.f1Nucleus}) δ (ppm)`)}
                    >
                      {labels.get('nmr2d_f1', `F1 (${activeSpec2D.f1Nucleus}) δ (ppm)`)}
                    </text>
                  </g>

                  {/* PANEL b: 2D Structure & Key Cross-Peak Correlations */}
                  <g>
                    <text data-panel-label="true" x={rightX} y={p1Y0 + 8} fontSize={J.panelLabelPt} fontWeight="bold" fill={C.charcoal}>
                      {formatPanelLabel(1, J)}
                    </text>
                    <text
                      x={rightX + 11}
                      y={p1Y0 + 8}
                      fontSize={J.annotationPt}
                      fill={C.muted}
                      {...labels.bindSvgText('nmr2d_p1', '2D Structure Subtitle', 'Structure & correlation summary')}
                    >
                      {labels.get('nmr2d_p1', 'Structure & correlation summary')}
                    </text>

                    {structure && (
                      <StructureVectorPanel
                        structure={structure}
                        x={rightX + 2}
                        y={p1Y0 + 14}
                        w={rightW - 4}
                        h={Math.min(110 * hs, p1H * 0.56)}
                        config={config}
                        showShiftHint={false}
                      />
                    )}

                    {/* Cross-peak correlation table */}
                    {activeSpec2D.crossPeaks.length > 0 && (() => {
                      const tableY = p1Y0 + 18 + (structure ? Math.min(110 * hs, p1H * 0.56) : 0);
                      const maxRows = Math.max(2, Math.floor((p1Y0 + p1H - tableY - 12) / 9.5));
                      const rows = activeSpec2D.crossPeaks.slice(0, maxRows);
                      return (
                        <g>
                          <line x1={rightX + 4} y1={tableY} x2={rightX + rightW - 4} y2={tableY} stroke={C.charcoal} strokeWidth={0.55} />
                          <text x={rightX + 6} y={tableY + 7.5} fontSize={5.2} fontWeight="bold" fill={C.charcoal}>Correlation</text>
                          <text x={rightX + rightW * 0.62} y={tableY + 7.5} textAnchor="end" fontSize={5.2} fontWeight="bold" fill={C.charcoal}>F2</text>
                          <text x={rightX + rightW - 6} y={tableY + 7.5} textAnchor="end" fontSize={5.2} fontWeight="bold" fill={C.charcoal}>F1</text>
                          <line x1={rightX + 4} y1={tableY + 10} x2={rightX + rightW - 4} y2={tableY + 10} stroke={C.grid} strokeWidth={0.5} />
                          {rows.map((cp, i) => {
                            const ry = tableY + 18 + i * 9;
                            return (
                              <g key={i}>
                                <text x={rightX + 6} y={ry} fontSize={5.0} fill={cp.sign < 0 ? C.red : C.navy}>
                                  {cp.label}
                                </text>
                                <text x={rightX + rightW * 0.62} y={ry} textAnchor="end" fontSize={5.0} fill={C.charcoal}>
                                  {cp.f2Ppm.toFixed(2)}
                                </text>
                                <text x={rightX + rightW - 6} y={ry} textAnchor="end" fontSize={5.0} fill={C.charcoal}>
                                  {activeSpec2D.f1Nucleus === '13C' ? cp.f1Ppm.toFixed(1) : cp.f1Ppm.toFixed(2)}
                                </text>
                              </g>
                            );
                          })}
                        </g>
                      );
                    })()}
                  </g>
                </>
              );
            })()}

          {/* ════════════════════════════════════════════════════════════════ */}
          {/* VIEW 4: LC-MS (TIC/BPC + XIC, CLICKABLE RT, MS1, ADDUCT TABLE)   */}
          {/* ════════════════════════════════════════════════════════════════ */}
          {view === 'lcms' &&
            (() => {
              const chromH = Math.round(98 * hs);
              const cx = pad + 26;
              const cy = pad + 18;
              const cw = W - pad * 2 - 32;
              const ch = chromH - 32;

              const minRt = activeLcMs.rtMin[0] ?? 0;
              const maxRt = Math.max(minRt + 0.1, activeLcMs.rtMin[activeLcMs.rtMin.length - 1] ?? 10);
              const maxChromI = Math.max(1e-6, ...Array.from(activeLcMs.tic), ...Array.from(xicResult.intensity));
              const mapRtX = (rt: number) => cx + ((rt - minRt) / (maxRt - minRt)) * cw;
              const mapChromY = (v: number) => cy + ch - (Math.max(0, v) / maxChromI) * (ch - 8);

              const ticPts = Array.from(activeLcMs.rtMin, (rt, i) => `${mapRtX(rt).toFixed(1)},${mapChromY(activeLcMs.tic[i]).toFixed(1)}`).join(' ');
              const bpcPts = showBpc
                ? Array.from(activeLcMs.rtMin, (rt, i) => `${mapRtX(rt).toFixed(1)},${mapChromY(activeLcMs.bpc[i]).toFixed(1)}`).join(' ')
                : '';
              const xicPts = Array.from(xicResult.rtMin, (rt, i) => `${mapRtX(rt).toFixed(1)},${mapChromY(xicResult.intensity[i]).toFixed(1)}`).join(' ');

              const selRt = currentScan?.rtMin ?? 0;
              const selX = mapRtX(selRt);

              // Bottom row: Panel b (Mass Spectrum at selected RT) + Panel c (Structure & Adduct Table)
              const botY0 = pad + chromH + 14;
              const bW = wide ? (W - pad * 2 - gap) * 0.56 : W - pad * 2;
              const bH = wide ? H - botY0 - pad : Math.round(112 * hs);
              const msX = pad + 26;
              const msY = botY0 + 18;
              const msW = bW - 32;
              const msH = bH - 36;

              const cX0 = wide ? pad + bW + gap : pad;
              const cY0 = wide ? botY0 : botY0 + bH + 12;
              const cW = wide ? W - cX0 - pad : W - pad * 2;
              const cH = H - cY0 - pad;

              // Mass spectrum peaks & matched adduct highlights
              const scanMz = currentScan ? Array.from(currentScan.mz) : [];
              const scanInt = currentScan ? Array.from(currentScan.intensity) : [];
              const minMz = scanMz.length ? Math.max(50, Math.floor(Math.min(...scanMz) / 25) * 25 - 15) : 50;
              const maxMz = scanMz.length ? Math.ceil(Math.max(...scanMz) / 25) * 25 + 25 : 400;
              const maxMsI = Math.max(1e-6, ...scanInt);
              const mapMzX = (m: number) => msX + ((m - minMz) / Math.max(1, maxMz - minMz)) * msW;
              const mapMsY = (v: number) => msY + msH - (Math.max(0, v) / maxMsI) * (msH - 14);

              // Pick top non-overlapping peaks to label on MS1
              const matchedByMz = new Map<number, string>();
              for (const am of adductMatches) {
                if (am.matched && am.observedMz !== null) {
                  matchedByMz.set(
                    Number(am.observedMz.toFixed(2)),
                    `${am.adduct.name} (${am.ppmError !== null && am.ppmError >= 0 ? '+' : ''}${am.ppmError?.toFixed(1)} ppm)`,
                  );
                }
              }

              const labeledPeaks = scanMz
                .map((m, i) => ({ m, iv: scanInt[i], rel: scanInt[i] / maxMsI }))
                .filter((p) => p.rel >= 0.08 || matchedByMz.has(Number(p.m.toFixed(2))))
                .sort((a, b) => b.iv - a.iv)
                .slice(0, 7)
                .sort((a, b) => a.m - b.m);

              const handleChromClick = (e: React.MouseEvent<SVGRectElement>) => {
                const svgEl = svgRef.current;
                if (!svgEl) return;
                const pt = svgEl.createSVGPoint();
                pt.x = e.clientX;
                pt.y = e.clientY;
                const ctm = e.currentTarget.getScreenCTM();
                if (!ctm) return;
                const local = pt.matrixTransform(ctm.inverse());
                const frac = Math.max(0, Math.min(1, (local.x - cx) / cw));
                const targetRt = minRt + frac * (maxRt - minRt);
                let bestIdx = 0;
                let bestDist = Infinity;
                for (let i = 0; i < activeLcMs.rtMin.length; i++) {
                  const d = Math.abs(activeLcMs.rtMin[i] - targetRt);
                  if (d < bestDist) {
                    bestDist = d;
                    bestIdx = i;
                  }
                }
                setSelectedScanIdx(bestIdx);
              };

              return (
                <>
                  {/* PANEL a: LC-MS Chromatogram (TIC / BPC / XIC) with Clickable RT */}
                  <g>
                    <text data-panel-label="true" x={pad} y={pad + 8} fontSize={J.panelLabelPt} fontWeight="bold" fill={C.charcoal}>
                      {formatPanelLabel(0, J)}
                    </text>
                    <text
                      x={pad + 11}
                      y={pad + 8}
                      fontSize={J.annotationPt}
                      fill={C.muted}
                      {...labels.bindSvgText('lcms_p0', 'Chromatogram Subtitle', defaultLcmsChromSubtitle)}
                    >
                      {labels.get('lcms_p0', defaultLcmsChromSubtitle)}
                    </text>

                    {/* Traces */}
                    <polyline points={ticPts} fill="none" stroke={C.charcoal} strokeWidth={0.85 * config.lineScale} />
                    {showBpc && <polyline points={bpcPts} fill="none" stroke={C.blue} strokeWidth={0.85 * config.lineScale} />}
                    <polyline points={xicPts} fill="none" stroke={C.red} strokeWidth={1.05 * config.lineScale} />

                    {/* Selected RT Vertical Cursor */}
                    <line x1={selX} y1={cy} x2={selX} y2={cy + ch} stroke={C.navy} strokeWidth={0.75} strokeDasharray="2.5,2" />
                    <text x={Math.min(cx + cw - 24, Math.max(cx + 24, selX))} y={cy + 6} textAnchor="middle" fontSize={5.2} fontWeight="bold" fill={C.navy}>
                      RT {selRt.toFixed(2)} min
                    </text>

                    {/* Compact Legend */}
                    <g transform={`translate(${cx + cw - 98}, ${cy + 5})`}>
                      <line x1={0} y1={0} x2={8} y2={0} stroke={C.charcoal} strokeWidth={1.1} />
                      <text
                        x={11}
                        y={2}
                        fontSize={J.legendPt}
                        fill={C.charcoal}
                        {...labels.bindSvgText('lcms_leg_tic', 'TIC Legend', 'TIC')}
                      >
                        {labels.get('lcms_leg_tic', 'TIC')}
                      </text>
                      <line x1={32} y1={0} x2={40} y2={0} stroke={C.red} strokeWidth={1.1} />
                      <text
                        x={43}
                        y={2}
                        fontSize={J.legendPt}
                        fill={C.red}
                        {...labels.bindSvgText('lcms_leg_xic', 'XIC Legend', `XIC ${effectiveXicMz.toFixed(2)}`)}
                      >
                        {labels.get('lcms_leg_xic', `XIC ${effectiveXicMz.toFixed(2)}`)}
                      </text>
                    </g>

                    {/* Interactive-only click surface for choosing RT (stripped in export) */}
                    <rect
                      data-ui="true"
                      x={cx}
                      y={cy}
                      width={cw}
                      height={ch}
                      fill="transparent"
                      style={{ cursor: 'crosshair' }}
                      onClick={handleChromClick}
                    >
                      <title>Click anywhere along the chromatogram to inspect the mass spectrum at that retention time</title>
                    </rect>

                    {/* Open L-Axes */}
                    <line x1={cx} y1={cy} x2={cx} y2={cy + ch} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
                    <line x1={cx} y1={cy + ch} x2={cx + cw} y2={cy + ch} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
                    {[0, 0.5, 1].map((f) => (
                      <text key={f} x={cx - 3.5} y={cy + (1 - f) * ch + 1.8} textAnchor="end" fontSize={J.tickLabelPt} fill={C.charcoal}>
                        {Math.round(f * 100)}%
                      </text>
                    ))}
                    {[0, 0.25, 0.5, 0.75, 1].map((f) => {
                      const rt = minRt + f * (maxRt - minRt);
                      const px = mapRtX(rt);
                      return (
                        <g key={f}>
                          <line x1={px} y1={cy + ch} x2={px} y2={cy + ch + 2} stroke={C.charcoal} strokeWidth={0.5} />
                          <text x={px} y={cy + ch + 8.5} textAnchor="middle" fontSize={J.tickLabelPt} fill={C.charcoal}>
                            {rt.toFixed(1)}
                          </text>
                        </g>
                      );
                    })}
                    <text
                      x={cx + cw / 2}
                      y={cy + ch + 16.5}
                      textAnchor="middle"
                      fontSize={J.axisTitlePt}
                      fill={C.charcoal}
                      {...labels.bindSvgText('lcms_rt_x', 'Chromatogram X-Axis', 'Retention Time (min)')}
                    >
                      {labels.get('lcms_rt_x', 'Retention Time (min)')}
                    </text>
                    <text
                      x={pad + 6}
                      y={cy + ch / 2}
                      textAnchor="middle"
                      fontSize={J.axisTitlePt}
                      fill={C.charcoal}
                      transform={`rotate(-90 ${pad + 6} ${cy + ch / 2})`}
                    >
                      Rel. Int.
                    </text>
                  </g>

                  {/* PANEL b: Mass Spectrum at Selected RT */}
                  <g>
                    <text data-panel-label="true" x={pad} y={botY0 + 8} fontSize={J.panelLabelPt} fontWeight="bold" fill={C.charcoal}>
                      {formatPanelLabel(1, J)}
                    </text>
                    <text
                      x={pad + 11}
                      y={botY0 + 8}
                      fontSize={J.annotationPt}
                      fill={C.muted}
                      {...labels.bindSvgText('lcms_p1', 'Mass Spectrum Subtitle', `MS1 spectrum @ RT ${selRt.toFixed(2)} min`)}
                    >
                      {labels.get('lcms_p1', `MS1 spectrum @ RT ${selRt.toFixed(2)} min`)}
                    </text>

                    {activeLcMs.chromatogramOnly || scanMz.length === 0 ? (
                      <text x={msX + msW / 2} y={msY + msH / 2} textAnchor="middle" fontSize={J.annotationPt} fill={C.muted}>
                        Chromatogram-only CSV (no per-scan m/z peaks stored)
                      </text>
                    ) : (
                      <>
                        {scanMz.map((m, i) => {
                          const px = mapMzX(m);
                          const py = mapMsY(scanInt[i]);
                          const isMatched = matchedByMz.has(Number(m.toFixed(2)));
                          return (
                            <line
                              key={i}
                              x1={px}
                              y1={msY + msH}
                              x2={px}
                              y2={py}
                              stroke={isMatched ? C.red : C.navy}
                              strokeWidth={isMatched ? 1.15 : 0.75}
                            />
                          );
                        })}

                        {/* Non-overlapping peak & adduct m/z labels */}
                        {(() => {
                          let lastX = -999;
                          let alt = 0;
                          return labeledPeaks.map((pk, idx) => {
                            const px = mapMzX(pk.m);
                            const py = mapMsY(pk.iv);
                            const tag = matchedByMz.get(Number(pk.m.toFixed(2)));
                            const close = Math.abs(px - lastX) < 28;
                            alt = close ? (alt === 0 ? 1 : 0) : 0;
                            lastX = px;
                            const ly = Math.max(msY + 6, py - 3.5 - alt * 7.5);
                            return (
                              <text
                                key={idx}
                                x={px}
                                y={ly}
                                textAnchor="middle"
                                fontSize={5.0}
                                fontWeight={tag ? 'bold' : 'normal'}
                                fill={tag ? C.red : C.charcoal}
                              >
                                {tag ? `${pk.m.toFixed(2)} ${tag.split(' ')[0]}` : pk.m.toFixed(2)}
                              </text>
                            );
                          });
                        })()}
                      </>
                    )}

                    <line x1={msX} y1={msY} x2={msX} y2={msY + msH} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
                    <line x1={msX} y1={msY + msH} x2={msX + msW} y2={msY + msH} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
                    {[0, 0.5, 1].map((f) => (
                      <text key={f} x={msX - 3.5} y={msY + (1 - f) * msH + 1.8} textAnchor="end" fontSize={J.tickLabelPt} fill={C.charcoal}>
                        {Math.round(f * 100)}
                      </text>
                    ))}
                    {[0, 0.33, 0.67, 1].map((f) => {
                      const mv = minMz + f * (maxMz - minMz);
                      return (
                        <text key={f} x={mapMzX(mv)} y={msY + msH + 8.5} textAnchor="middle" fontSize={J.tickLabelPt} fill={C.charcoal}>
                          {Math.round(mv)}
                        </text>
                      );
                    })}
                    <text
                      x={msX + msW / 2}
                      y={msY + msH + 16.5}
                      textAnchor="middle"
                      fontSize={J.axisTitlePt}
                      fill={C.charcoal}
                      {...labels.bindSvgText('lcms_ms_x', 'Mass Spectrum X-Axis', 'm/z')}
                    >
                      {labels.get('lcms_ms_x', 'm/z')}
                    </text>
                  </g>

                  {/* PANEL c: Structure & Monoisotopic Adduct Table */}
                  <g>
                    <text data-panel-label="true" x={cX0} y={cY0 + 8} fontSize={J.panelLabelPt} fontWeight="bold" fill={C.charcoal}>
                      {formatPanelLabel(2, J)}
                    </text>
                    <text
                      x={cX0 + 11}
                      y={cY0 + 8}
                      fontSize={J.annotationPt}
                      fill={C.muted}
                      {...labels.bindSvgText('lcms_p2', 'Adduct Panel Subtitle', 'Structure & adduct ppm check')}
                    >
                      {labels.get('lcms_p2', 'Structure & adduct ppm check')}
                    </text>

                    {structure ? (
                      <>
                        <StructureVectorPanel
                          structure={structure}
                          x={cX0 + 2}
                          y={cY0 + 12}
                          w={cW - 4}
                          h={Math.max(40, cH * 0.43)}
                          config={config}
                          showShiftHint={false}
                        />
                        {(() => {
                          const ty = cY0 + 14 + Math.max(40, cH * 0.43);
                          const rows = adductMatches.slice(0, 4); // [M+H]+, [M+Na]+, [M+K]+, [2M+H]+ or swap in [M-H]-
                          const coreRows = [
                            adductMatches.find((m) => m.adduct.name === '[M+H]+'),
                            adductMatches.find((m) => m.adduct.name === '[M+Na]+'),
                            adductMatches.find((m) => m.adduct.name === '[M-H]-'),
                            adductMatches.find((m) => m.adduct.name === '[M+K]+'),
                          ].filter((x): x is NonNullable<typeof x> => Boolean(x));
                          const displayRows = coreRows.length ? coreRows : rows;

                          return (
                            <g>
                              <line x1={cX0 + 4} y1={ty} x2={cX0 + cW - 4} y2={ty} stroke={C.charcoal} strokeWidth={0.55} />
                              <text x={cX0 + 6} y={ty + 7} fontSize={5.0} fontWeight="bold" fill={C.charcoal}>Adduct</text>
                              <text x={cX0 + cW * 0.48} y={ty + 7} textAnchor="end" fontSize={5.0} fontWeight="bold" fill={C.charcoal}>Calc.</text>
                              <text x={cX0 + cW * 0.74} y={ty + 7} textAnchor="end" fontSize={5.0} fontWeight="bold" fill={C.charcoal}>Obs.</text>
                              <text x={cX0 + cW - 5} y={ty + 7} textAnchor="end" fontSize={5.0} fontWeight="bold" fill={C.charcoal}>Δppm</text>
                              <line x1={cX0 + 4} y1={ty + 9.5} x2={cX0 + cW - 4} y2={ty + 9.5} stroke={C.grid} strokeWidth={0.5} />
                              {displayRows.map((m, i) => {
                                const ry = ty + 17 + i * 8.8;
                                return (
                                  <g key={m.adduct.name}>
                                    <text x={cX0 + 6} y={ry} fontSize={5.0} fontWeight={m.matched ? 'bold' : 'normal'} fill={m.matched ? C.teal : C.charcoal}>
                                      {m.adduct.name}
                                    </text>
                                    <text x={cX0 + cW * 0.48} y={ry} textAnchor="end" fontSize={5.0} fill={C.charcoal}>
                                      {m.adduct.mz.toFixed(3)}
                                    </text>
                                    <text x={cX0 + cW * 0.74} y={ry} textAnchor="end" fontSize={5.0} fill={m.matched ? C.charcoal : C.muted}>
                                      {m.observedMz !== null ? m.observedMz.toFixed(3) : '—'}
                                    </text>
                                    <text x={cX0 + cW - 5} y={ry} textAnchor="end" fontSize={5.0} fontWeight={m.matched ? 'bold' : 'normal'} fill={m.matched ? C.teal : C.muted}>
                                      {m.ppmError !== null ? `${m.ppmError >= 0 ? '+' : ''}${m.ppmError.toFixed(1)}` : '—'}
                                    </text>
                                  </g>
                                );
                              })}
                            </g>
                          );
                        })()}
                      </>
                    ) : (
                      <text x={cX0 + cW / 2} y={cY0 + cH / 2} textAnchor="middle" fontSize={J.annotationPt} fill={C.muted}>
                        Enter a SMILES string to calculate adducts
                      </text>
                    )}
                  </g>
                </>
              );
            })()}
        </svg>
      </PublicationFrame>
    </StudioWorkbench>
  );
};
