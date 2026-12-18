import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { AlertTriangle, Check, CheckCircle2, Copy, RotateCcw, Trash2 } from 'lucide-react';
import { FigureConfig, formatPanelLabel, MM_TO_PT, StyleOverrides } from '../../lib/journalPresets';
import { usePersistentState } from '../../lib/projectStore';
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
import {
  AA_THREE_LETTER,
  analyzeTranslation,
  assembleSangerContig,
  CODON_TABLE,
  createDemoPlasmidAndSanger,
  CrisprNuclease,
  designCloningPrimers,
  designCrisprGuides,
  ENZYME_DATABASE,
  FeatureRole,
  gelMigrationY,
  GoldenGateEnzyme,
  NEB_1KB_PLUS_LADDER,
  parseAb1Buffer,
  parseFasta,
  parseFastqMulti,
  parseGenBank,
  parseSnapGeneBuffer,
  PlasmidData,
  PlasmidFeature,
  PREFERRED_CODON_BY_AA,
  ReadingFrame,
  realignSangerTrace,
  RestrictionCut,
  reverseComplement,
  SangerTrace,
  scanAllRestrictionSites,
  scanRestrictionSites,
  virtualDigest,
} from './cloneEngine';
import { generateCloneMapCode } from './codegen';

interface CloneMapStudioProps {
  config: FigureConfig;
  styleState: StyleOverrides;
  onUpdateStyle: (patch: Partial<StyleOverrides>) => void;
  externalFile?: File | null;
}

type StudioView = 'overview' | 'digest' | 'contig' | 'crispr' | 'translate';
type MapViewMode = 'circular' | 'linear';

const PT = (v: number) => Math.max(5.0, Number(v.toFixed(2)));

// ── Geometry & Collision-Free Label Helpers ─────────────────────────────────────────────────

interface PlacedLabel {
  id: string;
  label: string;
  angle: number;
  x1: number;
  y1: number;
  lx: number;
  ly: number;
  side: 'left' | 'right';
  color: string;
  sub?: string;
  bold?: boolean;
}

function resolveLabelCollisions(items: PlacedLabel[], minGapY: number, minY: number, maxY: number): PlacedLabel[] {
  const resolveSide = (sideItems: PlacedLabel[]) => {
    const sorted = [...sideItems].sort((a, b) => a.ly - b.ly);
    for (let pass = 0; pass < 8; pass++) {
      for (let i = 1; i < sorted.length; i++) {
        const diff = sorted[i].ly - sorted[i - 1].ly;
        if (diff < minGapY) {
          const push = (minGapY - diff) / 2;
          sorted[i - 1].ly -= push;
          sorted[i].ly += push;
        }
      }
      for (const it of sorted) {
        it.ly = Math.max(minY, Math.min(maxY, it.ly));
      }
    }
    return sorted;
  };
  return [
    ...resolveSide(items.filter((i) => i.side === 'right')),
    ...resolveSide(items.filter((i) => i.side === 'left')),
  ];
}

interface LinearLabelItem {
  id: string;
  label: string;
  anchorX: number;
  width: number;
  color: string;
  bold?: boolean;
}

interface PlacedLinearLabel extends LinearLabelItem {
  xCenter: number;
  tier: number;
}

/** Greedy collision-free horizontal tier stacker for linear map features & enzyme cuts */
function stackLinearLabels(
  items: LinearLabelItem[],
  minX: number,
  maxX: number,
  maxTiers = 4,
  padX = 4,
): PlacedLinearLabel[] {
  const sorted = [...items].sort((a, b) => a.anchorX - b.anchorX);
  const tierRight = new Array<number>(maxTiers).fill(minX - 10);
  const placed: PlacedLinearLabel[] = [];

  for (const it of sorted) {
    const half = it.width / 2;
    const clampedCenter = Math.max(minX + half, Math.min(maxX - half, it.anchorX));
    let chosenTier = -1;
    let chosenCenter = clampedCenter;

    for (let t = 0; t < maxTiers; t++) {
      const leftEdge = Math.max(clampedCenter - half, tierRight[t] + padX);
      if (leftEdge + it.width <= maxX + 1) {
        chosenTier = t;
        chosenCenter = leftEdge + half;
        tierRight[t] = leftEdge + it.width;
        break;
      }
    }
    if (chosenTier === -1) {
      // Pick tier with smallest right edge
      let bestT = 0;
      for (let t = 1; t < maxTiers; t++) {
        if (tierRight[t] < tierRight[bestT]) bestT = t;
      }
      chosenTier = bestT;
      const leftEdge = Math.min(maxX - it.width, Math.max(minX, tierRight[bestT] + padX));
      chosenCenter = leftEdge + half;
      tierRight[bestT] = leftEdge + it.width;
    }

    placed.push({ ...it, xCenter: chosenCenter, tier: chosenTier });
  }
  return placed;
}

/** Assign overlapping linear features into minimal non-overlapping horizontal tracks */
function assignFeatureTracks(features: PlasmidFeature[]): Map<string, number> {
  const sorted = [...features].sort((a, b) => a.start - b.start);
  const trackEnd: number[] = [];
  const map = new Map<string, number>();
  for (const f of sorted) {
    let t = trackEnd.findIndex((endBp) => endBp < f.start);
    if (t === -1) {
      t = trackEnd.length;
      trackEnd.push(f.end);
    } else {
      trackEnd[t] = f.end;
    }
    map.set(f.id, Math.min(t, 2));
  }
  return map;
}

function describeFeatureArc(
  cx: number,
  cy: number,
  rIn: number,
  rOut: number,
  startAngle: number,
  endAngle: number,
  strand: 1 | -1,
): string {
  const span = Math.max(0.06, endAngle - startAngle);
  const arrowAng = Math.min(0.11, span * 0.35);
  const rMid = (rIn + rOut) / 2;
  const pt = (r: number, a: number) => `${(cx + r * Math.sin(a)).toFixed(2)} ${(cy - r * Math.cos(a)).toFixed(2)}`;

  if (strand === 1) {
    const bodyEnd = endAngle - arrowAng;
    const largeBody = bodyEnd - startAngle > Math.PI ? 1 : 0;
    return [
      `M ${pt(rIn, startAngle)}`,
      `L ${pt(rOut, startAngle)}`,
      `A ${rOut} ${rOut} 0 ${largeBody} 1 ${pt(rOut, bodyEnd)}`,
      `L ${pt(rOut + 2.2, bodyEnd)}`,
      `L ${pt(rMid, endAngle)}`,
      `L ${pt(rIn - 2.2, bodyEnd)}`,
      `L ${pt(rIn, bodyEnd)}`,
      `A ${rIn} ${rIn} 0 ${largeBody} 0 ${pt(rIn, startAngle)}`,
      'Z',
    ].join(' ');
  }

  const bodyStart = startAngle + arrowAng;
  const largeBody = endAngle - bodyStart > Math.PI ? 1 : 0;
  return [
    `M ${pt(rMid, startAngle)}`,
    `L ${pt(rOut + 2.2, bodyStart)}`,
    `L ${pt(rOut, bodyStart)}`,
    `A ${rOut} ${rOut} 0 ${largeBody} 1 ${pt(rOut, endAngle)}`,
    `L ${pt(rIn, endAngle)}`,
    `A ${rIn} ${rIn} 0 ${largeBody} 0 ${pt(rIn, bodyStart)}`,
    `L ${pt(rIn - 2.2, bodyStart)}`,
    `L ${pt(rMid, startAngle)}`,
    'Z',
  ].join(' ');
}

function describeLinearArrow(x1: number, x2: number, yMid: number, halfH: number, strand: 1 | -1): string {
  const w = Math.max(4, x2 - x1);
  const head = Math.min(6, w * 0.38);
  const tipH = halfH + 1.4;
  if (strand === 1) {
    const bx = x2 - head;
    return `${x1.toFixed(1)},${(yMid - halfH).toFixed(1)} ${bx.toFixed(1)},${(yMid - halfH).toFixed(1)} ${bx.toFixed(1)},${(yMid - tipH).toFixed(1)} ${x2.toFixed(1)},${yMid.toFixed(1)} ${bx.toFixed(1)},${(yMid + tipH).toFixed(1)} ${bx.toFixed(1)},${(yMid + halfH).toFixed(1)} ${x1.toFixed(1)},${(yMid + halfH).toFixed(1)}`;
  }
  const bx = x1 + head;
  return `${x1.toFixed(1)},${yMid.toFixed(1)} ${bx.toFixed(1)},${(yMid - tipH).toFixed(1)} ${bx.toFixed(1)},${(yMid - halfH).toFixed(1)} ${x2.toFixed(1)},${(yMid - halfH).toFixed(1)} ${x2.toFixed(1)},${(yMid + halfH).toFixed(1)} ${bx.toFixed(1)},${(yMid + halfH).toFixed(1)} ${bx.toFixed(1)},${(yMid + tipH).toFixed(1)}`;
}

/** Resolve vertical collisions among gel band labels */
function resolveGelLabelYs(ys: number[], minGap: number, minY: number, maxY: number): number[] {
  const indexed = ys.map((y, idx) => ({ y, idx })).sort((a, b) => a.y - b.y);
  for (let pass = 0; pass < 8; pass++) {
    for (let i = 1; i < indexed.length; i++) {
      const diff = indexed[i].y - indexed[i - 1].y;
      if (diff < minGap) {
        const push = (minGap - diff) / 2;
        indexed[i - 1].y -= push;
        indexed[i].y += push;
      }
    }
    for (const item of indexed) {
      item.y = Math.max(minY, Math.min(maxY, item.y));
    }
  }
  const out = new Array<number>(ys.length);
  for (const item of indexed) out[item.idx] = item.y;
  return out;
}

function niceBpStep(length: number): number {
  if (length <= 800) return 200;
  if (length <= 2000) return 500;
  if (length <= 8000) return 1000;
  if (length <= 16000) return 2000;
  return 5000;
}

function fmtBpShort(bp: number): string {
  if (bp >= 1000 && bp % 1000 === 0) return `${bp / 1000} kb`;
  if (bp >= 1000) return `${(bp / 1000).toFixed(1)} kb`;
  return `${bp} bp`;
}

// ── Main Studio Component ───────────────────────────────────────────────────────────────────

export const CloneMapStudio: React.FC<CloneMapStudioProps> = ({
  config,
  styleState,
  onUpdateStyle,
  externalFile,
}) => {
  const svgRef = useRef<SVGSVGElement | null>(null);
  const labels = useFigureLabels('clonemap');
  const demo = useMemo(() => createDemoPlasmidAndSanger(), []);

  // Construct & Sanger state (raw binary/sequences remain in component state, never in projectStore)
  const [plasmid, setPlasmid] = useState<PlasmidData>(demo.plasmid);
  const [sangerReads, setSangerReads] = useState<SangerTrace[]>(demo.sangerReads);
  const [activeReadIdx, setActiveReadIdx] = useState(0);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [copiedKey, setCopiedKey] = useState<string | null>(null);
  const [enzymeFilter, setEnzymeFilter] = useState('');

  // Persistent lightweight settings
  const [viewMode, setViewMode] = usePersistentState<StudioView>('clonemap.viewMode', 'overview');
  const [mapView, setMapView] = usePersistentState<MapViewMode>('clonemap.mapView', 'circular');
  const [showEnzymes, setShowEnzymes] = usePersistentState<boolean>('clonemap.showEnzymes', true);
  const [targetFeatIdx, setTargetFeatIdx] = usePersistentState<number>('clonemap.targetFeatIdx', 1);
  const [primerMode, setPrimerMode] = usePersistentState<'gibson' | 'goldengate' | 'mutagenesis'>('clonemap.primerMode', 'gibson');
  const [ggEnzyme, setGgEnzyme] = usePersistentState<GoldenGateEnzyme>('clonemap.ggEnzyme', 'BsaI');
  const [sdmCodonIdx, setSdmCodonIdx] = usePersistentState<number>('clonemap.sdmCodonIdx', 12);
  const [sdmTargetAa, setSdmTargetAa] = usePersistentState<string>('clonemap.sdmTargetAa', 'C');
  const [selectedEnzymes, setSelectedEnzymes] = usePersistentState<string[]>('clonemap.digestEnzymes', ['EcoRI', 'BamHI', 'HindIII']);
  const [agarosePct, setAgarosePct] = usePersistentState<number>('clonemap.agarosePct', 1.0);
  const [qThreshold, setQThreshold] = usePersistentState<number>('clonemap.qThreshold', 20);
  const [crisprNuclease, setCrisprNuclease] = usePersistentState<CrisprNuclease>('clonemap.crisprNuclease', 'SpCas9');
  const [hidePolyT, setHidePolyT] = usePersistentState<boolean>('clonemap.hidePolyT', false);
  const [selectedGuideIdx, setSelectedGuideIdx] = useState(0);
  const [translationFrame, setTranslationFrame] = usePersistentState<ReadingFrame>('clonemap.translationFrame', 1);
  const [codonWindowStart, setCodonWindowStart] = useState(0);

  // Re-trim & re-align reads whenever Mott Q threshold or plasmid sequence changes
  const alignedReads = useMemo(
    () =>
      sangerReads.map((rd) =>
        rd.qThreshold === qThreshold && rd.raw
          ? rd
          : realignSangerTrace(rd, plasmid.sequence, { qThreshold, circular: plasmid.circular }),
      ),
    [sangerReads, plasmid.sequence, plasmid.circular, qThreshold],
  );

  const activeSanger = alignedReads[Math.min(activeReadIdx, Math.max(0, alignedReads.length - 1))] || demo.sanger;
  const contig = useMemo(() => assembleSangerContig(alignedReads, plasmid.sequence), [alignedReads, plasmid.sequence]);

  const handleFiles = useCallback(
    async (files: File[]) => {
      setUploadError(null);
      let activePlasmid = plasmid;
      const addedReads: SangerTrace[] = [];
      let replacedPlasmid = false;

      for (const f of files) {
        try {
          if (/\.(gbk|gb)$/i.test(f.name)) {
            const parsed = parseGenBank(await f.text(), f.name);
            setPlasmid(parsed);
            activePlasmid = parsed;
            replacedPlasmid = true;
            setTargetFeatIdx(0);
            setMapView(parsed.circular ? 'circular' : 'linear');
          } else if (/\.dna$/i.test(f.name)) {
            const parsed = parseSnapGeneBuffer(await f.arrayBuffer(), f.name);
            setPlasmid(parsed);
            activePlasmid = parsed;
            replacedPlasmid = true;
            setTargetFeatIdx(0);
            setMapView(parsed.circular ? 'circular' : 'linear');
          } else if (/\.(fasta|fa|fna)$/i.test(f.name)) {
            const parsed = parseFasta(await f.text(), f.name);
            setPlasmid(parsed);
            activePlasmid = parsed;
            replacedPlasmid = true;
            setTargetFeatIdx(0);
          } else if (/\.ab1$/i.test(f.name)) {
            const parsed = parseAb1Buffer(await f.arrayBuffer(), f.name, activePlasmid.sequence, {
              qThreshold,
              circular: activePlasmid.circular,
            });
            addedReads.push(parsed);
          } else if (/\.(fastq|fq)$/i.test(f.name)) {
            const parsedList = parseFastqMulti(await f.text(), f.name, activePlasmid.sequence, {
              qThreshold,
              circular: activePlasmid.circular,
            });
            addedReads.push(...parsedList);
          } else {
            throw new Error(`Unsupported file "${f.name}". Use .gbk, .dna, .fasta, .ab1, or .fastq.`);
          }
        } catch (err) {
          setUploadError(err instanceof Error ? err.message : 'Unable to parse sequence file.');
        }
      }

      if (addedReads.length > 0) {
        setSangerReads((prev) => {
          // If only demo reads were loaded before, replace with uploaded contig; otherwise append
          const isAllDemo = prev.every((r) => r.name.startsWith('KRAS_'));
          const next = replacedPlasmid || isAllDemo ? addedReads : [...prev, ...addedReads];
          setActiveReadIdx(next.length - 1);
          return next;
        });
      } else if (replacedPlasmid) {
        // Re-align existing reads against the newly loaded plasmid
        setSangerReads((prev) =>
          prev.map((r) => realignSangerTrace(r, activePlasmid.sequence, { qThreshold, circular: activePlasmid.circular })),
        );
      }
    },
    [plasmid, qThreshold, setMapView, setTargetFeatIdx],
  );

  useEffect(() => {
    if (externalFile) void handleFiles([externalFile]);
  }, [externalFile, handleFiles]);

  const toggleTopology = () => {
    setPlasmid((prev) => {
      const nextCirc = !prev.circular;
      return {
        ...prev,
        circular: nextCirc,
        uniqueSites: scanRestrictionSites(prev.sequence, nextCirc),
      };
    });
  };

  const resetDemo = () => {
    const fresh = createDemoPlasmidAndSanger();
    setPlasmid(fresh.plasmid);
    setSangerReads(fresh.sangerReads);
    setActiveReadIdx(0);
    setTargetFeatIdx(1);
    setSelectedEnzymes(['EcoRI', 'BamHI', 'HindIII']);
    setUploadError(null);
  };

  const selectedFeature: PlasmidFeature =
    plasmid.features[Math.min(targetFeatIdx, Math.max(0, plasmid.features.length - 1))] || {
      id: 'fallback',
      name: 'Insert',
      type: 'CDS',
      role: 'orf' as FeatureRole,
      start: 1,
      end: Math.min(plasmid.length, 600),
      strand: 1 as const,
    };

  // Current WT codon info for SDM selector
  const sdmFeatureCodonInfo = useMemo(() => {
    const seq = plasmid.sequence.toUpperCase();
    const sIdx = Math.max(0, Math.min(seq.length - 3, selectedFeature.start - 1));
    const eIdx = Math.max(sIdx + 3, Math.min(seq.length, selectedFeature.end));
    const totalCodons = Math.max(1, Math.floor((eIdx - sIdx) / 3));
    const clampedIdx = Math.max(1, Math.min(totalCodons, sdmCodonIdx));
    const codonStart =
      selectedFeature.strand === 1 ? sIdx + (clampedIdx - 1) * 3 : Math.max(sIdx, eIdx - clampedIdx * 3);
    const raw = seq.slice(codonStart, codonStart + 3);
    const wtCodon = selectedFeature.strand === 1 ? raw : reverseComplement(raw);
    const wtAa = CODON_TABLE[wtCodon] ?? 'X';
    return { totalCodons, clampedIdx, wtCodon, wtAa };
  }, [plasmid.sequence, selectedFeature, sdmCodonIdx]);

  const sdmTargetCodon = PREFERRED_CODON_BY_AA[sdmTargetAa] || 'TGT';

  const primers = useMemo(
    () =>
      designCloningPrimers(plasmid, selectedFeature, primerMode, {
        goldenGateEnzyme: ggEnzyme,
        sdmCodonIndex: sdmFeatureCodonInfo.clampedIdx,
        sdmTargetCodon,
      }),
    [plasmid, selectedFeature, primerMode, ggEnzyme, sdmFeatureCodonInfo.clampedIdx, sdmTargetCodon],
  );

  // Restriction enzyme counts across the plasmid (all 46 enzymes)
  const enzymeCutCounts = useMemo(() => {
    const counts: Record<string, number> = {};
    for (const e of ENZYME_DATABASE) counts[e.name] = 0;
    const all = scanAllRestrictionSites(plasmid.sequence, plasmid.circular);
    for (const c of all) counts[c.enzyme] = (counts[c.enzyme] || 0) + 1;
    return counts;
  }, [plasmid.sequence, plasmid.circular]);

  const digest = useMemo(
    () => virtualDigest(plasmid.sequence, selectedEnzymes, plasmid.circular),
    [plasmid.sequence, selectedEnzymes, plasmid.circular],
  );

  // CRISPR guides on selected feature
  const rawGuides = useMemo(
    () => designCrisprGuides(plasmid, { start: selectedFeature.start, end: selectedFeature.end }, crisprNuclease),
    [plasmid, selectedFeature, crisprNuclease],
  );
  const crisprGuides = useMemo(
    () => (hidePolyT ? rawGuides.filter((g) => !g.polyTFlag) : rawGuides),
    [rawGuides, hidePolyT],
  );
  const activeGuide = crisprGuides[Math.min(selectedGuideIdx, Math.max(0, crisprGuides.length - 1))] || null;

  // Translation analysis
  const translation = useMemo(
    () => analyzeTranslation(plasmid, selectedFeature, translationFrame),
    [plasmid, selectedFeature, translationFrame],
  );

  useEffect(() => {
    setCodonWindowStart(0);
    setSelectedGuideIdx(0);
  }, [selectedFeature.id, translationFrame, crisprNuclease]);

  // Code export bundle (Biopython + R Biostrings + SI Parameter log)
  const codeExport = useMemo(
    () =>
      generateCloneMapCode({
        plasmid,
        mapView,
        selectedFeature,
        digest,
        agarosePct,
        contig,
        qThreshold,
        crisprNuclease,
        crisprGuides,
        translationFrame,
        translation,
        primerMode,
        goldenGateEnzyme: ggEnzyme,
        primers,
      }),
    [
      plasmid,
      mapView,
      selectedFeature,
      digest,
      agarosePct,
      contig,
      qThreshold,
      crisprNuclease,
      crisprGuides,
      translationFrame,
      translation,
      primerMode,
      ggEnzyme,
      primers,
    ],
  );

  const C = config.colors;
  const J = config.journal;
  const hs = config.heightScale;

  const roleColor = useCallback(
    (role: FeatureRole): string => {
      switch (role) {
        case 'promoter':
          return C.teal;
        case 'orf':
          return C.blue;
        case 'resistance':
          return C.red;
        case 'origin':
          return C.navy;
        case 'tag':
          return C.orange;
        case 'terminator':
          return C.charcoal;
        default:
          return C.muted;
      }
    },
    [C],
  );

  // ── Responsive Print-Point Layout (strictly obeying widthPt, heightScale, and maxHeightMm) ──
  const W = config.widthPt;
  const maxAllowedH = Math.floor(J.maxHeightMm * MM_TO_PT) - 6;
  const twoCol = W >= 360;
  const pad = 12;

  const layout = useMemo(() => {
    const scaleH = (base: number) => Number((base * hs).toFixed(1));
    if (viewMode === 'overview') {
      const mapW = twoCol ? W * 0.49 : W - pad * 2;
      const mapH = scaleH(twoCol ? 228 : 196);
      const rightX = twoCol ? pad + mapW + 10 : pad;
      const rightW = twoCol ? W - rightX - pad : W - pad * 2;
      const sangerY = twoCol ? pad : pad + mapH + 10;
      const sangerH = scaleH(120);
      const primerY = sangerY + sangerH + 10;
      const primerH = scaleH(98);
      const H = Math.min(maxAllowedH, Number((Math.max(pad + mapH, primerY + primerH) + pad).toFixed(2)));
      return { mapW, mapH, rightX, rightW, sangerY, sangerH, primerY, primerH, H };
    }
    if (viewMode === 'digest') {
      const mapW = twoCol ? W * 0.47 : W - pad * 2;
      const mapH = scaleH(twoCol ? 220 : 185);
      const rightX = twoCol ? pad + mapW + 10 : pad;
      const rightW = twoCol ? W - rightX - pad : W - pad * 2;
      const gelY = twoCol ? pad : pad + mapH + 10;
      const gelH = scaleH(twoCol ? 220 : 195);
      const H = Math.min(maxAllowedH, Number((Math.max(pad + mapH, gelY + gelH) + pad).toFixed(2)));
      return { mapW, mapH, rightX, rightW, sangerY: gelY, sangerH: gelH, primerY: 0, primerH: 0, H };
    }
    if (viewMode === 'contig') {
      const topH = scaleH(Math.min(180, 108 + alignedReads.length * 16));
      const botY = pad + topH + 12;
      const botH = scaleH(126);
      const H = Math.min(maxAllowedH, Number((botY + botH + pad).toFixed(2)));
      return { mapW: W - pad * 2, mapH: topH, rightX: pad, rightW: W - pad * 2, sangerY: botY, sangerH: botH, primerY: 0, primerH: 0, H };
    }
    if (viewMode === 'crispr') {
      const topH = scaleH(96);
      const botY = pad + topH + 12;
      const botH = scaleH(158);
      const H = Math.min(maxAllowedH, Number((botY + botH + pad).toFixed(2)));
      return { mapW: W - pad * 2, mapH: topH, rightX: pad, rightW: W - pad * 2, sangerY: botY, sangerH: botH, primerY: 0, primerH: 0, H };
    }
    // translate
    const topH = scaleH(86);
    const botY = pad + topH + 12;
    const botH = scaleH(170);
    const H = Math.min(maxAllowedH, Number((botY + botH + pad).toFixed(2)));
    return { mapW: W - pad * 2, mapH: topH, rightX: pad, rightW: W - pad * 2, sangerY: botY, sangerH: botH, primerY: 0, primerH: 0, H };
  }, [viewMode, W, twoCol, hs, maxAllowedH, alignedReads.length]);

  const { H } = layout;

  // Sanger chromatogram display window (~30 bases centered around first variant)
  const sangerWindow = useMemo(() => {
    const totalBases = activeSanger.bases.length;
    const winLen = Math.min(twoCol ? 32 : 24, totalBases);
    const focus = activeSanger.variants.length > 0 ? activeSanger.variants[0].offset : Math.floor(totalBases / 2);
    const startIdx = Math.max(0, Math.min(Math.max(0, totalBases - winLen), focus - Math.floor(winLen / 2)));
    const endIdx = startIdx + winLen;
    const sampleStart = Math.max(0, (activeSanger.peakLocations[startIdx] ?? startIdx * 10) - 5);
    const sampleEnd = Math.min(
      Math.max(0, activeSanger.traces.A.length - 1),
      (activeSanger.peakLocations[Math.max(0, endIdx - 1)] ?? endIdx * 10) + 5,
    );
    let maxAmp = 1;
    for (const ch of ['A', 'C', 'G', 'T'] as const) {
      for (let i = sampleStart; i <= sampleEnd; i++) {
        if ((activeSanger.traces[ch][i] || 0) > maxAmp) maxAmp = activeSanger.traces[ch][i];
      }
    }
    return { startIdx, endIdx, winLen, sampleStart, sampleEnd, maxAmp };
  }, [activeSanger, twoCol]);

  // ── Publication Methods Text (naming every exact scientific method & approximation) ──
  const methodsText = useMemo(() => {
    const baseDesc = `Construct ${plasmid.name} (${plasmid.length.toLocaleString()} bp, ${plasmid.circular ? 'circular' : 'linear'}, ${plasmid.gcPercent.toFixed(1)}% GC, ${plasmid.features.length} features, ${plasmid.uniqueSites.length} unique cutters from a 46-enzyme NEB panel${plasmid.format === 'snapgene' ? ', imported from binary SnapGene .dna packets 0x00/0x0A' : ''}) was analyzed in PandaLab CloneMap.`;
    if (viewMode === 'digest') {
      const fragList = digest.fragments.map((f) => `${f.sizeBp} bp`).join(', ');
      return `${baseDesc} Virtual restriction digestion with ${digest.enzymes.join(' + ') || 'no enzymes'} (${plasmid.circular ? 'circular' : 'linear'} topology) yielded ${digest.fragments.length} fragment(s): ${fragList}. Band migration was rendered as a simulated ${agarosePct.toFixed(1)}% agarose gel using a log-linear migration model calibrated against the NEB 1 kb Plus DNA Ladder (N3200; 100 bp–10 kb, bright references at 3.0, 1.0, and 0.5 kb).`;
    }
    if (viewMode === 'contig') {
      const varTxt = contig.variants.length
        ? `${contig.variants.length} consensus variant(s) (${contig.variants.map((v) => `${v.label} [${v.supportingReads}/${v.totalDepth} reads, +${v.fwdSupport}/-${v.revSupport}]`).join(', ')})`
        : '0 consensus variants (100% identity)';
      return `${baseDesc} Multi-read Sanger contig assembly (${contig.reads.length} reads: ${contig.fwdReadCount} forward, ${contig.revReadCount} reverse-complement) applied Mott's modified Phred quality trimming (Q ≥ ${qThreshold}) followed by orientation auto-detection and banded Gotoh affine-gap Smith–Waterman local alignment (match +2, mismatch −3, gap open −5, gap extend −2), yielding ${contig.coveredBp} bp coverage (mean ${contig.meanCoverage.toFixed(1)}×, max ${contig.maxCoverage}×) and quality-weighted consensus calling detecting ${varTxt}.`;
    }
    if (viewMode === 'crispr') {
      const top = crisprGuides[0];
      return `${baseDesc} ${crisprNuclease} (${crisprNuclease === 'SpCas9' ? '5′-20nt-NGG-3′' : '5′-TTTV-20nt-3′'}) guide scanning across ${selectedFeature.name} (${selectedFeature.start}–${selectedFeature.end} bp, both strands) identified ${crisprGuides.length} candidate 20-nt spacers.${crisprNuclease === 'SpCas9' ? ' On-target activity was scored using the published Doench et al. (2014) Rule Set 1 logistic regression model (72 mono-/dinucleotide weights and asymmetric GC penalties).' : ' Doench 2014 Rule Set 1 applies to SpCas9 only; Cas12a guides were ranked by GC optimality (40–60%), absence of Pol III poly-T (TTTT) motifs, and plasmid-local specificity.'}${top ? ` Top candidate ${top.spacer} [${top.pam}] cuts at bp ${top.cutBp} (GC ${top.gcPct.toFixed(0)}%${top.doench2014Score !== null ? `, Doench14 = ${(top.doench2014Score * 100).toFixed(1)}` : ''}).` : ''} Off-target mismatch counts reflect plasmid-local scanning only (≤3 mismatches across both strands of the construct) and do not represent genome-wide off-target specificity.`;
    }
    if (viewMode === 'translate') {
      return `${baseDesc} Six-frame translation of ${selectedFeature.name} (bp ${selectedFeature.start}–${selectedFeature.end}, NCBI Standard Genetic Code Table 1) in frame ${translationFrame > 0 ? `+${translationFrame}` : translationFrame} produced a ${translation.aaLength}-aa polypeptide (${translation.stopCount} stop codon(s)) with average molecular weight ${translation.mwKda.toFixed(2)} kDa (IUPAC/ExPASy residue masses) and isoelectric point pI = ${translation.pI.toFixed(2)} (Bjellqvist et al. 1993 pKa set; net charge at pH 7.4 = ${translation.netChargePh74 >= 0 ? '+' : ''}${translation.netChargePh74.toFixed(2)}).`;
    }
    const contigSummary = `${contig.reads.length}-read Sanger contig (Mott Q≥${qThreshold} trim, banded Smith–Waterman, ${contig.variants.length ? contig.variants.slice(0, 3).map((v) => v.label).join(', ') : '100% identity'})`;
    return `${baseDesc} Sequence verification used ${contigSummary}; active trace ${activeSanger.name} (${activeSanger.orientation}, mean Q${activeSanger.meanPhred.toFixed(1)}, CIGAR ${activeSanger.cigar || 'n/a'}). ${primerMode === 'gibson' ? 'Gibson Assembly' : primerMode === 'goldengate' ? `Golden Gate (${ggEnzyme})` : `Site-Directed Mutagenesis (${primers[0]?.sdmSummary ?? ''})`} primers targeting ${selectedFeature.name} were designed with SantaLucia (1998) unified nearest-neighbor Tm (50 mM Na+, 250 nM oligo; anneal Tm = ${primers[0]?.tmAnneal.toFixed(1)} / ${primers[1]?.tmAnneal.toFixed(1)} °C) and screened via simplified heuristic self-dimer/hairpin ΔG37 rules.`;
  }, [
    plasmid,
    viewMode,
    digest,
    agarosePct,
    contig,
    qThreshold,
    crisprNuclease,
    selectedFeature,
    crisprGuides,
    translationFrame,
    translation,
    activeSanger,
    primerMode,
    ggEnzyme,
    primers,
  ]);

  // Context-aware CSV export
  const csvExport = useMemo(() => {
    if (viewMode === 'digest') {
      return {
        headers: ['Fragment', 'Size_bp', 'Start_bp', 'End_bp', 'Left_End', 'Right_End', 'Mass_Pct'],
        rows: digest.fragments.map((f) => [
          f.index,
          f.sizeBp,
          f.startBp,
          f.endBp,
          f.leftEnzyme,
          f.rightEnzyme,
          (f.massFraction * 100).toFixed(1),
        ]),
        filename: `CloneMap_${plasmid.name}_digest.csv`,
      };
    }
    if (viewMode === 'contig') {
      return {
        headers: ['Plasmid_bp', 'Type', 'Ref', 'Alt', 'Supporting_Reads', 'Total_Depth', 'Fwd_Support', 'Rev_Support', 'Mean_Phred', 'Label'],
        rows: contig.variants.map((v) => [
          v.plasmidBp,
          v.type,
          v.refAllele,
          v.altAllele,
          v.supportingReads,
          v.totalDepth,
          v.fwdSupport,
          v.revSupport,
          v.meanQuality.toFixed(1),
          v.label,
        ]),
        filename: `CloneMap_${plasmid.name}_contig_variants.csv`,
      };
    }
    if (viewMode === 'crispr') {
      return {
        headers: ['Rank', 'Nuclease', 'Spacer_20nt', 'PAM', 'Strand', 'Start_bp', 'End_bp', 'Cut_bp', 'GC_Pct', 'PolyT_Flag', 'Doench2014_Score', 'PlasmidOnly_OT_Exact', 'PlasmidOnly_OT_1to3mm'],
        rows: crisprGuides.map((g, i) => [
          i + 1,
          g.nuclease,
          g.spacer,
          g.pam,
          g.strand > 0 ? '+' : '-',
          g.startBp,
          g.endBp,
          g.cutBp,
          g.gcPct.toFixed(1),
          g.polyTFlag ? 'YES' : 'NO',
          g.doench2014Score !== null ? g.doench2014Score.toFixed(4) : 'N/A',
          g.plasmidOffTargetExact,
          g.plasmidOffTargetMm1to3,
        ]),
        filename: `CloneMap_${plasmid.name}_${crisprNuclease}_guides.csv`,
      };
    }
    if (viewMode === 'translate') {
      return {
        headers: ['Codon_Num', 'Plasmid_bp', 'Codon_DNA', 'AA_1Letter', 'AA_3Letter'],
        rows: translation.codons.map((c) => [c.codonNum, c.bpStart, c.dna, c.aa, AA_THREE_LETTER[c.aa] ?? c.aa]),
        filename: `CloneMap_${plasmid.name}_${selectedFeature.name}_frame${translationFrame}.csv`,
      };
    }
    return {
      headers: ['Primer', 'Direction', 'Mode', 'Sequence_5to3', 'Length', 'Anneal_Tm_SL98_C', 'Full_Tm_SL98_C', 'GC_Pct', 'Warnings'],
      rows: primers.map((p) => [
        p.name,
        p.direction,
        p.mode === 'goldengate' ? `goldengate:${p.goldenGateEnzyme}` : p.mode,
        p.fullSeq,
        p.length,
        p.tmAnneal,
        p.tmFull,
        p.gcPct.toFixed(1),
        p.structure.warnings.join('; ') || 'None',
      ]),
      filename: `CloneMap_${plasmid.name}_primers.csv`,
    };
  }, [viewMode, digest, plasmid.name, contig, crisprGuides, crisprNuclease, translation, selectedFeature.name, translationFrame, primers]);

  // Editable figure fields for Style & Legend inspector
  const editableFields: EditableFieldDef[] = useMemo(() => {
    if (viewMode === 'digest') {
      return [
        { key: 'plasmid_name', label: 'Construct Title', group: 'Legend', defaultValue: plasmid.name },
        { key: 'dig_p0', label: 'Panel a Subtitle', group: 'Panels', defaultValue: `${mapView === 'circular' ? 'Circular' : 'Linear'} cut map (${digest.enzymes.join(' + ') || 'none'})` },
        { key: 'dig_p1', label: 'Panel b Subtitle', group: 'Panels', defaultValue: `Simulated ${agarosePct.toFixed(1)}% agarose gel (log-linear) · NEB 1 kb Plus` },
        { key: 'dig_lane_m', label: 'Ladder Lane Label', group: 'Axes', defaultValue: '1kb+' },
        { key: 'dig_lane_d', label: 'Digest Lane Label', group: 'Axes', defaultValue: digest.enzymes.length <= 2 ? digest.enzymes.join('+') || 'Uncut' : `${digest.enzymes.length}-enz` },
      ];
    }
    if (viewMode === 'contig') {
      return [
        { key: 'ctg_p0', label: 'Panel a Subtitle', group: 'Panels', defaultValue: `Multi-read Sanger contig (${contig.reads.length} reads · Mott Q≥${qThreshold} · banded SW)` },
        { key: 'ctg_y', label: 'Coverage Y-Axis', group: 'Axes', defaultValue: 'Depth (×)' },
        { key: 'ctg_p1', label: 'Panel b Subtitle', group: 'Panels', defaultValue: `Active trace: ${activeSanger.name} (${activeSanger.orientation === 'forward' ? 'Fwd +' : 'RevComp −'} · Q${activeSanger.meanPhred.toFixed(0)})` },
        { key: 'sanger_status', label: 'Variant Callout', group: 'Legend', defaultValue: activeSanger.variants.length ? `Variant: ${activeSanger.variants[0].label}` : '100% Match' },
      ];
    }
    if (viewMode === 'crispr') {
      return [
        { key: 'cr_p0', label: 'Panel a Subtitle', group: 'Panels', defaultValue: `${crisprNuclease} (${crisprNuclease === 'SpCas9' ? 'NGG' : 'TTTV'}) PAM landscape — ${selectedFeature.name}` },
        { key: 'cr_p1', label: 'Panel b Subtitle', group: 'Panels', defaultValue: `Top ${crisprNuclease} guides · ${crisprNuclease === 'SpCas9' ? 'Doench 2014 Rule Set 1' : 'GC & specificity'} · Plasmid-only OT` },
        { key: 'cr_x', label: 'Locus X-Axis', group: 'Axes', defaultValue: 'Plasmid coordinate (bp)' },
      ];
    }
    if (viewMode === 'translate') {
      return [
        { key: 'tr_p0', label: 'Panel a Subtitle', group: 'Panels', defaultValue: `Six-frame ORF map — ${selectedFeature.name} (${selectedFeature.start}–${selectedFeature.end} bp)` },
        { key: 'tr_p1', label: 'Panel b Subtitle', group: 'Panels', defaultValue: `Frame ${translationFrame > 0 ? `+${translationFrame}` : translationFrame} translation · ${translation.aaLength} aa · ${translation.mwKda.toFixed(2)} kDa · pI ${translation.pI.toFixed(2)}` },
      ];
    }
    return [
      { key: 'plasmid_name', label: 'Construct Title', group: 'Legend', defaultValue: plasmid.name },
      { key: 'sanger_status', label: 'Variant Callout Label', group: 'Legend', defaultValue: activeSanger.variants.length ? `Variant: ${activeSanger.variants[0].label} (${contig.reads.length} reads)` : '100% Match' },
      { key: 'p0_sub', label: 'Panel a Subtitle', group: 'Panels', defaultValue: `${mapView === 'circular' ? 'Circular' : 'Linear'} construct map (${plasmid.features.length} features, ${plasmid.uniqueSites.length} unique cutters)` },
      { key: 'p1_sub', label: 'Panel b Subtitle', group: 'Panels', defaultValue: `Sanger contig (${contig.reads.length} reads · ${activeSanger.name} · Q${activeSanger.meanPhred.toFixed(0)})` },
      { key: 'p2_sub', label: 'Panel c Subtitle', group: 'Panels', defaultValue: `${primerMode === 'gibson' ? 'Gibson Assembly' : primerMode === 'goldengate' ? `Golden Gate (${ggEnzyme})` : `SDM ${primers[0]?.sdmSummary ?? ''}`} · SantaLucia 1998 Tm` },
    ];
  }, [
    viewMode,
    plasmid.name,
    plasmid.features.length,
    plasmid.uniqueSites.length,
    mapView,
    digest.enzymes,
    agarosePct,
    contig.reads.length,
    qThreshold,
    activeSanger,
    crisprNuclease,
    selectedFeature,
    translationFrame,
    translation.aaLength,
    translation.mwKda,
    translation.pI,
    primerMode,
    ggEnzyme,
    primers,
  ]);

  const copyText = async (key: string, val: string) => {
    try {
      await navigator.clipboard.writeText(val);
      setCopiedKey(key);
      setTimeout(() => setCopiedKey(null), 1500);
    } catch {
      // ignore clipboard restrictions
    }
  };

  const toggleEnzyme = (name: string) => {
    setSelectedEnzymes((prev) => (prev.includes(name) ? prev.filter((e) => e !== name) : [...prev, name]));
  };

  // ── Shared Sub-Renderers for Circular & Linear Maps and Sanger Chromatogram ─────────────

  const renderPlasmidMap = (
    x0: number,
    y0: number,
    boxW: number,
    boxH: number,
    panelIdx: number,
    subKey: string,
    subFallback: string,
    highlightCuts?: RestrictionCut[],
  ) => {
    const bpToAngle = (bp: number) => ((bp % Math.max(1, plasmid.length)) / Math.max(1, plasmid.length)) * Math.PI * 2;

    if (mapView === 'circular') {
      const cx = x0 + boxW / 2;
      const cy = y0 + boxH / 2 + 5;
      const rBase = Math.min(boxW * 0.25, (boxH - 22) * 0.32);
      const rIn = Math.max(14, rBase - 5.2);
      const rOut = rBase + 5.2;

      const rawLabels: PlacedLabel[] = [];
      const rLabel = rOut + 14;
      plasmid.features.slice(0, 12).forEach((f) => {
        const mid = (f.start + f.end) / 2;
        const a = bpToAngle(mid);
        const side = Math.sin(a) >= 0 ? 'right' : 'left';
        rawLabels.push({
          id: f.id,
          label: f.name,
          sub: `${f.end - f.start + 1} bp`,
          angle: a,
          x1: cx + (rOut + 2) * Math.sin(a),
          y1: cy - (rOut + 2) * Math.cos(a),
          lx: side === 'right' ? cx + rLabel + 8 : cx - rLabel - 8,
          ly: cy - (rLabel + 4) * Math.cos(a),
          side,
          color: roleColor(f.role),
          bold: true,
        });
      });

      const cutsToShow = highlightCuts ?? (showEnzymes ? plasmid.uniqueSites.slice(0, 8) : []);
      cutsToShow.slice(0, 10).forEach((cut, idx) => {
        const pos = cut.cutIndex !== undefined ? cut.cutIndex + 1 : cut.position;
        const a = bpToAngle(pos);
        const side = Math.sin(a) >= 0 ? 'right' : 'left';
        rawLabels.push({
          id: `cut-${cut.enzyme}-${idx}`,
          label: `${cut.enzyme} (${pos})`,
          angle: a,
          x1: cx + (rOut + 1.5) * Math.sin(a),
          y1: cy - (rOut + 1.5) * Math.cos(a),
          lx: side === 'right' ? cx + rLabel + 8 : cx - rLabel - 8,
          ly: cy - (rLabel + 4) * Math.cos(a),
          side,
          color: highlightCuts ? C.red : C.muted,
          bold: !!highlightCuts,
        });
      });

      const placed = resolveLabelCollisions(rawLabels, 9.2, y0 + 18, y0 + boxH - 8);
      const kbStep = niceBpStep(plasmid.length);

      return (
        <g>
          <text data-panel-label="true" x={x0} y={y0 + 8} fontSize={J.panelLabelPt} fontWeight="bold" fill={C.charcoal}>
            {formatPanelLabel(panelIdx, J)}
          </text>
          <text
            x={x0 + 11}
            y={y0 + 8}
            fontSize={PT(J.annotationPt)}
            fill={C.muted}
            {...labels.bindSvgText(subKey, `Panel ${formatPanelLabel(panelIdx, J)} Subtitle`, subFallback)}
          >
            {labels.get(subKey, subFallback)}
          </text>

          <circle
            cx={cx}
            cy={cy}
            r={rBase}
            fill="none"
            stroke={C.charcoal}
            strokeWidth={J.axisStrokePt * 1.25}
            strokeDasharray={plasmid.circular ? undefined : '3,2'}
          />

          {/* Scale ticks */}
          {Array.from({ length: Math.floor(plasmid.length / kbStep) }, (_, idx) => {
            const bp = (idx + 1) * kbStep;
            const a = bpToAngle(bp);
            const x1 = cx + (rIn - 1.8) * Math.sin(a);
            const y1 = cy - (rIn - 1.8) * Math.cos(a);
            const x2 = cx + (rIn - 5) * Math.sin(a);
            const y2 = cy - (rIn - 5) * Math.cos(a);
            const tx = cx + (rIn - 10.5) * Math.sin(a);
            const ty = cy - (rIn - 10.5) * Math.cos(a);
            return (
              <g key={bp}>
                <line x1={x1} y1={y1} x2={x2} y2={y2} stroke={C.muted} strokeWidth={0.5} />
                <text x={tx} y={ty + 1.8} textAnchor="middle" fontSize={5} fill={C.muted}>
                  {bp >= 1000 ? `${bp / 1000}k` : bp}
                </text>
              </g>
            );
          })}

          {/* Digest cut ticks on circle */}
          {highlightCuts?.map((cut, idx) => {
            const pos = cut.cutIndex !== undefined ? cut.cutIndex + 1 : cut.position;
            const a = bpToAngle(pos);
            return (
              <line
                key={`ct-${cut.enzyme}-${idx}`}
                x1={cx + (rIn - 4) * Math.sin(a)}
                y1={cy - (rIn - 4) * Math.cos(a)}
                x2={cx + (rOut + 4) * Math.sin(a)}
                y2={cy - (rOut + 4) * Math.cos(a)}
                stroke={C.red}
                strokeWidth={1.1}
              />
            );
          })}

          {/* Feature arcs */}
          {plasmid.features.map((f) => {
            const a1 = bpToAngle(f.start);
            let a2 = bpToAngle(f.end);
            if (a2 <= a1) a2 += Math.PI * 2;
            const isSelected = f.id === selectedFeature.id;
            return (
              <path
                key={f.id}
                d={describeFeatureArc(cx, cy, rIn, rOut, a1, a2, f.strand)}
                fill={roleColor(f.role)}
                fillOpacity={0.88}
                stroke={isSelected ? C.charcoal : '#FFFFFF'}
                strokeWidth={isSelected ? 1.1 : 0.45}
              />
            );
          })}

          {/* Center title */}
          <text
            x={cx}
            y={cy - 3}
            textAnchor="middle"
            fontSize={PT(J.axisTitlePt * 0.95)}
            fontWeight="bold"
            fill={C.charcoal}
            {...labels.bindSvgText('plasmid_name', 'Construct Title', plasmid.name)}
          >
            {labels.get('plasmid_name', plasmid.name)}
          </text>
          <text x={cx} y={cy + 5.5} textAnchor="middle" fontSize={PT(J.tickLabelPt)} fill={C.muted}>
            {plasmid.length.toLocaleString()} bp · {plasmid.gcPercent.toFixed(1)}% GC
          </text>
          <text x={cx} y={cy + 13} textAnchor="middle" fontSize={5} fill={C.muted}>
            {plasmid.circular ? 'Circular' : 'Linear'}
          </text>

          {/* Collision-free radial labels */}
          {placed.map((lbl) => {
            const elbowX = lbl.side === 'right' ? lbl.lx - 5.5 : lbl.lx + 5.5;
            return (
              <g key={lbl.id}>
                <polyline
                  points={`${lbl.x1.toFixed(1)},${lbl.y1.toFixed(1)} ${elbowX.toFixed(1)},${lbl.ly.toFixed(1)} ${lbl.lx.toFixed(1)},${lbl.ly.toFixed(1)}`}
                  fill="none"
                  stroke={lbl.color}
                  strokeWidth={0.5}
                  strokeOpacity={0.75}
                />
                <text
                  x={lbl.side === 'right' ? lbl.lx + 2 : lbl.lx - 2}
                  y={lbl.ly + 1.8}
                  textAnchor={lbl.side === 'right' ? 'start' : 'end'}
                  fontSize={5.2}
                  fontWeight={lbl.bold ? 'bold' : 'normal'}
                  fill={lbl.color}
                  {...labels.bindSvgText(`feat_${lbl.id}`, 'Feature / Cut Label', lbl.label)}
                >
                  {labels.get(`feat_${lbl.id}`, lbl.label)}
                </text>
              </g>
            );
          })}
        </g>
      );
    }

    // ── LINEAR MAP VIEW (directional arrows, unique/digest cutters, bp scale bar, collision-free label stacking) ──
    const lx0 = x0 + 8;
    const lx1 = x0 + boxW - 8;
    const lw = Math.max(40, lx1 - lx0);
    const bpToX = (bp: number) => lx0 + ((Math.max(0, Math.min(plasmid.length, bp)) / Math.max(1, plasmid.length)) * lw);

    const backboneY = y0 + boxH * 0.5;
    const cutsToShow = highlightCuts ?? (showEnzymes ? plasmid.uniqueSites.slice(0, 12) : []);
    const enzymeLabelItems: LinearLabelItem[] = cutsToShow.map((cut, idx) => {
      const pos = cut.cutIndex !== undefined ? cut.cutIndex + 1 : cut.position;
      const txt = `${cut.enzyme} (${pos})`;
      return {
        id: `cut-${cut.enzyme}-${idx}`,
        label: txt,
        anchorX: bpToX(pos),
        width: txt.length * 3.1 + 4,
        color: highlightCuts ? C.red : C.muted,
        bold: !!highlightCuts,
      };
    });
    const stackedEnzymes = stackLinearLabels(enzymeLabelItems, lx0, lx1, 4, 4);
    const maxEnzTier = Math.max(0, ...stackedEnzymes.map((e) => e.tier));
    const enzAvailH = Math.max(12, backboneY - 12 - (y0 + 26));
    const enzTierStep = maxEnzTier > 0 ? Math.min(10.5, enzAvailH / maxEnzTier) : 10.5;

    const featureTracks = assignFeatureTracks(plasmid.features);
    const maxTrack = Math.max(0, ...Array.from(featureTracks.values()));
    const trackSpacing = 11;
    const featBaseY = backboneY;
    const labelZoneTop = featBaseY + (maxTrack + 1) * trackSpacing + 4;

    const featureLabelItems: LinearLabelItem[] = plasmid.features.slice(0, 14).map((f) => {
      const midBp = (f.start + f.end) / 2;
      return {
        id: f.id,
        label: f.name,
        anchorX: bpToX(midBp),
        width: f.name.length * 3.25 + 5,
        color: roleColor(f.role),
        bold: true,
      };
    });
    const stackedFeatures = stackLinearLabels(featureLabelItems, lx0, lx1, 4, 4);
    const maxFeatTier = Math.max(0, ...stackedFeatures.map((f) => f.tier));

    const bpStep = niceBpStep(plasmid.length);
    const rulerY = y0 + boxH - 18;
    const featAvailH = Math.max(10, rulerY - 7 - labelZoneTop);
    const featTierStep = maxFeatTier > 0 ? Math.min(9.5, featAvailH / maxFeatTier) : 9.5;
    const scaleBarBp = bpStep;
    const scaleBarW = Math.max(18, (scaleBarBp / Math.max(1, plasmid.length)) * lw);

    return (
      <g>
        <text data-panel-label="true" x={x0} y={y0 + 8} fontSize={J.panelLabelPt} fontWeight="bold" fill={C.charcoal}>
          {formatPanelLabel(panelIdx, J)}
        </text>
        <text
          x={x0 + 11}
          y={y0 + 8}
          fontSize={PT(J.annotationPt)}
          fill={C.muted}
          {...labels.bindSvgText(subKey, `Panel ${formatPanelLabel(panelIdx, J)} Subtitle`, subFallback)}
        >
          {labels.get(subKey, subFallback)}
        </text>

        {/* Construct title + bp metadata */}
        <text
          x={lx0}
          y={y0 + 18}
          fontSize={PT(J.axisTitlePt * 0.92)}
          fontWeight="bold"
          fill={C.charcoal}
          {...labels.bindSvgText('plasmid_name', 'Construct Title', plasmid.name)}
        >
          {labels.get('plasmid_name', plasmid.name)}
        </text>
        <text x={lx1} y={y0 + 18} textAnchor="end" fontSize={PT(J.tickLabelPt)} fill={C.muted}>
          {plasmid.length.toLocaleString()} bp · {plasmid.gcPercent.toFixed(1)}% GC · {plasmid.circular ? 'Circular (opened at bp 1)' : 'Linear'}
        </text>

        {/* Collision-free restriction enzyme ticks & stacked labels above backbone */}
        {stackedEnzymes.map((en) => {
          const ly = backboneY - 12 - en.tier * enzTierStep;
          const clampedLy = Math.max(y0 + 26, ly);
          return (
            <g key={en.id}>
              <polyline
                points={`${en.anchorX.toFixed(1)},${(backboneY - 4).toFixed(1)} ${en.anchorX.toFixed(1)},${(clampedLy + 3).toFixed(1)} ${en.xCenter.toFixed(1)},${(clampedLy + 1.5).toFixed(1)}`}
                fill="none"
                stroke={en.color}
                strokeWidth={highlightCuts ? 0.75 : 0.45}
                strokeOpacity={0.85}
              />
              <text
                x={en.xCenter}
                y={clampedLy}
                textAnchor="middle"
                fontSize={5.1}
                fontWeight={en.bold ? 'bold' : 'normal'}
                fill={en.color}
                {...labels.bindSvgText(`feat_${en.id}`, 'Cut Site Label', en.label)}
              >
                {labels.get(`feat_${en.id}`, en.label)}
              </text>
            </g>
          );
        })}

        {/* Main dsDNA linear backbone */}
        <line x1={lx0} y1={backboneY} x2={lx1} y2={backboneY} stroke={C.charcoal} strokeWidth={J.axisStrokePt * 1.4} />
        <line x1={lx0} y1={backboneY - 4} x2={lx0} y2={backboneY + 4} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
        <line x1={lx1} y1={backboneY - 4} x2={lx1} y2={backboneY + 4} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />

        {/* Directional feature arrows */}
        {plasmid.features.map((f) => {
          const track = featureTracks.get(f.id) ?? 0;
          const fy = featBaseY + track * trackSpacing;
          const fx1 = bpToX(f.start);
          const fx2 = Math.max(fx1 + 4, bpToX(f.end));
          const isSel = f.id === selectedFeature.id;
          return (
            <polygon
              key={f.id}
              points={describeLinearArrow(fx1, fx2, fy, 4.2, f.strand)}
              fill={roleColor(f.role)}
              fillOpacity={0.88}
              stroke={isSel ? C.charcoal : '#FFFFFF'}
              strokeWidth={isSel ? 1.0 : 0.4}
            />
          );
        })}

        {/* Collision-free stacked feature labels below track */}
        {stackedFeatures.map((fl) => {
          const ly = Math.min(rulerY - 7, labelZoneTop + fl.tier * featTierStep);
          return (
            <g key={fl.id}>
              <polyline
                points={`${fl.anchorX.toFixed(1)},${(featBaseY + 5).toFixed(1)} ${fl.anchorX.toFixed(1)},${(ly - 5).toFixed(1)} ${fl.xCenter.toFixed(1)},${(ly - 4).toFixed(1)}`}
                fill="none"
                stroke={fl.color}
                strokeWidth={0.45}
                strokeOpacity={0.75}
              />
              <text
                x={fl.xCenter}
                y={ly}
                textAnchor="middle"
                fontSize={5.2}
                fontWeight="bold"
                fill={fl.color}
                {...labels.bindSvgText(`feat_${fl.id}`, 'Feature Label', fl.label)}
              >
                {labels.get(`feat_${fl.id}`, fl.label)}
              </text>
            </g>
          );
        })}

        {/* bp coordinate ruler + scale bar */}
        <line x1={lx0} y1={rulerY} x2={lx1} y2={rulerY} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
        {Array.from({ length: Math.floor(plasmid.length / bpStep) + 1 }, (_, i) => {
          const bp = i * bpStep;
          const tx = bpToX(bp);
          return (
            <g key={bp}>
              <line x1={tx} y1={rulerY} x2={tx} y2={rulerY + 2.5} stroke={C.charcoal} strokeWidth={0.5} />
              <text x={tx} y={rulerY + 8.5} textAnchor="middle" fontSize={5} fill={C.charcoal}>
                {bp === 0 ? '1' : bp >= 1000 ? `${bp / 1000}k` : bp}
              </text>
            </g>
          );
        })}
        {/* Explicit physical scale bar */}
        <g>
          <line x1={lx1 - scaleBarW} y1={rulerY + 13} x2={lx1} y2={rulerY + 13} stroke={C.charcoal} strokeWidth={1.1} />
          <line x1={lx1 - scaleBarW} y1={rulerY + 11} x2={lx1 - scaleBarW} y2={rulerY + 15} stroke={C.charcoal} strokeWidth={0.7} />
          <line x1={lx1} y1={rulerY + 11} x2={lx1} y2={rulerY + 15} stroke={C.charcoal} strokeWidth={0.7} />
          <text x={lx1 - scaleBarW - 3} y={rulerY + 15} textAnchor="end" fontSize={5} fill={C.muted}>
            Scale: {fmtBpShort(scaleBarBp)}
          </text>
        </g>
      </g>
    );
  };

  const renderChromatogramPanel = (
    x0: number,
    y0: number,
    boxW: number,
    boxH: number,
    panelIdx: number,
    subKey: string,
    subFallback: string,
  ) => {
    const bx = x0 + 18;
    const by = y0 + 34;
    const bw = Math.max(60, boxW - 24);
    const bh = Math.max(36, boxH - 50);
    const { startIdx, winLen, sampleStart, sampleEnd, maxAmp } = sangerWindow;
    const sampleSpan = Math.max(1, sampleEnd - sampleStart);

    const channelColors: Record<'A' | 'C' | 'G' | 'T', string> = {
      A: C.teal,
      C: C.blue,
      G: C.charcoal,
      T: C.red,
    };

    const statusFallback = activeSanger.variants.length
      ? `Variant: ${activeSanger.variants[0].label}${contig.reads.length > 1 ? ` (${contig.reads.length} reads)` : ''}`
      : '100% Match';

    return (
      <g>
        <text data-panel-label="true" x={x0} y={y0 + 8} fontSize={J.panelLabelPt} fontWeight="bold" fill={C.charcoal}>
          {formatPanelLabel(panelIdx, J)}
        </text>
        <text
          x={x0 + 11}
          y={y0 + 8}
          fontSize={PT(J.annotationPt)}
          fill={C.muted}
          {...labels.bindSvgText(subKey, `Panel ${formatPanelLabel(panelIdx, J)} Subtitle`, subFallback)}
        >
          {labels.get(subKey, subFallback)}
        </text>

        {Array.from({ length: winLen }, (_, k) => {
          const idx = startIdx + k;
          const readBase = activeSanger.bases[idx] || 'N';
          const refBase = activeSanger.referenceSlice[idx] || readBase;
          const qual = activeSanger.qualities[idx] ?? 45;
          const isMismatch = readBase !== refBase;
          const xPos = bx + ((k + 0.5) / Math.max(1, winLen)) * bw;
          const colW = bw / Math.max(1, winLen);

          return (
            <g key={idx}>
              {isMismatch && (
                <rect
                  x={xPos - colW / 2}
                  y={y0 + 14}
                  width={colW}
                  height={bh + 22}
                  fill={C.red}
                  fillOpacity={0.12}
                />
              )}
              {/* Phred quality micro-bar */}
              <rect
                x={xPos - colW * 0.34}
                y={by - 17 + (1 - Math.min(60, qual) / 60) * 6}
                width={colW * 0.68}
                height={(Math.min(60, qual) / 60) * 6}
                fill={isMismatch ? C.red : C.blue}
                fillOpacity={0.55}
              />
              {/* Reference base (Courier) */}
              <text
                className="seq-mono"
                x={xPos}
                y={by - 5}
                textAnchor="middle"
                fontSize={5.2}
                fontFamily={J.sequenceFont}
                fill={C.muted}
              >
                {refBase}
              </text>
              {/* Read base (Courier) */}
              <text
                className="seq-mono"
                x={xPos}
                y={by + 3}
                textAnchor="middle"
                fontSize={5.6}
                fontWeight="bold"
                fontFamily={J.sequenceFont}
                fill={isMismatch ? C.red : channelColors[readBase as 'A' | 'C' | 'G' | 'T'] || C.charcoal}
              >
                {readBase}
              </text>
            </g>
          );
        })}

        <text x={bx - 3} y={by - 5} textAnchor="end" fontSize={5} fill={C.muted}>
          Ref
        </text>
        <text x={bx - 3} y={by + 3} textAnchor="end" fontSize={5} fontWeight="bold" fill={C.charcoal}>
          Seq
        </text>

        {/* 4-channel vector chromatogram polylines */}
        {(['A', 'C', 'G', 'T'] as const).map((base) => {
          const arr = activeSanger.traces[base];
          if (!arr.length) return null;
          const pts: string[] = [];
          for (let sIdx = sampleStart; sIdx <= sampleEnd; sIdx++) {
            const fx = (sIdx - sampleStart) / sampleSpan;
            const fy = Math.min(1, (arr[sIdx] || 0) / maxAmp);
            pts.push(`${(bx + fx * bw).toFixed(1)},${(by + bh - fy * (bh - 8)).toFixed(1)}`);
          }
          return (
            <polyline
              key={base}
              points={pts.join(' ')}
              fill="none"
              stroke={channelColors[base]}
              strokeWidth={J.dataStrokePt * 0.75}
            />
          );
        })}

        <line x1={bx} y1={by + bh} x2={bx + bw} y2={by + bh} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
        <text x={bx} y={by + bh + 9} fontSize={PT(J.tickLabelPt)} fill={C.muted}>
          bp {activeSanger.alignedStartBp + startIdx} · {activeSanger.orientation === 'forward' ? 'Fwd (+)' : 'RevComp (−)'} · {activeSanger.cigar || 'SW'}
        </text>
        <text
          x={bx + bw}
          y={by + bh + 9}
          textAnchor="end"
          fontSize={PT(J.tickLabelPt)}
          fontWeight="bold"
          fill={activeSanger.variants.length ? C.red : C.teal}
          {...labels.bindSvgText('sanger_status', 'Variant Callout', statusFallback)}
        >
          {labels.get('sanger_status', statusFallback)}
        </text>
      </g>
    );
  };

  // ── Inspector Sidebar Controls ────────────────────────────────────────────────────────────

  const filteredEnzymes = useMemo(() => {
    const q = enzymeFilter.trim().toLowerCase();
    return ENZYME_DATABASE.filter(
      (e) => !q || e.name.toLowerCase().includes(q) || e.site.toLowerCase().includes(q),
    ).sort((a, b) => {
      const ca = enzymeCutCounts[a.name] || 0;
      const cb = enzymeCutCounts[b.name] || 0;
      const sa = selectedEnzymes.includes(a.name) ? 1 : 0;
      const sb = selectedEnzymes.includes(b.name) ? 1 : 0;
      if (sa !== sb) return sb - sa;
      if ((ca > 0) !== (cb > 0)) return cb > 0 ? 1 : -1;
      return a.name.localeCompare(b.name);
    });
  }, [enzymeFilter, enzymeCutCounts, selectedEnzymes]);

  const analysisControls = (
    <div>
      <InspectorSection title="CloneMap Workspace">
        <SegmentedControl<StudioView>
          layoutGroup="clone-view-mode"
          fullWidth
          value={viewMode}
          onChange={setViewMode}
          options={[
            { value: 'overview', label: 'Map' },
            { value: 'digest', label: 'Digest' },
            { value: 'contig', label: 'Contig' },
            { value: 'crispr', label: 'CRISPR' },
            { value: 'translate', label: 'ORF' },
          ]}
        />
      </InspectorSection>

      <InspectorSection
        title="Plasmid & Sequencing Files"
        right={
          <button
            type="button"
            onClick={resetDemo}
            title="Reset to demo pLV-CMV-KRAS-eGFP & 3-read contig"
            className="inline-flex items-center gap-1 text-[11px] text-[var(--text-secondary)] hover:text-[var(--text-primary)] cursor-pointer"
          >
            <RotateCcw className="w-3 h-3" />
            <span>Demo</span>
          </button>
        }
      >
        <MagneticDropZone
          compact
          accept=".gbk,.gb,.dna,.fasta,.fa,.fna,.ab1,.fastq,.fq"
          title="Drop GenBank, SnapGene .dna, FASTA, or .ab1"
          subtitle="Multi-file .ab1/.fastq builds a Sanger contig"
          formats={['.gbk', '.dna', '.fasta', '.ab1', '.fastq']}
          onFiles={handleFiles}
          multiple
        />
        {uploadError && (
          <p className="text-[11.5px] text-[var(--status-err)] bg-[var(--status-err-soft)] px-2.5 py-1.5 rounded-[6px] m-0">
            {uploadError}
          </p>
        )}

        {(viewMode === 'overview' || viewMode === 'digest') && (
          <div className="space-y-2 pt-1">
            <div className="flex items-center justify-between gap-2">
              <span className="text-[12px] text-[var(--text-secondary)]">Map projection</span>
              <SegmentedControl<MapViewMode>
                layoutGroup="clone-map-proj"
                value={mapView}
                onChange={setMapView}
                options={[
                  { value: 'circular', label: 'Circular' },
                  { value: 'linear', label: 'Linear' },
                ]}
              />
            </div>
            <div className="flex items-center justify-between gap-2">
              <span className="text-[12px] text-[var(--text-secondary)]">DNA topology</span>
              <button
                type="button"
                onClick={toggleTopology}
                className="text-[11.5px] font-medium px-2.5 py-1 rounded-[6px] bg-[var(--bg-surface)] text-[var(--text-primary)] border border-[var(--border-medium)] cursor-pointer"
              >
                {plasmid.circular ? 'Circular' : 'Linear'}
              </button>
            </div>
            {viewMode === 'overview' && (
              <div className="flex items-center justify-between gap-2">
                <span className="text-[12px] text-[var(--text-secondary)]">Unique restriction cuts</span>
                <button
                  type="button"
                  onClick={() => setShowEnzymes((v) => !v)}
                  className={[
                    'text-[11.5px] font-medium px-2.5 py-1 rounded-[6px] border transition-colors duration-150 cursor-pointer',
                    showEnzymes
                      ? 'bg-[var(--accent)] text-white border-transparent'
                      : 'bg-[var(--bg-surface)] text-[var(--text-secondary)] border-[var(--border-medium)]',
                  ].join(' ')}
                >
                  {showEnzymes ? 'Visible' : 'Hidden'}
                </button>
              </div>
            )}
          </div>
        )}
      </InspectorSection>

      {/* OVERVIEW: CLONING PRIMER DESIGNER */}
      {viewMode === 'overview' && (
        <InspectorSection title="Cloning Primer Designer">
          <SegmentedControl
            layoutGroup="clone-primer-mode"
            fullWidth
            value={primerMode}
            onChange={setPrimerMode}
            options={[
              { value: 'gibson', label: 'Gibson' },
              { value: 'goldengate', label: 'Golden Gate' },
              { value: 'mutagenesis', label: 'SDM' },
            ]}
          />

          <label className="block space-y-1">
            <span className="text-[11.5px] text-[var(--text-secondary)]">Target feature / ORF</span>
            <select
              value={targetFeatIdx}
              onChange={(e) => setTargetFeatIdx(Number(e.target.value))}
              className="w-full rounded-[6px] bg-[var(--bg-surface)] border border-[var(--border-medium)] px-2 py-1.5 text-[12px] text-[var(--text-primary)]"
            >
              {plasmid.features.map((f, idx) => (
                <option key={f.id} value={idx}>
                  {f.name} ({f.start}–{f.end} bp)
                </option>
              ))}
            </select>
          </label>

          {primerMode === 'goldengate' && (
            <div className="space-y-1">
              <span className="text-[11.5px] text-[var(--text-secondary)]">Type IIS enzyme</span>
              <SegmentedControl<GoldenGateEnzyme>
                layoutGroup="clone-gg-enz"
                fullWidth
                value={ggEnzyme}
                onChange={setGgEnzyme}
                options={[
                  { value: 'BsaI', label: 'BsaI' },
                  { value: 'BsmBI', label: 'BsmBI' },
                  { value: 'BbsI', label: 'BbsI' },
                ]}
              />
            </div>
          )}

          {primerMode === 'mutagenesis' && (
            <div className="grid grid-cols-2 gap-2">
              <label className="block space-y-1">
                <span className="text-[11px] text-[var(--text-secondary)]">
                  Codon (1–{sdmFeatureCodonInfo.totalCodons})
                </span>
                <input
                  type="number"
                  min={1}
                  max={sdmFeatureCodonInfo.totalCodons}
                  value={sdmFeatureCodonInfo.clampedIdx}
                  onChange={(e) => setSdmCodonIdx(Math.max(1, Number(e.target.value) || 1))}
                  className="w-full rounded-[6px] bg-[var(--bg-surface)] border border-[var(--border-medium)] px-2 py-1 text-[12px] text-[var(--text-primary)] font-mono"
                />
              </label>
              <label className="block space-y-1">
                <span className="text-[11px] text-[var(--text-secondary)]">
                  WT {sdmFeatureCodonInfo.wtCodon} ({AA_THREE_LETTER[sdmFeatureCodonInfo.wtAa] ?? sdmFeatureCodonInfo.wtAa}) →
                </span>
                <select
                  value={sdmTargetAa}
                  onChange={(e) => setSdmTargetAa(e.target.value)}
                  className="w-full rounded-[6px] bg-[var(--bg-surface)] border border-[var(--border-medium)] px-2 py-1 text-[12px] text-[var(--text-primary)]"
                >
                  {Object.entries(PREFERRED_CODON_BY_AA).map(([aa, cod]) => (
                    <option key={aa} value={aa}>
                      {AA_THREE_LETTER[aa]} ({cod})
                    </option>
                  ))}
                </select>
              </label>
            </div>
          )}

          <div className="space-y-1.5 pt-1">
            {primers.map((p) => (
              <div
                key={p.name}
                className="rounded-[8px] bg-[var(--bg-surface)] border border-[var(--border-hairline)] p-2.5 space-y-1"
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="text-[12px] font-medium text-[var(--text-primary)] truncate">{p.name}</span>
                  <button
                    type="button"
                    onClick={() => copyText(p.name, p.fullSeq)}
                    className="inline-flex items-center gap-1 text-[11px] text-[var(--accent)] hover:underline cursor-pointer shrink-0"
                  >
                    {copiedKey === p.name ? <Check className="w-3 h-3" /> : <Copy className="w-3 h-3" />}
                    <span>{copiedKey === p.name ? 'Copied' : 'Copy'}</span>
                  </button>
                </div>
                <div className="font-mono text-[10.5px] break-all leading-snug text-[var(--text-secondary)]">
                  {p.overhang && <span className="text-[var(--npg-teal)]">{p.overhang}</span>}
                  <span className="text-[var(--text-primary)]">{p.anneal}</span>
                </div>
                <div className="text-[11px] text-[var(--text-tertiary)] tabular-nums">
                  {p.length} nt · SL98 Tm {p.tmAnneal}°C (full {p.tmFull}°C) · GC {p.gcPct.toFixed(0)}%
                </div>
                {p.structure.warnings.length > 0 ? (
                  <div className="flex items-start gap-1.5 text-[10.5px] text-[var(--status-warn)] bg-[var(--status-warn-soft)] px-2 py-1 rounded-[5px]">
                    <AlertTriangle className="w-3 h-3 mt-0.5 shrink-0" />
                    <span>{p.structure.warnings.join(' · ')}</span>
                  </div>
                ) : (
                  <div className="flex items-center gap-1 text-[10.5px] text-[var(--status-ok)]">
                    <CheckCircle2 className="w-3 h-3 shrink-0" />
                    <span>No self-dimer / hairpin alert</span>
                  </div>
                )}
              </div>
            ))}
          </div>
        </InspectorSection>
      )}

      {/* DIGEST MODE CONTROLS */}
      {viewMode === 'digest' && (
        <InspectorSection
          title={`Restriction Enzymes (${selectedEnzymes.length} selected)`}
          right={
            <button
              type="button"
              onClick={() => setSelectedEnzymes([])}
              className="text-[11px] text-[var(--text-secondary)] hover:text-[var(--text-primary)] cursor-pointer"
            >
              Clear
            </button>
          }
        >
          <div className="space-y-1">
            <span className="text-[11.5px] text-[var(--text-secondary)]">Simulated agarose gel %</span>
            <SegmentedControl
              layoutGroup="clone-agarose"
              fullWidth
              value={String(agarosePct)}
              onChange={(v) => setAgarosePct(Number(v))}
              options={[
                { value: '0.8', label: '0.8%' },
                { value: '1', label: '1.0%' },
                { value: '1.5', label: '1.5%' },
                { value: '2', label: '2.0%' },
              ]}
            />
          </div>

          <input
            type="text"
            placeholder="Filter 46 enzymes (e.g. EcoRI, GAATTC)..."
            value={enzymeFilter}
            onChange={(e) => setEnzymeFilter(e.target.value)}
            className="w-full rounded-[6px] bg-[var(--bg-surface)] border border-[var(--border-medium)] px-2.5 py-1.5 text-[12px] text-[var(--text-primary)]"
          />

          <div className="max-h-[210px] overflow-y-auto grid grid-cols-2 gap-1 pr-0.5">
            {filteredEnzymes.map((enz) => {
              const active = selectedEnzymes.includes(enz.name);
              const cuts = enzymeCutCounts[enz.name] || 0;
              return (
                <button
                  key={enz.name}
                  type="button"
                  onClick={() => toggleEnzyme(enz.name)}
                  className={[
                    'flex items-center justify-between px-2 py-1 rounded-[6px] border text-[11.5px] cursor-pointer transition-colors duration-150',
                    active
                      ? 'bg-[var(--accent)] text-white border-transparent'
                      : cuts > 0
                        ? 'bg-[var(--bg-surface)] text-[var(--text-primary)] border-[var(--border-medium)] hover:bg-[var(--bg-hover)]'
                        : 'bg-[var(--bg-subtle)] text-[var(--text-tertiary)] border-transparent opacity-70',
                  ].join(' ')}
                >
                  <span className="font-medium truncate">{enz.name}</span>
                  <span className="font-mono text-[10.5px] opacity-85">{cuts}×</span>
                </button>
              );
            })}
          </div>

          <div className="divide-y divide-[var(--border-hairline)] pt-1">
            <MetricRow label="Topology" value={plasmid.circular ? 'Circular' : 'Linear'} />
            <MetricRow label="Cut sites" value={String(digest.cuts.length)} />
            <MetricRow label="Fragments" value={String(digest.fragments.length)} accent={C.navy} />
          </div>
        </InspectorSection>
      )}

      {/* CONTIG MODE CONTROLS */}
      {viewMode === 'contig' && (
        <InspectorSection title={`Sanger Contig (${alignedReads.length} reads)`}>
          <SliderControl
            label="Mott Phred trim threshold"
            value={qThreshold}
            min={0}
            max={30}
            step={2}
            displayValue={qThreshold === 0 ? 'Off' : `Q${qThreshold}`}
            onChange={setQThreshold}
          />

          <div className="space-y-1.5">
            {alignedReads.map((rd, idx) => {
              const isSelected = idx === Math.min(activeReadIdx, alignedReads.length - 1);
              const trimmed = rd.rawLength - (rd.trimEnd - rd.trimStart);
              return (
                <div
                  key={`${rd.name}-${idx}`}
                  onClick={() => setActiveReadIdx(idx)}
                  className={[
                    'rounded-[8px] border px-2.5 py-2 cursor-pointer transition-colors duration-150',
                    isSelected
                      ? 'bg-[var(--accent-soft)] border-[var(--accent)]'
                      : 'bg-[var(--bg-surface)] border-[var(--border-hairline)] hover:bg-[var(--bg-hover)]',
                  ].join(' ')}
                >
                  <div className="flex items-center justify-between gap-1.5">
                    <span className="text-[12px] font-medium text-[var(--text-primary)] truncate">{rd.name}</span>
                    <div className="flex items-center gap-1 shrink-0">
                      <span
                        className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-[var(--bg-subtle)]"
                        style={{ color: rd.orientation === 'forward' ? C.blue : C.teal }}
                      >
                        {rd.orientation === 'forward' ? 'Fwd +' : 'RC −'}
                      </span>
                      {alignedReads.length > 1 && (
                        <button
                          type="button"
                          aria-label={`Remove ${rd.name}`}
                          onClick={(e) => {
                            e.stopPropagation();
                            setSangerReads((prev) => prev.filter((_, i) => i !== idx));
                            setActiveReadIdx(0);
                          }}
                          className="text-[var(--text-tertiary)] hover:text-[var(--status-err)] cursor-pointer p-0.5"
                        >
                          <Trash2 className="w-3 h-3" />
                        </button>
                      )}
                    </div>
                  </div>
                  <div className="text-[10.5px] text-[var(--text-secondary)] font-mono tabular-nums mt-0.5">
                    bp {rd.alignedStartBp}–{rd.alignedEndBp} · Q{rd.meanPhred.toFixed(0)} · {rd.identityPct.toFixed(1)}% · trim {trimmed} nt
                  </div>
                </div>
              );
            })}
          </div>

          <div className="divide-y divide-[var(--border-hairline)] pt-1">
            <MetricRow label="Covered span" value={`${contig.coveredBp} bp`} />
            <MetricRow label="Mean / max depth" value={`${contig.meanCoverage.toFixed(1)}× / ${contig.maxCoverage}×`} />
            <MetricRow
              label="Consensus variants"
              value={contig.variants.length ? `${contig.variants.length} called` : 'Clean (0)'}
              accent={contig.variants.length ? C.red : C.teal}
            />
          </div>
        </InspectorSection>
      )}

      {/* CRISPR MODE CONTROLS */}
      {viewMode === 'crispr' && (
        <InspectorSection title="CRISPR Guide Designer">
          <SegmentedControl<CrisprNuclease>
            layoutGroup="clone-crispr-nuc"
            fullWidth
            value={crisprNuclease}
            onChange={setCrisprNuclease}
            options={[
              { value: 'SpCas9', label: 'SpCas9 (NGG)' },
              { value: 'Cas12a', label: 'Cas12a (TTTV)' },
            ]}
          />

          <label className="block space-y-1">
            <span className="text-[11.5px] text-[var(--text-secondary)]">Target feature / region</span>
            <select
              value={targetFeatIdx}
              onChange={(e) => setTargetFeatIdx(Number(e.target.value))}
              className="w-full rounded-[6px] bg-[var(--bg-surface)] border border-[var(--border-medium)] px-2 py-1.5 text-[12px] text-[var(--text-primary)]"
            >
              {plasmid.features.map((f, idx) => (
                <option key={f.id} value={idx}>
                  {f.name} ({f.start}–{f.end} bp)
                </option>
              ))}
            </select>
          </label>

          <div className="flex items-center justify-between">
            <span className="text-[12px] text-[var(--text-secondary)]">Exclude poly-T (TTTT)</span>
            <button
              type="button"
              onClick={() => setHidePolyT((v) => !v)}
              className={[
                'text-[11.5px] font-medium px-2.5 py-1 rounded-[6px] border cursor-pointer',
                hidePolyT
                  ? 'bg-[var(--accent)] text-white border-transparent'
                  : 'bg-[var(--bg-surface)] text-[var(--text-secondary)] border-[var(--border-medium)]',
              ].join(' ')}
            >
              {hidePolyT ? 'Filtered' : 'Show all'}
            </button>
          </div>

          <p className="text-[11px] text-[var(--text-tertiary)] m-0 leading-snug">
            Off-target mismatch counts are <strong>plasmid-only</strong> (not genome-wide).
            {crisprNuclease === 'Cas12a' && ' Doench 2014 score applies to SpCas9 only.'}
          </p>

          <div className="max-h-[210px] overflow-y-auto space-y-1.5 pr-0.5">
            {crisprGuides.slice(0, 12).map((g, idx) => {
              const sel = idx === Math.min(selectedGuideIdx, Math.max(0, crisprGuides.length - 1));
              return (
                <div
                  key={g.id}
                  onClick={() => setSelectedGuideIdx(idx)}
                  className={[
                    'rounded-[8px] border p-2 cursor-pointer transition-colors duration-150 space-y-0.5',
                    sel
                      ? 'bg-[var(--accent-soft)] border-[var(--accent)]'
                      : 'bg-[var(--bg-surface)] border-[var(--border-hairline)] hover:bg-[var(--bg-hover)]',
                  ].join(' ')}
                >
                  <div className="flex items-center justify-between gap-1">
                    <span className="font-mono text-[10.5px] font-semibold text-[var(--text-primary)]">
                      {g.spacer} <span className="text-[var(--npg-teal)]">{g.pam}</span>
                    </span>
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        void copyText(g.id, g.spacer);
                      }}
                      className="text-[10.5px] text-[var(--accent)] hover:underline cursor-pointer shrink-0"
                    >
                      {copiedKey === g.id ? 'Copied' : 'Copy'}
                    </button>
                  </div>
                  <div className="flex items-center justify-between text-[10.5px] text-[var(--text-secondary)] tabular-nums">
                    <span>
                      {g.strand > 0 ? '+' : '−'} bp {g.cutBp} · GC {g.gcPct.toFixed(0)}%
                    </span>
                    <span className="font-mono font-medium">
                      {g.doench2014Score !== null ? `D14 ${(g.doench2014Score * 100).toFixed(0)}` : 'D14 N/A'} · OT {g.plasmidOffTargetTotal}
                    </span>
                  </div>
                </div>
              );
            })}
            {crisprGuides.length === 0 && (
              <p className="text-[11.5px] text-[var(--text-tertiary)] m-0">No PAM sites found in this feature.</p>
            )}
          </div>
        </InspectorSection>
      )}

      {/* TRANSLATION MODE CONTROLS */}
      {viewMode === 'translate' && (
        <InspectorSection title="ORF Translation">
          <label className="block space-y-1">
            <span className="text-[11.5px] text-[var(--text-secondary)]">Target feature / ORF</span>
            <select
              value={targetFeatIdx}
              onChange={(e) => setTargetFeatIdx(Number(e.target.value))}
              className="w-full rounded-[6px] bg-[var(--bg-surface)] border border-[var(--border-medium)] px-2 py-1.5 text-[12px] text-[var(--text-primary)]"
            >
              {plasmid.features.map((f, idx) => (
                <option key={f.id} value={idx}>
                  {f.name} ({f.start}–{f.end} bp, {f.strand > 0 ? '+' : '−'})
                </option>
              ))}
            </select>
          </label>

          <div className="space-y-1">
            <span className="text-[11.5px] text-[var(--text-secondary)]">Reading frame</span>
            <div className="grid grid-cols-6 gap-1">
              {([1, 2, 3, -1, -2, -3] as ReadingFrame[]).map((fr) => (
                <button
                  key={fr}
                  type="button"
                  onClick={() => setTranslationFrame(fr)}
                  className={[
                    'py-1 rounded-[6px] text-[11.5px] font-mono font-medium border cursor-pointer',
                    translationFrame === fr
                      ? 'bg-[var(--accent)] text-white border-transparent'
                      : 'bg-[var(--bg-surface)] text-[var(--text-secondary)] border-[var(--border-medium)] hover:text-[var(--text-primary)]',
                  ].join(' ')}
                >
                  {fr > 0 ? `+${fr}` : fr}
                </button>
              ))}
            </div>
          </div>

          {translation.codons.length > 75 && (
            <SliderControl
              label="Codon display offset"
              value={codonWindowStart}
              min={0}
              max={Math.max(0, translation.codons.length - 60)}
              step={15}
              displayValue={`aa ${codonWindowStart + 1}`}
              onChange={setCodonWindowStart}
            />
          )}

          <div className="divide-y divide-[var(--border-hairline)] pt-1">
            <MetricRow label="ORF length" value={`${translation.aaLength} aa`} accent={C.blue} />
            <MetricRow label="Molecular weight" value={`${translation.mwKda.toFixed(2)} kDa`} accent={C.navy} />
            <MetricRow label="Isoelectric point (pI)" value={translation.pI.toFixed(2)} accent={C.teal} />
            <MetricRow
              label="Net charge (pH 7.4)"
              value={`${translation.netChargePh74 >= 0 ? '+' : ''}${translation.netChargePh74.toFixed(2)}`}
            />
            <MetricRow label="Stop codons in frame" value={String(translation.stopCount)} />
          </div>
        </InspectorSection>
      )}

      {/* ALWAYS-AVAILABLE CONSTRUCT METRICS */}
      <InspectorSection title="Construct Metrics">
        <div className="divide-y divide-[var(--border-hairline)]">
          <MetricRow label="Vector size" value={`${plasmid.length.toLocaleString()} bp`} />
          <MetricRow label="GC content" value={`${plasmid.gcPercent.toFixed(1)}%`} />
          <MetricRow label="Annotated features" value={String(plasmid.features.length)} />
          <MetricRow label="Unique 1-cutters (46 enz)" value={String(plasmid.uniqueSites.length)} />
          <MetricRow
            label="Contig variants"
            value={contig.variants.length ? `${contig.variants.length} called` : 'Clean (0)'}
            accent={contig.variants.length ? C.red : C.teal}
          />
          <MetricRow label="Active trace Phred" value={`Q${activeSanger.meanPhred.toFixed(1)}`} />
        </div>
      </InspectorSection>
    </div>
  );

  // ── Publication SVG Plate Rendering ───────────────────────────────────────────────────────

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
        baseFilename={`CloneMap_${plasmid.name}_${viewMode}`}
        title={`CloneMap — ${plasmid.name} (${plasmid.length.toLocaleString()} bp)`}
        studioName="CloneMap"
        storageKey={`clonemap.${viewMode}`}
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

          {/* ── VIEW 1: OVERVIEW (MAP + SANGER CHROMATOGRAM + CLONING PRIMERS) ─────────── */}
          {viewMode === 'overview' && (
            <>
              {renderPlasmidMap(
                pad,
                pad,
                layout.mapW,
                layout.mapH,
                0,
                'p0_sub',
                `${mapView === 'circular' ? 'Circular' : 'Linear'} construct map (${plasmid.features.length} features, ${plasmid.uniqueSites.length} unique cutters)`,
              )}

              {renderChromatogramPanel(
                layout.rightX,
                layout.sangerY,
                layout.rightW,
                layout.sangerH,
                1,
                'p1_sub',
                `Sanger contig (${contig.reads.length} reads · ${activeSanger.name} · Q${activeSanger.meanPhred.toFixed(0)})`,
              )}

              {/* PANEL c: Cloning Primer Schematic */}
              {(() => {
                const px = layout.rightX;
                const py = layout.primerY;
                const pw = layout.rightW;
                const lineY = py + Math.max(26, layout.primerH * 0.35);
                const seqStartY = Math.min(py + layout.primerH - 22, lineY + 29);
                const p2SubDefault = `${primerMode === 'gibson' ? 'Gibson Assembly' : primerMode === 'goldengate' ? `Golden Gate (${ggEnzyme})` : `SDM ${primers[0]?.sdmSummary ?? ''}`} · SantaLucia 1998 Tm`;
                const anyWarn = primers.some((p) => p.structure.warnings.length > 0);
                return (
                  <g>
                    <text data-panel-label="true" x={px} y={py + 8} fontSize={J.panelLabelPt} fontWeight="bold" fill={C.charcoal}>
                      {formatPanelLabel(2, J)}
                    </text>
                    <text
                      x={px + 11}
                      y={py + 8}
                      fontSize={PT(J.annotationPt)}
                      fill={C.muted}
                      {...labels.bindSvgText('p2_sub', 'Panel c Subtitle', p2SubDefault)}
                    >
                      {labels.get('p2_sub', p2SubDefault)}
                    </text>

                    {/* Target dsDNA schematic */}
                    <line x1={px + 10} y1={lineY} x2={px + pw - 10} y2={lineY} stroke={C.charcoal} strokeWidth={0.9} />
                    <line x1={px + 10} y1={lineY + 3.5} x2={px + pw - 10} y2={lineY + 3.5} stroke={C.charcoal} strokeWidth={0.9} />
                    <rect
                      x={px + pw * 0.25}
                      y={lineY - 4}
                      width={pw * 0.5}
                      height={11.5}
                      rx={2}
                      fill={C.blue}
                      fillOpacity={0.14}
                      stroke={C.blue}
                      strokeWidth={0.75}
                    />
                    <text x={px + pw * 0.5} y={lineY + 3.8} textAnchor="middle" fontSize={5.5} fontWeight="bold" fill={C.navy}>
                      {selectedFeature.name} ({selectedFeature.end - selectedFeature.start + 1} bp)
                    </text>

                    {/* Forward Primer arrow */}
                    <polyline
                      points={`${px + 14},${lineY - 12} ${px + pw * 0.28},${lineY - 8} ${px + pw * 0.44},${lineY - 8}`}
                      fill="none"
                      stroke={C.teal}
                      strokeWidth={J.dataStrokePt * 1.1}
                    />
                    <polygon
                      points={`${px + pw * 0.44},${lineY - 10.2} ${px + pw * 0.44 + 4},${lineY - 8} ${px + pw * 0.44},${lineY - 5.8}`}
                      fill={C.teal}
                    />
                    <text x={px + 14} y={lineY - 14.5} fontSize={5.3} fontWeight="bold" fill={C.teal}>
                      {primers[0]?.name} · Tm {primers[0]?.tmAnneal}°C
                    </text>

                    {/* Reverse Primer arrow */}
                    <polyline
                      points={`${px + pw - 14},${lineY + 15.5} ${px + pw * 0.72},${lineY + 11.5} ${px + pw * 0.56},${lineY + 11.5}`}
                      fill="none"
                      stroke={C.red}
                      strokeWidth={J.dataStrokePt * 1.1}
                    />
                    <polygon
                      points={`${px + pw * 0.56},${lineY + 9.3} ${px + pw * 0.56 - 4},${lineY + 11.5} ${px + pw * 0.56},${lineY + 13.7}`}
                      fill={C.red}
                    />
                    <text x={px + pw - 14} y={lineY + 23} textAnchor="end" fontSize={5.3} fontWeight="bold" fill={C.red}>
                      {primers[1]?.name} · Tm {primers[1]?.tmAnneal}°C
                    </text>

                    {/* Monospace Courier primer sequences */}
                    {primers.map((p, i) => {
                      const maxChars = Math.max(26, Math.floor((pw - 76) / 3.1));
                      const displaySeq = (p.overhang ? p.overhang.toLowerCase() : '') + p.anneal;
                      const trunc = displaySeq.length > maxChars ? `${displaySeq.slice(0, maxChars - 1)}…` : displaySeq;
                      return (
                        <text
                          key={p.name}
                          className="seq-mono"
                          x={px + 4}
                          y={seqStartY + i * 8.5}
                          fontSize={5.1}
                          fontFamily={J.sequenceFont}
                          fill={C.charcoal}
                        >
                          {p.direction}: 5′-{trunc}-3′ ({p.length} nt, GC {p.gcPct.toFixed(0)}%)
                        </text>
                      );
                    })}

                    <text
                      x={px + pw - 4}
                      y={Math.min(py + layout.primerH - 2, seqStartY + 18.5)}
                      textAnchor="end"
                      fontSize={5}
                      fill={anyWarn ? C.red : C.muted}
                    >
                      {anyWarn
                        ? `Alert: ${primers.flatMap((p) => p.structure.warnings)[0]}`
                        : 'SL98 (50 mM Na+, 250 nM) · No self-dimer/hairpin alert'}
                    </text>
                  </g>
                );
              })()}
            </>
          )}

          {/* ── VIEW 2: VIRTUAL RESTRICTION DIGEST & SIMULATED AGAROSE GEL ─────────────── */}
          {viewMode === 'digest' && (
            <>
              {renderPlasmidMap(
                pad,
                pad,
                layout.mapW,
                layout.mapH,
                0,
                'dig_p0',
                `${mapView === 'circular' ? 'Circular' : 'Linear'} cut map (${digest.enzymes.join(' + ') || 'none'})`,
                digest.cuts,
              )}

              {/* PANEL b: Simulated Agarose Gel + NEB 1 kb Plus Ladder + Fragment Table */}
              {(() => {
                const bx0 = layout.rightX;
                const by0 = layout.sangerY;
                const bw = layout.rightW;
                const bh = layout.sangerH;
                const gelX = bx0 + 28;
                const gelY = by0 + 22;
                const gelW = Math.min(82, bw * 0.38);
                const gelH = Math.max(90, bh - 38);
                const laneMW = gelW * 0.36;
                const laneMX = gelX + gelW * 0.1;
                const laneDX = gelX + gelW * 0.54;
                const wellH = 3.5;

                // Ladder labels (select representative non-crowded tick labels)
                const labelBands = NEB_1KB_PLUS_LADDER.filter((b) =>
                  [10000, 6000, 4000, 3000, 2000, 1500, 1000, 500, 300, 100].includes(b.sizeBp),
                );
                const rawLadderYs = labelBands.map((b) => gelY + 8 + gelMigrationY(b.sizeBp, agarosePct) * (gelH - 14));
                const resolvedLadderYs = resolveGelLabelYs(rawLadderYs, 7.2, gelY + 8, gelY + gelH - 4);

                const fragRawYs = digest.fragments
                  .slice(0, 10)
                  .map((f) => gelY + 8 + gelMigrationY(f.sizeBp, agarosePct) * (gelH - 14));
                const resolvedFragYs = resolveGelLabelYs(fragRawYs, 7.2, gelY + 8, gelY + gelH - 4);

                const tblX = gelX + gelW + 26;
                const tblW = Math.max(60, bx0 + bw - tblX - 2);
                const showTable = tblW >= 78;

                return (
                  <g>
                    <text data-panel-label="true" x={bx0} y={by0 + 8} fontSize={J.panelLabelPt} fontWeight="bold" fill={C.charcoal}>
                      {formatPanelLabel(1, J)}
                    </text>
                    <text
                      x={bx0 + 11}
                      y={by0 + 8}
                      fontSize={PT(J.annotationPt)}
                      fill={C.muted}
                      {...labels.bindSvgText('dig_p1', 'Panel b Subtitle', `Simulated ${agarosePct.toFixed(1)}% agarose gel (log-linear) · NEB 1 kb Plus`)}
                    >
                      {labels.get('dig_p1', `Simulated ${agarosePct.toFixed(1)}% agarose gel (log-linear) · NEB 1 kb Plus`)}
                    </text>

                    {/* Lane headers */}
                    <text
                      x={laneMX + laneMW / 2}
                      y={gelY - 3}
                      textAnchor="middle"
                      fontSize={5.3}
                      fontWeight="bold"
                      fill={C.charcoal}
                      {...labels.bindSvgText('dig_lane_m', 'Ladder Lane Label', '1kb+')}
                    >
                      {labels.get('dig_lane_m', '1kb+')}
                    </text>
                    <text
                      x={laneDX + laneMW / 2}
                      y={gelY - 3}
                      textAnchor="middle"
                      fontSize={5.3}
                      fontWeight="bold"
                      fill={C.navy}
                      {...labels.bindSvgText('dig_lane_d', 'Digest Lane Label', digest.enzymes.length <= 2 ? digest.enzymes.join('+') || 'Uncut' : `${digest.enzymes.length}-enz`)}
                    >
                      {labels.get('dig_lane_d', digest.enzymes.length <= 2 ? digest.enzymes.join('+') || 'Uncut' : `${digest.enzymes.length}-enz`)}
                    </text>

                    {/* Flat vector publication gel slab (inverted dark-on-light for journal print clarity) */}
                    <rect
                      x={gelX}
                      y={gelY}
                      width={gelW}
                      height={gelH}
                      fill="#F7F8FA"
                      stroke={C.charcoal}
                      strokeWidth={J.axisStrokePt}
                    />
                    {/* Wells */}
                    <rect x={laneMX} y={gelY + 3} width={laneMW} height={wellH} fill="#FFFFFF" stroke={C.charcoal} strokeWidth={0.5} />
                    <rect x={laneDX} y={gelY + 3} width={laneMW} height={wellH} fill="#FFFFFF" stroke={C.charcoal} strokeWidth={0.5} />

                    {/* NEB 1 kb Plus Ladder bands */}
                    {NEB_1KB_PLUS_LADDER.map((band) => {
                      const by = gelY + 8 + gelMigrationY(band.sizeBp, agarosePct) * (gelH - 14);
                      return (
                        <line
                          key={band.sizeBp}
                          x1={laneMX + 1.5}
                          y1={by}
                          x2={laneMX + laneMW - 1.5}
                          y2={by}
                          stroke={C.charcoal}
                          strokeWidth={band.referenceBright ? 1.8 : 0.95}
                          strokeOpacity={band.referenceBright ? 0.95 : 0.65}
                        />
                      );
                    })}

                    {/* Ladder size ticks */}
                    {labelBands.map((band, i) => {
                      const trueY = gelY + 8 + gelMigrationY(band.sizeBp, agarosePct) * (gelH - 14);
                      const lblY = resolvedLadderYs[i];
                      return (
                        <g key={`lbl-${band.sizeBp}`}>
                          <line x1={gelX - 3} y1={lblY} x2={gelX} y2={trueY} stroke={C.muted} strokeWidth={0.4} />
                          <text
                            x={gelX - 4.5}
                            y={lblY + 1.6}
                            textAnchor="end"
                            fontSize={5}
                            fontWeight={band.referenceBright ? 'bold' : 'normal'}
                            fill={band.referenceBright ? C.charcoal : C.muted}
                          >
                            {band.label}
                          </text>
                        </g>
                      );
                    })}

                    {/* Virtual digest sample bands */}
                    {digest.fragments.map((frag, i) => {
                      const by = gelY + 8 + gelMigrationY(frag.sizeBp, agarosePct) * (gelH - 14);
                      const sw = frag.uncutCircular ? 1.5 : 0.9 + Math.min(1.6, frag.massFraction * 2.8);
                      const op = frag.uncutCircular ? 0.8 : 0.45 + Math.min(0.55, frag.massFraction * 1.4);
                      const lblY = i < resolvedFragYs.length ? resolvedFragYs[i] : null;
                      return (
                        <g key={`frag-${frag.index}`}>
                          <line
                            x1={laneDX + 1.5}
                            y1={by}
                            x2={laneDX + laneMW - 1.5}
                            y2={by}
                            stroke={frag.uncutCircular ? C.red : C.navy}
                            strokeWidth={sw}
                            strokeOpacity={op}
                            strokeDasharray={frag.uncutCircular ? '2.5,1.5' : undefined}
                          />
                          {lblY !== null && (
                            <>
                              <line x1={gelX + gelW} y1={by} x2={gelX + gelW + 3} y2={lblY} stroke={C.navy} strokeWidth={0.4} />
                              <text
                                x={gelX + gelW + 4}
                                y={lblY + 1.6}
                                fontSize={5}
                                fontWeight="bold"
                                fill={frag.uncutCircular ? C.red : C.navy}
                              >
                                {frag.sizeBp >= 1000 ? `${(frag.sizeBp / 1000).toFixed(2)}k` : `${frag.sizeBp}`}
                              </text>
                            </>
                          )}
                        </g>
                      );
                    })}

                    {/* Fragment table beside gel */}
                    {showTable && (
                      <g>
                        <text x={tblX} y={gelY + 4} fontSize={5.4} fontWeight="bold" fill={C.charcoal}>
                          Digest Fragments ({digest.fragments.length})
                        </text>
                        <line x1={tblX} y1={gelY + 7} x2={tblX + tblW} y2={gelY + 7} stroke={C.charcoal} strokeWidth={0.6} />
                        <text x={tblX} y={gelY + 14} fontSize={5} fontWeight="bold" fill={C.muted}>
                          #
                        </text>
                        <text x={tblX + 12} y={gelY + 14} fontSize={5} fontWeight="bold" fill={C.muted}>
                          Size (bp)
                        </text>
                        <text x={tblX + 48} y={gelY + 14} fontSize={5} fontWeight="bold" fill={C.muted}>
                          Ends
                        </text>
                        {tblW >= 112 && (
                          <text x={tblX + tblW} y={gelY + 14} textAnchor="end" fontSize={5} fontWeight="bold" fill={C.muted}>
                            Mass
                          </text>
                        )}
                        <line x1={tblX} y1={gelY + 16.5} x2={tblX + tblW} y2={gelY + 16.5} stroke={C.grid} strokeWidth={0.5} />

                        {digest.fragments.slice(0, 11).map((f, idx) => {
                          const ry = gelY + 25 + idx * 10.5;
                          if (ry > gelY + gelH - 4) return null;
                          const endsTxt = `${f.leftEnzyme}–${f.rightEnzyme}`;
                          const shortEnds = endsTxt.length > 15 ? `${endsTxt.slice(0, 14)}…` : endsTxt;
                          return (
                            <g key={f.index}>
                              <text x={tblX} y={ry} fontSize={5.1} fill={C.muted}>
                                {f.index}
                              </text>
                              <text x={tblX + 12} y={ry} fontSize={5.2} fontWeight="bold" fill={f.uncutCircular ? C.red : C.charcoal}>
                                {f.sizeBp.toLocaleString()}
                              </text>
                              <text x={tblX + 48} y={ry} fontSize={5} fill={C.charcoal}>
                                {shortEnds}
                              </text>
                              {tblW >= 112 && (
                                <text x={tblX + tblW} y={ry} textAnchor="end" fontSize={5} fill={C.muted}>
                                  {(f.massFraction * 100).toFixed(0)}%
                                </text>
                              )}
                            </g>
                          );
                        })}
                      </g>
                    )}

                    {/* Model disclosure footnote */}
                    <text x={gelX} y={gelY + gelH + 10} fontSize={5} fill={C.muted}>
                      Simulated log-linear migration ({agarosePct.toFixed(1)}% agarose);{' '}
                      {digest.fragments.some((f) => f.uncutCircular)
                        ? 'uncut circular supercoil migrates anomalously.'
                        : '3.0/1.0/0.5 kb = bright NEB N3200 refs.'}
                    </text>
                  </g>
                );
              })()}
            </>
          )}

          {/* ── VIEW 3: MULTI-READ SANGER CONTIG OVERVIEW + CHROMATOGRAM ───────────────── */}
          {viewMode === 'contig' && (
            <>
              {(() => {
                const cx0 = pad;
                const cy0 = pad;
                const cw = layout.mapW;
                const ch = layout.mapH;
                const plotX = cx0 + 78;
                const plotW = Math.max(80, cw - 86);
                const spanStart = contig.contigStartBp;
                const spanEnd = Math.max(spanStart + 10, contig.contigEndBp);
                const bpToX = (bp: number) => plotX + ((bp - spanStart) / (spanEnd - spanStart)) * plotW;

                const covY = cy0 + 20;
                const covH = Math.max(26, ch * 0.28);
                const maxD = Math.max(1, contig.maxCoverage);

                // Build coverage area & step polyline
                const covPts = contig.coverage.map((d, i) => {
                  const x = bpToX(spanStart + i);
                  const y = covY + covH - (d / maxD) * (covH - 3);
                  return `${x.toFixed(1)},${y.toFixed(1)}`;
                });
                const areaPts =
                  covPts.length > 0
                    ? `${plotX.toFixed(1)},${(covY + covH).toFixed(1)} ${covPts.join(' ')} ${(plotX + plotW).toFixed(1)},${(covY + covH).toFixed(1)}`
                    : '';

                const tracksY = covY + covH + 16;
                const trackH = 12;

                // Overlapping features in contig span
                const overlapFeats = plasmid.features.filter(
                  (f) => f.end >= spanStart && f.start <= spanEnd,
                );

                return (
                  <g>
                    <text data-panel-label="true" x={cx0} y={cy0 + 8} fontSize={J.panelLabelPt} fontWeight="bold" fill={C.charcoal}>
                      {formatPanelLabel(0, J)}
                    </text>
                    <text
                      x={cx0 + 11}
                      y={cy0 + 8}
                      fontSize={PT(J.annotationPt)}
                      fill={C.muted}
                      {...labels.bindSvgText('ctg_p0', 'Panel a Subtitle', `Multi-read Sanger contig (${contig.reads.length} reads · Mott Q≥${qThreshold} · banded SW)`)}
                    >
                      {labels.get('ctg_p0', `Multi-read Sanger contig (${contig.reads.length} reads · Mott Q≥${qThreshold} · banded SW)`)}
                    </text>

                    {/* Coverage histogram (open L-axis) */}
                    {areaPts && <polygon points={areaPts} fill={C.blue} fillOpacity={0.22} />}
                    {covPts.length > 1 && (
                      <polyline points={covPts.join(' ')} fill="none" stroke={C.navy} strokeWidth={J.dataStrokePt * 0.9} />
                    )}
                    <line x1={plotX} y1={covY} x2={plotX} y2={covY + covH} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
                    <line x1={plotX} y1={covY + covH} x2={plotX + plotW} y2={covY + covH} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
                    <text x={plotX - 4} y={covY + 4} textAnchor="end" fontSize={5} fill={C.charcoal}>
                      {maxD}×
                    </text>
                    <text x={plotX - 4} y={covY + covH} textAnchor="end" fontSize={5} fill={C.muted}>
                      0
                    </text>
                    <text
                      x={cx0 + 8}
                      y={covY + covH / 2 + 2}
                      fontSize={PT(J.tickLabelPt)}
                      fill={C.charcoal}
                      {...labels.bindSvgText('ctg_y', 'Coverage Y-Axis', 'Depth (×)')}
                    >
                      {labels.get('ctg_y', 'Depth (×)')}
                    </text>

                    {/* Reference feature bar */}
                    {overlapFeats.map((f) => {
                      const fx1 = Math.max(plotX, bpToX(f.start));
                      const fx2 = Math.min(plotX + plotW, bpToX(f.end));
                      return (
                        <g key={f.id}>
                          <rect x={fx1} y={covY + covH + 4} width={Math.max(4, fx2 - fx1)} height={6.5} fill={roleColor(f.role)} fillOpacity={0.28} stroke={roleColor(f.role)} strokeWidth={0.5} />
                          <text x={(fx1 + fx2) / 2} y={covY + covH + 9.2} textAnchor="middle" fontSize={5} fontWeight="bold" fill={roleColor(f.role)}>
                            {f.name}
                          </text>
                        </g>
                      );
                    })}

                    {/* Aligned read tracks */}
                    {contig.reads.slice(0, 6).map((rd, idx) => {
                      const ry = tracksY + idx * trackH;
                      const rx1 = Math.max(plotX, bpToX(rd.alignedStartBp));
                      const rx2 = Math.min(plotX + plotW, Math.max(rx1 + 6, bpToX(rd.alignedEndBp)));
                      const col = rd.orientation === 'forward' ? C.blue : C.teal;
                      const isSel = idx === Math.min(activeReadIdx, contig.reads.length - 1);
                      const shortName = rd.name.length > 14 ? `${rd.name.slice(0, 13)}…` : rd.name;
                      return (
                        <g key={`${rd.name}-${idx}`}>
                          <rect
                            data-ui="true"
                            x={cx0}
                            y={ry - 3}
                            width={cw}
                            height={trackH}
                            fill={isSel ? C.blue : 'transparent'}
                            fillOpacity={isSel ? 0.06 : 0}
                            style={{ cursor: 'pointer' }}
                            onClick={() => setActiveReadIdx(idx)}
                          />
                          <text x={plotX - 4} y={ry + 4} textAnchor="end" fontSize={5} fontWeight={isSel ? 'bold' : 'normal'} fill={C.charcoal}>
                            {shortName} {rd.orientation === 'forward' ? '→' : '←'}
                          </text>
                          <polygon
                            points={describeLinearArrow(rx1, rx2, ry + 2, 2.8, rd.orientation === 'forward' ? 1 : -1)}
                            fill={col}
                            fillOpacity={isSel ? 0.92 : 0.65}
                            stroke={isSel ? C.charcoal : 'none'}
                            strokeWidth={isSel ? 0.6 : 0}
                          />
                          {/* Per-read SNP/indel ticks */}
                          {rd.variants.map((v, vi) => {
                            const vx = bpToX(v.plasmidBp);
                            if (vx < plotX || vx > plotX + plotW) return null;
                            return (
                              <line
                                key={vi}
                                x1={vx}
                                y1={ry - 1.5}
                                x2={vx}
                                y2={ry + 5.5}
                                stroke={v.type === 'SNP' ? C.red : C.orange}
                                strokeWidth={1.1}
                              />
                            );
                          })}
                        </g>
                      );
                    })}

                    {/* Consensus variant callout vertical dashed lines + footer */}
                    {contig.variants.slice(0, 5).map((v, vi) => {
                      const vx = bpToX(v.plasmidBp);
                      return (
                        <g key={`cv-${vi}`}>
                          <line x1={vx} y1={covY} x2={vx} y2={tracksY + Math.min(6, contig.reads.length) * trackH} stroke={C.red} strokeWidth={0.55} strokeDasharray="2,1.5" />
                          <text x={vx + 2} y={covY + 6} fontSize={5} fontWeight="bold" fill={C.red}>
                            {v.label} ({v.supportingReads}/{v.totalDepth})
                          </text>
                        </g>
                      );
                    })}

                    {/* Coordinate ticks at bottom of Panel a */}
                    {(() => {
                      const axisY = cy0 + ch - 12;
                      return (
                        <g>
                          <line x1={plotX} y1={axisY} x2={plotX + plotW} y2={axisY} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
                          {[0, 0.25, 0.5, 0.75, 1].map((f) => {
                            const bp = Math.round(spanStart + f * (spanEnd - spanStart));
                            const tx = plotX + f * plotW;
                            return (
                              <g key={f}>
                                <line x1={tx} y1={axisY} x2={tx} y2={axisY + 2} stroke={C.charcoal} strokeWidth={0.5} />
                                <text x={tx} y={axisY + 8} textAnchor="middle" fontSize={5} fill={C.charcoal}>
                                  {bp}
                                </text>
                              </g>
                            );
                          })}
                          <text x={cx0} y={axisY + 8} fontSize={5} fill={C.muted}>
                            Legend: → Fwd · ← RC · red = SNP
                          </text>
                        </g>
                      );
                    })()}
                  </g>
                );
              })()}

              {renderChromatogramPanel(
                layout.rightX,
                layout.sangerY,
                layout.rightW,
                layout.sangerH,
                1,
                'ctg_p1',
                `Active trace: ${activeSanger.name} (${activeSanger.orientation === 'forward' ? 'Fwd +' : 'RevComp −'} · Q${activeSanger.meanPhred.toFixed(0)})`,
              )}
            </>
          )}

          {/* ── VIEW 4: CRISPR GUIDE DESIGNER (SpCas9 NGG / Cas12a TTTV + DOENCH 2014) ── */}
          {viewMode === 'crispr' && (
            <>
              {/* Panel a: PAM & On-Target Score Landscape */}
              {(() => {
                const px = pad;
                const py = pad;
                const pw = layout.mapW;
                const ph = layout.mapH;
                const plotX = px + 24;
                const plotW = pw - 32;
                const midY = py + ph * 0.52;
                const fStart = selectedFeature.start;
                const fEnd = Math.max(fStart + 25, selectedFeature.end);
                const bpToX = (bp: number) => plotX + ((bp - fStart) / (fEnd - fStart)) * plotW;
                const maxStem = Math.max(18, ph * 0.28);

                const guideColor = (g: typeof crisprGuides[number]) => {
                  if (g.polyTFlag || g.plasmidOffTargetExact > 0) return C.red;
                  if (g.doench2014Score !== null) {
                    return g.doench2014Score >= 0.6 ? C.teal : g.doench2014Score >= 0.4 ? C.blue : C.orange;
                  }
                  return g.gcPct >= 40 && g.gcPct <= 60 ? C.teal : C.blue;
                };

                return (
                  <g>
                    <text data-panel-label="true" x={px} y={py + 8} fontSize={J.panelLabelPt} fontWeight="bold" fill={C.charcoal}>
                      {formatPanelLabel(0, J)}
                    </text>
                    <text
                      x={px + 11}
                      y={py + 8}
                      fontSize={PT(J.annotationPt)}
                      fill={C.muted}
                      {...labels.bindSvgText('cr_p0', 'Panel a Subtitle', `${crisprNuclease} (${crisprNuclease === 'SpCas9' ? 'NGG' : 'TTTV'}) PAM landscape — ${selectedFeature.name}`)}
                    >
                      {labels.get('cr_p0', `${crisprNuclease} (${crisprNuclease === 'SpCas9' ? 'NGG' : 'TTTV'}) PAM landscape — ${selectedFeature.name}`)}
                    </text>

                    {/* Feature backbone bar */}
                    <rect x={plotX} y={midY - 3.5} width={plotW} height={7} fill={C.blue} fillOpacity={0.14} stroke={C.blue} strokeWidth={0.6} />
                    <text x={plotX - 4} y={midY - 12} textAnchor="end" fontSize={5} fill={C.charcoal}>
                      + str
                    </text>
                    <text x={plotX - 4} y={midY + 16} textAnchor="end" fontSize={5} fill={C.charcoal}>
                      − str
                    </text>

                    {/* Lollipop score markers on both strands */}
                    {crisprGuides.slice(0, 60).map((g) => {
                      const gx = bpToX(g.cutBp);
                      const mag = g.doench2014Score !== null ? Math.max(0.2, g.doench2014Score) : 0.65;
                      const tipY = g.strand > 0 ? midY - 4 - mag * maxStem : midY + 4 + mag * maxStem;
                      const isSel = activeGuide?.id === g.id;
                      const col = guideColor(g);
                      return (
                        <g key={g.id}>
                          <line
                            x1={gx}
                            y1={g.strand > 0 ? midY - 3.5 : midY + 3.5}
                            x2={gx}
                            y2={tipY}
                            stroke={col}
                            strokeWidth={isSel ? 1.3 : 0.7}
                          />
                          <circle
                            cx={gx}
                            cy={tipY}
                            r={isSel ? 2.8 : 1.7}
                            fill={col}
                            stroke={isSel ? C.charcoal : '#FFFFFF'}
                            strokeWidth={isSel ? 0.8 : 0.35}
                          />
                        </g>
                      );
                    })}

                    {/* Axis & ticks */}
                    <line x1={plotX} y1={py + ph - 14} x2={plotX + plotW} y2={py + ph - 14} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
                    {[0, 0.25, 0.5, 0.75, 1].map((f) => {
                      const bp = Math.round(fStart + f * (fEnd - fStart));
                      const tx = plotX + f * plotW;
                      return (
                        <g key={f}>
                          <line x1={tx} y1={py + ph - 14} x2={tx} y2={py + ph - 12} stroke={C.charcoal} strokeWidth={0.5} />
                          <text x={tx} y={py + ph - 6} textAnchor="middle" fontSize={5} fill={C.charcoal}>
                            {bp}
                          </text>
                        </g>
                      );
                    })}
                    <text
                      x={plotX + plotW / 2}
                      y={py + ph}
                      textAnchor="middle"
                      fontSize={PT(J.tickLabelPt)}
                      fill={C.charcoal}
                      {...labels.bindSvgText('cr_x', 'Locus X-Axis', 'Plasmid coordinate (bp)')}
                    >
                      {labels.get('cr_x', 'Plasmid coordinate (bp)')}
                    </text>
                  </g>
                );
              })()}

              {/* Panel b: Ranked Top Guides Table */}
              {(() => {
                const bx = pad;
                const by = layout.sangerY;
                const bw = layout.rightW;
                const bh = layout.sangerH;
                const topY = by + 22;
                const rowH = Math.max(11, Math.min(14, (bh - 36) / 9));
                const maxRows = Math.min(9, Math.max(4, Math.floor((bh - 34) / rowH)));

                const cRank = bx + 2;
                const cSpacer = bx + 14;
                const cPam = bx + (twoCol ? 116 : 82);
                const cStr = bx + (twoCol ? 146 : 102);
                const cCut = bx + (twoCol ? 166 : 116);
                const cGc = bx + (twoCol ? 198 : 140);
                const cScore = bx + (twoCol ? 228 : 162);
                const cOt = bx + bw - 2;

                return (
                  <g>
                    <text data-panel-label="true" x={bx} y={by + 8} fontSize={J.panelLabelPt} fontWeight="bold" fill={C.charcoal}>
                      {formatPanelLabel(1, J)}
                    </text>
                    <text
                      x={bx + 11}
                      y={by + 8}
                      fontSize={PT(J.annotationPt)}
                      fill={C.muted}
                      {...labels.bindSvgText('cr_p1', 'Panel b Subtitle', `Top ${crisprNuclease} guides · ${crisprNuclease === 'SpCas9' ? 'Doench 2014 Rule Set 1' : 'GC & specificity'} · Plasmid-only OT`)}
                    >
                      {labels.get('cr_p1', `Top ${crisprNuclease} guides · ${crisprNuclease === 'SpCas9' ? 'Doench 2014 Rule Set 1' : 'GC & specificity'} · Plasmid-only OT`)}
                    </text>

                    {/* Table headers */}
                    <text x={cRank} y={topY} fontSize={5.2} fontWeight="bold" fill={C.muted}>#</text>
                    <text x={cSpacer} y={topY} fontSize={5.2} fontWeight="bold" fill={C.muted}>20-nt Spacer (5′→3′)</text>
                    <text x={cPam} y={topY} fontSize={5.2} fontWeight="bold" fill={C.muted}>PAM</text>
                    <text x={cStr} y={topY} fontSize={5.2} fontWeight="bold" fill={C.muted}>Str</text>
                    <text x={cCut} y={topY} fontSize={5.2} fontWeight="bold" fill={C.muted}>Cut</text>
                    <text x={cGc} y={topY} fontSize={5.2} fontWeight="bold" fill={C.muted}>GC%</text>
                    <text x={cScore} y={topY} fontSize={5.2} fontWeight="bold" fill={C.muted}>
                      {crisprNuclease === 'SpCas9' ? 'Doench 2014' : 'Score'}
                    </text>
                    <text x={cOt} y={topY} textAnchor="end" fontSize={5.2} fontWeight="bold" fill={C.muted}>
                      {twoCol ? 'Plasmid OT (≤3mm) / Flags' : 'Pl. OT'}
                    </text>
                    <line x1={bx} y1={topY + 3.5} x2={bx + bw} y2={topY + 3.5} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />

                    {crisprGuides.slice(0, maxRows).map((g, i) => {
                      const ry = topY + 12.5 + i * rowH;
                      const isSel = activeGuide?.id === g.id;
                      const dScore = g.doench2014Score;
                      const barW = twoCol ? 42 : 24;
                      return (
                        <g key={g.id}>
                          {isSel && (
                            <rect x={bx} y={ry - 7.5} width={bw} height={rowH - 1} fill={C.blue} fillOpacity={0.09} />
                          )}
                          <text x={cRank} y={ry} fontSize={5.1} fill={C.muted}>{i + 1}</text>
                          <text
                            className="seq-mono"
                            x={cSpacer}
                            y={ry}
                            fontSize={5.2}
                            fontFamily={J.sequenceFont}
                            fontWeight={isSel ? 'bold' : 'normal'}
                            fill={C.charcoal}
                          >
                            {g.spacer}
                          </text>
                          <text
                            className="seq-mono"
                            x={cPam}
                            y={ry}
                            fontSize={5.2}
                            fontFamily={J.sequenceFont}
                            fontWeight="bold"
                            fill={C.teal}
                          >
                            {g.pam}
                          </text>
                          <text x={cStr} y={ry} fontSize={5.2} fill={C.charcoal}>{g.strand > 0 ? '+' : '−'}</text>
                          <text x={cCut} y={ry} fontSize={5.1} fill={C.charcoal}>{g.cutBp}</text>
                          <text x={cGc} y={ry} fontSize={5.1} fill={g.gcPct >= 40 && g.gcPct <= 65 ? C.charcoal : C.orange}>
                            {g.gcPct.toFixed(0)}%
                          </text>
                          {dScore !== null ? (
                            twoCol ? (
                              <g>
                                <rect x={cScore} y={ry - 5} width={barW} height={4.8} fill={C.grid} />
                                <rect
                                  x={cScore}
                                  y={ry - 5}
                                  width={Math.max(1, dScore * barW)}
                                  height={4.8}
                                  fill={dScore >= 0.6 ? C.teal : dScore >= 0.4 ? C.blue : C.orange}
                                />
                                <text x={cScore + barW + 4} y={ry} fontSize={5.1} fontWeight="bold" fill={C.charcoal}>
                                  {(dScore * 100).toFixed(1)}
                                </text>
                              </g>
                            ) : (
                              <text x={cScore} y={ry} fontSize={5.1} fontWeight="bold" fill={dScore >= 0.6 ? C.teal : C.charcoal}>
                                {(dScore * 100).toFixed(0)}
                              </text>
                            )
                          ) : (
                            <text x={cScore} y={ry} fontSize={5} fill={C.muted}>{twoCol ? 'N/A (SpCas9 only)' : 'N/A'}</text>
                          )}
                          <text
                            x={cOt}
                            y={ry}
                            textAnchor="end"
                            fontSize={5}
                            fill={g.polyTFlag || g.plasmidOffTargetExact > 0 ? C.red : C.charcoal}
                          >
                            {twoCol
                              ? `${g.plasmidOffTargetExact}×0mm / ${g.plasmidOffTargetMm1to3}×1–3mm${g.polyTFlag ? ' · TTTT!' : ''}`
                              : `${g.plasmidOffTargetExact}/${g.plasmidOffTargetMm1to3}${g.polyTFlag ? ' T4!' : ''}`}
                          </text>
                        </g>
                      );
                    })}

                    <text x={bx} y={by + bh - 2} fontSize={5} fill={C.muted}>
                      Note: Off-target counts scan this plasmid only (both strands, ≤3 mm) — not a genome-wide off-target search.
                    </text>
                  </g>
                );
              })()}
            </>
          )}

          {/* ── VIEW 5: 6-FRAME TRANSLATION VIEW (COURIER DNA + PROTEIN, MW & pI) ──────── */}
          {viewMode === 'translate' && (
            <>
              {/* Panel a: 6-Frame Start/Stop ORF Map */}
              {(() => {
                const px = pad;
                const py = pad;
                const pw = layout.mapW;
                const ph = layout.mapH;
                const plotX = px + 24;
                const plotW = pw - 32;
                const frames: ReadingFrame[] = [1, 2, 3, -1, -2, -3];
                const rowH = Math.max(9.5, (ph - 22) / 6);
                const featLen = Math.max(3, selectedFeature.end - selectedFeature.start + 1);
                const slice = plasmid.sequence.slice(selectedFeature.start - 1, selectedFeature.end).toUpperCase();

                return (
                  <g>
                    <text data-panel-label="true" x={px} y={py + 8} fontSize={J.panelLabelPt} fontWeight="bold" fill={C.charcoal}>
                      {formatPanelLabel(0, J)}
                    </text>
                    <text
                      x={px + 11}
                      y={py + 8}
                      fontSize={PT(J.annotationPt)}
                      fill={C.muted}
                      {...labels.bindSvgText('tr_p0', 'Panel a Subtitle', `Six-frame ORF map — ${selectedFeature.name} (${selectedFeature.start}–${selectedFeature.end} bp)`)}
                    >
                      {labels.get('tr_p0', `Six-frame ORF map — ${selectedFeature.name} (${selectedFeature.start}–${selectedFeature.end} bp)`)}
                    </text>

                    {frames.map((fr, idx) => {
                      const ry = py + 17 + idx * rowH;
                      const isSel = fr === translationFrame;
                      const oriented = fr > 0 ? slice : reverseComplement(slice);
                      const off = Math.abs(fr) - 1;
                      const starts: number[] = [];
                      const stops: number[] = [];
                      for (let i = off; i + 3 <= oriented.length; i += 3) {
                        const cod = oriented.slice(i, i + 3);
                        const frac = fr > 0 ? i / featLen : 1 - (i + 3) / featLen;
                        if (cod === 'ATG') starts.push(frac);
                        else if (cod === 'TAA' || cod === 'TAG' || cod === 'TGA') stops.push(frac);
                      }
                      return (
                        <g key={fr}>
                          <rect
                            x={plotX}
                            y={ry - 3.5}
                            width={plotW}
                            height={rowH - 2}
                            fill={isSel ? C.blue : C.grid}
                            fillOpacity={isSel ? 0.14 : 0.35}
                            stroke={isSel ? C.blue : 'none'}
                            strokeWidth={0.5}
                          />
                          <text
                            x={plotX - 4}
                            y={ry + 2.5}
                            textAnchor="end"
                            fontSize={5.2}
                            fontWeight={isSel ? 'bold' : 'normal'}
                            fill={isSel ? C.navy : C.charcoal}
                          >
                            {fr > 0 ? `+${fr}` : fr}
                          </text>
                          {starts.map((f, si) => (
                            <line
                              key={`m-${si}`}
                              x1={plotX + f * plotW}
                              y1={ry - 3}
                              x2={plotX + f * plotW}
                              y2={ry + rowH - 6}
                              stroke={C.teal}
                              strokeWidth={0.95}
                            />
                          ))}
                          {stops.map((f, si) => (
                            <line
                              key={`s-${si}`}
                              x1={plotX + f * plotW}
                              y1={ry - 3}
                              x2={plotX + f * plotW}
                              y2={ry + rowH - 6}
                              stroke={C.red}
                              strokeWidth={0.95}
                            />
                          ))}
                        </g>
                      );
                    })}
                    <text x={plotX + plotW} y={py + 8} textAnchor="end" fontSize={5} fill={C.muted}>
                      Teal = ATG (Start) · Red = Stop (*)
                    </text>
                  </g>
                );
              })()}

              {/* Panel b: Aligned DNA + Protein Sequence in Courier with Codon Numbers, MW & pI */}
              {(() => {
                const bx = pad;
                const by = layout.sangerY;
                const bw = layout.rightW;
                const bh = layout.sangerH;
                const codonsPerRow = twoCol ? 18 : 10;
                const maxRows = Math.max(3, Math.min(6, Math.floor((bh - 30) / 23)));
                const startCodon = Math.min(codonWindowStart, Math.max(0, translation.codons.length - 1));
                const sliceCodons = translation.codons.slice(startCodon, startCodon + codonsPerRow * maxRows);
                const leftGutter = 32;
                const usableW = Math.max(80, bw - leftGutter - 6);
                const colStep = usableW / codonsPerRow;

                const subFallback = `Frame ${translationFrame > 0 ? `+${translationFrame}` : translationFrame} translation · ${translation.aaLength} aa · ${translation.mwKda.toFixed(2)} kDa · pI ${translation.pI.toFixed(2)}`;

                return (
                  <g>
                    <text data-panel-label="true" x={bx} y={by + 8} fontSize={J.panelLabelPt} fontWeight="bold" fill={C.charcoal}>
                      {formatPanelLabel(1, J)}
                    </text>
                    <text
                      x={bx + 11}
                      y={by + 8}
                      fontSize={PT(J.annotationPt)}
                      fill={C.muted}
                      {...labels.bindSvgText('tr_p1', 'Panel b Subtitle', subFallback)}
                    >
                      {labels.get('tr_p1', subFallback)}
                    </text>

                    {/* Sequence alignment rows */}
                    {Array.from({ length: Math.ceil(sliceCodons.length / codonsPerRow) }, (_, rIdx) => {
                      const rowCodons = sliceCodons.slice(rIdx * codonsPerRow, (rIdx + 1) * codonsPerRow);
                      if (!rowCodons.length) return null;
                      const ry = by + 23 + rIdx * 23;
                      return (
                        <g key={rIdx}>
                          {/* Gutter: codon number & bp */}
                          <text x={bx + leftGutter - 4} y={ry} textAnchor="end" fontSize={5} fontWeight="bold" fill={C.navy}>
                            aa {rowCodons[0].codonNum}
                          </text>
                          <text x={bx + leftGutter - 4} y={ry + 8} textAnchor="end" fontSize={5} fill={C.muted}>
                            {rowCodons[0].bpStart}
                          </text>

                          {rowCodons.map((c, cIdx) => {
                            const cx = bx + leftGutter + (cIdx + 0.5) * colStep;
                            const isStart = c.aa === 'M';
                            const isStop = c.aa === '*';
                            return (
                              <g key={c.codonNum}>
                                {(c.codonNum === 1 || c.codonNum % 5 === 0) && (
                                  <text x={cx} y={ry - 7} textAnchor="middle" fontSize={5} fill={C.muted}>
                                    {c.codonNum}
                                  </text>
                                )}
                                <text
                                  className="seq-mono"
                                  x={cx}
                                  y={ry}
                                  textAnchor="middle"
                                  fontSize={5.6}
                                  fontWeight="bold"
                                  fontFamily={J.sequenceFont}
                                  fill={isStop ? C.red : isStart ? C.teal : C.navy}
                                >
                                  {c.aa}
                                </text>
                                <text
                                  className="seq-mono"
                                  x={cx}
                                  y={ry + 8}
                                  textAnchor="middle"
                                  fontSize={5.1}
                                  fontFamily={J.sequenceFont}
                                  fill={isStop ? C.red : C.charcoal}
                                >
                                  {c.dna}
                                </text>
                              </g>
                            );
                          })}
                        </g>
                      );
                    })}

                    {/* Biochemical summary footer */}
                    <text x={bx} y={by + bh - 2} fontSize={5.1} fill={C.muted}>
                      Standard genetic code (Table 1) · Showing aa {startCodon + 1}–{Math.min(translation.codons.length, startCodon + sliceCodons.length)} of {translation.codons.length} · MW {translation.mwKda.toFixed(2)} kDa · pI {translation.pI.toFixed(2)} (Bjellqvist 1993) · Net charge (pH 7.4): {translation.netChargePh74 >= 0 ? '+' : ''}{translation.netChargePh74.toFixed(2)}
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
