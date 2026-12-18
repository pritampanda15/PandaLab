/**
 * Hierarchical Drawable Cytometry Gating Engine & Batch MFI Analytics
 * Supports:
 *  - Editable Polygon (ray-casting), Rectangle, Ellipse (arbitrary rotation), and Quadrant gates
 *  - Arbitrary parent -> child gate trees (including downstream gates attached to quadrant subsets)
 *  - Batch multi-sample evaluation with cross-sample summary statistics via src/lib/stats.ts
 *  - Sample x Marker MFI matrix computation for publication heatmaps
 *  - Named gate template serialization helpers
 */

import { summarize, Summary } from '../../lib/stats';
import { computeMedian, computeMedianFloat, FcsDataset, resolveChannel } from './fcsParser';

export type GateShapeType = 'polygon' | 'rectangle' | 'ellipse' | 'quadrant';
export type QuadrantKey = 'UL' | 'UR' | 'LR' | 'LL';
export type GateColorSlot = 'blue' | 'red' | 'teal' | 'navy' | 'orange';

export interface PolygonGeometry {
  points: [number, number][];
}

export interface RectGeometry {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

export interface EllipseGeometry {
  cx: number;
  cy: number;
  rx: number;
  ry: number;
  angleRad?: number;
}

export interface QuadrantGeometry {
  x: number;
  y: number;
  labels: Record<QuadrantKey, string>;
}

export interface GateNode {
  id: string;
  name: string;
  /** 'root', another gate id, or a quadrant child id `${gateId}:UL|UR|LR|LL` */
  parentId: string;
  /** Channel shortName (or stain/display fallback) */
  xChannel: string;
  yChannel: string;
  type: GateShapeType;
  colorSlot: GateColorSlot;
  polygon?: [number, number][];
  rect?: RectGeometry;
  ellipse?: EllipseGeometry;
  quadrant?: QuadrantGeometry;
}

export interface GateTemplate {
  id: string;
  name: string;
  createdAt: string;
  gates: GateNode[];
}

export interface BiaxialPanelConfig {
  id: string;
  parentId: string;
  xChannel: string;
  yChannel: string;
}

export interface PopulationResult {
  id: string;
  gateId: string;
  quadrant?: QuadrantKey;
  name: string;
  parentId: string;
  parentName: string;
  depth: number;
  indices: number[];
  count: number;
  pctParent: number;
  pctTotal: number;
  xChannel: string;
  yChannel: string;
  type: GateShapeType | 'root';
  colorSlot: GateColorSlot;
}

export interface GateTreeEvaluation {
  populations: PopulationResult[];
  byId: Record<string, PopulationResult>;
  totalEvents: number;
}

export interface BatchPopulationRow {
  sampleId: string;
  sampleName: string;
  populationId: string;
  populationName: string;
  parentName: string;
  count: number;
  pctParent: number;
  pctTotal: number;
  medianMfi: number;
}

export interface BatchEvaluationResult {
  perSample: {
    sampleId: string;
    sampleName: string;
    evaluation: GateTreeEvaluation;
  }[];
  rows: BatchPopulationRow[];
  summaryByPop: Record<string, { name: string; pctParent: Summary; pctTotal: Summary }>;
}

export interface MfiHeatmapData {
  sampleIds: string[];
  sampleNames: string[];
  markerShortNames: string[];
  markerLabels: string[];
  /** [sampleIdx][markerIdx] raw median fluorescence intensity */
  rawMedians: number[][];
  /** [sampleIdx][markerIdx] median asinh(FI / cofactor) */
  asinhMedians: number[][];
  /** [sampleIdx][markerIdx] per-marker column z-score across samples */
  zScores: number[][];
  minAsinh: number;
  maxAsinh: number;
  maxAbsZ: number;
  populationName: string;
}

export const QUADRANT_KEYS: QuadrantKey[] = ['UL', 'UR', 'LR', 'LL'];

export function makeQuadrantPopId(gateId: string, q: QuadrantKey): string {
  return `${gateId}:${q}`;
}

export function parseQuadrantPopId(popId: string): { gateId: string; quadrant: QuadrantKey } | null {
  const m = popId.match(/^(.+):(UL|UR|LR|LL)$/);
  if (!m) return null;
  return { gateId: m[1], quadrant: m[2] as QuadrantKey };
}

/** Exact ray-casting point-in-polygon test in normalized [0..1] space */
export function pointInPolygon(x: number, y: number, poly: [number, number][]): boolean {
  const n = poly.length;
  if (n < 3) return false;
  let inside = false;
  for (let i = 0, j = n - 1; i < n; j = i++) {
    const xi = poly[i][0];
    const yi = poly[i][1];
    const xj = poly[j][0];
    const yj = poly[j][1];
    const intersect = yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi + 1e-18) + xi;
    if (intersect) inside = !inside;
  }
  return inside;
}

/** Point-in-rectangle test handling inverted drag bounds cleanly */
export function pointInRect(x: number, y: number, rect: RectGeometry): boolean {
  const minX = Math.min(rect.x1, rect.x2);
  const maxX = Math.max(rect.x1, rect.x2);
  const minY = Math.min(rect.y1, rect.y2);
  const maxY = Math.max(rect.y1, rect.y2);
  return x >= minX && x <= maxX && y >= minY && y <= maxY;
}

/** Point-in-ellipse test supporting optional rotation angle (radians) */
export function pointInEllipse(x: number, y: number, e: EllipseGeometry): boolean {
  const rx = Math.max(1e-6, Math.abs(e.rx));
  const ry = Math.max(1e-6, Math.abs(e.ry));
  const dx = x - e.cx;
  const dy = y - e.cy;
  if (!e.angleRad) {
    const nx = dx / rx;
    const ny = dy / ry;
    return nx * nx + ny * ny <= 1.0;
  }
  const cosA = Math.cos(-e.angleRad);
  const sinA = Math.sin(-e.angleRad);
  const rxp = (dx * cosA - dy * sinA) / rx;
  const ryp = (dx * sinA + dy * cosA) / ry;
  return rxp * rxp + ryp * ryp <= 1.0;
}

export function classifyQuadrant(x: number, y: number, qx: number, qy: number): QuadrantKey {
  if (x < qx && y >= qy) return 'UL';
  if (x >= qx && y >= qy) return 'UR';
  if (x >= qx && y < qy) return 'LR';
  return 'LL';
}

/** Default editable 4-step immune gating cascade replacing previously hardcoded gates */
export function createDefaultGateTree(): GateNode[] {
  return [
    {
      id: 'gate_lymph',
      name: 'Lymphocytes',
      parentId: 'root',
      xChannel: 'FSC-A',
      yChannel: 'SSC-A',
      type: 'ellipse',
      colorSlot: 'navy',
      ellipse: { cx: 0.34, cy: 0.19, rx: 0.15, ry: 0.12, angleRad: 0 },
    },
    {
      id: 'gate_singlets',
      name: 'Singlets',
      parentId: 'gate_lymph',
      xChannel: 'FSC-A',
      yChannel: 'FSC-H',
      type: 'polygon',
      colorSlot: 'teal',
      polygon: [
        [0.14, 0.22],
        [0.56, 0.63],
        [0.56, 0.47],
        [0.14, 0.06],
      ],
    },
    {
      id: 'gate_tcells',
      name: 'CD4 / CD8',
      parentId: 'gate_singlets',
      xChannel: 'BV421-A',
      yChannel: 'APC-A',
      type: 'quadrant',
      colorSlot: 'navy',
      quadrant: {
        x: 0.46,
        y: 0.46,
        labels: {
          UL: 'CD8⁺ T',
          UR: 'CD4⁺CD8⁺',
          LR: 'CD4⁺ T',
          LL: 'CD4⁻CD8⁻',
        },
      },
    },
    {
      id: 'gate_exhaustion',
      name: 'PD-1 / TIM-3',
      parentId: 'gate_tcells:UL',
      xChannel: 'PE-A',
      yChannel: 'BV711-A',
      type: 'quadrant',
      colorSlot: 'red',
      quadrant: {
        x: 0.48,
        y: 0.48,
        labels: {
          UL: 'TIM-3⁺',
          UR: 'Exh (PD-1⁺TIM-3⁺)',
          LR: 'PD-1⁺',
          LL: 'Eff (PD-1⁻TIM-3⁻)',
        },
      },
    },
  ];
}

export function createDefaultPanelConfigs(): BiaxialPanelConfig[] {
  return [
    { id: 'panel_0', parentId: 'root', xChannel: 'FSC-A', yChannel: 'SSC-A' },
    { id: 'panel_1', parentId: 'gate_lymph', xChannel: 'FSC-A', yChannel: 'FSC-H' },
    { id: 'panel_2', parentId: 'gate_singlets', xChannel: 'BV421-A', yChannel: 'APC-A' },
    { id: 'panel_3', parentId: 'gate_tcells:UL', xChannel: 'PE-A', yChannel: 'BV711-A' },
  ];
}

/**
 * Evaluate the complete hierarchical gate tree on a dataset.
 * Performs breadth-first traversal from 'root' so arbitrary parent->child nesting works reliably
 * and cycles or orphaned references are safely handled.
 */
export function evaluateGateTree(dataset: FcsDataset, gates: GateNode[]): GateTreeEvaluation {
  const N = dataset.eventCount;
  const allIndices = new Array<number>(N);
  for (let i = 0; i < N; i++) allIndices[i] = i;

  const rootPop: PopulationResult = {
    id: 'root',
    gateId: 'root',
    name: 'All Events',
    parentId: '',
    parentName: '—',
    depth: 0,
    indices: allIndices,
    count: N,
    pctParent: 100,
    pctTotal: 100,
    xChannel: dataset.channels[0]?.shortName || '',
    yChannel: dataset.channels[1]?.shortName || dataset.channels[0]?.shortName || '',
    type: 'root',
    colorSlot: 'navy',
  };

  const populations: PopulationResult[] = [rootPop];
  const byId: Record<string, PopulationResult> = { root: rootPop };

  // Index children by parentId
  const childrenByParent = new Map<string, GateNode[]>();
  for (const g of gates) {
    const list = childrenByParent.get(g.parentId) || [];
    list.push(g);
    childrenByParent.set(g.parentId, list);
  }

  const visitedGates = new Set<string>();

  const visitParent = (parentId: string, depth: number) => {
    const parentPop = byId[parentId];
    if (!parentPop) return;
    const childGates = childrenByParent.get(parentId);
    if (!childGates || childGates.length === 0) return;

    for (const gate of childGates) {
      if (visitedGates.has(gate.id)) continue;
      visitedGates.add(gate.id);

      const xCh = resolveChannel(dataset, gate.xChannel, 0);
      const yCh = resolveChannel(dataset, gate.yChannel, Math.min(1, dataset.channels.length - 1));
      const xs = xCh.norm;
      const ys = yCh.norm;
      const parentIdx = parentPop.indices;
      const parentCount = parentIdx.length;

      if (gate.type === 'quadrant' && gate.quadrant) {
        const q = gate.quadrant;
        const buckets: Record<QuadrantKey, number[]> = { UL: [], UR: [], LR: [], LL: [] };
        for (let k = 0; k < parentCount; k++) {
          const ev = parentIdx[k];
          buckets[classifyQuadrant(xs[ev], ys[ev], q.x, q.y)].push(ev);
        }
        // Register each quadrant as a population node so downstream gates can attach to it
        for (const qk of QUADRANT_KEYS) {
          const qId = makeQuadrantPopId(gate.id, qk);
          const idx = buckets[qk];
          const pop: PopulationResult = {
            id: qId,
            gateId: gate.id,
            quadrant: qk,
            name: q.labels[qk] || `${gate.name} ${qk}`,
            parentId,
            parentName: parentPop.name,
            depth: depth + 1,
            indices: idx,
            count: idx.length,
            pctParent: parentCount > 0 ? (idx.length / parentCount) * 100 : 0,
            pctTotal: N > 0 ? (idx.length / N) * 100 : 0,
            xChannel: gate.xChannel,
            yChannel: gate.yChannel,
            type: 'quadrant',
            colorSlot: qk === 'UR' && gate.colorSlot === 'red' ? 'red' : gate.colorSlot,
          };
          populations.push(pop);
          byId[qId] = pop;
          visitParent(qId, depth + 1);
        }
      } else {
        const passed: number[] = [];
        if (gate.type === 'polygon' && gate.polygon && gate.polygon.length >= 3) {
          const poly = gate.polygon;
          for (let k = 0; k < parentCount; k++) {
            const ev = parentIdx[k];
            if (pointInPolygon(xs[ev], ys[ev], poly)) passed.push(ev);
          }
        } else if (gate.type === 'rectangle' && gate.rect) {
          const rect = gate.rect;
          for (let k = 0; k < parentCount; k++) {
            const ev = parentIdx[k];
            if (pointInRect(xs[ev], ys[ev], rect)) passed.push(ev);
          }
        } else if (gate.type === 'ellipse' && gate.ellipse) {
          const ell = gate.ellipse;
          for (let k = 0; k < parentCount; k++) {
            const ev = parentIdx[k];
            if (pointInEllipse(xs[ev], ys[ev], ell)) passed.push(ev);
          }
        }
        const pop: PopulationResult = {
          id: gate.id,
          gateId: gate.id,
          name: gate.name,
          parentId,
          parentName: parentPop.name,
          depth: depth + 1,
          indices: passed,
          count: passed.length,
          pctParent: parentCount > 0 ? (passed.length / parentCount) * 100 : 0,
          pctTotal: N > 0 ? (passed.length / N) * 100 : 0,
          xChannel: gate.xChannel,
          yChannel: gate.yChannel,
          type: gate.type,
          colorSlot: gate.colorSlot,
        };
        populations.push(pop);
        byId[gate.id] = pop;
        visitParent(gate.id, depth + 1);
      }
    }
  };

  visitParent('root', 0);

  return { populations, byId, totalEvents: N };
}

/** Delete a gate and all of its descendant gates (including children of its quadrant sub-populations) */
export function deleteGateCascade(gates: GateNode[], gateId: string): GateNode[] {
  const toRemove = new Set<string>([gateId]);
  let changed = true;
  while (changed) {
    changed = false;
    for (const g of gates) {
      if (toRemove.has(g.id)) continue;
      const parsedParent = parseQuadrantPopId(g.parentId);
      const parentGateId = parsedParent ? parsedParent.gateId : g.parentId;
      if (toRemove.has(g.parentId) || toRemove.has(parentGateId)) {
        toRemove.add(g.id);
        changed = true;
      }
    }
  }
  return gates.filter((g) => !toRemove.has(g.id));
}

/** Rename either a shape gate or a specific quadrant label */
export function renameGateOrQuadrant(gates: GateNode[], popId: string, newName: string): GateNode[] {
  const trimmed = newName.trim();
  if (!trimmed) return gates;
  const parsed = parseQuadrantPopId(popId);
  if (parsed) {
    return gates.map((g) =>
      g.id === parsed.gateId && g.quadrant
        ? { ...g, quadrant: { ...g.quadrant, labels: { ...g.quadrant.labels, [parsed.quadrant]: trimmed } } }
        : g,
    );
  }
  return gates.map((g) => (g.id === popId ? { ...g, name: trimmed } : g));
}

/** Compute centroid [x, y] in normalized [0..1] coordinates for clean gate annotation placement */
export function getGateCentroid(gate: GateNode): [number, number] {
  if (gate.type === 'ellipse' && gate.ellipse) {
    return [gate.ellipse.cx, Math.min(0.95, gate.ellipse.cy + gate.ellipse.ry + 0.03)];
  }
  if (gate.type === 'rectangle' && gate.rect) {
    const cx = (gate.rect.x1 + gate.rect.x2) / 2;
    const topY = Math.max(gate.rect.y1, gate.rect.y2);
    return [cx, Math.min(0.95, topY + 0.03)];
  }
  if (gate.type === 'polygon' && gate.polygon && gate.polygon.length > 0) {
    let sx = 0;
    let maxY = 0;
    for (const [px, py] of gate.polygon) {
      sx += px;
      if (py > maxY) maxY = py;
    }
    return [sx / gate.polygon.length, Math.min(0.95, maxY + 0.03)];
  }
  if (gate.type === 'quadrant' && gate.quadrant) {
    return [gate.quadrant.x, gate.quadrant.y];
  }
  return [0.5, 0.5];
}

/** Apply the active gate tree to all loaded batch samples and aggregate per-sample & summary statistics */
export function evaluateBatchGateTree(
  samples: FcsDataset[],
  gates: GateNode[],
  mfiChannelRef?: string,
): BatchEvaluationResult {
  const perSample = samples.map((sample) => ({
    sampleId: sample.id,
    sampleName: sample.name,
    evaluation: evaluateGateTree(sample, gates),
  }));

  const rows: BatchPopulationRow[] = [];
  const pctParentMap = new Map<string, { name: string; pVals: number[]; tVals: number[] }>();

  for (let sIdx = 0; sIdx < samples.length; sIdx++) {
    const sample = samples[sIdx];
    const evalRes = perSample[sIdx].evaluation;
    const mfiCh = mfiChannelRef
      ? resolveChannel(sample, mfiChannelRef, Math.min(5, sample.channels.length - 1))
      : sample.channels.find((c) => !c.isScatter) || sample.channels[0];

    for (const pop of evalRes.populations) {
      const mfi = mfiCh ? computeMedian(mfiCh.raw, pop.indices) : 0;
      rows.push({
        sampleId: sample.id,
        sampleName: sample.name,
        populationId: pop.id,
        populationName: pop.name,
        parentName: pop.parentName,
        count: pop.count,
        pctParent: pop.pctParent,
        pctTotal: pop.pctTotal,
        medianMfi: mfi,
      });
      const bucket = pctParentMap.get(pop.id) || { name: pop.name, pVals: [], tVals: [] };
      bucket.pVals.push(pop.pctParent);
      bucket.tVals.push(pop.pctTotal);
      pctParentMap.set(pop.id, bucket);
    }
  }

  const summaryByPop: Record<string, { name: string; pctParent: Summary; pctTotal: Summary }> = {};
  for (const [popId, bucket] of pctParentMap.entries()) {
    summaryByPop[popId] = {
      name: bucket.name,
      pctParent: summarize(bucket.pVals),
      pctTotal: summarize(bucket.tVals),
    };
  }

  return { perSample, rows, summaryByPop };
}

/**
 * Compute Sample x Marker MFI matrix for a selected gated population across loaded samples.
 * Returns raw FI medians, asinh-transformed medians, and per-marker Z-scores across samples.
 */
export function computeSampleMarkerMfiHeatmap(
  samples: FcsDataset[],
  gates: GateNode[],
  populationId: string,
): MfiHeatmapData {
  if (samples.length === 0) {
    return {
      sampleIds: [],
      sampleNames: [],
      markerShortNames: [],
      markerLabels: [],
      rawMedians: [],
      asinhMedians: [],
      zScores: [],
      minAsinh: 0,
      maxAsinh: 1,
      maxAbsZ: 1,
      populationName: 'All Events',
    };
  }

  // Choose fluorescence markers from the first sample (fallback to all channels if scatter-only)
  const firstFluor = samples[0].channels.filter((c) => !c.isScatter);
  const targetChannels = firstFluor.length > 0 ? firstFluor : samples[0].channels;
  const markerShortNames = targetChannels.map((c) => c.shortName);
  const markerLabels = targetChannels.map((c) => c.stainName || c.displayLabel);

  const sampleIds: string[] = [];
  const sampleNames: string[] = [];
  const rawMedians: number[][] = [];
  const asinhMedians: number[][] = [];
  let populationName = 'All Events';
  let minAsinh = Infinity;
  let maxAsinh = -Infinity;

  for (const sample of samples) {
    const evalRes = evaluateGateTree(sample, gates);
    const pop = evalRes.byId[populationId] || evalRes.byId.root;
    populationName = pop.name;
    sampleIds.push(sample.id);
    sampleNames.push(sample.name.replace(/\.[^.]+$/, ''));

    const rowRaw: number[] = [];
    const rowAsinh: number[] = [];
    const safeC = Math.max(1, sample.cofactor);

    for (let m = 0; m < markerShortNames.length; m++) {
      const ch = resolveChannel(sample, markerShortNames[m], targetChannels[m].index);
      const medRaw = computeMedianFloat(ch.raw, pop.indices);
      const medAsinh = Math.asinh(medRaw / safeC);
      rowRaw.push(Math.round(medRaw));
      rowAsinh.push(medAsinh);
      if (medAsinh < minAsinh) minAsinh = medAsinh;
      if (medAsinh > maxAsinh) maxAsinh = medAsinh;
    }
    rawMedians.push(rowRaw);
    asinhMedians.push(rowAsinh);
  }

  if (!Number.isFinite(minAsinh) || !Number.isFinite(maxAsinh) || maxAsinh <= minAsinh) {
    minAsinh = 0;
    maxAsinh = 1;
  }

  // Column-wise Z-scores across samples per marker
  const zScores: number[][] = samples.map(() => new Array<number>(markerShortNames.length).fill(0));
  let maxAbsZ = 1;
  for (let m = 0; m < markerShortNames.length; m++) {
    const colVals = asinhMedians.map((r) => r[m]);
    const stats = summarize(colVals);
    for (let s = 0; s < samples.length; s++) {
      const z = stats.sd > 1e-6 ? (colVals[s] - stats.mean) / stats.sd : 0;
      zScores[s][m] = z;
      if (Math.abs(z) > maxAbsZ) maxAbsZ = Math.abs(z);
    }
  }

  return {
    sampleIds,
    sampleNames,
    markerShortNames,
    markerLabels,
    rawMedians,
    asinhMedians,
    zScores,
    minAsinh,
    maxAsinh,
    maxAbsZ,
    populationName,
  };
}
