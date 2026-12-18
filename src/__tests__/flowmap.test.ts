import React, { act } from 'react';
import { createRoot } from 'react-dom/client';
import { describe, expect, it, vi } from 'vitest';
import { buildFigureConfig, DEFAULT_STYLE_OVERRIDES } from '../lib/journalPresets';
import { runNatureQCAudit, serializePublicationSvg } from '../lib/figureExporter';
import { FlowMapStudio } from '../modules/flowmap/FlowMapStudio';
import {
  applyCompensation,
  computeHistogram,
  computeMedian,
  computeMedianFloat,
  createIdentityMatrix,
  generateDemoCohort,
  getChannelAxisTicks,
  invertMatrix,
  normalizedToRaw,
  parseCytometryCsv,
  parseFcsBuffer,
  rawToNormalized,
  resolveChannel,
  retransformDataset,
} from '../modules/flowmap/fcsParser';
import {
  classifyQuadrant,
  computeSampleMarkerMfiHeatmap,
  createDefaultGateTree,
  deleteGateCascade,
  evaluateBatchGateTree,
  evaluateGateTree,
  GateNode,
  getGateCentroid,
  makeQuadrantPopId,
  pointInEllipse,
  pointInPolygon,
  pointInRect,
  renameGateOrQuadrant,
} from '../modules/flowmap/gatingEngine';
import {
  extractClusteringFeatures,
  runFlowDimRedPipeline,
  runFlowSom,
  runUmapEmbedding,
  trainSomGrid,
  wardHierarchicalCluster,
} from '../modules/flowmap/flowClustering';
import { parseFlowJoWsp } from '../modules/flowmap/wspParser';
import { generateFlowMapCode } from '../modules/flowmap/codegen';
import {
  buildClusterPalette,
  contrastTextOnHex,
  divergingHeatmapColor,
  sequentialHeatmapColor,
} from '../modules/flowmap/heatmapColor';

function buildTestFcsWithSpillover(
  events: [number, number, number][],
  spillMatrix: [[number, number], [number, number]],
): ArrayBuffer {
  const nTot = events.length;
  const spillStr = `2,FL1-A,FL2-A,${spillMatrix[0][0]},${spillMatrix[0][1]},${spillMatrix[1][0]},${spillMatrix[1][1]}`;
  const textSeg =
    `/$TOT/${nTot}/$PAR/3/$DATATYPE/F/$BYTEORD/1,2,3,4` +
    `/$P1N/FSC-A/$P1B/32/$P1R/262144` +
    `/$P2N/FL1-A/$P2S/CD4-FITC/$P2B/32/$P2R/262144` +
    `/$P3N/FL2-A/$P3S/CD8-PE/$P3B/32/$P3R/262144` +
    `/$SPILLOVER/${spillStr}/`;

  const textStart = 58;
  const textEnd = textStart + textSeg.length - 1;
  const dataStart = textEnd + 1;
  const dataBytes = nTot * 3 * 4;
  const dataEnd = dataStart + dataBytes - 1;

  const header =
    'FCS3.1    ' +
    String(textStart).padStart(8, ' ') +
    String(textEnd).padStart(8, ' ') +
    String(dataStart).padStart(8, ' ') +
    String(dataEnd).padStart(8, ' ') +
    '       0       0';

  const buf = new ArrayBuffer(dataEnd + 1);
  const u8 = new Uint8Array(buf);
  for (let i = 0; i < header.length; i++) u8[i] = header.charCodeAt(i);
  for (let i = 0; i < textSeg.length; i++) u8[textStart + i] = textSeg.charCodeAt(i);

  const dv = new DataView(buf);
  let off = dataStart;
  for (const [fsc, fl1, fl2] of events) {
    dv.setFloat32(off, fsc, true);
    dv.setFloat32(off + 4, fl1, true);
    dv.setFloat32(off + 8, fl2, true);
    off += 12;
  }
  return buf;
}

describe('FlowMap FCS Parser & Live Spillover Compensation', () => {
  it('parses $SPILLOVER, recovers true compensated signals via C = U * S^-1, and supports live editing', () => {
    // True biological signals: (1000, 0) and (0, 2000)
    // Spillover S: 25% of FL1 spills into FL2, 10% of FL2 spills into FL1
    const S: [[number, number], [number, number]] = [
      [1.0, 0.25],
      [0.1, 1.0],
    ];
    const measured: [number, number, number][] = [
      [100000, 1000 * S[0][0] + 0 * S[1][0], 1000 * S[0][1] + 0 * S[1][1]], // (1000, 250)
      [120000, 0 * S[0][0] + 2000 * S[1][0], 0 * S[0][1] + 2000 * S[1][1]], // (200, 2000)
      [150000, 500 * S[0][0] + 500 * S[1][0], 500 * S[0][1] + 500 * S[1][1]], // (550, 625)
    ];

    const buf = buildTestFcsWithSpillover(measured, S);
    const parsed = parseFcsBuffer(buf, 'comp_test.fcs', 150, true);

    expect(parsed.hasSpillover).toBe(true);
    expect(parsed.compensated).toBe(true);
    expect(parsed.spilloverChannels).toEqual(['FL1-A', 'FL2-A']);

    // Compensated raw values must recover exact true signals
    expect(parsed.channels[1].raw[0]).toBeCloseTo(1000, 2);
    expect(parsed.channels[2].raw[0]).toBeCloseTo(0, 2);
    expect(parsed.channels[1].raw[1]).toBeCloseTo(0, 2);
    expect(parsed.channels[2].raw[1]).toBeCloseTo(2000, 2);
    expect(parsed.channels[1].raw[2]).toBeCloseTo(500, 2);
    expect(parsed.channels[2].raw[2]).toBeCloseTo(500, 2);

    // Uncompensated arrays must remain intact
    expect(parsed.channels[2].uncompRaw[0]).toBeCloseTo(250, 2);
    expect(parsed.channels[1].uncompRaw[1]).toBeCloseTo(200, 2);

    // Toggling compensation OFF restores original measured values
    const uncomp = applyCompensation(parsed, S, false, 150);
    expect(uncomp.compensated).toBe(false);
    expect(uncomp.channels[2].raw[0]).toBeCloseTo(250, 2);

    // Live editing matrix cell changes compensated values immediately
    const edited = applyCompensation(parsed, [[1, 0.5], [0, 1]], true, 150);
    expect(edited.compensated).toBe(true);
    // U = (1000, 250), S^-1 = [[1, -0.5], [0, 1]] => FL2_comp = 1000*(-0.5) + 250 = -250
    expect(edited.channels[2].raw[0]).toBeCloseTo(-250, 1);

    // Singular matrix is caught cleanly with compensationError
    const singular = applyCompensation(parsed, [[1, 1], [1, 1]], true, 150);
    expect(singular.compensated).toBe(false);
    expect(singular.compensationError).toMatch(/singular/i);
  });

  it('inverts matrices, parses CSV with identity spillover, retransforms cofactor, and round-trips physical coords', () => {
    const inv = invertMatrix([
      [2, 1],
      [5, 3],
    ]);
    expect(inv).not.toBeNull();
    expect(inv![0][0]).toBeCloseTo(3, 6);
    expect(inv![0][1]).toBeCloseTo(-1, 6);
    expect(invertMatrix([[1, 2], [2, 4]])).toBeNull();
    expect(createIdentityMatrix(3)).toEqual([
      [1, 0, 0],
      [0, 1, 0],
      [0, 0, 1],
    ]);

    const csv = 'FSC-A,SSC-A,CD4-BV421,CD8-APC\n80000,40000,1200,50\n90000,45000,100,2400\n75000,35000,1500,80\n';
    const ds = parseCytometryCsv(csv, 'panel.csv', 150);
    expect(ds.eventCount).toBe(3);
    expect(ds.spilloverChannels).toEqual(['CD4-BV421', 'CD8-APC']);
    expect(ds.spilloverMatrix).toEqual([
      [1, 0],
      [0, 1],
    ]);

    const ret = retransformDataset(ds, 300);
    expect(ret.cofactor).toBe(300);
    expect(ret.channels[2].raw[0]).toBe(1200);

    // Coordinate conversion round-trip
    const cohort = generateDemoCohort('tumor', 202, 150);
    const pd1 = resolveChannel(cohort, 'PD-1-PE');
    expect(pd1.shortName).toBe('PE-A');
    const nVal = rawToNormalized(2500, pd1, 150);
    expect(normalizedToRaw(nVal, pd1, 150)).toBeCloseTo(2500, 1);

    const ticks = getChannelAxisTicks(pd1, 150);
    expect(ticks.length).toBeGreaterThanOrEqual(2);

    const hist = computeHistogram(pd1.norm, [0, 1, 2, 3, 4, 5], 24);
    expect(hist.length).toBe(24);
    expect(Math.max(...hist)).toBeCloseTo(1, 5);
    expect(computeMedian(new Float32Array([10, 40, 20, 80, 30]), [0, 1, 2, 3, 4])).toBe(30);
    expect(computeMedianFloat(new Float32Array([1, 2, 3, 4]), [0, 1, 2, 3])).toBeCloseTo(2.5, 5);
  });
});

describe('FlowMap Hierarchical Drawable Gating & Batch MFI Engine', () => {
  it('accurately evaluates polygon, rectangle, rotated ellipse, and quadrant geometry', () => {
    // Concave L-shaped polygon
    const lPoly: [number, number][] = [
      [0.1, 0.1],
      [0.8, 0.1],
      [0.8, 0.3],
      [0.3, 0.3],
      [0.3, 0.8],
      [0.1, 0.8],
    ];
    expect(pointInPolygon(0.2, 0.2, lPoly)).toBe(true);
    expect(pointInPolygon(0.2, 0.6, lPoly)).toBe(true);
    expect(pointInPolygon(0.6, 0.6, lPoly)).toBe(false); // concave notch

    // Rectangle (handles inverted x2 < x1)
    expect(pointInRect(0.4, 0.5, { x1: 0.7, y1: 0.8, x2: 0.2, y2: 0.3 })).toBe(true);
    expect(pointInRect(0.1, 0.5, { x1: 0.7, y1: 0.8, x2: 0.2, y2: 0.3 })).toBe(false);

    // Rotated ellipse (45 deg, major axis along y = x)
    const rotE = { cx: 0.5, cy: 0.5, rx: 0.25, ry: 0.05, angleRad: Math.PI / 4 };
    expect(pointInEllipse(0.62, 0.62, rotE)).toBe(true); // along major axis
    expect(pointInEllipse(0.62, 0.38, rotE)).toBe(false); // along minor axis (outside)

    // Quadrants
    expect(classifyQuadrant(0.2, 0.8, 0.5, 0.5)).toBe('UL');
    expect(classifyQuadrant(0.8, 0.8, 0.5, 0.5)).toBe('UR');
    expect(classifyQuadrant(0.8, 0.2, 0.5, 0.5)).toBe('LR');
    expect(classifyQuadrant(0.2, 0.2, 0.5, 0.5)).toBe('LL');
  });

  it('evaluates hierarchical gate trees, cascade deletes, renames, and batch MFI heatmaps', () => {
    const healthy = generateDemoCohort('healthy', 101, 150);
    const treated = generateDemoCohort('treated', 303, 150);
    const tumor = generateDemoCohort('tumor', 202, 150);
    const gates = createDefaultGateTree();

    const evalTumor = evaluateGateTree(tumor, gates);
    const evalHealthy = evaluateGateTree(healthy, gates);

    expect(evalTumor.byId.root.count).toBe(24000);
    expect(evalTumor.byId.gate_lymph.pctTotal).toBeGreaterThan(35);
    expect(evalTumor.byId.gate_lymph.pctTotal).toBeLessThan(60);
    expect(evalTumor.byId.gate_singlets.pctParent).toBeGreaterThan(80);

    // Exhausted CD8+ (UR of PD-1/TIM-3) must be far higher in Tumor TIL than Healthy PBMC
    const exhPopId = makeQuadrantPopId('gate_exhaustion', 'UR');
    expect(evalTumor.byId[exhPopId].pctParent).toBeGreaterThan(35);
    expect(evalHealthy.byId[exhPopId].pctParent).toBeLessThan(12);

    // Rename gate & quadrant child
    const renamed = renameGateOrQuadrant(gates, exhPopId, 'Terminally Exhausted');
    expect(renamed.find((g) => g.id === 'gate_exhaustion')?.quadrant?.labels.UR).toBe('Terminally Exhausted');
    const renamedShape = renameGateOrQuadrant(renamed, 'gate_lymph', 'Live Lymphs');
    expect(renamedShape.find((g) => g.id === 'gate_lymph')?.name).toBe('Live Lymphs');
    expect(getGateCentroid(renamedShape[0])[0]).toBeCloseTo(0.34, 2);

    // Cascade delete removing CD4/CD8 quadrant must also remove downstream PD-1/TIM-3 gate
    const pruned = deleteGateCascade(gates, 'gate_tcells');
    expect(pruned.map((g) => g.id)).toEqual(['gate_lymph', 'gate_singlets']);

    // Batch multi-sample evaluation & Sample x Marker MFI heatmap
    const batch = evaluateBatchGateTree([healthy, treated, tumor], gates, 'PE-A');
    expect(batch.perSample.length).toBe(3);
    expect(batch.rows.length).toBe(evalTumor.populations.length * 3);
    expect(batch.summaryByPop[exhPopId].pctParent.n).toBe(3);

    const cd8PopId = makeQuadrantPopId('gate_tcells', 'UL');
    const mfi = computeSampleMarkerMfiHeatmap([healthy, treated, tumor], gates, cd8PopId);
    expect(mfi.sampleNames.length).toBe(3);
    expect(mfi.markerShortNames).toEqual(['BV421-A', 'APC-A', 'PE-A', 'BV711-A']);
    // Tumor TIL CD8+ T cells have higher PD-1 (marker index 2) median asinh than Healthy PBMC
    expect(mfi.asinhMedians[2][2]).toBeGreaterThan(mfi.asinhMedians[0][2]);
    // Column Z-scores across samples sum to ~0 for every marker
    for (let m = 0; m < mfi.markerShortNames.length; m++) {
      const colSum = mfi.zScores.reduce((acc, row) => acc + row[m], 0);
      expect(colSum).toBeCloseTo(0, 5);
    }
  });
});

describe('FlowMap Real FlowSOM Clustering & Real UMAP (umap-js)', () => {
  it('trains 8x8 Kohonen SOM + Ward hierarchical clustering to recover synthetic populations', () => {
    // 3 well-separated clusters in 4D space
    const centers = [
      [4.2, 0.2, 0.2, 0.2],
      [0.2, 4.3, 0.3, 0.2],
      [0.2, 4.2, 4.1, 4.0],
    ];
    const data: number[][] = [];
    const raw: number[][] = [];
    const trueCluster: number[] = [];
    let s = 12345;
    const rng = () => {
      s = (s * 1664525 + 1013904223) >>> 0;
      return s / 4294967296;
    };
    for (let c = 0; c < 3; c++) {
      for (let i = 0; i < 80; i++) {
        const pt = centers[c].map((m) => m + (rng() - 0.5) * 0.45);
        data.push(pt);
        raw.push(pt.map((v) => 150 * Math.sinh(v)));
        trueCluster.push(c);
      }
    }

    const som = trainSomGrid(data, 8, 8, 8, 42);
    expect(som.codes.length).toBe(64);
    expect(som.quantizationError).toBeLessThan(0.5);

    const ward = wardHierarchicalCluster(centers, 3);
    expect(new Set(ward).size).toBe(3);

    const fsom = runFlowSom(data, raw, ['CD4', 'CD8', 'PD-1', 'TIM-3'], { gridX: 8, gridY: 8, k: 3, rlen: 8, seed: 42 });
    expect(fsom.k).toBe(3);
    expect(fsom.clusters.length).toBe(3);

    // Purity check: each true cluster should map almost entirely to one metacluster
    for (let tc = 0; tc < 3; tc++) {
      const counts = new Map<number, number>();
      for (let i = 0; i < data.length; i++) {
        if (trueCluster[i] === tc) {
          const mc = fsom.metaclusters[i];
          counts.set(mc, (counts.get(mc) || 0) + 1);
        }
      }
      const dominant = Math.max(...counts.values());
      expect(dominant).toBeGreaterThanOrEqual(78); // >= 97.5% purity
    }
  });

  it('runs real umap-js + FlowSOM pipeline on subsampled gated events with deterministic output & progress', () => {
    const tumor = generateDemoCohort('tumor', 202, 150);
    const gates = createDefaultGateTree();
    const evalRes = evaluateGateTree(tumor, gates);
    const singlets = evalRes.byId.gate_singlets.indices;

    const extracted = extractClusteringFeatures(tumor, singlets, 240, 42);
    expect(extracted.nEvents).toBe(240);
    expect(extracted.nDims).toBe(4);
    expect(extracted.markerNames).toEqual(['CD4-BV421', 'CD8-APC', 'PD-1-PE', 'TIM-3-BV711']);

    const progressEvents: number[] = [];
    const res1 = runFlowDimRedPipeline({
      asinhFlat: extracted.asinhFlat,
      rawFlat: extracted.rawFlat,
      nEvents: extracted.nEvents,
      nDims: extracted.nDims,
      totalGatedEvents: extracted.totalGatedEvents,
      markerNames: extracted.markerNames,
      cofactor: 150,
      gridX: 8,
      gridY: 8,
      k: 4,
      rlen: 6,
      nNeighbors: 12,
      minDist: 0.2,
      nEpochs: 60,
      seed: 42,
      onProgress: (_phase, pct) => progressEvents.push(pct),
    });

    expect(progressEvents.length).toBeGreaterThan(2);
    expect(progressEvents[progressEvents.length - 1]).toBe(100);
    expect(res1.k).toBe(4);
    expect(res1.umap.nEvents).toBe(240);
    expect(res1.umap.xMax).toBeGreaterThan(res1.umap.xMin);
    expect(res1.umap.yMax).toBeGreaterThan(res1.umap.yMin);

    // Deterministic reproducibility with identical seed
    const res2 = runUmapEmbedding(
      Array.from({ length: 60 }, (_, i) => [
        extracted.asinhFlat[i * 4],
        extracted.asinhFlat[i * 4 + 1],
        extracted.asinhFlat[i * 4 + 2],
        extracted.asinhFlat[i * 4 + 3],
      ]),
      { nNeighbors: 8, minDist: 0.2, nEpochs: 40, seed: 99 },
    );
    const res2Repeat = runUmapEmbedding(
      Array.from({ length: 60 }, (_, i) => [
        extracted.asinhFlat[i * 4],
        extracted.asinhFlat[i * 4 + 1],
        extracted.asinhFlat[i * 4 + 2],
        extracted.asinhFlat[i * 4 + 3],
      ]),
      { nNeighbors: 8, minDist: 0.2, nEpochs: 40, seed: 99 },
    );
    expect(res2.normX[10]).toBeCloseTo(res2Repeat.normX[10], 5);
    expect(res2.normY[10]).toBeCloseTo(res2Repeat.normY[10], 5);
  });
});

describe('FlowMap FlowJo .wsp XML Importer', () => {
  it('parses nested PolygonGate, RectangleGate, and EllipsoidGate (covariance + foci/edge) via fast-xml-parser', () => {
    const sampleWsp = `<?xml version="1.0" encoding="UTF-8"?>
    <Workspace version="20.0">
      <SampleList>
        <Sample>
          <Transformations>
            <transforms:linear transforms:minRange="0" transforms:maxRange="250000">
              <data-type:parameter data-type:name="FSC-A" />
            </transforms:linear>
            <transforms:biex transforms:length="256" transforms:maxRange="262144" transforms:neg="0" transforms:width="-10" transforms:pos="4.418">
              <data-type:parameter data-type:name="Comp-BV421-A" />
            </transforms:biex>
          </Transformations>
          <SampleNode name="Tumor_TIL_Exhausted.fcs">
            <Subpopulations>
              <Population name="Lymphocytes">
                <Gate>
                  <gating:PolygonGate>
                    <gating:dimension><data-type:fcs-dimension data-type:name="FSC-A" /></gating:dimension>
                    <gating:dimension><data-type:fcs-dimension data-type:name="SSC-A" /></gating:dimension>
                    <gating:vertex><gating:coordinate data-type:value="45000" /><gating:coordinate data-type:value="15000" /></gating:vertex>
                    <gating:vertex><gating:coordinate data-type:value="125000" /><gating:coordinate data-type:value="15000" /></gating:vertex>
                    <gating:vertex><gating:coordinate data-type:value="125000" /><gating:coordinate data-type:value="85000" /></gating:vertex>
                    <gating:vertex><gating:coordinate data-type:value="45000" /><gating:coordinate data-type:value="85000" /></gating:vertex>
                  </gating:PolygonGate>
                </Gate>
                <Subpopulations>
                  <Population name="CD4+ T">
                    <Gate>
                      <gating:RectangleGate>
                        <gating:dimension gating:min="400" gating:max="25000">
                          <data-type:fcs-dimension data-type:name="Comp-BV421-A" />
                        </gating:dimension>
                        <gating:dimension gating:min="-200" gating:max="400">
                          <data-type:fcs-dimension data-type:name="Comp-APC-A" />
                        </gating:dimension>
                      </gating:RectangleGate>
                    </Gate>
                  </Population>
                  <Population name="CD8+ Ellip">
                    <Gate>
                      <gating:EllipsoidGate>
                        <gating:dimension><data-type:fcs-dimension data-type:name="Comp-BV421-A" /></gating:dimension>
                        <gating:dimension><data-type:fcs-dimension data-type:name="Comp-APC-A" /></gating:dimension>
                        <gating:mean>
                          <gating:coordinate data-type:value="50" />
                          <gating:coordinate data-type:value="3500" />
                        </gating:mean>
                        <gating:covarianceMatrix>
                          <gating:row><gating:entry data-type:value="25000" /><gating:entry data-type:value="0" /></gating:row>
                          <gating:row><gating:entry data-type:value="0" /><gating:entry data-type:value="4000000" /></gating:row>
                        </gating:covarianceMatrix>
                        <gating:distanceSquare data-type:value="1" />
                      </gating:EllipsoidGate>
                    </Gate>
                  </Population>
                </Subpopulations>
              </Population>
            </Subpopulations>
          </SampleNode>
        </Sample>
      </SampleList>
    </Workspace>`;

    const tumor = generateDemoCohort('tumor', 202, 150);
    const res = parseFlowJoWsp(sampleWsp, tumor, 150, 'panel_analysis.wsp');

    expect(res.parsedCount).toBe(3);
    expect(res.skippedCount).toBe(0);
    expect(res.gates.length).toBe(3);
    expect(res.gates[0].type).toBe('polygon');
    expect(res.gates[0].parentId).toBe('root');
    expect(res.gates[1].type).toBe('rectangle');
    expect(res.gates[1].parentId).toBe(res.gates[0].id);
    expect(res.gates[1].xChannel).toBe('BV421-A'); // Comp- prefix stripped!
    expect(res.gates[2].type).toBe('ellipse');
    expect(res.gates[2].parentId).toBe(res.gates[0].id);
    expect(res.warnings.some((w) => /biexponential/i.test(w))).toBe(true);
    expect(res.transformNote).toContain('asinh');

    // Imported gates must evaluate cleanly on the active dataset
    const evaluated = evaluateGateTree(tumor, res.gates);
    expect(evaluated.byId[res.gates[0].id].count).toBeGreaterThan(5000);
    expect(evaluated.byId[res.gates[1].id].count).toBeGreaterThan(1000);
  });

  it('parses FlowJo foci/edge EllipsoidGate and 1D RectangleGate from Groups fallback', () => {
    const edgeWsp = `<?xml version="1.0" encoding="UTF-8"?>
    <Workspace version="20.0">
      <Groups>
        <GroupNode name="All Samples">
          <Subpopulations>
            <Population name="EdgeEllipse">
              <Gate>
                <gating:EllipsoidGate>
                  <gating:dimension><data-type:fcs-dimension data-type:name="FSC-A" /></gating:dimension>
                  <gating:dimension><data-type:fcs-dimension data-type:name="SSC-A" /></gating:dimension>
                  <gating:edge>
                    <gating:vertex><gating:coordinate data-type:value="120000" /><gating:coordinate data-type:value="50000" /></gating:vertex>
                    <gating:vertex><gating:coordinate data-type:value="50000" /><gating:coordinate data-type:value="50000" /></gating:vertex>
                    <gating:vertex><gating:coordinate data-type:value="85000" /><gating:coordinate data-type:value="80000" /></gating:vertex>
                    <gating:vertex><gating:coordinate data-type:value="85000" /><gating:coordinate data-type:value="20000" /></gating:vertex>
                  </gating:edge>
                </gating:EllipsoidGate>
              </Gate>
              <Subpopulations>
                <Population name="PD1+ 1D">
                  <Gate>
                    <gating:RectangleGate>
                      <gating:dimension gating:min="600" gating:max="80000">
                        <data-type:fcs-dimension data-type:name="PE-A" />
                      </gating:dimension>
                    </gating:RectangleGate>
                  </Gate>
                </Population>
              </Subpopulations>
            </Population>
          </Subpopulations>
        </GroupNode>
      </Groups>
    </Workspace>`;

    const sampleDs = generateDemoCohort('tumor', 202, 150);
    const parsed = parseFlowJoWsp(edgeWsp, sampleDs, 150, 'edge_group.wsp');
    expect(parsed.parsedCount).toBe(2);
    expect(parsed.gates[0].type).toBe('ellipse');
    expect(parsed.gates[1].type).toBe('rectangle');
    expect(parsed.warnings.some((w) => /1D range/i.test(w))).toBe(true);

    const ev = evaluateGateTree(sampleDs, parsed.gates);
    expect(ev.byId[parsed.gates[0].id].count).toBeGreaterThan(0);
  });
});

describe('FlowMapStudio Publication Figure QC & Export Contract', () => {
  it('passes Nature 6/6 QC audit, honors config.heightScale, and strips data-ui handles on export', () => {
    (globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
    const ctxSpy = vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(null);

    const container = document.createElement('div');
    document.body.appendChild(container);
    const root = createRoot(container);

    const findPlateSvg = (): SVGSVGElement | null => {
      const svgs = Array.from(container.querySelectorAll('svg[viewBox]')) as SVGSVGElement[];
      return svgs.find((s) => Number((s.getAttribute('viewBox') || '').split(/\s+/)[2]) > 100) || null;
    };

    const cfg1 = buildFigureConfig({ ...DEFAULT_STYLE_OVERRIDES, journalId: 'nature', column: 'double', heightScale: 1.0 });
    act(() => {
      root.render(
        React.createElement(FlowMapStudio, {
          config: cfg1,
          styleState: { ...DEFAULT_STYLE_OVERRIDES, heightScale: 1.0 },
          onUpdateStyle: () => {},
        }),
      );
    });

    const svg1 = findPlateSvg();
    expect(svg1).not.toBeNull();
    const qcDouble = runNatureQCAudit(svg1, cfg1);
    expect(qcDouble.items.filter((i) => !i.passed)).toEqual([]);
    expect(qcDouble.passedAll).toBe(true);

    // Export serialization must strip all interactive data-ui="true" handles
    expect(svg1!.querySelectorAll('[data-ui="true"]').length).toBeGreaterThan(0);
    const serialized = serializePublicationSvg(svg1!, cfg1);
    expect(serialized.svgText).not.toContain('data-ui="true"');

    const h1 = serialized.heightPt;

    // Increasing heightScale must increase SVG figure height proportionally
    const cfgTall = buildFigureConfig({ ...DEFAULT_STYLE_OVERRIDES, journalId: 'nature', column: 'double', heightScale: 1.35 });
    act(() => {
      root.render(
        React.createElement(FlowMapStudio, {
          config: cfgTall,
          styleState: { ...DEFAULT_STYLE_OVERRIDES, heightScale: 1.35 },
          onUpdateStyle: () => {},
        }),
      );
    });
    const svgTall = findPlateSvg()!;
    const hTall = serializePublicationSvg(svgTall, cfgTall).heightPt;
    expect(hTall).toBeGreaterThan(h1 * 1.2);
    expect(runNatureQCAudit(svgTall, cfgTall).passedAll).toBe(true);

    // Single-column Nature layout must also pass QC (within maxHeightMm = 247 mm)
    const cfgSingle = buildFigureConfig({ ...DEFAULT_STYLE_OVERRIDES, journalId: 'nature', column: 'single', heightScale: 1.0 });
    act(() => {
      root.render(
        React.createElement(FlowMapStudio, {
          config: cfgSingle,
          styleState: { ...DEFAULT_STYLE_OVERRIDES, column: 'single', heightScale: 1.0 },
          onUpdateStyle: () => {},
        }),
      );
    });
    const svgSingle = findPlateSvg()!;
    const qcSingle = runNatureQCAudit(svgSingle, cfgSingle);
    expect(qcSingle.items.filter((i) => !i.passed)).toEqual([]);
    expect(qcSingle.passedAll).toBe(true);

    act(() => {
      root.unmount();
    });
    container.remove();
    ctxSpy.mockRestore();
  });
});

describe('FlowMap Reproducible Code Export & Scientific Color Scales', () => {
  it('generates runnable R, Python, and Parameter Log scripts matching current gates and clustering', () => {
    const healthy = generateDemoCohort('healthy', 101, 150);
    const tumor = generateDemoCohort('tumor', 202, 150);
    const gates: GateNode[] = createDefaultGateTree();
    const evaluation = evaluateGateTree(tumor, gates);

    const bundle = generateFlowMapCode({
      activeDataset: tumor,
      batchSamples: [healthy, tumor],
      gates,
      evaluation,
      cofactor: 150,
      compensationEnabled: true,
      umapParentPopId: 'gate_singlets',
      umapMaxEvents: 1500,
      umapNeighbors: 15,
      umapMinDist: 0.25,
      somK: 5,
      dimRedResult: null,
      overlayPopId: makeQuadrantPopId('gate_tcells', 'UL'),
      overlayChannel: 'PE-A',
      wspNote: 'Imported from test.wsp',
    });

    expect(bundle.r).toContain('library(flowCore)');
    expect(bundle.r).toContain('library(flowWorkspace)');
    expect(bundle.r).toContain('library(FlowSOM)');
    expect(bundle.r).toContain('library(uwot)');
    expect(bundle.r).toContain('ellipsoidGate');
    expect(bundle.r).toContain('polygonGate');
    expect(bundle.r).toContain('quadGate');

    expect(bundle.python).toContain('import flowkit as fk');
    expect(bundle.python).toContain('import umap');
    expect(bundle.python).toContain('AsinhTransform');
    expect(bundle.python).toContain('umap.UMAP');

    expect(bundle.params).toContain('Tumor_TIL_Exhausted.fcs');
    expect(bundle.params).toContain('asinh(x / 150)');
    expect(bundle.params).toContain('Imported from test.wsp');
  });

  it('produces valid sequential, diverging, contrast, and cluster palettes from FigureConfig colors', () => {
    const nat = buildFigureConfig('nature', 'double', 'nature-npg');
    const gray = buildFigureConfig('nature', 'double', 'grayscale-pub');

    const seqLo = sequentialHeatmapColor(0, nat.colors, nat.paletteId);
    const seqHi = sequentialHeatmapColor(1, nat.colors, nat.paletteId);
    expect(seqLo).toMatch(/^#[0-9A-F]{6}$/);
    expect(seqHi).toMatch(/^#[0-9A-F]{6}$/);
    expect(seqLo).not.toBe(seqHi);

    // Diverging scale at 0 must be near-white
    expect(divergingHeatmapColor(0, nat.colors, nat.paletteId)).toBe('#FCFCFC');
    expect(divergingHeatmapColor(-1, nat.colors, nat.paletteId)).not.toBe(
      divergingHeatmapColor(1, nat.colors, nat.paletteId),
    );
    expect(sequentialHeatmapColor(0.5, gray.colors, gray.paletteId)).toMatch(/^#[0-9A-F]{6}$/);

    expect(contrastTextOnHex('#111111')).toBe('#FFFFFF');
    expect(contrastTextOnHex('#FFFFFF')).toBe('#2A2A2A');

    const pal10 = buildClusterPalette(nat.colors, 10);
    expect(pal10.length).toBe(10);
    expect(pal10.slice(0, 5)).toEqual(nat.colors.categorical);
  });
});
