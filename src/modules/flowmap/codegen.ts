/**
 * Reproducible R, Python, and Parameter Log Code Generator for FlowMap
 * Generates publication-ready SI scripts using:
 *  - R: flowCore, flowWorkspace, FlowSOM, uwot, pheatmap
 *  - Python: flowkit, umap-learn, scipy, numpy, pandas, seaborn
 */

import type { CodeExportBundle } from '../../components/shared/CodeExportSheet';
import { FcsDataset, normalizedToRaw, resolveChannel } from './fcsParser';
import { FlowDimRedResult } from './flowClustering';
import { GateNode, GateTreeEvaluation } from './gatingEngine';

export interface FlowCodegenInput {
  activeDataset: FcsDataset;
  batchSamples: FcsDataset[];
  gates: GateNode[];
  evaluation: GateTreeEvaluation;
  cofactor: number;
  compensationEnabled: boolean;
  umapParentPopId: string;
  umapMaxEvents: number;
  umapNeighbors: number;
  umapMinDist: number;
  somK: number;
  dimRedResult: FlowDimRedResult | null;
  overlayPopId: string;
  overlayChannel: string;
  wspNote?: string | null;
}

function escStr(s: string): string {
  return s.replace(/\\/g, '\\\\').replace(/"/g, '\\"');
}

function toTransformedValue(normVal: number, dataset: FcsDataset, chRef: string, cofactor: number): number {
  const ch = resolveChannel(dataset, chRef, 0);
  if (ch.isScatter) {
    return normalizedToRaw(normVal, ch, cofactor);
  }
  return ch.minVal + normVal * (ch.maxVal - ch.minVal);
}

function formatMatrixR(matrix: number[][], channels: string[]): string {
  if (matrix.length === 0) return 'NULL';
  const flat = matrix.flat().map((v) => v.toFixed(4)).join(', ');
  const names = channels.map((c) => `"${escStr(c)}"`).join(', ');
  return `matrix(c(${flat}), nrow = ${matrix.length}, byrow = TRUE, dimnames = list(c(${names}), c(${names})))`;
}

function formatMatrixPy(matrix: number[][]): string {
  if (matrix.length === 0) return 'np.eye(1)';
  const rows = matrix.map((r) => `    [${r.map((v) => v.toFixed(4)).join(', ')}]`).join(',\n');
  return `np.array([\n${rows}\n])`;
}

export function generateFlowMapCode(input: FlowCodegenInput): CodeExportBundle {
  const {
    activeDataset,
    batchSamples,
    gates,
    evaluation,
    cofactor,
    compensationEnabled,
    umapParentPopId,
    umapMaxEvents,
    umapNeighbors,
    umapMinDist,
    somK,
    dimRedResult,
    overlayPopId,
    overlayChannel,
    wspNote,
  } = input;

  const fluorChannels = activeDataset.channels.filter((c) => !c.isScatter).map((c) => c.shortName);
  const sampleFiles = (batchSamples.length > 0 ? batchSamples : [activeDataset]).map((s) => s.name);
  const umapPopName = evaluation.byId[umapParentPopId]?.name || 'All Events';
  const overlayPopName = evaluation.byId[overlayPopId]?.name || 'All Events';

  // ── 1. R Script (flowCore + flowWorkspace + FlowSOM + uwot) ───────────────
  const rGateLines: string[] = [];
  for (const g of gates) {
    const parentPop = evaluation.byId[g.parentId];
    const rParent = g.parentId === 'root' ? 'root' : parentPop ? `/${parentPop.name}` : 'root';
    const xCh = resolveChannel(activeDataset, g.xChannel, 0).shortName;
    const yCh = resolveChannel(activeDataset, g.yChannel, 1).shortName;

    if (g.type === 'polygon' && g.polygon) {
      const xs = g.polygon.map(([x]) => toTransformedValue(x, activeDataset, xCh, cofactor).toFixed(3)).join(', ');
      const ys = g.polygon.map(([, y]) => toTransformedValue(y, activeDataset, yCh, cofactor).toFixed(3)).join(', ');
      rGateLines.push(
        `# Gate: ${g.name} (polygon, parent = ${rParent})`,
        `g_${g.id} <- polygonGate(filterId = "${escStr(g.name)}", .gate = matrix(c(${xs}, ${ys}), ncol = 2, dimnames = list(NULL, c("${escStr(xCh)}", "${escStr(yCh)}"))))`,
        `gs_pop_add(gs, g_${g.id}, parent = "${escStr(rParent)}")`,
      );
    } else if (g.type === 'rectangle' && g.rect) {
      const x1 = toTransformedValue(Math.min(g.rect.x1, g.rect.x2), activeDataset, xCh, cofactor).toFixed(3);
      const x2 = toTransformedValue(Math.max(g.rect.x1, g.rect.x2), activeDataset, xCh, cofactor).toFixed(3);
      const y1 = toTransformedValue(Math.min(g.rect.y1, g.rect.y2), activeDataset, yCh, cofactor).toFixed(3);
      const y2 = toTransformedValue(Math.max(g.rect.y1, g.rect.y2), activeDataset, yCh, cofactor).toFixed(3);
      rGateLines.push(
        `# Gate: ${g.name} (rectangle, parent = ${rParent})`,
        `g_${g.id} <- rectangleGate(filterId = "${escStr(g.name)}", "${escStr(xCh)}" = c(${x1}, ${x2}), "${escStr(yCh)}" = c(${y1}, ${y2}))`,
        `gs_pop_add(gs, g_${g.id}, parent = "${escStr(rParent)}")`,
      );
    } else if (g.type === 'ellipse' && g.ellipse) {
      const cx = toTransformedValue(g.ellipse.cx, activeDataset, xCh, cofactor);
      const cy = toTransformedValue(g.ellipse.cy, activeDataset, yCh, cofactor);
      const xHi = toTransformedValue(g.ellipse.cx + g.ellipse.rx, activeDataset, xCh, cofactor);
      const yHi = toTransformedValue(g.ellipse.cy + g.ellipse.ry, activeDataset, yCh, cofactor);
      const rx = Math.max(1e-3, Math.abs(xHi - cx));
      const ry = Math.max(1e-3, Math.abs(yHi - cy));
      const th = g.ellipse.angleRad || 0;
      const c2 = Math.cos(th) ** 2;
      const s2 = Math.sin(th) ** 2;
      const cs = Math.cos(th) * Math.sin(th);
      const s00 = rx * rx * c2 + ry * ry * s2;
      const s01 = (rx * rx - ry * ry) * cs;
      const s11 = rx * rx * s2 + ry * ry * c2;
      rGateLines.push(
        `# Gate: ${g.name} (ellipse, parent = ${rParent})`,
        `cov_${g.id} <- matrix(c(${s00.toFixed(4)}, ${s01.toFixed(4)}, ${s01.toFixed(4)}, ${s11.toFixed(4)}), nrow = 2, dimnames = list(c("${escStr(xCh)}", "${escStr(yCh)}"), c("${escStr(xCh)}", "${escStr(yCh)}")))`,
        `g_${g.id} <- ellipsoidGate(filterId = "${escStr(g.name)}", .gate = cov_${g.id}, mean = c("${escStr(xCh)}" = ${cx.toFixed(3)}, "${escStr(yCh)}" = ${cy.toFixed(3)}), distance = 1)`,
        `gs_pop_add(gs, g_${g.id}, parent = "${escStr(rParent)}")`,
      );
    } else if (g.type === 'quadrant' && g.quadrant) {
      const qx = toTransformedValue(g.quadrant.x, activeDataset, xCh, cofactor).toFixed(3);
      const qy = toTransformedValue(g.quadrant.y, activeDataset, yCh, cofactor).toFixed(3);
      rGateLines.push(
        `# Gate: ${g.name} (quadrant, parent = ${rParent})`,
        `g_${g.id} <- quadGate(filterId = "${escStr(g.name)}", "${escStr(xCh)}" = ${qx}, "${escStr(yCh)}" = ${qy})`,
        `gs_pop_add(gs, g_${g.id}, parent = "${escStr(rParent)}")`,
      );
    }
  }

  const r = [
    '# Reproducible FlowMap Analysis Script (R)',
    '# Packages: flowCore, flowWorkspace, FlowSOM, uwot, pheatmap',
    'suppressPackageStartupMessages({',
    '  library(flowCore)',
    '  library(flowWorkspace)',
    '  library(FlowSOM)',
    '  library(uwot)',
    '  library(pheatmap)',
    '})',
    '',
    `set.seed(42)`,
    `fcs_files <- c(${sampleFiles.map((f) => `"${escStr(f)}"`).join(', ')})`,
    `fs <- read.flowSet(fcs_files, transformation = FALSE, truncate_max_range = FALSE)`,
    '',
    '# 1. Fluorescence spillover compensation',
    `spill_mat <- ${formatMatrixR(activeDataset.activeSpilloverMatrix, activeDataset.spilloverChannels)}`,
    compensationEnabled
      ? 'fs <- compensate(fs, spill_mat)'
      : '# Compensation disabled in current PandaLab view (uncomment to apply):\n# fs <- compensate(fs, spill_mat)',
    '',
    `# 2. Biexponential hyperbolic arcsine transform: asinh(x / ${cofactor})`,
    `cofactor <- ${cofactor}`,
    `fluor_channels <- c(${fluorChannels.map((c) => `"${escStr(c)}"`).join(', ')})`,
    `asinh_trans <- arcsinhTransform(a = 0, b = 1 / cofactor, c = 0)`,
    `trans_list <- transformList(fluor_channels, asinh_trans)`,
    `fs_trans <- transform(fs, trans_list)`,
    '',
    '# 3. Hierarchical GatingSet (coordinates in transformed space)',
    'gs <- GatingSet(fs_trans)',
    ...rGateLines,
    'recompute(gs)',
    'pop_stats <- gs_pop_get_stats(gs, type = "percent")',
    'print(pop_stats)',
    '',
    `# 4. FlowSOM (8x8 SOM grid + Ward hierarchical metaclustering to k = ${somK}) + UMAP`,
    `active_ff <- gh_pop_get_data(gs[[1]], "${umapParentPopId === 'root' ? 'root' : `/${escStr(umapPopName)}`}")`,
    `expr_mat <- exprs(active_ff)[, fluor_channels, drop = FALSE]`,
    `idx <- sample(seq_len(nrow(expr_mat)), min(nrow(expr_mat), ${umapMaxEvents}))`,
    `sub_mat <- expr_mat[idx, , drop = FALSE]`,
    '',
    `fsom <- FlowSOM(active_ff[idx, ], colsToUse = fluor_channels, xdim = 8, ydim = 8, nClus = ${somK}, rlen = 10, seed = 42)`,
    `meta_ids <- GetMetaclusters(fsom)`,
    `umap_emb <- uwot::umap(sub_mat, n_neighbors = ${umapNeighbors}, min_dist = ${umapMinDist}, n_epochs = ${dimRedResult?.umap.nEpochs ?? 180}, metric = "euclidean")`,
    '',
    '# 5. Cluster-by-marker median heatmap & Sample-by-marker MFI heatmap',
    `cluster_medians <- apply(sub_mat, 2, function(col) tapply(col, meta_ids, median))`,
    `pheatmap(cluster_medians, main = "FlowSOM metacluster medians (asinh, c = ${cofactor})", cluster_rows = FALSE, cluster_cols = FALSE)`,
    '',
    `# Overlay marker: ${overlayChannel} on population "${overlayPopName}"`,
  ].join('\n');

  // ── 2. Python Script (flowkit + umap-learn + scipy) ───────────────────────
  const pyGateLines: string[] = [];
  for (const g of gates) {
    const parentPop = evaluation.byId[g.parentId];
    const pyParent = g.parentId === 'root' ? '("root",)' : `("root", "${escStr(parentPop?.name || g.parentId)}")`;
    const xCh = resolveChannel(activeDataset, g.xChannel, 0).shortName;
    const yCh = resolveChannel(activeDataset, g.yChannel, 1).shortName;
    const dimX = `fk.Dimension("${escStr(xCh)}", transformation_ref=${resolveChannel(activeDataset, xCh, 0).isScatter ? 'None' : '"asinh"'})`;
    const dimY = `fk.Dimension("${escStr(yCh)}", transformation_ref=${resolveChannel(activeDataset, yCh, 1).isScatter ? 'None' : '"asinh"'})`;

    if (g.type === 'polygon' && g.polygon) {
      const verts = g.polygon
        .map(
          ([x, y]) =>
            `[${toTransformedValue(x, activeDataset, xCh, cofactor).toFixed(3)}, ${toTransformedValue(y, activeDataset, yCh, cofactor).toFixed(3)}]`,
        )
        .join(', ');
      pyGateLines.push(
        `g_strat.add_gate(fk.gates.PolygonGate("${escStr(g.name)}", dimensions=[${dimX}, ${dimY}], vertices=[${verts}]), gate_path=${pyParent})`,
      );
    } else if (g.type === 'rectangle' && g.rect) {
      const x1 = toTransformedValue(Math.min(g.rect.x1, g.rect.x2), activeDataset, xCh, cofactor).toFixed(3);
      const x2 = toTransformedValue(Math.max(g.rect.x1, g.rect.x2), activeDataset, xCh, cofactor).toFixed(3);
      const y1 = toTransformedValue(Math.min(g.rect.y1, g.rect.y2), activeDataset, yCh, cofactor).toFixed(3);
      const y2 = toTransformedValue(Math.max(g.rect.y1, g.rect.y2), activeDataset, yCh, cofactor).toFixed(3);
      pyGateLines.push(
        `g_strat.add_gate(fk.gates.RectangleGate("${escStr(g.name)}", dimensions=[fk.Dimension("${escStr(xCh)}", range_min=${x1}, range_max=${x2}), fk.Dimension("${escStr(yCh)}", range_min=${y1}, range_max=${y2})]), gate_path=${pyParent})`,
      );
    } else if (g.type === 'ellipse' && g.ellipse) {
      const cx = toTransformedValue(g.ellipse.cx, activeDataset, xCh, cofactor);
      const cy = toTransformedValue(g.ellipse.cy, activeDataset, yCh, cofactor);
      const rx = Math.max(1e-3, Math.abs(toTransformedValue(g.ellipse.cx + g.ellipse.rx, activeDataset, xCh, cofactor) - cx));
      const ry = Math.max(1e-3, Math.abs(toTransformedValue(g.ellipse.cy + g.ellipse.ry, activeDataset, yCh, cofactor) - cy));
      pyGateLines.push(
        `g_strat.add_gate(fk.gates.EllipsoidGate("${escStr(g.name)}", dimensions=[${dimX}, ${dimY}], coordinates=[${cx.toFixed(3)}, ${cy.toFixed(3)}], covariance_matrix=[[${(rx * rx).toFixed(4)}, 0.0], [0.0, ${(ry * ry).toFixed(4)}]], distance_square=1.0), gate_path=${pyParent})`,
      );
    } else if (g.type === 'quadrant' && g.quadrant) {
      const qx = toTransformedValue(g.quadrant.x, activeDataset, xCh, cofactor).toFixed(3);
      const qy = toTransformedValue(g.quadrant.y, activeDataset, yCh, cofactor).toFixed(3);
      pyGateLines.push(
        `# Quadrant divider "${g.name}" at (${xCh} = ${qx}, ${yCh} = ${qy})`,
        `div_x_${g.id} = fk.QuadrantDivider("${g.id}_x", "${escStr(xCh)}", values=[${qx}])`,
        `div_y_${g.id} = fk.QuadrantDivider("${g.id}_y", "${escStr(yCh)}", values=[${qy}])`,
      );
    }
  }

  const python = [
    '# Reproducible FlowMap Analysis Script (Python)',
    '# pip install flowkit umap-learn scipy pandas seaborn matplotlib',
    'import numpy as np',
    'import pandas as pd',
    'import flowkit as fk',
    'import umap',
    'from scipy.cluster.hierarchy import linkage, fcluster',
    'import seaborn as sns',
    'import matplotlib.pyplot as plt',
    '',
    `COFACTOR = ${cofactor}`,
    `SAMPLE_FILES = [${sampleFiles.map((f) => `"${escStr(f)}"`).join(', ')}]`,
    `FLUOR_CHANNELS = [${fluorChannels.map((c) => `"${escStr(c)}"`).join(', ')}]`,
    '',
    '# 1. Compensation matrix & hyperbolic arcsine transform',
    `SPILL_CHANNELS = [${activeDataset.spilloverChannels.map((c) => `"${escStr(c)}"`).join(', ')}]`,
    `SPILL_MATRIX = ${formatMatrixPy(activeDataset.activeSpilloverMatrix)}`,
    'comp_matrix = fk.Matrix("pandalab_comp", SPILL_MATRIX, SPILL_CHANNELS)',
    'asinh_xform = fk.transforms.AsinhTransform("asinh", param_t=COFACTOR, param_m=1.0, param_a=0.0)',
    '',
    'samples = []',
    'for path in SAMPLE_FILES:',
    '    s = fk.Sample(path)',
    compensationEnabled ? '    s.apply_compensation(comp_matrix)' : '    # Compensation disabled in current view',
    '    s.apply_transform(asinh_xform)',
    '    samples.append(s)',
    '',
    '# 2. Hierarchical GatingStrategy (FlowKit)',
    'g_strat = fk.GatingStrategy()',
    'g_strat.add_transform("asinh", asinh_xform)',
    ...pyGateLines,
    '',
    '# 3. Subsample gated events, run UMAP (umap-learn) & Ward metaclustering',
    `rng = np.random.default_rng(42)`,
    `df = samples[0].as_dataframe(source="xform")`,
    `X_full = df[FLUOR_CHANNELS].to_numpy(dtype=np.float64)`,
    `n_sub = min(len(X_full), ${umapMaxEvents})`,
    `sub_idx = rng.choice(len(X_full), size=n_sub, replace=False)`,
    `X_sub = X_full[sub_idx]`,
    '',
    `reducer = umap.UMAP(n_neighbors=${umapNeighbors}, min_dist=${umapMinDist}, n_components=2, n_epochs=${dimRedResult?.umap.nEpochs ?? 180}, random_state=42)`,
    'embedding = reducer.fit_transform(X_sub)',
    '',
    `# Ward hierarchical clustering into k = ${somK} clusters (or MiniSom 8x8 + Ward)`,
    `Z = linkage(X_sub, method="ward")`,
    `labels = fcluster(Z, t=${somK}, criterion="maxclust")`,
    '',
    '# 4. Cluster-by-marker median heatmap',
    `heat_df = pd.DataFrame(X_sub, columns=FLUOR_CHANNELS).groupby(labels).median()`,
    'sns.heatmap(heat_df, cmap="YlGnBu", cbar_kws={"label": f"Median asinh(FI / {COFACTOR})"})',
    'plt.tight_layout()',
    'plt.savefig("FlowMap_cluster_heatmap.pdf")',
  ].join('\n');

  // ── 3. Plain-text SI Parameter Log ────────────────────────────────────────
  const popLines = evaluation.populations.map(
    (p) =>
      `  ${'  '.repeat(p.depth)}${p.name} [${p.type}] | n = ${p.count.toLocaleString()} | % parent = ${p.pctParent.toFixed(1)}% | % total = ${p.pctTotal.toFixed(1)}%`,
  );

  const clusterLines = dimRedResult
    ? dimRedResult.clusters.map(
        (c) =>
          `  ${c.label}: n = ${c.count} (${(c.fraction * 100).toFixed(1)}%) | medians (asinh): ${dimRedResult.markerNames.map((m, i) => `${m}=${c.medianAsinh[i].toFixed(2)}`).join(', ')}`,
      )
    : ['  (UMAP / FlowSOM not yet computed or pending in worker)'];

  const params = [
    'PandaLab FlowMap — Supplementary Information Parameter Log',
    '======================================================',
    `Active sample        : ${activeDataset.name} (${activeDataset.version}, ${activeDataset.eventCount.toLocaleString()} events)`,
    `Batch samples (${sampleFiles.length})    : ${sampleFiles.join(', ')}`,
    `Transform            : Hyperbolic arcsine asinh(x / ${cofactor}) for fluorescence; linear for scatter`,
    `Compensation         : ${compensationEnabled ? (activeDataset.compensated ? 'Enabled (Gauss-Jordan inversion C = U * S^-1)' : 'Requested (matrix singular)') : 'Disabled (uncompensated raw)'}`,
    `Spillover channels   : ${activeDataset.spilloverChannels.join(', ') || 'None'}`,
    '',
    'Spillover Matrix (rows = fluorochrome, cols = detector):',
    ...activeDataset.activeSpilloverMatrix.map(
      (row, r) => `  ${(activeDataset.spilloverChannels[r] || `CH${r}`).padEnd(10)} : ${row.map((v) => v.toFixed(4)).join('  ')}`,
    ),
    '',
    'Hierarchical Gate Tree & Population Counts (Active Sample):',
    ...popLines,
    '',
    'Dimensionality Reduction & Clustering (Web Worker):',
    `  Input population   : ${umapPopName}`,
    `  Subsample cap      : up to ${umapMaxEvents.toLocaleString()} events (computed: ${dimRedResult?.nEvents.toLocaleString() ?? 'pending'})`,
    `  UMAP engine        : umap-js (n_neighbors = ${umapNeighbors}, min_dist = ${umapMinDist}, n_epochs = ${dimRedResult?.umap.nEpochs ?? 180}, seed = 42)`,
    `  Clustering engine  : FlowSOM-style 8x8 Kohonen SOM (rlen = 10, QE = ${dimRedResult ? dimRedResult.quantizationError.toFixed(3) : 'n/a'}) + Ward minimum-variance metaclustering (k = ${somK})`,
    ...clusterLines,
    '',
    `Overlay & MFI Panel  : Population = "${overlayPopName}", Overlay Marker = "${overlayChannel}"`,
    ...(wspNote ? ['', 'FlowJo .wsp Import Notes:', `  ${wspNote}`] : []),
  ].join('\n');

  return { r, python, params };
}
