/**
 * Reproducible Analysis Code Export for BlotMap & FluoroMap
 * Generates publication-ready scripts matching exact current parameters:
 *  - Python (`tifffile`, `scikit-image`, `scipy.stats`, `numpy`)
 *  - R (`tiff` / `EBImage`, `stats::t.test`, `aov`, `p.adjust(..., method="holm")`)
 *  - ImageJ / Fiji Macro (`.ijm`, placed in `cli` tab of CodeExportSheet)
 *  - Supplementary Information parameter log (`params`)
 */
import type { CodeExportBundle } from '../../components/shared/CodeExportSheet';
import type { BlotAnalysis } from './blotEngine';
import type { ChannelDisplaySettings, FluoroAnalysis, SegmentationOptions } from './fluoroEngine';

function pyStr(s: string): string {
  return JSON.stringify(s);
}

function rStr(s: string): string {
  return JSON.stringify(s);
}

export interface BlotCodegenContext {
  blot: BlotAnalysis;
  targetName: string;
  houseName: string;
}

export function buildBlotCodeExport(ctx: BlotCodegenContext): CodeExportBundle {
  const { blot, targetName, houseName } = ctx;
  const isMultiplex = blot.assayMode === 'multiplex';
  const isRolling = blot.backgroundMethod === 'rolling-ball';
  const isMultiGroup = blot.stats.groups.length > 2;

  const lanesPy = blot.lanes
    .map(
      (l) =>
        `    {"lane": ${l.lane}, "label": ${pyStr(l.label)}, "group": ${pyStr(l.group)}, "x0": ${l.x0}, "x1": ${l.x1}, "target_y": (${l.targetY0}, ${l.targetY1}), "norm_y": (${l.houseY0}, ${l.houseY1})},`,
    )
    .join('\n');

  const python = `"""
PandaLab BlotMap — Reproducible Western Blot Densitometry Script
File: ${blot.name} (${blot.width}x${blot.height} px, ${blot.bitDepth}-bit, ${isMultiplex ? '700/800 nm multiplex' : blot.polarity})
Packages: numpy, tifffile, scikit-image, scipy
"""
import numpy as np
import tifffile
from scipy import stats
${isRolling ? 'from skimage.restoration import rolling_ball\n' : ''}
FILENAME = ${pyStr(blot.name)}
BIT_DEPTH = ${blot.bitDepth}
MAX_VAL = ${blot.bitDepth === 16 ? 65535 : 255}
ASSAY_MODE = ${pyStr(blot.assayMode)}
POLARITY = ${pyStr(blot.polarity)}
BG_METHOD = ${pyStr(blot.backgroundMethod)}
ROLLING_BALL_RADIUS = ${blot.rollingBallRadius}
CONTROL_GROUP = ${pyStr(blot.stats.controlGroup)}

# Lane & band ROIs (pixel coordinates on uncropped source membrane)
LANES = [
${lanesPy}
]

img = tifffile.imread(FILENAME)
if ASSAY_MODE == "multiplex":
    # Expect (2, H, W) multi-page OME-TIFF [700 nm, 800 nm] or (H, W, 3) RGB [R=700, G=800]
    if img.ndim == 3 and img.shape[0] >= 2 and img.shape[0] <= 4:
        raw_norm = img[0].astype(np.float64)   # 700 nm (${houseName})
        raw_target = img[1].astype(np.float64) # 800 nm (${targetName})
    else:
        raw_norm = img[..., 0].astype(np.float64)
        raw_target = img[..., 1].astype(np.float64)
else:
    gray = img.mean(axis=-1) if img.ndim == 3 else img.astype(np.float64)
    raw_target = gray.astype(np.float64)
    raw_norm = raw_target

# Pixel saturation QC (exact bit-depth max ${blot.bitDepth === 16 ? 65535 : 255})
sat_max = int(np.sum(raw_target >= MAX_VAL))
if ASSAY_MODE == "multiplex":
    sat_max += int(np.sum(raw_norm >= MAX_VAL))
print(f"Saturation check: {sat_max} pixels at max ({MAX_VAL})")

def to_signal(arr):
    return np.clip(MAX_VAL - arr, 0, MAX_VAL) if POLARITY == "dark-on-light" else np.clip(arr, 0, MAX_VAL)

sig_target = to_signal(raw_target)
sig_norm = to_signal(raw_norm) if ASSAY_MODE == "multiplex" else sig_target

${
  isRolling
    ? `# Sternberg (1983) rolling-ball background subtraction
scale = 255.0 / MAX_VAL
bg_target = rolling_ball(sig_target * scale, radius=ROLLING_BALL_RADIUS) / scale
clean_target = np.clip(sig_target - bg_target, 0, None)
if ASSAY_MODE == "multiplex":
    bg_norm = rolling_ball(sig_norm * scale, radius=ROLLING_BALL_RADIUS) / scale
    clean_norm = np.clip(sig_norm - bg_norm, 0, None)
else:
    clean_norm = clean_target
`
    : `clean_target = sig_target
clean_norm = sig_norm
`
}
def box_iod(arr, x0, x1, y0, y1):
    patch = arr[y0:y1 + 1, x0:x1]
    if BG_METHOD == "local-edge":
        edge_bg = 0.5 * (patch[0, :].mean() + patch[-1, :].mean())
        return float(np.maximum(0.0, patch - edge_bg).sum())
    return float(patch.sum())

results = []
for row in LANES:
    t_iod = box_iod(clean_target, row["x0"], row["x1"], *row["target_y"])
    n_iod = box_iod(clean_norm, row["x0"], row["x1"], *row["norm_y"])
    results.append({**row, "target_iod": t_iod, "norm_iod": n_iod, "ratio": t_iod / max(1e-6, n_iod)})

ctrl_mean = np.mean([r["ratio"] for r in results if r["group"] == CONTROL_GROUP])
for r in results:
    r["fold_change"] = r["ratio"] / ctrl_mean
    print(f"Lane {r['lane']} ({r['label']}, {r['group']}): fold-change = {r['fold_change']:.3f}")

# Group statistics (exact Welch t-test for 2 groups; one-way ANOVA + Holm pairwise Welch for >2 groups)
groups = {}
for r in results:
    groups.setdefault(r["group"], []).append(r["fold_change"])

group_names = list(groups.keys())
${
  isMultiGroup
    ? `f_stat, p_anova = stats.f_oneway(*[groups[g] for g in group_names])
print(f"One-way ANOVA: F = {f_stat:.3f}, P = {p_anova:.4g}")

# Pairwise two-tailed Welch t-tests with Holm-Bonferroni correction
pairs, raw_p = [], []
for i in range(len(group_names)):
    for j in range(i + 1, len(group_names)):
        g1, g2 = group_names[i], group_names[j]
        res = stats.ttest_ind(groups[g1], groups[g2], equal_var=False)
        pairs.append((g1, g2, res.statistic, res.pvalue))
        raw_p.append(res.pvalue)

order = np.argsort(raw_p)
m = len(raw_p)
adj_p = np.empty(m)
running = 0.0
for rank, idx in enumerate(order):
    running = max(running, min(1.0, (m - rank) * raw_p[idx]))
    adj_p[idx] = running
for (g1, g2, t_val, p_raw), p_adj in zip(pairs, adj_p):
    print(f"  {g1} vs {g2}: t = {t_val:.3f}, P_raw = {p_raw:.4g}, P_Holm = {p_adj:.4g}")`
    : `if len(group_names) == 2:
    res = stats.ttest_ind(groups[group_names[0]], groups[group_names[1]], equal_var=False)
    print(f"Welch two-sample t-test ({group_names[0]} vs {group_names[1]}): t = {res.statistic:.3f}, df = {res.df:.2f}, P = {res.pvalue:.4g}")`
}
`;

  const rLanes = blot.lanes
    .map(
      (l) =>
        `  c(${l.lane}, ${rStr(l.label)}, ${rStr(l.group)}, ${l.targetIod.toFixed(1)}, ${l.housekeepingIod.toFixed(1)}, ${l.foldChange.toFixed(4)})`,
    )
    .join(',\n');

  const r = `# PandaLab BlotMap — Reproducible Western Blot Statistical Analysis (R)
# Source image: ${blot.name} (${blot.width}x${blot.height} px, ${blot.bitDepth}-bit)
# Background: ${isRolling ? `Sternberg (1983) rolling-ball (r = ${blot.rollingBallRadius} px)` : 'Local-edge ROI border subtraction'}
# Normalization: ${targetName} / ${houseName}${isMultiplex ? ` (${blot.multiplexNormMode})` : ''}

df <- data.frame(
  lane = c(${blot.lanes.map((l) => l.lane).join(', ')}),
  sample = c(${blot.lanes.map((l) => rStr(l.label)).join(', ')}),
  group = factor(c(${blot.lanes.map((l) => rStr(l.group)).join(', ')}), levels = c(${blot.stats.groups.map((g) => rStr(g.group)).join(', ')})),
  target_iod = c(${blot.lanes.map((l) => l.targetIod.toFixed(1)).join(', ')}),
  loading_iod = c(${blot.lanes.map((l) => l.housekeepingIod.toFixed(1)).join(', ')})
)

df$normalized <- df$target_iod / df$loading_iod
ctrl_mean <- mean(df$normalized[df$group == ${rStr(blot.stats.controlGroup)}])
df$fold_change <- df$normalized / ctrl_mean

# Group summaries (mean, SD, n)
aggregate(fold_change ~ group, data = df, FUN = function(x) c(n = length(x), mean = mean(x), sd = sd(x)))

${
  isMultiGroup
    ? `# One-way ANOVA + Holm-adjusted pairwise two-tailed Welch t-tests
fit <- aov(fold_change ~ group, data = df)
print(summary(fit))

grps <- levels(df$group)
combs <- combn(grps, 2, simplify = FALSE)
raw_p <- sapply(combs, function(pair) {
  t.test(df$fold_change[df$group == pair[1]], df$fold_change[df$group == pair[2]], var.equal = FALSE)$p.value
})
adj_p <- p.adjust(raw_p, method = "holm")
data.frame(
  comparison = sapply(combs, paste, collapse = " vs "),
  p_raw = raw_p,
  p_holm = adj_p
)`
    : `# Exact two-tailed Welch's unequal-variance t-test
grps <- levels(df$group)
if (length(grps) == 2) {
  res <- t.test(df$fold_change[df$group == grps[1]], df$fold_change[df$group == grps[2]], var.equal = FALSE)
  print(res)
}`
}
# Reference measured table from PandaLab (lane, sample, group, target_iod, loading_iod, fold_change):
# ${rLanes.replace(/\n/g, '\n# ')}
`;

  const ijmRects = blot.lanes
    .map(
      (l) =>
        `// Lane ${l.lane}: ${l.label} (${l.group})
makeRectangle(${l.x0}, ${l.targetY0}, ${l.x1 - l.x0}, ${l.targetY1 - l.targetY0 + 1});
run("Measure"); // ${targetName}
makeRectangle(${l.x0}, ${l.houseY0}, ${l.x1 - l.x0}, ${l.houseY1 - l.houseY0 + 1});
run("Measure"); // ${houseName}`,
    )
    .join('\n');

  const cli = `// PandaLab BlotMap — ImageJ / Fiji Reproducible Macro (.ijm)
// Open in Fiji: Plugins > New > Macro, paste & Run
// Source: ${blot.name} (${blot.width}x${blot.height}, ${blot.bitDepth}-bit)

run("Bio-Formats Importer", "open=[" + File.openDialog("Select ${blot.name}") + "] color_mode=Default view=Hyperstack stack_order=XYCZT");
${blot.polarity === 'dark-on-light' ? 'run("Invert"); // Convert dark-on-light bands to positive intensity\n' : ''}${
    isRolling
      ? `run("Subtract Background...", "rolling=${blot.rollingBallRadius}${isMultiplex ? ' stack' : ''}"); // Sternberg (1983)\n`
      : '// Background method: Local-edge ROI border subtraction\n'
  }run("Set Measurements...", "area mean integrated min max redirect=None decimal=3");
run("Clear Results");

${ijmRects}

// Check RawIntDen column in Results table; check Max column for saturation (>= ${blot.bitDepth === 16 ? 65535 : 255})
print("BlotMap densitometry complete for ${blot.lanes.length} lanes.");
`;

  const groupLines = blot.stats.groups
    .map((g) => `  - ${g.group} (n = ${g.n}): mean = ${g.mean.toFixed(3)}, SD = ${g.sd.toFixed(3)}, 95% CI [${g.ci95[0].toFixed(3)}, ${g.ci95[1].toFixed(3)}]`)
    .join('\n');

  const statLines =
    blot.stats.kind === 'welch-2group' && blot.stats.welch
      ? `Statistical test      : Two-tailed Welch's unequal-variance t-test\n  t = ${blot.stats.welch.t.toFixed(3)}, df = ${blot.stats.welch.df.toFixed(2)}, ${blot.stats.pText}, Cohen's d = ${blot.stats.welch.cohensD.toFixed(2)}`
      : blot.stats.kind === 'anova-holm' && blot.stats.anova
        ? `Statistical test      : One-way ANOVA + Holm-adjusted pairwise Welch t-tests\n  Omnibus: F(${blot.stats.anova.dfBetween}, ${blot.stats.anova.dfWithin}) = ${blot.stats.anova.f.toFixed(3)}, ${blot.stats.pText}, eta^2 = ${blot.stats.anova.etaSquared.toFixed(3)}\n` +
          blot.stats.pairwise
            .map((p) => `  Pairwise ${p.groupA} vs ${p.groupB}: t = ${p.t.toFixed(2)}, df = ${p.df.toFixed(1)}, P_adj = ${p.pAdjText}`)
            .join('\n')
        : 'Statistical test      : Insufficient replicates (requires >= 2 lanes per group)';

  const params = `PandaLab BlotMap — Supplementary Information Parameter Log
========================================================
Source file           : ${blot.name}
Dimensions            : ${blot.width} x ${blot.height} px (${blot.bitDepth}-bit)
Assay mode            : ${isMultiplex ? `Two-channel fluorescent multiplex 700/800 nm (${blot.multiplexNormMode})` : `Single-channel chemiluminescent (${blot.polarity})`}
Target / Loading      : ${targetName} / ${houseName}
Background method     : ${isRolling ? `Sternberg (1983) rolling-ball (radius = ${blot.rollingBallRadius} px)` : 'Local-edge ROI border subtraction'}
Detected lanes        : ${blot.lanes.length}${blot.ladderX !== null ? ` (left MW ladder excluded at x = ${blot.ladderX} px)` : ''}
Control group         : ${blot.stats.controlGroup}
Saturation QC         : ${blot.saturation.hasSaturation ? `WARNING — ${blot.saturation.saturatedInBands} band px / ${blot.saturation.saturatedAtMaxTotal} total px at bit-depth limit (${blot.saturation.maxValue}); lanes: ${blot.saturation.saturatedLanes.join(', ') || 'outside ROIs'}` : `PASS — 0 saturated pixels at ${blot.saturation.maxValue}`}

Group Summaries (normalized fold-change):
${groupLines}

${statLines}

Per-Lane ROIs & Measurements:
${blot.lanes
  .map(
    (l) =>
      `  Lane ${l.lane} | ${l.label} | ${l.group} | x=[${l.x0},${l.x1}] | targetY=[${l.targetY0},${l.targetY1}] | normY=[${l.houseY0},${l.houseY1}] | targetIOD=${Math.round(l.targetIod)} | normIOD=${Math.round(l.housekeepingIod)} | fold=${l.foldChange.toFixed(3)}`,
  )
  .join('\n')}
`;

  return { python, r, cli, params };
}

export interface FluoroCodegenContext {
  fluoro: FluoroAnalysis;
  channelDisplay: [ChannelDisplaySettings, ChannelDisplaySettings, ChannelDisplaySettings];
  segmentation: SegmentationOptions;
  scaleUm: number;
}

export function buildFluoroCodeExport(ctx: FluoroCodegenContext): CodeExportBundle {
  const { fluoro, channelDisplay, segmentation, scaleUm } = ctx;
  const chNames = fluoro.channelNames;
  const segChLabel =
    segmentation.channel === 'merged'
      ? 'merged'
      : `${segmentation.channel} (${chNames[segmentation.channel]})`;
  const minAreaPx = Math.max(4, Math.round(segmentation.minAreaUm2 / (fluoro.umPerPx * fluoro.umPerPx)));

  const python = `"""
PandaLab FluoroMap — Reproducible Fluorescence Microscopy, Segmentation & Colocalization Script
File: ${fluoro.name} (${fluoro.width}x${fluoro.height} px, Z=${fluoro.sizeZ}, C=${fluoro.sizeC}, ${fluoro.bitDepth}-bit)
Calibration: ${fluoro.umPerPx.toFixed(4)} um/px (${fluoro.metadataSource})
Packages: numpy, tifffile, scikit-image, scipy
"""
import numpy as np
import tifffile
from scipy import ndimage as ndi
from scipy.stats import pearsonr
from skimage.filters import gaussian, threshold_otsu
from skimage.feature import peak_local_max
from skimage.measure import label, regionprops_table
from skimage.segmentation import watershed

FILENAME = ${pyStr(fluoro.name)}
UM_PER_PX = ${fluoro.umPerPx.toFixed(4)}
Z_MODE = ${pyStr(fluoro.zMode)}  # "mip", "mean", or "slice"
Z_SLICE = ${fluoro.zSlice}
SEG_ENABLED = ${segmentation.enabled ? 'True' : 'False'}
SEG_CHANNEL = ${segmentation.channel === 'merged' ? '"merged"' : segmentation.channel}
BLUR_SIGMA = ${segmentation.blurSigma.toFixed(2)}
THRESH_SCALE = ${segmentation.thresholdScale.toFixed(2)}
USE_WATERSHED = ${segmentation.useWatershed ? 'True' : 'False'}
MIN_AREA_UM2 = ${segmentation.minAreaUm2.toFixed(2)}
MIN_AREA_PX = ${minAreaPx}
COLOC_METHOD = ${pyStr(fluoro.coloc.method)}  # "costes", "otsu", or "manual"
WITHIN_CELLS_ONLY = ${fluoro.coloc.withinCellsOnly ? 'True' : 'False'}

# Load OME-TIFF / multi-page TIFF (raw linear intensities; display gamma is never applied to quantification)
arr = tifffile.imread(FILENAME)
if arr.ndim == 4:      # (Z, C, Y, X) or (C, Z, Y, X)
    if arr.shape[0] == ${fluoro.sizeZ}:
        stack_cz = np.moveaxis(arr, 1, 0)
    else:
        stack_cz = arr
elif arr.ndim == 3 and arr.shape[-1] in (3, 4):  # Single-slice RGB
    stack_cz = np.moveaxis(arr[..., :3], -1, 0)[:, None, :, :]
elif arr.ndim == 3:
    stack_cz = arr[:, None, :, :] if arr.shape[0] <= 4 else arr[None, :, :, :]
else:
    stack_cz = arr[None, None, :, :]

def project_z(vol):
    if Z_MODE == "mip":
        return vol.max(axis=1).astype(np.float64)
    if Z_MODE == "mean":
        return vol.mean(axis=1).astype(np.float64)
    return vol[:, min(Z_SLICE, vol.shape[1] - 1)].astype(np.float64)

proj = project_z(stack_cz)
ch1 = proj[0]
ch2 = proj[1] if proj.shape[0] > 1 else np.zeros_like(ch1)
ch3 = proj[2] if proj.shape[0] > 2 else np.zeros_like(ch1)

# Cell / nucleus segmentation (Gaussian blur + Otsu + watershed/connected-components + min-area filter)
cell_labels = np.zeros(ch1.shape, dtype=np.int32)
if SEG_ENABLED:
    if SEG_CHANNEL == "merged":
        seg_src = ch1 / max(1, ch1.max()) + ch2 / max(1, ch2.max()) + ch3 / max(1, ch3.max())
    else:
        seg_src = [ch1, ch2, ch3][SEG_CHANNEL]
    blurred = gaussian(seg_src, sigma=BLUR_SIGMA, preserve_range=True)
    thresh = threshold_otsu(blurred) * THRESH_SCALE
    fg = blurred >= thresh
    if USE_WATERSHED:
        dist = gaussian(ndi.distance_transform_edt(fg), sigma=1.4, preserve_range=True)
        coords = peak_local_max(dist, min_distance=max(5, int(np.sqrt(MIN_AREA_PX / np.pi) * 0.9)), labels=fg)
        markers = np.zeros(fg.shape, dtype=np.int32)
        for i, (r, c) in enumerate(coords, start=1):
            markers[r, c] = i
        raw_labels = watershed(-dist, markers, mask=fg)
    else:
        raw_labels = label(fg, connectivity=2)
    # Minimum-area filter
    next_id = 1
    for prop_id in range(1, raw_labels.max() + 1):
        m = raw_labels == prop_id
        if m.sum() >= MIN_AREA_PX:
            cell_labels[m] = next_id
            next_id += 1
    props = regionprops_table(cell_labels, intensity_image=np.stack([ch1, ch2, ch3], axis=-1),
                              properties=("label", "area", "centroid", "intensity_mean"))
    print(f"Segmented cells: {cell_labels.max()} (mean area = {np.mean(props['area']) * UM_PER_PX**2:.1f} um^2)" if cell_labels.max() else "Segmented cells: 0")

# Pixel-wise Pearson r and Manders M1/M2 (Costes 2004 or Otsu thresholding)
mask = (cell_labels > 0) if (WITHIN_CELLS_ONLY and cell_labels.max() > 0) else np.ones(ch1.shape, dtype=bool)
x, y = ch1[mask], ch2[mask]
r_val, _ = pearsonr(x, y)

if COLOC_METHOD == "costes":
    # Orthogonal regression (Costes et al. 2004, Biophys. J. 86:3993-4003)
    dx, dy = x - x.mean(), y - y.mean()
    sxx, syy, sxy = np.dot(dx, dx), np.dot(dy, dy), np.dot(dx, dy)
    slope = (syy - sxx + np.sqrt((syy - sxx)**2 + 4 * sxy**2)) / (2 * sxy)
    intercept = y.mean() - slope * x.mean()
    t1 = float(x.max())
    for cand in np.linspace(x.max(), x.min(), 128):
        t2_c = slope * cand + intercept
        below = (x < cand) | (y < t2_c)
        if below.sum() > 5 and pearsonr(x[below], y[below])[0] <= 0:
            t1 = float(cand)
            break
    t2 = max(0.0, slope * t1 + intercept)
elif COLOC_METHOD == "otsu":
    t1, t2 = float(threshold_otsu(x)), float(threshold_otsu(y))
else:
    t1, t2 = ${fluoro.coloc.threshold1.toFixed(2)}, ${fluoro.coloc.threshold2.toFixed(2)}

m1 = float(x[(x > t1) & (y > t2)].sum() / max(1e-9, x[x > t1].sum()))
m2 = float(y[(y > t2) & (x > t1)].sum() / max(1e-9, y[y > t2].sum()))
print(f"Pearson r = {r_val:.4f}, Manders M1 = {m1:.4f}, M2 = {m2:.4f} (T1={t1:.1f}, T2={t2:.1f}, scope={'cells' if WITHIN_CELLS_ONLY else 'whole'})")
`;

  const r = `# PandaLab FluoroMap — Reproducible Microscopy Segmentation & Colocalization (R / EBImage)
# File: ${fluoro.name} (${fluoro.width}x${fluoro.height} px, ${fluoro.umPerPx.toFixed(4)} um/px)
# Install: BiocManager::install("EBImage")
library(EBImage)

um_per_px <- ${fluoro.umPerPx.toFixed(4)}
min_area_px <- ${minAreaPx}
img <- readImage(${rStr(fluoro.name)})
# Extract channels (adjust indexing for your OME-TIFF axis layout)
ch1 <- channel(img, "red")
ch2 <- channel(img, "green")
ch3 <- channel(img, "blue")

# Cell / nucleus segmentation: Gaussian blur -> Otsu -> Watershed -> Min-area filter
seg_src <- ${segmentation.channel === 0 ? 'ch1' : segmentation.channel === 1 ? 'ch2' : segmentation.channel === 2 ? 'ch3' : '(ch1 + ch2 + ch3) / 3'}
blurred <- gblur(seg_src, sigma = ${segmentation.blurSigma.toFixed(2)})
thr <- otsu(blurred) * ${segmentation.thresholdScale.toFixed(2)}
fg <- blurred >= thr
${
  segmentation.useWatershed
    ? `labels <- watershed(distmap(fg), tolerance = 1, ext = 2)`
    : `labels <- bwlabel(fg)`
}
shape <- computeFeatures.shape(labels)
keep <- which(shape[, "s.area"] >= min_area_px)
cell_mask <- rmObjects(labels, setdiff(seq_len(max(labels)), keep))

# Per-cell area (um^2) and mean intensity table
cell_table <- data.frame(
  cell_id = seq_len(max(cell_mask)),
  area_um2 = computeFeatures.shape(cell_mask)[, "s.area"] * (um_per_px^2),
  mean_ch1 = computeFeatures.basic(cell_mask, ch1)[, "b.mean"],
  mean_ch2 = computeFeatures.basic(cell_mask, ch2)[, "b.mean"],
  mean_ch3 = computeFeatures.basic(cell_mask, ch3)[, "b.mean"]
)
print(cell_table)

# Colocalization (${fluoro.coloc.withinCellsOnly ? 'inside segmented cells only' : 'whole image'})
roi <- ${fluoro.coloc.withinCellsOnly ? 'which(as.vector(cell_mask) > 0)' : 'seq_along(as.vector(ch1))'}
x <- as.vector(ch1)[roi]
y <- as.vector(ch2)[roi]
r_val <- cor(x, y)
t1 <- ${fluoro.coloc.threshold1.toFixed(3)} / ${fluoro.maxVal}
t2 <- ${fluoro.coloc.threshold2.toFixed(3)} / ${fluoro.maxVal}
m1 <- sum(x[x > t1 & y > t2]) / sum(x[x > t1])
m2 <- sum(y[y > t2 & x > t1]) / sum(y[y > t2])
cat(sprintf("Pearson r = %.4f | Manders M1 = %.4f | Manders M2 = %.4f\\n", r_val, m1, m2))
`;

  const zProjFiji =
    fluoro.zMode === 'mip'
      ? '[Max Intensity]'
      : fluoro.zMode === 'mean'
        ? '[Average Intensity]'
        : null;

  const cli = `// PandaLab FluoroMap — ImageJ / Fiji Reproducible Macro (.ijm)
// Open in Fiji: Plugins > New > Macro, paste & Run
// Source: ${fluoro.name} (${fluoro.width}x${fluoro.height}, Z=${fluoro.sizeZ}, C=${fluoro.sizeC}, ${fluoro.umPerPx.toFixed(4)} um/px)

run("Bio-Formats Importer", "open=[" + File.openDialog("Select ${fluoro.name}") + "] color_mode=Composite view=Hyperstack stack_order=XYCZT");
run("Properties...", "pixel_width=${fluoro.umPerPx.toFixed(4)} pixel_height=${fluoro.umPerPx.toFixed(4)} unit=micron");
${
  fluoro.sizeZ > 1 && zProjFiji
    ? `run("Z Project...", "projection=${zProjFiji}");\n`
    : fluoro.sizeZ > 1
      ? `Stack.setSlice(${fluoro.zSlice + 1});\n`
      : ''
}
// Display LUT range & gamma (for figure rendering only; measure on unadjusted raw duplicate)
run("Duplicate...", "title=raw_quant duplicate");
selectWindow(getTitle());
run("Split Channels");

// Per-channel display stretch (visual only)
// Ch1 (${chNames[0]}): min=${Math.round(channelDisplay[0].min * fluoro.maxVal)}, max=${Math.round(channelDisplay[0].max * fluoro.maxVal)}, gamma=${channelDisplay[0].gamma.toFixed(2)}
// Ch2 (${chNames[1]}): min=${Math.round(channelDisplay[1].min * fluoro.maxVal)}, max=${Math.round(channelDisplay[1].max * fluoro.maxVal)}, gamma=${channelDisplay[1].gamma.toFixed(2)}
// Ch3 (${chNames[2]}): min=${Math.round(channelDisplay[2].min * fluoro.maxVal)}, max=${Math.round(channelDisplay[2].max * fluoro.maxVal)}, gamma=${channelDisplay[2].gamma.toFixed(2)}

${
  segmentation.enabled
    ? `// Cell / nucleus segmentation on channel ${segChLabel}
selectWindow("C${segmentation.channel === 'merged' ? 3 : segmentation.channel + 1}-raw_quant");
run("Duplicate...", "title=seg_mask");
run("Gaussian Blur...", "sigma=${segmentation.blurSigma.toFixed(2)}");
setAutoThreshold("Otsu dark");
run("Convert to Mask");
${segmentation.useWatershed ? 'run("Watershed");\n' : ''}run("Set Measurements...", "area mean centroid perimeter shape redirect=None decimal=3");
run("Analyze Particles...", "size=${segmentation.minAreaUm2.toFixed(2)}-Infinity display clear add");
`
    : '// Segmentation disabled\n'
}
// Colocalization via Fiji Coloc 2 (Pearson r & Costes/Otsu Manders M1/M2)
run("Coloc 2", "channel_1=C1-raw_quant channel_2=C2-raw_quant roi_or_mask=${fluoro.coloc.withinCellsOnly ? '[ROI Manager]' : '<None>'} threshold_regression=${fluoro.coloc.method === 'costes' ? 'Costes' : 'Bisection'} display_shuffled_images=false");

// Add calibrated scale bar (${scaleUm} um)
run("Scale Bar...", "width=${scaleUm} height=4 font=14 color=White background=None location=[Lower Right] bold");
`;

  const params = `PandaLab FluoroMap — Supplementary Information Parameter Log
==========================================================
Source file           : ${fluoro.name}
Dimensions            : ${fluoro.width} x ${fluoro.height} px (C=${fluoro.sizeC}, Z=${fluoro.sizeZ}, ${fluoro.bitDepth}-bit)
Pixel calibration     : ${fluoro.umPerPx.toFixed(4)} um/px (source: ${fluoro.metadataSource})
Scale bar             : ${scaleUm} um
Z-projection          : ${fluoro.zMode === 'mip' ? 'Maximum Intensity Projection (MIP)' : fluoro.zMode === 'mean' ? 'Mean Intensity Projection' : `Single Z-slice (${fluoro.zSlice + 1}/${fluoro.sizeZ})`}
Channels              : Ch1=${chNames[0]} (Cyan), Ch2=${chNames[1]} (Magenta), Ch3=${chNames[2]} (Cool Gray-Blue)

Display LUT (visual rendering only; quantification uses raw linear intensities):
  Ch1 (${chNames[0]}): min=${(channelDisplay[0].min * 100).toFixed(0)}%, max=${(channelDisplay[0].max * 100).toFixed(0)}%, gamma=${channelDisplay[0].gamma.toFixed(2)}
  Ch2 (${chNames[1]}): min=${(channelDisplay[1].min * 100).toFixed(0)}%, max=${(channelDisplay[1].max * 100).toFixed(0)}%, gamma=${channelDisplay[1].gamma.toFixed(2)}
  Ch3 (${chNames[2]}): min=${(channelDisplay[2].min * 100).toFixed(0)}%, max=${(channelDisplay[2].max * 100).toFixed(0)}%, gamma=${channelDisplay[2].gamma.toFixed(2)}

Cell / Nucleus Segmentation:
  Enabled             : ${segmentation.enabled ? 'Yes' : 'No'}
  Channel             : ${segChLabel}
  Gaussian sigma      : ${segmentation.blurSigma.toFixed(2)} px
  Threshold           : Otsu (${fluoro.segmentation.otsuThreshold.toFixed(2)}) x ${segmentation.thresholdScale.toFixed(2)} = ${fluoro.segmentation.appliedThreshold.toFixed(2)}
  Watershed split     : ${segmentation.useWatershed ? 'Enabled (EDT local maxima + Meyer watershed)' : 'Disabled (8-connected components)'}
  Min area filter     : ${segmentation.minAreaUm2.toFixed(1)} um^2 (${minAreaPx} px)
  Detected cells      : ${fluoro.segmentation.cellCount}

Colocalization Metrics (raw linear intensities):
  Scope               : ${fluoro.coloc.withinCellsOnly ? `Inside segmented cells only (n = ${fluoro.coloc.pixelCount} px)` : `Whole image (n = ${fluoro.coloc.pixelCount} px)`}
  Threshold method    : ${fluoro.coloc.method === 'costes' ? `Costes (2004) orthogonal regression${fluoro.coloc.costesConverged === false ? ' [fallback to Otsu]' : ''}` : fluoro.coloc.method === 'otsu' ? 'Otsu per-channel automatic threshold' : 'Manual fixed threshold'}
  Thresholds          : T1 = ${fluoro.coloc.threshold1.toFixed(2)}, T2 = ${fluoro.coloc.threshold2.toFixed(2)}
  Pearson's r         : ${fluoro.coloc.pearsonR.toFixed(4)}
  Manders' M1         : ${fluoro.coloc.mandersM1.toFixed(4)}
  Manders' M2         : ${fluoro.coloc.mandersM2.toFixed(4)}
`;

  return { python, r, cli, params };
}
