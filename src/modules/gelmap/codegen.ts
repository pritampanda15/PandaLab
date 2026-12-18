/**
 * GelMap Reproducible Code & Parameter Log Generator
 * Produces runnable Python (scikit-image / scipy.signal.find_peaks / PchipInterpolator),
 * R (monoH.FC semi-log spline + lm), ImageJ/Fiji macro (.ijm in `cli`), and an SI parameter log.
 */

import type { CodeExportBundle } from '../../components/shared/CodeExportSheet';
import { formatBandSize, GelAnalysisResult } from './gelEngine';

function escPyStr(s: string): string {
  return s.replace(/\\/g, '\\\\').replace(/"/g, '\\"');
}

function escRStr(s: string): string {
  return s.replace(/\\/g, '\\\\').replace(/"/g, '\\"');
}

export function generateGelCodeExport(analysis: GelAnalysisResult, laneNameOverrides?: Record<number, string>): CodeExportBundle {
  const { image, options, lanes, calibration, saturation, yRoiStart, yRoiEnd } = analysis;
  const ladder = calibration.ladder;
  const laneName = (i: number) => laneNameOverrides?.[i] ?? lanes[i]?.name ?? `Lane ${i + 1}`;

  const lanesPy = lanes
    .map((l) => `    (${l.index}, "${escPyStr(laneName(l.index))}", ${l.xStart}, ${l.xEnd})`)
    .join(',\n');

  const ladderSizesStr = ladder.bands.map((b) => b.size).join(', ');
  const loadScale = ladder.defaultLoadUg > 0 ? options.ladderLoadUg / ladder.defaultLoadUg : 1;
  const ladderMassStr = ladder.bands.map((b) => (b.massNg * loadScale).toFixed(1)).join(', ');
  const relProm = (0.008 + Math.pow(1 - Math.max(0.05, Math.min(1, options.sensitivity)), 1.6) * 0.24).toFixed(4);
  const invertComment = options.polarity === 'dark-on-light' ? 'True  # dark-on-light (e.g. Coomassie/inverted)' : 'False  # light-on-dark (e.g. SYBR/EtBr)';

  const demoBanner = image.isSimulatedDemo
    ? `# NOTE: Generated from PandaLab simulated demo gel (${image.name}). Replace IMAGE_PATH with your acquired gel file.\n`
    : '';

  // ── Python (scikit-image + scipy.signal.find_peaks + PchipInterpolator + linregress) ──
  const python = `#!/usr/bin/env python3
"""
Reproducible Gel Densitometry & Ladder Calibration Script (exported from PandaLab GelMap)
Image: ${image.name} (${image.width}x${image.height} px, ${image.bitDepth}-bit)
Ladder: ${ladder.name} (${ladder.catalog})
"""
${demoBanner}
import numpy as np
import pandas as pd
from skimage import io, color
from scipy.ndimage import gaussian_filter1d, grey_opening
from scipy.signal import find_peaks
from scipy.interpolate import PchipInterpolator
from scipy.stats import linregress

# 1. Analysis parameters (identical to PandaLab GelMap session)
IMAGE_PATH = "${escPyStr(image.name)}"
DARK_ON_LIGHT = ${invertComment}
Y_ROI_START, Y_ROI_END = ${yRoiStart}, ${yRoiEnd}
BALL_RADIUS_PX = ${options.ballRadiusPx}
REL_PROMINENCE = ${relProm}   # derived from sensitivity=${options.sensitivity.toFixed(2)}
MIN_PEAK_DIST_PX = ${options.minPeakDistancePx}
LADDER_LANE_IDX = ${options.ladderLaneIndex}
ACTIVE_MODEL = "${options.calibrationModel}"  # "spline" (PCHIP) or "log-linear"
UNIT = "${ladder.unit}"

LANES = [
${lanesPy}
]

LADDER_SIZES = np.array([${ladderSizesStr}], dtype=float)  # ${ladder.unit}
LADDER_MASS_NG = np.array([${ladderMassStr}], dtype=float)  # ng at ${options.ladderLoadUg.toFixed(2)} ug load

# 2. Load gel image (preserves 16-bit TIFF dynamic range via tifffile/skimage)
raw = io.imread(IMAGE_PATH)
max_val = 65535.0 if raw.dtype == np.uint16 else 255.0
if raw.ndim == 3:
    lum = 0.2126 * raw[..., 0] + 0.7152 * raw[..., 1] + 0.0722 * raw[..., 2]
else:
    lum = raw.astype(float)

signal = (max_val - lum) if DARK_ON_LIGHT else lum
sat_pixels = int(np.sum(signal >= max_val - 0.5))
if sat_pixels > 0:
    print(f"WARNING: {sat_pixels} saturated pixels detected (peak >= {max_val:.0f}). Densitometry may be non-linear.")

# 3. Extract trimmed per-lane profiles, 1D rolling-ball opening baseline, and find_peaks
def analyze_lane(x0, x1):
    span = x1 - x0 + 1
    trim = int(span * 0.1) if span >= 10 else 0
    prof = signal[:, x0 + trim : x1 - trim + 1].mean(axis=1)
    # 1D morphological opening (rolling-minimum -> rolling-maximum) + smoothing
    opened = grey_opening(prof, size=2 * BALL_RADIUS_PX + 1)
    baseline = np.minimum(prof, gaussian_filter1d(opened, sigma=max(1.0, BALL_RADIUS_PX * 0.3)))
    corr = np.maximum(0.0, prof - baseline)
    smooth = gaussian_filter1d(corr, sigma=1.15)
    roi = smooth[Y_ROI_START : Y_ROI_END + 1]
    noise = np.median(np.abs(np.diff(corr[Y_ROI_START : Y_ROI_END + 1]))) / (0.6745 * np.sqrt(2))
    prom_thr = max(noise * 3.0, roi.max() * REL_PROMINENCE)
    peaks_rel, props = find_peaks(roi, prominence=prom_thr, distance=MIN_PEAK_DIST_PX)
    peaks_y = peaks_rel + Y_ROI_START
    return prof, baseline, corr, peaks_y, props

lane_results = {}
for idx, name, x0, x1 in LANES:
    lane_results[idx] = (name, x0, x1, *analyze_lane(x0, x1))

# 4. Fit semi-log calibration on ladder lane (PCHIP piecewise cubic spline + OLS log-linear)
_, lx0, lx1, _, l_base, l_corr, l_peaks, _ = lane_results[LADDER_LANE_IDX]
n_match = min(len(l_peaks), len(LADDER_SIZES))
y_cal = l_peaks[:n_match].astype(float)
log_cal = np.log10(LADDER_SIZES[:n_match])

ols = linregress(y_cal, log_cal)
pchip = PchipInterpolator(y_cal, log_cal, extrapolate=True)
print(f"Calibration ({n_match} ladder bands): OLS log10({UNIT}) = {ols.intercept:.4f} + ({ols.slope:.6f})*y, R^2 = {ols.rvalue**2:.5f}")

# Zero-intercept mass calibration factor (ng per intensity volume unit)
def band_volume(x0, x1, base, y_pk, half_w=8):
    ya, yb = max(Y_ROI_START, int(y_pk - half_w)), min(Y_ROI_END, int(y_pk + half_w))
    sub = signal[ya : yb + 1, x0 : x1 + 1] - base[ya : yb + 1, None]
    return float(np.sum(np.maximum(0.0, sub)))

l_vols = np.array([band_volume(lx0, lx1, l_base, yp) for yp in y_cal])
ng_per_vol = float(np.dot(l_vols, LADDER_MASS_NG[:n_match]) / np.dot(l_vols, l_vols)) if np.dot(l_vols, l_vols) > 0 else np.nan

# 5. Quantify all bands and flag extrapolations outside [y_cal.min(), y_cal.max()]
rows = []
for idx, (name, x0, x1, _, base, corr, peaks_y, props) in lane_results.items():
    vols = [band_volume(x0, x1, base, yp) for yp in peaks_y]
    tot = sum(vols) or 1.0
    for b_i, (yp, vol) in enumerate(zip(peaks_y, vols), start=1):
        extrap = bool(yp < y_cal.min() - 0.5 or yp > y_cal.max() + 0.5)
        size_spline = float(10.0 ** pchip(yp))
        size_lin = float(10.0 ** (ols.intercept + ols.slope * yp))
        rows.append({
            "lane_index": idx + 1,
            "lane_name": name,
            "band": b_i,
            "y_px": float(yp),
            "rf": float((yp - Y_ROI_START) / max(1, Y_ROI_END - Y_ROI_START)),
            f"size_spline_{UNIT}": round(size_spline, 2),
            f"size_loglinear_{UNIT}": round(size_lin, 2),
            "extrapolated": extrap,
            "adj_volume": round(vol, 1),
            "rel_volume_pct": round(100.0 * vol / tot, 2),
            "est_mass_ng": round(vol * ng_per_vol, 2) if np.isfinite(ng_per_vol) else np.nan,
        })

df = pd.DataFrame(rows)
df.to_csv("gelmap_quantification.csv", index=False)
print(df.to_string(index=False))
`;

  // ── R (tiff/png + morphological rolling-ball + monoH.FC spline + lm) ──
  const lanesR = lanes
    .map((l) => `  data.frame(index = ${l.index + 1}, name = "${escRStr(laneName(l.index))}", x0 = ${l.xStart + 1}, x1 = ${l.xEnd + 1})`)
    .join(',\n');

  const r = `# Reproducible Gel Densitometry & Ladder Calibration (exported from PandaLab GelMap)
# Image: ${image.name} (${image.width}x${image.height} px, ${image.bitDepth}-bit)
# Ladder: ${ladder.name} (${ladder.catalog})
${demoBanner}
# Packages: install.packages(c("tiff", "png"))
img_path <- "${escRStr(image.name)}"
dark_on_light <- ${options.polarity === 'dark-on-light' ? 'TRUE' : 'FALSE'}
y_roi <- c(${yRoiStart + 1}, ${yRoiEnd + 1})
ball_radius <- ${options.ballRadiusPx}L
rel_prom <- ${relProm}
min_dist <- ${options.minPeakDistancePx}L
ladder_lane <- ${options.ladderLaneIndex + 1}L
unit_label <- "${ladder.unit}"

lanes <- do.call(rbind, list(
${lanesR}
))

ladder_sizes <- c(${ladderSizesStr})
ladder_mass_ng <- c(${ladderMassStr})

# 1. Load image into numeric luminance matrix [0, 1]
read_gel <- function(path) {
  if (grepl("\\\\.tiff?$", path, ignore.case = TRUE)) {
    im <- tiff::readTIFF(path, native = FALSE)
  } else {
    im <- png::readPNG(path)
  }
  if (length(dim(im)) == 3) {
    lum <- 0.2126 * im[, , 1] + 0.7152 * im[, , 2] + 0.0722 * im[, , 3]
  } else {
    lum <- im
  }
  if (dark_on_light) 1.0 - lum else lum
}

sig <- read_gel(img_path)

# 2. 1D rolling-minimum / rolling-maximum morphological opening baseline
rolling_ball_1d <- function(v, r) {
  n <- length(v)
  erod <- vapply(seq_len(n), function(i) min(v[max(1, i - r):min(n, i + r)]), numeric(1))
  open <- vapply(seq_len(n), function(i) max(erod[max(1, i - r):min(n, i + r)]), numeric(1))
  pmin(v, as.numeric(stats::filter(open, rep(1 / max(3, r), max(3, r)), sides = 2)))
}

find_lane_peaks <- function(corr, y0, y1, rel_thr, min_sep) {
  roi <- corr[y0:y1]
  roi[is.na(roi)] <- 0
  thr <- max(roi) * rel_thr
  idx <- which(diff(sign(diff(roi))) == -2) + 1
  idx <- idx[roi[idx] >= thr]
  idx <- idx[order(roi[idx], decreasing = TRUE)]
  kept <- integer(0)
  for (p in idx) {
    if (all(abs(kept - p) >= min_sep)) kept <- c(kept, p)
  }
  sort(kept + y0 - 1)
}

# 3. Extract lane profiles and peaks
lane_data <- lapply(seq_len(nrow(lanes)), function(i) {
  x0 <- lanes$x0[i]; x1 <- lanes$x1[i]
  prof <- rowMeans(sig[, x0:x1, drop = FALSE])
  base <- rolling_ball_1d(prof, ball_radius)
  base[is.na(base)] <- min(prof)
  corr <- pmax(0, prof - base)
  pks <- find_lane_peaks(corr, y_roi[1], y_roi[2], rel_prom, min_dist)
  list(name = lanes$name[i], x0 = x0, x1 = x1, base = base, corr = corr, peaks = pks)
})

# 4. Fit semi-log calibration: Fritsch-Carlson monotone cubic spline (monoH.FC) + OLS lm()
lp <- lane_data[[ladder_lane]]$peaks
n_m <- min(length(lp), length(ladder_sizes))
cal_df <- data.frame(y = lp[seq_len(n_m)], log_size = log10(ladder_sizes[seq_len(n_m)]))
fit_lm <- lm(log_size ~ y, data = cal_df)
spline_fn <- splinefun(cal_df$y, cal_df$log_size, method = "monoH.FC")
cat(sprintf("OLS log10(%s) ~ y: R^2 = %.5f, slope = %.6f (95%% CI: %.6f to %.6f)\\n",
            unit_label, summary(fit_lm)$r.squared, coef(fit_lm)[2],
            confint(fit_lm)[2, 1], confint(fit_lm)[2, 2]))

# 5. Band quantification & CSV output
band_vol <- function(ld, yp, hw = 8L) {
  ya <- max(y_roi[1], yp - hw); yb <- min(y_roi[2], yp + hw)
  sub <- sig[ya:yb, ld$x0:ld$x1, drop = FALSE] - ld$base[ya:yb]
  sum(pmax(0, sub))
}
l_vols <- vapply(cal_df$y, function(yp) band_vol(lane_data[[ladder_lane]], yp), numeric(1))
ng_per_vol <- sum(l_vols * ladder_mass_ng[seq_len(n_m)]) / sum(l_vols^2)

out <- do.call(rbind, lapply(seq_along(lane_data), function(i) {
  ld <- lane_data[[i]]
  if (length(ld$peaks) == 0) return(NULL)
  vols <- vapply(ld$peaks, function(yp) band_vol(ld, yp), numeric(1))
  data.frame(
    lane = ld$name,
    band = seq_along(ld$peaks),
    y_px = ld$peaks,
    rf = (ld$peaks - y_roi[1]) / max(1, y_roi[2] - y_roi[1]),
    size_spline = 10^spline_fn(ld$peaks),
    size_loglinear = 10^predict(fit_lm, newdata = data.frame(y = ld$peaks)),
    extrapolated = ld$peaks < min(cal_df$y) | ld$peaks > max(cal_df$y),
    adj_volume = vols,
    rel_pct = 100 * vols / max(1e-9, sum(vols)),
    est_mass_ng = vols * ng_per_vol
  )
}))
write.csv(out, "gelmap_quantification.csv", row.names = FALSE)
print(out)
`;

  // ── ImageJ / Fiji Macro (.ijm) + Headless CLI Invocation ──
  const ijLaneMacro = lanes
    .map((l, idx) => {
      const w = Math.max(4, l.xEnd - l.xStart + 1);
      const h = Math.max(8, yRoiEnd - yRoiStart + 1);
      const cmd = idx === 0 ? 'Select First Lane' : 'Select Next Lane';
      return `// Lane ${idx + 1}: ${laneName(idx)}\nmakeRectangle(${l.xStart}, ${yRoiStart}, ${w}, ${h});\nrun("${cmd}");`;
    })
    .join('\n');

  const cli = `# ImageJ / Fiji Macro + Headless CLI Reproduction (exported from PandaLab GelMap)
# Save the macro below as "gelmap_quant.ijm" and run:
#   fiji --headless --console --run gelmap_quant.ijm 'imagePath="${escPyStr(image.name)}"'
#
# ---- Begin ImageJ Macro (gelmap_quant.ijm) ----
#@ File (label="Gel image") imagePath

open(imagePath);
run("32-bit");
${options.polarity === 'dark-on-light' ? '// Dark bands on light background (Coomassie/silver): subtract rolling-ball light background and invert\nrun("Subtract Background...", "rolling=' + options.ballRadiusPx + ' light");\nrun("Invert");' : '// Light bands on dark background (SYBR/EtBr): subtract rolling-ball dark background\nrun("Subtract Background...", "rolling=' + options.ballRadiusPx + '");'}

// Define exact lane ROIs from PandaLab GelMap (${lanes.length} lanes, y=${yRoiStart}..${yRoiEnd} px)
${ijLaneMacro}

// Plot lane intensity profiles for interactive peak integration
run("Plot Lanes");

// Export per-lane numerical intensity profiles for external semi-log calibration (${ladder.name})
Table.create("GelMap_Summary");
${lanes
  .map(
    (l, idx) =>
      `makeRectangle(${l.xStart}, ${yRoiStart}, ${Math.max(4, l.xEnd - l.xStart + 1)}, ${Math.max(8, yRoiEnd - yRoiStart + 1)});\nprofile = getProfile();\nArray.getStatistics(profile, pMin, pMax, pMean, pStd);\nTable.set("Lane", ${idx}, "${escPyStr(laneName(idx))}");\nTable.set("PeakMax", ${idx}, pMax);\nTable.set("MeanIntensity", ${idx}, pMean);`,
  )
  .join('\n')}
Table.update;
saveAs("Results", "gelmap_imagej_lanes.csv");
// ---- End ImageJ Macro ----
`;

  // ── SI Parameter & Calibration Audit Log ──
  const olsSummary = calibration.linearRf
    ? `OLS log10(${ladder.unit}) = ${calibration.linearRf.intercept.toFixed(4)} + (${calibration.linearRf.slope.toFixed(4)}) * Rf\n` +
      `  Slope 95% CI: [${calibration.linearRf.slopeCi95[0].toFixed(4)}, ${calibration.linearRf.slopeCi95[1].toFixed(4)}] (SE = ${calibration.linearRf.slopeSe.toFixed(4)})\n` +
      `  R^2 = ${calibration.linearRf.r2.toFixed(5)}, Residual SD = ${calibration.linearRf.residualSd.toFixed(4)} log10(${ladder.unit}), n = ${calibration.linearRf.n} standards`
    : 'Calibration unavailable (< 2 matched ladder standards)';

  const matchedLines = calibration.matched
    .map(
      (m) =>
        `  ${m.label.padStart(6)} ${ladder.unit} | y = ${m.yPeak.toFixed(1).padStart(5)} px | Rf = ${m.rf.toFixed(3)} | Vol = ${Math.round(m.volume).toLocaleString().padStart(10)} | Ref mass = ${m.expectedMassNg.toFixed(1)} ng${m.isSaturated ? ' [SATURATED]' : ''}`,
    )
    .join('\n');

  const sampleLines = lanes
    .filter((l) => !l.isLadder)
    .flatMap((l) =>
      l.bands.map(
        (b) =>
          `  ${laneName(l.index).padEnd(14)} | B${b.bandIndex + 1} | Rf=${b.rf.toFixed(3)} | Spline=${formatBandSize(b.sizeSpline, ladder.unit).padStart(8)} | OLS=${formatBandSize(b.sizeLogLinear, ladder.unit).padStart(8)} | Rel=${b.laneVolumePct.toFixed(1).padStart(5)}% | Mass=${Number.isFinite(b.estimatedMassNg) ? b.estimatedMassNg.toFixed(1).padStart(6) + ' ng' : '  n/a'}${b.extrapolated ? ' [EXTRAP]' : ''}${b.isSaturated ? ' [SAT]' : ''}`,
      ),
    )
    .join('\n');

  const params = `PandaLab GelMap — Supplementary Information Parameter & Audit Log
====================================================================
Source image:        ${image.name}
Provenance:          ${image.sourceNote}
Simulated demo:      ${image.isSimulatedDemo ? 'YES (procedurally generated demo gel)' : 'NO (user-supplied image)'}
Dimensions:          ${image.width} x ${image.height} px (${image.bitDepth}-bit, max = ${image.maxValue})
Signal polarity:     ${options.polarity === 'light-on-dark' ? 'Light bands on dark background (fluorescence)' : 'Dark bands on light background (colorimetric / inverted)'}
Active vertical ROI: y = ${yRoiStart}..${yRoiEnd} px
Lane detection:      ${options.customLanes ? 'User-adjusted lane boundaries' : options.laneCountOverride ? `Manual count (${options.laneCountOverride} lanes)` : `Automatic projection (${lanes.length} lanes)`}
Background method:   1D rolling-minimum/rolling-ball morphological opening (radius = ${options.ballRadiusPx} px)
Peak finder:         Topographic prominence (sensitivity = ${options.sensitivity.toFixed(2)}, relProm = ${relProm}, minDist = ${options.minPeakDistancePx} px)
Ladder preset:       ${ladder.name} (${ladder.catalog}), Lane ${options.ladderLaneIndex + 1}, load = ${options.ladderLoadUg.toFixed(2)} ug
Active size model:   ${options.calibrationModel === 'spline' ? 'Fritsch-Carlson monotone piecewise cubic semi-log spline (PCHIP)' : 'Ordinary least-squares log-linear regression'}
Mass calibration:    ${calibration.ngPerVolume ? `${calibration.ngPerVolume.toExponential(3)} ng / adj.vol (${ladder.massCalibrated ? 'vendor-published ng standards' : 'APPROXIMATE prestained standard'})` : 'Unavailable'}
Saturation check:    ${saturation.hasSaturation ? `WARNING: ${saturation.laneSaturatedPixels} saturated pixels in lanes (${saturation.laneSaturatedPct.toFixed(3)}%), ${saturation.saturatedBandCount} band(s) clipped` : 'PASS: 0 saturated pixels in analyzed lanes'}

Calibration Fit
---------------
${olsSummary}

Matched Ladder Standards (${calibration.matched.length}/${ladder.bands.length})
--------------------------------------------------
${matchedLines || '  (none)'}

Quantified Sample Bands (${analysis.totalSampleBands} bands, ${analysis.extrapolatedBandCount} extrapolated)
--------------------------------------------------
${sampleLines || '  (none)'}
`;

  return { python, r, cli, params };
}
