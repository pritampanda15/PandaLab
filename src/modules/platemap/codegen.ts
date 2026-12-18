/**
 * PlateMap Reproducible Code Generator
 * Emits ready-to-run R (`drc`), Python (`scipy.optimize.curve_fit`), CLI commands,
 * and a Supplementary Information parameter log matching the active PlateMap analysis.
 */

import type { CodeExportBundle } from '../../components/shared/CodeExportSheet';
import type {
  AssayViewMode,
  PlateAnalysisOptions,
  PlateAnalysisResult,
  PlateDataset,
  PlateLayoutMap,
} from './plateEngine';
import { wellId } from './plateEngine';

function fmtNum(v: number, digits = 4): string {
  if (!Number.isFinite(v)) return 'NA';
  if (Math.abs(v) >= 10000 || (Math.abs(v) > 0 && Math.abs(v) < 0.001)) return v.toExponential(3);
  return Number(v.toPrecision(digits)).toString();
}

export function buildPlateCodeExport(
  dataset: PlateDataset,
  layout: PlateLayoutMap,
  options: PlateAnalysisOptions,
  analysis: PlateAnalysisResult,
  viewMode: AssayViewMode,
  selectedCompoundName?: string,
): CodeExportBundle {
  const primaryWl = dataset.wavelengths.find((w) => w.id === options.primaryWavelengthId) ?? dataset.wavelengths[0];
  const refWl = options.referenceWavelengthId
    ? dataset.wavelengths.find((w) => w.id === options.referenceWavelengthId) ?? null
    : null;

  const isElisa = viewMode === 'elisa';
  const safeSlug = dataset.name.toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_|_$/g, '') || 'platemap';

  // Extract inline data rows for direct standalone reproducibility
  const stdRows = analysis.standardLevels.flatMap((lvl) =>
    lvl.wellIds.map((wid, i) => ({
      well: wid,
      conc: lvl.conc,
      signal: lvl.netSignals[i],
    })),
  );

  const activeCompound =
    analysis.compoundFits.find((c) => c.name === selectedCompoundName) ??
    analysis.compoundFits.find((c) => c.status === 'active') ??
    analysis.compoundFits[0] ??
    null;

  const drcFct = options.model === '5pl' ? 'LL.5(names = c("b", "c", "d", "e", "f"))' : 'LL.4(names = c("b", "c", "d", "e"))';

  // ── 1. R Script (`drc`) ─────────────────────────────────────────────────────
  const rLines: string[] = [
    `# PandaLab PlateMap — Reproducible R Analysis Script`,
    `# Dataset: ${dataset.name} (${dataset.format}-well, ${dataset.signalUnit})`,
    `# Model: ${options.model.toUpperCase()} | Weighting: ${options.weighting} | Wavelength: ${primaryWl.label}${refWl ? ` - ${refWl.label}` : ''}`,
    `# Packages: install.packages(c("drc", "dplyr", "readr"))`,
    ``,
    `library(drc)`,
    `library(dplyr)`,
    ``,
  ];

  if (isElisa && stdRows.length >= 4) {
    rLines.push(
      `# 1. Blank- and wavelength-corrected standard curve measurements`,
      `standards <- data.frame(`,
      `  well = c(${stdRows.map((s) => `"${s.well}"`).join(', ')}),`,
      `  conc = c(${stdRows.map((s) => s.conc).join(', ')}),`,
      `  signal = c(${stdRows.map((s) => Number(s.signal.toFixed(5))).join(', ')})`,
      `)`,
      ``,
    );

    if (options.model === 'linear') {
      rLines.push(
        `# 2. Ordinary linear regression standard curve`,
        `fit <- lm(signal ~ conc, data = standards)`,
        `print(summary(fit))`,
        `print(confint(fit))`,
        `invert_curve <- function(y) (y - coef(fit)[1]) / coef(fit)[2]`,
      );
    } else if (options.model === 'log-log') {
      rLines.push(
        `# 2. Log10-Log10 linear standard curve`,
        `fit <- lm(log10(signal) ~ log10(conc), data = subset(standards, signal > 0 & conc > 0))`,
        `print(summary(fit))`,
        `print(confint(fit))`,
        `invert_curve <- function(y) ifelse(y > 0, 10^((log10(y) - coef(fit)[1]) / coef(fit)[2]), NA_real_)`,
      );
    } else {
      const weightExpr =
        options.weighting === '1/y2'
          ? ', weights = 1 / pmax(abs(standards$signal), 1e-4)^2'
          : options.weighting === '1/y'
            ? ', weights = 1 / pmax(abs(standards$signal), 1e-4)'
            : '';
      rLines.push(
        `# 2. Fit ${options.model.toUpperCase()} nonlinear logistic model with drc`,
        `# Note: drc::LL.4/LL.5 uses f(x) = c + (d - c) / (1 + exp(b * (log(x) - log(e))))^f`,
        `# where b = -HillSlope, c = Bottom, d = Top, e = EC50/Inflection${options.model === '5pl' ? ', f = Asymmetry' : ''}`,
        `fit <- drm(signal ~ conc, data = standards, fct = ${drcFct}${weightExpr})`,
        `print(summary(fit))`,
        `print(confint(fit, level = 0.95))`,
        ``,
        `# Analytical inverse for unknown back-calculation`,
        `cf <- coef(fit)`,
        `invert_curve <- function(y) {`,
        `  b <- cf[["b:(Intercept)"]]`,
        `  c_bot <- cf[["c:(Intercept)"]]`,
        `  d_top <- cf[["d:(Intercept)"]]`,
        `  e_ec50 <- cf[["e:(Intercept)"]]`,
        options.model === '5pl' ? `  f_asym <- cf[["f:(Intercept)"]]` : `  f_asym <- 1`,
        `  ratio <- (d_top - c_bot) / (y - c_bot)`,
        `  ifelse(ratio > 1, e_ec50 * ((ratio^(1 / f_asym) - 1)^(1 / b)), NA_real_)`,
        `}`,
      );
    }

    const unkSlice = analysis.unknownWells.filter((w) => w.netSignal !== null);
    if (unkSlice.length > 0) {
      rLines.push(
        ``,
        `# 3. Back-calculate unknown concentrations x dilution with LLOQ/ULOQ flags`,
        `lloq <- ${analysis.standardCurve?.lloq ?? 'min(standards$conc)'}`,
        `uloq <- ${analysis.standardCurve?.uloq ?? 'max(standards$conc)'}`,
        `unknowns <- data.frame(`,
        `  well = c(${unkSlice.map((u) => `"${u.wellId}"`).join(', ')}),`,
        `  sample = c(${unkSlice.map((u) => `"${u.sampleName.replace(/"/g, '\\"')}"`).join(', ')}),`,
        `  dilution = c(${unkSlice.map((u) => u.dilution).join(', ')}),`,
        `  signal = c(${unkSlice.map((u) => Number((u.netSignal ?? 0).toFixed(5))).join(', ')})`,
        `) %>%`,
        `  mutate(`,
        `    conc_in_well = invert_curve(signal),`,
        `    conc_adjusted = conc_in_well * dilution,`,
        `    flag = case_when(`,
        `      is.na(conc_in_well) | conc_in_well < lloq ~ "< LLOQ",`,
        `      conc_in_well > uloq ~ "> ULOQ",`,
        `      TRUE ~ "OK"`,
        `    )`,
        `  )`,
        `print(unknowns %>% group_by(sample, dilution) %>% summarise(`,
        `  n = n(), mean_conc = mean(conc_adjusted, na.rm = TRUE),`,
        `  sd_conc = sd(conc_adjusted, na.rm = TRUE),`,
        `  cv_pct = 100 * sd_conc / abs(mean_conc), .groups = "drop"`,
        `))`,
      );
    }
  } else {
    // Screening mode R script
    if (analysis.screeningQc) {
      const posVals = analysis.screeningQc.posWells.map((w) => Number(w.value.toFixed(4)));
      const negVals = analysis.screeningQc.negWells.map((w) => Number(w.value.toFixed(4)));
      rLines.push(
        `# 1. Screening QC: Zhang et al. (1999) Z'-factor & S/B ratio`,
        `pos_ctrl <- c(${posVals.join(', ')})`,
        `neg_ctrl <- c(${negVals.join(', ')})`,
        `z_prime <- 1 - 3 * (sd(pos_ctrl) + sd(neg_ctrl)) / abs(mean(pos_ctrl) - mean(neg_ctrl))`,
        `sb_ratio <- max(mean(pos_ctrl), mean(neg_ctrl)) / min(mean(pos_ctrl), mean(neg_ctrl))`,
        `cat(sprintf("Z'-factor = %.4f | S/B = %.2fx\\n", z_prime, sb_ratio))`,
        ``,
      );
    }
    if (activeCompound) {
      rLines.push(
        `# 2. Per-compound dose-response fit (${activeCompound.name})`,
        `dr <- data.frame(`,
        `  conc = c(${activeCompound.points.map((p) => p.conc).join(', ')}),`,
        `  signal = c(${activeCompound.points.map((p) => Number(p.signal.toFixed(4))).join(', ')})`,
        `)`,
        `fit <- drm(signal ~ conc, data = dr, fct = ${drcFct})`,
        `print(summary(fit))`,
        `print(ED(fit, 50, interval = "delta"))  # IC50 with 95% CI`,
      );
    }
  }

  // ── 2. Python Script (`scipy.optimize.curve_fit`) ───────────────────────────
  const pyLines: string[] = [
    `"""PandaLab PlateMap — Reproducible Python Analysis Script`,
    `Dataset: ${dataset.name} (${dataset.format}-well, ${dataset.signalUnit})`,
    `Model: ${options.model.toUpperCase()} | Weighting: ${options.weighting}`,
    `"""`,
    `import numpy as np`,
    `import pandas as pd`,
    `from scipy.optimize import curve_fit`,
    `from scipy.stats import t as student_t`,
    ``,
    `def logistic_4pl(x, bottom, top, ec50, hill):`,
    `    return bottom + (top - bottom) / (1.0 + np.power(x / ec50, -hill))`,
    ``,
    `def logistic_5pl(x, bottom, top, ec50, hill, asym):`,
    `    return bottom + (top - bottom) / np.power(1.0 + np.power(x / ec50, -hill), asym)`,
    ``,
    `def invert_logistic(y, bottom, top, ec50, hill, asym=1.0):`,
    `    ratio = (top - bottom) / (y - bottom)`,
    `    if not np.isfinite(ratio) or ratio <= 1.0:`,
    `        return np.nan`,
    `    return ec50 * np.power(np.power(ratio, 1.0 / asym) - 1.0, -1.0 / hill)`,
    ``,
  ];

  if (isElisa && stdRows.length >= 4) {
    pyLines.push(
      `# 1. Corrected standard curve data`,
      `std_conc = np.array([${stdRows.map((s) => s.conc).join(', ')}], dtype=float)`,
      `std_sig = np.array([${stdRows.map((s) => Number(s.signal.toFixed(5))).join(', ')}], dtype=float)`,
      ``,
    );
    if (options.model === 'linear' || options.model === 'log-log') {
      const tx = options.model === 'log-log' ? 'np.log10(std_conc)' : 'std_conc';
      const ty = options.model === 'log-log' ? 'np.log10(std_sig)' : 'std_sig';
      pyLines.push(
        `slope, intercept = np.polyfit(${tx}, ${ty}, 1)`,
        `print(f"${options.model}: slope={slope:.6g}, intercept={intercept:.6g}")`,
      );
    } else {
      const fnName = options.model === '5pl' ? 'logistic_5pl' : 'logistic_4pl';
      const p0 =
        options.model === '5pl'
          ? `[float(std_sig.min()), float(std_sig.max()), float(np.median(std_conc)), 1.0, 1.0]`
          : `[float(std_sig.min()), float(std_sig.max()), float(np.median(std_conc)), 1.0]`;
      const sigmaLine =
        options.weighting === '1/y2'
          ? `sigma = np.maximum(np.abs(std_sig), 1e-4)`
          : options.weighting === '1/y'
            ? `sigma = np.sqrt(np.maximum(np.abs(std_sig), 1e-4))`
            : `sigma = None`;
      const paramNames =
        options.model === '5pl'
          ? `["Bottom", "Top", "Inflection (C)", "Hill Slope", "Asymmetry"]`
          : `["Bottom", "Top", "EC50", "Hill Slope"]`;
      pyLines.push(
        `# 2. Nonlinear least-squares fit with Jacobian covariance & Student-t 95% CIs`,
        sigmaLine,
        `popt, pcov = curve_fit(${fnName}, std_conc, std_sig, p0=${p0}, sigma=sigma, maxfev=10000)`,
        `se = np.sqrt(np.diag(pcov))`,
        `dof = max(1, len(std_conc) - len(popt))`,
        `t_crit = student_t.ppf(0.975, dof)`,
        `for name, val, s in zip(${paramNames}, popt, se):`,
        `    print(f"{name:15s} = {val:.5g} +/- {s:.4g}  (95% CI: [{val - t_crit*s:.5g}, {val + t_crit*s:.5g}])")`,
        ``,
        `# 3. Unknown back-calculation x dilution with LLOQ/ULOQ flags`,
        `lloq, uloq = ${analysis.standardCurve?.lloq ?? 'float(std_conc.min())'}, ${analysis.standardCurve?.uloq ?? 'float(std_conc.max())'}`,
        `unk_df = pd.DataFrame([`,
        ...analysis.unknownWells
          .filter((u) => u.netSignal !== null)
          .map(
            (u) =>
              `    {"well": "${u.wellId}", "sample": "${u.sampleName.replace(/"/g, '\\"')}", "dilution": ${u.dilution}, "signal": ${Number((u.netSignal ?? 0).toFixed(5))}},`,
          ),
        `])`,
        `unk_df["conc_well"] = [invert_logistic(y, *popt) for y in unk_df["signal"]]`,
        `unk_df["conc_adj"] = unk_df["conc_well"] * unk_df["dilution"]`,
        `unk_df["flag"] = np.where(unk_df["conc_well"] < lloq, "< LLOQ", np.where(unk_df["conc_well"] > uloq, "> ULOQ", "OK"))`,
        `print(unk_df.groupby(["sample", "dilution"])["conc_adj"].agg(["count", "mean", "std"]))`,
      );
    }
  } else {
    if (analysis.screeningQc) {
      pyLines.push(
        `# 1. Screening QC: Z'-factor & S/B ratio (Zhang et al. 1999)`,
        `pos_ctrl = np.array([${analysis.screeningQc.posWells.map((w) => Number(w.value.toFixed(4))).join(', ')}])`,
        `neg_ctrl = np.array([${analysis.screeningQc.negWells.map((w) => Number(w.value.toFixed(4))).join(', ')}])`,
        `z_prime = 1.0 - 3.0 * (pos_ctrl.std(ddof=1) + neg_ctrl.std(ddof=1)) / abs(pos_ctrl.mean() - neg_ctrl.mean())`,
        `sb_ratio = max(pos_ctrl.mean(), neg_ctrl.mean()) / min(pos_ctrl.mean(), neg_ctrl.mean())`,
        `print(f"Z'-factor = {z_prime:.4f} | S/B = {sb_ratio:.2f}x")`,
        ``,
      );
    }
    if (activeCompound) {
      const fnName = options.model === '5pl' ? 'logistic_5pl' : 'logistic_4pl';
      const p0 =
        options.model === '5pl'
          ? `[float(sig.min()), float(sig.max()), float(np.median(conc)), -1.0, 1.0]`
          : `[float(sig.min()), float(sig.max()), float(np.median(conc)), -1.0]`;
      pyLines.push(
        `# 2. Compound IC50 fit (${activeCompound.name})`,
        `conc = np.array([${activeCompound.points.map((p) => p.conc).join(', ')}], dtype=float)`,
        `sig = np.array([${activeCompound.points.map((p) => Number(p.signal.toFixed(4))).join(', ')}], dtype=float)`,
        `popt, pcov = curve_fit(${fnName}, conc, sig, p0=${p0}, maxfev=10000)`,
        `se = np.sqrt(np.diag(pcov))`,
        `dof = max(1, len(conc) - len(popt))`,
        `t_crit = student_t.ppf(0.975, dof)`,
        `print(f"${activeCompound.name} IC50 = {popt[2]:.4g} +/- {se[2]:.3g} ${dataset.concUnit} (95% CI [{popt[2]-t_crit*se[2]:.4g}, {popt[2]+t_crit*se[2]:.4g}])")`,
      );
    }
  }

  // ── 3. CLI Script ───────────────────────────────────────────────────────────
  const cli = [
    `# Run reproducible PlateMap R (drc) or Python (SciPy) script`,
    `Rscript ${safeSlug}_reproduce.R`,
    `python3 ${safeSlug}_reproduce.py`,
  ].join('\n');

  // ── 4. Plain-Text Parameter Log (for Supplementary Information) ─────────────
  const assignedCount = Object.values(layout).filter((v) => v && v.role !== 'empty').length;
  const paramLines: string[] = [
    `PandaLab PlateMap — Analysis & Parameter Log`,
    `============================================================`,
    `Dataset:              ${dataset.name}`,
    `Plate Geometry:       ${dataset.format}-well (${dataset.rows} rows x ${dataset.cols} cols)`,
    `Source Format:        ${dataset.sourceFormat}`,
    `Assigned Wells:       ${assignedCount} / ${dataset.rows * dataset.cols}`,
    `Primary Wavelength:   ${primaryWl.label}`,
    `Reference Wavelength: ${refWl ? `${refWl.label} (subtracted)` : 'None'}`,
    `Blank Subtraction:    ${options.subtractBlank && analysis.blankSummary.n > 0 ? `Enabled (n=${analysis.blankSummary.n}, mean=${fmtNum(analysis.blankSummary.mean)} +/- ${fmtNum(analysis.blankSummary.sd)} ${dataset.signalUnit}, CV=${fmtNum(analysis.blankSummary.cvPct, 3)}%)` : 'Disabled / no blanks'}`,
    `Curve Fit Model:      ${options.model.toUpperCase()} (weighting: ${options.weighting})`,
    `Optimizer:            Multi-start damped Levenberg-Marquardt NLS`,
    `Uncertainty Method:   Asymptotic Jacobian covariance sigma^2 * (J^T J)^-1, exact Student-t 95% CI`,
    ``,
  ];

  if (analysis.standardCurve) {
    const fit = analysis.standardCurve;
    paramLines.push(
      `--- Standard Curve Fit (n = ${fit.n}, dof = ${fit.dof}) ---`,
      `R^2 = ${fit.r2.toFixed(5)} | Adj R^2 = ${fit.adjR2.toFixed(5)} | RMSE = ${fmtNum(fit.rmse)} ${dataset.signalUnit} | AICc = ${fmtNum(fit.aicc)}`,
      `LLOQ = ${fmtNum(fit.lloq)} ${dataset.concUnit} | ULOQ = ${fmtNum(fit.uloq)} ${dataset.concUnit} | Mean Std Recovery = ${fmtNum(analysis.meanRecoveryPct, 4)}%`,
    );
    for (const prm of fit.params) {
      paramLines.push(
        `  ${prm.name.padEnd(16)} = ${fmtNum(prm.value)} +/- ${fmtNum(prm.se)}  [95% CI: ${fmtNum(prm.ci95[0])}, ${fmtNum(prm.ci95[1])}]`,
      );
    }
    paramLines.push('');
  }

  if (analysis.unknownGroups.length > 0 && isElisa) {
    paramLines.push(`--- Interpolated Unknown Samples (${analysis.unknownGroups.length} groups) ---`);
    for (const g of analysis.unknownGroups) {
      paramLines.push(
        `  ${g.sampleName.padEnd(18)} | ${g.dilution}x | n=${g.n} | Mean=${fmtNum(g.concMean)} +/- ${fmtNum(g.concSd)} ${dataset.concUnit} | CV=${fmtNum(g.concCvPct, 3)}% | Flag=${g.flag}`,
      );
    }
    paramLines.push('');
  }

  if (analysis.screeningQc) {
    const qc = analysis.screeningQc;
    paramLines.push(
      `--- Screening Assay QC (Zhang et al. 1999) ---`,
      `Z'-factor:            ${qc.zPrime.toFixed(4)} (${qc.tier})`,
      `S/B ratio:            ${fmtNum(qc.sbRatio, 4)}x | S/N ratio: ${fmtNum(qc.snRatio, 4)}`,
      `Pos Ctrl (n=${qc.posSummary.n}):      ${fmtNum(qc.posSummary.mean)} +/- ${fmtNum(qc.posSummary.sd)} ${dataset.signalUnit} (CV ${fmtNum(qc.posCvPct, 3)}%)`,
      `Neg Ctrl (n=${qc.negSummary.n}):      ${fmtNum(qc.negSummary.mean)} +/- ${fmtNum(qc.negSummary.sd)} ${dataset.signalUnit} (CV ${fmtNum(qc.negCvPct, 3)}%)`,
      ``,
    );
  }

  if (analysis.compoundFits.length > 0) {
    paramLines.push(`--- Per-Compound Dose-Response IC50 (${analysis.compoundFits.length} compounds) ---`);
    for (const c of analysis.compoundFits) {
      const ic50Str =
        c.status === 'inactive'
          ? `> ${fmtNum(c.maxConc)} ${dataset.concUnit}`
          : `${fmtNum(c.ic50)} ${dataset.concUnit} (95% CI [${fmtNum(c.ic50LogCi95[0])}, ${fmtNum(c.ic50LogCi95[1])}])`;
      paramLines.push(
        `  ${c.name.padEnd(18)} | ${c.status.padEnd(8)} | IC50 = ${ic50Str} | pIC50 = ${fmtNum(c.pIC50, 3)} | Hill = ${fmtNum(c.hill, 3)} | R^2 = ${Number.isFinite(c.r2) ? c.r2.toFixed(4) : 'NA'}`,
      );
    }
    paramLines.push('');
  }

  // Record a compact layout audit footer
  const firstWells = Object.keys(layout).slice(0, 6).join(', ');
  if (firstWells) {
    paramLines.push(`Layout sample wells: ${firstWells}${Object.keys(layout).length > 6 ? ` ... (${assignedCount} total)` : ''}`);
  }
  // Keep wellId referenced cleanly if needed for plate bounds
  paramLines.push(`Plate bounds: ${wellId(0, 0)}:${wellId(dataset.rows - 1, dataset.cols - 1)}`);

  return {
    r: rLines.join('\n'),
    python: pyLines.join('\n'),
    cli,
    params: paramLines.join('\n'),
  };
}
