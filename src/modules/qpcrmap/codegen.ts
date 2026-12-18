/**
 * qPCRMap Reproducible Code & MIQE Report Generator
 * Generates publication-ready R, Python, CLI commands, MIQE parameter logs,
 * and MIQE-compliant Materials & Methods text matching the live analysis state.
 */

import type { CodeExportBundle } from '../../components/shared/CodeExportSheet';
import { formatP } from '../../lib/stats';
import type { QpcrAnalysisResult, QpcrDataset } from './qpcrEngine';

export interface QpcrCodegenInput {
  dataset: QpcrDataset;
  analysis: QpcrAnalysisResult;
  yScale: 'linear' | 'log2';
  ampLogScale: boolean;
  showPlateHeatmap: boolean;
}

function rQuote(s: string): string {
  return `"${s.replace(/\\/g, '\\\\').replace(/"/g, '\\"')}"`;
}

function pyQuote(s: string): string {
  return `"${s.replace(/\\/g, '\\\\').replace(/"/g, '\\"')}"`;
}

/** Generate MIQE-compliant Materials & Methods text for publication */
export function buildMiqeMethodsText(dataset: QpcrDataset, analysis: QpcrAnalysisResult, yScale: 'linear' | 'log2'): string {
  const { options, refGenesUsed, targetResults, standardCurves, flaggedOutlierWells, ntcContaminatedWells, lateCqWells, meltResults, primerDimerWells } = analysis;

  const refStr =
    refGenesUsed.length > 1
      ? `the geometric mean of ${refGenesUsed.length} reference genes (${refGenesUsed.join(', ')}; Vandesompele et al., 2002)`
      : `the reference gene ${refGenesUsed[0] ?? 'n/a'}`;

  const quantMethodStr =
    options.method === 'livak'
      ? 'the Livak–Schmittgen 2^(-ΔΔCq) method assuming 100% amplification efficiency (E = 2.0)'
      : 'the Pfaffl–Vandesompele efficiency-corrected relative quantification model (NRQ = E_target^(ΔCq_target) / geomean_r(E_ref^(ΔCq_ref)))';

  const stdParts = standardCurves.map((sc) => {
    const ci =
      Number.isFinite(sc.efficiencyCi95[0]) && Number.isFinite(sc.efficiencyCi95[1])
        ? ` (95% CI: ${(sc.efficiencyCi95[0] * 100).toFixed(1)}–${(sc.efficiencyCi95[1] * 100).toFixed(1)}%)`
        : '';
    return `${sc.target}: slope = ${sc.fit.slope.toFixed(3)}, R² = ${sc.fit.r2.toFixed(4)}, E = ${(sc.efficiency * 100).toFixed(1)}%${ci}`;
  });
  const stdSentence =
    stdParts.length > 0
      ? ` Primer amplification efficiency was determined by ordinary least-squares linear regression of Cq versus log10(starting quantity) across a serial dilution standard curve (${stdParts.join('; ')}).`
      : '';

  const nConds = analysis.allConditions.length;
  const statTestName =
    nConds > 2
      ? 'one-way ANOVA with pairwise two-tailed Welch t-tests against the calibrator'
      : "two-tailed Welch's unequal-variance t-test";

  const targetSummaries = targetResults
    .map((tr) => {
      const comp = tr.comparisons[0];
      if (!comp) return `${tr.target}`;
      return `${tr.target} (${comp.conditionA} vs ${comp.conditionB}: ${comp.foldChangeRatio.toFixed(2)}-fold, log2FC = ${comp.log2FoldChange >= 0 ? '+' : ''}${comp.log2FoldChange.toFixed(2)}, Holm-adjusted ${comp.pFormatted})`;
    })
    .join('; ');

  const qcParts: string[] = [
    `technical replicates deviating by |Cq − median| > ${options.outlierThreshold.toFixed(2)} cycles were excluded (${flaggedOutlierWells.size} well${flaggedOutlierWells.size === 1 ? '' : 's'} flagged)`,
    ntcContaminatedWells.length > 0
      ? `${ntcContaminatedWells.length} NTC well${ntcContaminatedWells.length === 1 ? '' : 's'} showed late amplification (${ntcContaminatedWells.map((w) => `${w.well} Cq = ${w.cq?.toFixed(1)}`).join(', ')})`
      : 'no-template controls (NTC) showed no amplification',
    lateCqWells.length > 0
      ? `${lateCqWells.length} well${lateCqWells.length === 1 ? '' : 's'} exceeded Cq > ${options.lateCqThreshold}`
      : `all called Cq values were ≤ ${options.lateCqThreshold}`,
  ];

  let meltSentence = '';
  if (meltResults.length > 0) {
    const tmsByTarget = new Map<string, number[]>();
    for (const m of meltResults) {
      if (m.task !== 'NTC' && m.primaryTm !== null) {
        const arr = tmsByTarget.get(m.target) ?? [];
        arr.push(m.primaryTm);
        tmsByTarget.set(m.target, arr);
      }
    }
    const tmStr = Array.from(tmsByTarget.entries())
      .map(([g, arr]) => `${g} ${(arr.reduce((a, b) => a + b, 0) / arr.length).toFixed(1)} °C`)
      .join(', ');
    const dimerNote =
      primerDimerWells.length > 0
        ? `; ${primerDimerWells.length} well (${primerDimerWells.map((d) => d.well).join(', ')}) exhibited a secondary primer-dimer melt peak`
        : '; single amplicon melt peaks confirmed specificity across all reactions';
    meltSentence = ` Amplicon specificity was evaluated from 5-point Savitzky–Golay −dF/dT melt-curve derivatives (mean Tm: ${tmStr}${dimerNote}).`;
  }

  return (
    `Quantitative PCR data (${dataset.name}; ${dataset.wells.length} wells; calibrator: ${options.calibratorCondition}) were analyzed in PandaLab qPCRMap in accordance with MIQE guidelines (Bustin et al., 2009). ` +
    `Quality control criteria: ${qcParts.join('; ')}.${stdSentence} ` +
    `Target transcript levels were normalized to ${refStr} and quantified using ${quantMethodStr} (plotted on a ${yScale === 'log2' ? 'log2 fold-change' : 'linear fold-change'} scale as biological-replicate points with mean ± SD). ` +
    `Hypothesis testing was performed strictly on biological-replicate ${options.method === 'pfaffl' ? 'efficiency-weighted ΔCq' : 'ΔCq'} values (never on linear fold-change ratios) using ${statTestName} with Holm–Bonferroni multiple-testing correction across targets: ${targetSummaries || 'no targets analyzed'}.${meltSentence}`
  );
}

/** Generate R, Python, CLI, and MIQE parameter log code export bundle */
export function buildQpcrCodeExport({
  dataset,
  analysis,
  yScale,
  ampLogScale,
  showPlateHeatmap,
}: QpcrCodegenInput): CodeExportBundle {
  const { options, refGenesUsed, targetResults, standardCurves, flaggedOutlierWells, ntcContaminatedWells, lateCqWells, primerDimerWells } = analysis;

  const refVecR = `c(${refGenesUsed.map(rQuote).join(', ')})`;
  const refListPy = `[${refGenesUsed.map(pyQuote).join(', ')}]`;
  const effEntries = targetResults.map((t) => ({ target: t.target, eff: t.efficiency }));
  for (const rg of refGenesUsed) {
    const sc = standardCurves.find((s) => s.target === rg);
    const custom = options.customEfficiencies?.[rg];
    const eff =
      options.method === 'livak'
        ? 1.0
        : typeof custom === 'number'
          ? custom
          : sc
            ? sc.efficiency
            : 1.0;
    effEntries.push({ target: rg, eff });
  }
  const effVecR = effEntries.map((e) => `${rQuote(e.target)} = ${e.eff.toFixed(4)}`).join(', ');
  const effDictPy = effEntries.map((e) => `${pyQuote(e.target)}: ${e.eff.toFixed(4)}`).join(', ');

  const rScript = `# PandaLab qPCRMap — Reproducible MIQE qPCR Analysis (R)
# Dataset: ${dataset.name}
# Method: ${options.method === 'livak' ? 'Livak 2^(-ddCt) + Vandesompele multi-reference geometric mean' : 'Pfaffl-Vandesompele efficiency-corrected NRQ'}
# Packages: tidyverse (readr, dplyr, tidyr, ggplot2), stats (base R); optional: pcr / qpcR

library(readr)
library(dplyr)
library(tidyr)
library(ggplot2)

# ── Parameters ───────────────────────────────────────────────────────────────
cq_file           <- "qpcr_cq_results.csv"   # columns: Well, Sample, Condition, BioRep, Target, Task, Cq, Quantity
ref_genes         <- ${refVecR}
calibrator_cond   <- ${rQuote(options.calibratorCondition)}
quant_method      <- ${rQuote(options.method)}         # "livak" or "pfaffl"
outlier_thresh    <- ${options.outlierThreshold.toFixed(2)}            # |Cq - median| threshold (cycles)
late_cq_thresh    <- ${options.lateCqThreshold.toFixed(1)}            # MIQE late-amplification flag
efficiencies      <- c(${effVecR}) # fractional efficiency (1.0 = 100%, E = 2.0)

raw <- read_csv(cq_file, show_col_types = FALSE) |>
  mutate(Cq = suppressWarnings(as.numeric(Cq)))

# ── 1. QC Checks: NTC contamination & Cq > ${options.lateCqThreshold} ───────────────────────────────
ntc_flags <- raw |> filter(Task == "NTC", !is.na(Cq))
late_flags <- raw |> filter(!is.na(Cq), Cq > late_cq_thresh)
message(sprintf("NTC amplified wells: %d | Late Cq (>%.1f) wells: %d", nrow(ntc_flags), late_cq_thresh, nrow(late_flags)))

# ── 2. Standard Curve Regression (Cq ~ log10(Quantity)) ──────────────────────
std_data <- raw |> filter(Task == "Standard", !is.na(Cq), !is.na(Quantity), Quantity > 0)
if (nrow(std_data) >= 3) {
  std_summary <- std_data |>
    group_by(Target) |>
    summarise(
      n = n(),
      fit = list(lm(Cq ~ log10(Quantity))),
      slope = coef(fit[[1]])[2],
      intercept = coef(fit[[1]])[1],
      r2 = summary(fit[[1]])$r.squared,
      ci_lo = confint(fit[[1]])[2, 1],
      ci_hi = confint(fit[[1]])[2, 2],
      efficiency = 10^(-1 / slope) - 1,
      eff_ci_lo = 10^(-1 / ci_lo) - 1,
      eff_ci_hi = 10^(-1 / ci_hi) - 1,
      .groups = "drop"
    )
  print(std_summary |> select(-fit))
}

# ── 3. Technical Replicate Outlier Flagging (|Cq - median| > threshold) ──────
unk <- raw |>
  filter(Task == "Unknown", !is.na(Cq)) |>
  group_by(Sample, Condition, BioRep, Target) |>
  mutate(
    med_cq = median(Cq),
    is_outlier = (n() >= 3) & (abs(Cq - med_cq) > outlier_thresh)
  ) |>
  ungroup()

message(sprintf("Flagged technical-replicate outliers: %d", sum(unk$is_outlier)))

bio_cq <- unk |>
  filter(!is_outlier) |>
  group_by(Sample, Condition, BioRep, Target) |>
  summarise(mean_cq = mean(Cq), sd_cq = sd(Cq), n_tech = n(), .groups = "drop")

# ── 4. Vandesompele Multi-Ref Normalization + Livak / Pfaffl Quantification ──
eff_lookup <- function(g) ifelse(quant_method == "pfaffl" & g %in% names(efficiencies), 1 + efficiencies[g], 2.0)

cal_gene_means <- bio_cq |>
  filter(Condition == calibrator_cond) |>
  group_by(Target) |>
  summarise(cal_cq = mean(mean_cq), .groups = "drop")

ref_norm <- bio_cq |>
  filter(Target %in% ref_genes) |>
  left_join(cal_gene_means, by = "Target") |>
  mutate(
    E = eff_lookup(Target),
    log_rq = (cal_cq - mean_cq) * log(E),
    eff_cq = log2(E) * mean_cq
  ) |>
  group_by(Sample, Condition, BioRep) |>
  summarise(
    ref_cq_mean = mean(mean_cq),        # arithmetic mean Cq == log2 geometric mean of 2^-Cq
    nf_vandesompele = exp(mean(log_rq)),
    eff_ref_mean = mean(eff_cq),
    .groups = "drop"
  )

expr_df <- bio_cq |>
  filter(!(Target %in% ref_genes)) |>
  left_join(ref_norm, by = c("Sample", "Condition", "BioRep")) |>
  left_join(cal_gene_means, by = "Target") |>
  mutate(
    E = eff_lookup(Target),
    dCt = mean_cq - ref_cq_mean,
    eff_dCt = log2(E) * mean_cq - eff_ref_mean,
    stat_dCt = if (quant_method == "pfaffl") eff_dCt else dCt
  ) |>
  group_by(Target) |>
  mutate(
    cal_dCt = mean(dCt[Condition == calibrator_cond], na.rm = TRUE),
    ddCt = dCt - cal_dCt,
    livak_fc = 2^(-ddCt),
    pfaffl_nrq = (E^(cal_cq - mean_cq)) / nf_vandesompele,
    rel_expr = if (quant_method == "pfaffl") pfaffl_nrq else livak_fc,
    log2_expr = log2(rel_expr)
  ) |>
  ungroup()

# ── 5. Hypothesis Testing STRICTLY on Biological-Replicate dCt + Holm ────────
conds <- unique(expr_df$Condition)
stats_tbl <- expr_df |>
  group_by(Target) |>
  group_modify(~ {
    cal_vals <- .x$stat_dCt[.x$Condition == calibrator_cond]
    other_conds <- setdiff(unique(.x$Condition), calibrator_cond)
    bind_rows(lapply(other_conds, function(cond) {
      vals <- .x$stat_dCt[.x$Condition == cond]
      tt <- t.test(vals, cal_vals, var.equal = FALSE)
      tibble(Condition = cond, vs = calibrator_cond, t_stat = unname(tt$statistic), df = unname(tt$parameter), p_raw = tt$p.value)
    }))
  }) |>
  ungroup() |>
  mutate(p_holm = p.adjust(p_raw, method = "holm"))

if (length(conds) > 2) {
  anova_tbl <- expr_df |>
    group_by(Target) |>
    summarise(p_anova = summary(aov(stat_dCt ~ Condition))[[1]][["Pr(>F)"]][1], .groups = "drop") |>
    mutate(p_anova_holm = p.adjust(p_anova, method = "holm"))
  print(anova_tbl)
}
print(stats_tbl)

# ── 6. Nature-Style Plot (Points + Mean ± SD) ────────────────────────────────
y_col <- if (${rQuote(yScale)} == "log2") "log2_expr" else "rel_expr"
p <- ggplot(expr_df, aes(x = Target, y = .data[[y_col]], color = Condition)) +
  stat_summary(fun = mean, geom = "col", position = position_dodge(0.75), width = 0.6, alpha = 0.25) +
  stat_summary(fun.data = mean_sdl, fun.args = list(mult = 1), geom = "errorbar", position = position_dodge(0.75), width = 0.2) +
  geom_point(position = position_jitterdodge(jitter.width = 0.08, dodge.width = 0.75), size = 2) +
  theme_classic(base_size = 7, base_family = "Helvetica") +
  labs(x = "Target gene", y = if (${rQuote(yScale)} == "log2") "log2(Relative expression)" else "Relative expression (fold change)")
ggsave("qPCRMap_relative_expression.pdf", p, width = 89, height = 65, units = "mm")
`;

  const pythonScript = `#!/usr/bin/env python3
"""
PandaLab qPCRMap — Reproducible MIQE qPCR Analysis (Python)
Dataset: ${dataset.name}
Method:  ${options.method === 'livak' ? 'Livak 2^(-ddCt) + Vandesompele multi-reference geometric mean' : 'Pfaffl-Vandesompele efficiency-corrected NRQ'}
Packages: pandas, numpy, scipy, statsmodels, matplotlib
"""

import numpy as np
import pandas as pd
from scipy import stats, signal
from statsmodels.stats.multitest import multipletests
import matplotlib.pyplot as plt

# ── Parameters ───────────────────────────────────────────────────────────────
CQ_FILE = "qpcr_cq_results.csv"  # columns: Well, Sample, Condition, BioRep, Target, Task, Cq, Quantity
MELT_FILE = None                 # optional: melt_curves.csv (Temperature x Wells)
REF_GENES = ${refListPy}
CALIBRATOR = ${pyQuote(options.calibratorCondition)}
QUANT_METHOD = ${pyQuote(options.method)}      # "livak" or "pfaffl"
OUTLIER_THRESH = ${options.outlierThreshold.toFixed(2)}         # |Cq - median| threshold (cycles)
LATE_CQ_THRESH = ${options.lateCqThreshold.toFixed(1)}         # MIQE late-amplification threshold
EFFICIENCIES = {${effDictPy}}  # fractional efficiency (1.0 = 100%, E = 2.0)
Y_SCALE = ${pyQuote(yScale)}

df = pd.read_csv(CQ_FILE)
df["Cq"] = pd.to_numeric(df["Cq"], errors="coerce")

# ── 1. QC Flags: NTC Contamination & Late Cq ─────────────────────────────────
ntc_pos = df[(df["Task"] == "NTC") & df["Cq"].notna()]
late_cq = df[df["Cq"] > LATE_CQ_THRESH]
print(f"NTC amplified wells: {len(ntc_pos)} | Late Cq (>{LATE_CQ_THRESH}) wells: {len(late_cq)}")

# ── 2. Standard Curve Fit (Cq vs log10(Quantity)) + Efficiency 95% CI ────────
std = df[(df["Task"] == "Standard") & df["Cq"].notna() & (df["Quantity"] > 0)].copy()
for target, grp in std.groupby("Target"):
    if len(grp) < 3:
        continue
    x = np.log10(grp["Quantity"].to_numpy(dtype=float))
    y = grp["Cq"].to_numpy(dtype=float)
    res = stats.linregress(x, y)
    t_crit = stats.t.ppf(0.975, df=len(x) - 2)
    s_lo, s_hi = res.slope - t_crit * res.stderr, res.slope + t_crit * res.stderr
    eff = 10 ** (-1.0 / res.slope) - 1.0
    eff_ci = (10 ** (-1.0 / s_lo) - 1.0, 10 ** (-1.0 / s_hi) - 1.0)
    print(f"Std curve [{target}]: slope={res.slope:.3f}, R^2={res.rvalue**2:.4f}, "
          f"E={eff*100:.1f}% (95% CI: {eff_ci[0]*100:.1f}-{eff_ci[1]*100:.1f}%)")

# ── 3. Technical Replicate Outlier Flagging (|Cq - median| > threshold) ──────
unk = df[(df["Task"] == "Unknown") & df["Cq"].notna()].copy()
grp_cols = ["Sample", "Condition", "BioRep", "Target"]
unk["med_cq"] = unk.groupby(grp_cols)["Cq"].transform("median")
unk["n_rep"] = unk.groupby(grp_cols)["Cq"].transform("count")
unk["is_outlier"] = (unk["n_rep"] >= 3) & ((unk["Cq"] - unk["med_cq"]).abs() > OUTLIER_THRESH)
print(f"Flagged technical-replicate outliers: {int(unk['is_outlier'].sum())}")

bio = (
    unk[~unk["is_outlier"]]
    .groupby(grp_cols, as_index=False)
    .agg(mean_cq=("Cq", "mean"), sd_cq=("Cq", "std"), n_tech=("Cq", "count"))
)

# ── 4. Vandesompele Geometric Mean Ref + Livak / Pfaffl Quantification ───────
def e_factor(gene: str) -> float:
    return 1.0 + EFFICIENCIES.get(gene, 1.0) if QUANT_METHOD == "pfaffl" else 2.0

cal_means = bio[bio["Condition"] == CALIBRATOR].groupby("Target")["mean_cq"].mean().to_dict()

refs = bio[bio["Target"].isin(REF_GENES)].copy()
refs["E"] = refs["Target"].map(e_factor)
refs["log_rq"] = (refs["Target"].map(cal_means) - refs["mean_cq"]) * np.log(refs["E"])
refs["eff_cq"] = np.log2(refs["E"]) * refs["mean_cq"]

ref_norm = refs.groupby(["Sample", "Condition", "BioRep"], as_index=False).agg(
    ref_cq_mean=("mean_cq", "mean"),
    nf_vandesompele=("log_rq", lambda s: float(np.exp(np.mean(s)))),
    eff_ref_mean=("eff_cq", "mean"),
)

expr = bio[~bio["Target"].isin(REF_GENES)].merge(ref_norm, on=["Sample", "Condition", "BioRep"])
expr["E"] = expr["Target"].map(e_factor)
expr["dCt"] = expr["mean_cq"] - expr["ref_cq_mean"]
expr["eff_dCt"] = np.log2(expr["E"]) * expr["mean_cq"] - expr["eff_ref_mean"]
expr["stat_dCt"] = expr["eff_dCt"] if QUANT_METHOD == "pfaffl" else expr["dCt"]

cal_dct = expr[expr["Condition"] == CALIBRATOR].groupby("Target")["dCt"].mean().to_dict()
expr["ddCt"] = expr["dCt"] - expr["Target"].map(cal_dct)
expr["livak_fc"] = 2.0 ** (-expr["ddCt"])
expr["pfaffl_nrq"] = (expr["E"] ** (expr["Target"].map(cal_means) - expr["mean_cq"])) / expr["nf_vandesompele"]
expr["rel_expr"] = expr["pfaffl_nrq"] if QUANT_METHOD == "pfaffl" else expr["livak_fc"]
expr["log2_expr"] = np.log2(expr["rel_expr"])

# ── 5. Hypothesis Testing STRICTLY on Biological-Replicate dCt + Holm ────────
rows = []
for target, grp in expr.groupby("Target"):
    cal_vals = grp[grp["Condition"] == CALIBRATOR]["stat_dCt"].to_numpy()
    for cond in [c for c in grp["Condition"].unique() if c != CALIBRATOR]:
        c_vals = grp[grp["Condition"] == cond]["stat_dCt"].to_numpy()
        t_stat, p_val = stats.ttest_ind(c_vals, cal_vals, equal_var=False)
        rows.append({"Target": target, "Condition": cond, "vs": CALIBRATOR, "t": t_stat, "p_raw": p_val})

res_df = pd.DataFrame(rows)
if len(res_df) > 0:
    _, p_holm, _, _ = multipletests(res_df["p_raw"], method="holm")
    res_df["p_holm"] = p_holm
    print(res_df.to_string(index=False))

# ── 6. Optional Melt Curve -dF/dT Peak Calling (Savitzky-Golay) ──────────────
if MELT_FILE:
    melt = pd.read_csv(MELT_FILE)
    temps = melt.iloc[:, 0].to_numpy(dtype=float)
    dt = float(np.median(np.diff(temps)))
    for well in melt.columns[1:]:
        deriv = -signal.savgol_filter(melt[well].to_numpy(dtype=float), window_length=5, polyorder=2, deriv=1, delta=dt)
        peaks, _ = signal.find_peaks(deriv, height=np.max(deriv) * 0.16, distance=max(1, int(round(2.0 / dt))))
        if len(peaks) >= 2:
            print(f"Primer-dimer / multi-peak warning [{well}]: Tm = {np.round(temps[peaks], 1)} C")
`;

  const cliScript = `# Run reproducible qPCRMap analysis from the terminal
# 1. Export the source CSV from PandaLab qPCRMap ("CSV" button) or use your raw instrument CSV.
# 2. Execute either the R or Python pipeline:

Rscript qPCRMap_reproduce.R
# or
python3 qPCRMap_reproduce.py
`;

  const stdLog =
    standardCurves.length > 0
      ? standardCurves
          .map(
            (sc) =>
              `  - ${sc.target}: n=${sc.fit.n}, slope=${sc.fit.slope.toFixed(4)} (SE ${sc.fit.slopeSe.toFixed(4)}), R²=${sc.fit.r2.toFixed(5)}, E=${(sc.efficiency * 100).toFixed(2)}% [95% CI: ${(sc.efficiencyCi95[0] * 100).toFixed(2)}%, ${(sc.efficiencyCi95[1] * 100).toFixed(2)}%] (${sc.miqePass ? 'MIQE PASS' : 'CHECK'})`,
          )
          .join('\n')
      : '  (no standard curves in dataset)';

  const targetLog = targetResults
    .map((tr) => {
      const comps = tr.comparisons
        .map(
          (c) =>
            `${c.conditionA} vs ${c.conditionB}: FC=${c.foldChangeRatio.toFixed(3)}, log2FC=${c.log2FoldChange >= 0 ? '+' : ''}${c.log2FoldChange.toFixed(3)}, Welch t=${c.test.t.toFixed(3)} (df=${c.test.df.toFixed(2)}), p_raw=${formatP(c.pRaw)}, p_Holm=${c.pFormatted}`,
        )
        .join(' | ');
      const anovaPart = tr.anova
        ? ` | ANOVA F(${tr.anova.dfBetween},${tr.anova.dfWithin})=${tr.anova.f.toFixed(2)}, p_Holm=${formatP(tr.anovaPAdjusted ?? tr.anova.p)}`
        : '';
      return `  - ${tr.target} [E=${(tr.efficiency * 100).toFixed(1)}%, ${tr.efficiencySource}]: ${comps}${anovaPart}`;
    })
    .join('\n');

  const paramsLog = [
    'PandaLab qPCRMap — MIQE Analysis Parameter Log',
    '===========================================',
    `Dataset:              ${dataset.name}`,
    `Source format:        ${dataset.sourceFormat} (${dataset.instrument})`,
    `Total wells:          ${dataset.wells.length}`,
    `Reference genes:      ${refGenesUsed.join(', ') || 'none'} (${refGenesUsed.length > 1 ? 'Vandesompele geometric mean' : 'single reference'})`,
    `Ref stability SD:     ${analysis.vandesompeleRefStabilitySd !== null ? `${analysis.vandesompeleRefStabilitySd.toFixed(3)} Cq` : 'n/a'}`,
    `Calibrator condition: ${options.calibratorCondition}`,
    `Quantification model: ${options.method === 'livak' ? 'Livak 2^(-ddCt) (E = 2.0)' : 'Pfaffl-Vandesompele efficiency-corrected NRQ'}`,
    `Expression y-scale:   ${yScale}`,
    `Amp curve y-scale:    ${ampLogScale ? 'log10' : 'linear'}`,
    `Plate heatmap panel:  ${showPlateHeatmap ? 'shown' : 'hidden'}`,
    `Outlier rule:         |Cq - median| > ${options.outlierThreshold.toFixed(2)} cycles (${flaggedOutlierWells.size} flagged: ${Array.from(flaggedOutlierWells).join(', ') || 'none'})`,
    `Late Cq threshold:    Cq > ${options.lateCqThreshold.toFixed(1)} (${lateCqWells.length} flagged: ${lateCqWells.map((w) => `${w.well}=${w.cq?.toFixed(2)}`).join(', ') || 'none'})`,
    `NTC status:           ${ntcContaminatedWells.length > 0 ? `AMPLIFIED (${ntcContaminatedWells.map((w) => `${w.well} Cq=${w.cq?.toFixed(2)}`).join(', ')})` : 'Clean / Undetermined'}`,
    `Melt primer-dimers:   ${primerDimerWells.length > 0 ? primerDimerWells.map((m) => `${m.well} (${m.target}: ${m.peaks.map((p) => `${p.tm.toFixed(1)}°C`).join(' + ')})`).join('; ') : 'none'}`,
    '',
    'Standard Curves (OLS Cq ~ log10(Quantity)):',
    stdLog,
    '',
    'Target Expression & Statistical Tests (strictly on biological-replicate dCt, Holm-corrected):',
    targetLog || '  (none)',
  ].join('\n');

  return {
    r: rScript,
    python: pythonScript,
    cli: cliScript,
    params: paramsLog,
  };
}
