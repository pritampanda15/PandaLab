/**
 * NMRMap Reproducible Analysis Code Exporter
 * Generates runnable Python (nmrglue, pyteomics, numpy, matplotlib),
 * R (readJDX, Spectra / MSnbase, ggplot2), and SI parameter logs
 * matching the active NMRMap studio view and parameters.
 */

import type { CodeExportBundle } from '../../components/shared/CodeExportSheet';
import type { AnalyzedStructure } from './chemEngine';
import type { AdductMatch, LcMsDataset, XicResult } from './lcmsEngine';
import type { Nmr2DSpectrum, NmrExperiment1D, NmrSpectrum, ProcessedNmr } from './nmrEngine';

export interface Nmr1DCodegenInput {
  spectrum: NmrSpectrum;
  processed: ProcessedNmr;
  experiment: NmrExperiment1D;
  phase0: number;
  phase1: number;
  baselineOn: boolean;
  thresholdPct: number;
  ppmOffset: number;
  structure: AnalyzedStructure | null;
  assignments: Record<string, string>;
}

export interface Nmr2DCodegenInput {
  spec2D: Nmr2DSpectrum;
  baseLevelPct: number;
  nLevels: number;
  levelFactor: number;
  structure: AnalyzedStructure | null;
}

export interface LcMsCodegenInput {
  dataset: LcMsDataset;
  xic: XicResult;
  selectedScanIdx: number;
  ppmTolerance: number;
  structure: AnalyzedStructure | null;
  adductMatches: AdductMatch[];
}

export function buildNmr1DCodeExport(input: Nmr1DCodegenInput): CodeExportBundle {
  const { spectrum, processed, experiment, phase0, phase1, baselineOn, thresholdPct, ppmOffset, structure, assignments } =
    input;
  const isBruker = spectrum.metadataSource === 'bruker';
  const isDept = experiment === 'DEPT-135';
  const safeFile = spectrum.name.replace(/"/g, '\\"');
  const maxPpm = processed.ppm[0]?.toFixed(2) ?? (experiment === '1H' ? '10.00' : '220.00');
  const minPpm = processed.ppm[processed.ppm.length - 1]?.toFixed(2) ?? '0.00';

  const python = `#!/usr/bin/env python3
"""
PandaLab NMRMap — Reproducible 1D ${experiment} NMR Processing (nmrglue)
Dataset: ${spectrum.name}
Spectrometer: ${processed.freqMHz} MHz (${processed.solvent})
"""
import numpy as np
import nmrglue as ng
import matplotlib.pyplot as plt

FILENAME = "${safeFile}"
PHASE0_DEG = ${phase0}
PHASE1_DEG = ${phase1}
PPM_OFFSET = ${ppmOffset.toFixed(4)}
BASELINE_ON = ${baselineOn ? 'True' : 'False'}
THRESHOLD_FRAC = ${(thresholdPct / 100).toFixed(3)}
IS_DEPT135 = ${isDept ? 'True' : 'False'}

# 1. Load spectrum (${isBruker ? 'Bruker directory with acqus/procs' : 'JCAMP-DX or CSV'})
${
  isBruker
    ? `dic, data = ng.bruker.read(".")
${spectrum.grpdlyApplied ? `# Remove Bruker digital filter group delay (GRPDLY = ${spectrum.grpdlyApplied})\ndata = ng.bruker.remove_digital_filter(dic, data)\n` : ''}data = ng.proc_base.em(data, lb=0.001)
data = ng.proc_base.fft(data)
udic = ng.bruker.guess_udic(dic, data)
uc = ng.fileiobase.uc_from_udic(udic)
ppm = uc.ppm_scale() + PPM_OFFSET`
    : `if FILENAME.lower().endswith((".jdx", ".dx")):
    dic, data = ng.jcampdx.read(FILENAME)
    firstx = float(dic["FIRSTX"][0])
    lastx = float(dic["LASTX"][0])
    ppm = np.linspace(firstx, lastx, len(data)) + PPM_OFFSET
else:
    arr = np.loadtxt(FILENAME, delimiter=",", comments="#")
    ppm, data = arr[:, 0] + PPM_OFFSET, arr[:, 1]`
}

# 2. Phase correction (0th & 1st order)
if np.iscomplexobj(data):
    spec = ng.proc_base.ps(data, p0=PHASE0_DEG, p1=PHASE1_DEG).real
else:
    spec = np.asarray(data, dtype=float)

# 3. Rolling percentile baseline correction (${isDept ? 'median for signed DEPT-135' : '15th percentile'})
if BASELINE_ON:
    win = max(24, len(spec) // 28)
    q = 50 if IS_DEPT135 else 15
    base = np.array([
        np.percentile(spec[max(0, i - win):min(len(spec), i + win + 1)], q)
        for i in range(len(spec))
    ])
    spec = spec - base

norm = np.max(np.abs(spec)) if IS_DEPT135 else np.max(spec)
spec = spec / max(norm, 1e-12)

# 4. Plot reversed IUPAC chemical-shift axis
fig, ax = plt.subplots(figsize=(7.2, 2.8), dpi=300)
ax.plot(ppm, spec, color="#424242", lw=0.8)
if IS_DEPT135:
    ax.axhline(0.0, color="#6B7280", lw=0.5, ls="--")
ax.set_xlim(${maxPpm}, ${minPpm})
ax.set_xlabel("Chemical Shift δ (ppm)")
ax.set_ylabel("Normalized Intensity")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.set_title("${experiment} NMR (${processed.freqMHz} MHz, ${processed.solvent})")
fig.tight_layout()
fig.savefig("nmrmap_${experiment.toLowerCase()}.pdf")
`;

  const r = `# PandaLab NMRMap — Reproducible 1D ${experiment} NMR Script (R)
# Packages: readJDX (for .jdx), ggplot2
library(ggplot2)

filename <- "${safeFile}"
ppm_offset <- ${ppmOffset.toFixed(4)}
is_dept135 <- ${isDept ? 'TRUE' : 'FALSE'}

if (grepl("\\\\.(jdx|dx)$", filename, ignore.case = TRUE)) {
  library(readJDX)
  jdx <- readJDX(filename)
  df <- data.frame(ppm = jdx[[4]]$x + ppm_offset, intensity = jdx[[4]]$y)
} else {
  raw <- read.csv(filename)
  df <- data.frame(ppm = raw[[1]] + ppm_offset, intensity = raw[[2]])
}

# Baseline subtraction & normalization
if (${baselineOn ? 'TRUE' : 'FALSE'}) {
  q <- if (is_dept135) 0.50 else 0.15
  w <- max(24L, as.integer(nrow(df) / 28))
  n <- nrow(df)
  base <- vapply(seq_len(n), function(i) {
    quantile(df$intensity[max(1L, i - w):min(n, i + w)], probs = q, names = FALSE)
  }, numeric(1))
  df$intensity <- df$intensity - base
}
denom <- if (is_dept135) max(abs(df$intensity)) else max(df$intensity)
df$intensity <- df$intensity / max(denom, 1e-12)

p <- ggplot(df, aes(x = ppm, y = intensity)) +
  geom_line(color = "#424242", linewidth = 0.35) +
  scale_x_reverse(limits = c(${maxPpm}, ${minPpm})) +
  labs(
    x = "Chemical Shift delta (ppm)",
    y = "Normalized Intensity",
    title = "${experiment} NMR (${processed.freqMHz} MHz, ${processed.solvent})"
  ) +
  theme_classic(base_size = 8)

ggsave("nmrmap_${experiment.toLowerCase()}.pdf", p, width = 183, height = 75, units = "mm")
`;

  const assignedEntries = Object.entries(assignments)
    .map(([k, v]) => `  ${k} -> ${v}`)
    .join('\n');

  const params = [
    `PandaLab NMRMap — 1D Analysis Parameter Log`,
    `=========================================`,
    `Dataset:              ${spectrum.name}`,
    `Source:               ${spectrum.source}${spectrum.simulated ? ' (simulated demo)' : ''} [metadata: ${spectrum.metadataSource ?? 'default'}]`,
    `Experiment / Nucleus: ${experiment} (${spectrum.nucleus})`,
    `Spectrometer Freq:    ${processed.freqMHz} MHz`,
    `Solvent:              ${processed.solvent}`,
    `Chemical Shift Ref:   ${ppmOffset >= 0 ? '+' : ''}${ppmOffset.toFixed(4)} ppm offset`,
    `Phase Correction:     phi0 = ${phase0} deg, phi1 = ${phase1} deg`,
    `Baseline Correction:  ${baselineOn ? (isDept ? 'Rolling 50th-percentile (median)' : 'Rolling 15th-percentile') : 'Off (raw)'}`,
    `Peak Pick Threshold:  ${thresholdPct}% of normalized max`,
    ...(spectrum.grpdlyApplied !== undefined ? [`Bruker GRPDLY:        ${spectrum.grpdlyApplied} complex pts (digital filter corrected)`] : []),
    `Detected Signals:     ${processed.multiplets.length}`,
    ...(structure
      ? [
          `Structure SMILES:     ${structure.smiles}`,
          `Molecular Formula:    ${structure.formula}`,
          `Exact Mass (mono):    ${structure.exactMass.toFixed(5)} Da`,
          `Average MW:           ${structure.molecularWeight.toFixed(2)} Da`,
        ]
      : []),
    ...(assignedEntries ? [`Atom Assignments:\n${assignedEntries}`] : []),
    ``,
    `ACS Experimental SI Line:`,
    processed.acsText,
  ].join('\n');

  return { python, r, params };
}

export function buildNmr2DCodeExport(input: Nmr2DCodegenInput): CodeExportBundle {
  const { spec2D, baseLevelPct, nLevels, levelFactor, structure } = input;
  const f2Hi = spec2D.f2Ppm[0]?.toFixed(2) ?? '9.00';
  const f2Lo = spec2D.f2Ppm[spec2D.cols - 1]?.toFixed(2) ?? '0.00';
  const f1Hi = spec2D.f1Ppm[0]?.toFixed(2) ?? (spec2D.experiment === 'HSQC' ? '160.00' : '9.00');
  const f1Lo = spec2D.f1Ppm[spec2D.rows - 1]?.toFixed(2) ?? '0.00';

  const python = `#!/usr/bin/env python3
"""
PandaLab NMRMap — Reproducible 2D ${spec2D.experiment} Contour Processing (nmrglue)
Dataset: ${spec2D.name} (${spec2D.rows} x ${spec2D.cols})
"""
import numpy as np
import nmrglue as ng
import matplotlib.pyplot as plt

# Load Bruker 2D processed matrix (pdata/1: 2rr + procs + proc2s) or CSV matrix
# dic, data = ng.bruker.read_pdata("pdata/1")
# udic = ng.bruker.guess_udic(dic, data)
# uc_f1 = ng.fileiobase.uc_from_udic(udic, 0)
# uc_f2 = ng.fileiobase.uc_from_udic(udic, 1)
# f1_ppm, f2_ppm = uc_f1.ppm_scale(), uc_f2.ppm_scale()

# Alternatively, load 2D CSV matrix exported from PandaLab:
raw = np.loadtxt("nmr2d_matrix.csv", delimiter=",", skiprows=1)
f1_ppm = raw[:, 0]
data = raw[:, 1:]
f2_ppm = np.linspace(${f2Hi}, ${f2Lo}, data.shape[1])

max_abs = np.max(np.abs(data))
base = max_abs * ${(baseLevelPct / 100).toFixed(3)}
pos_levels = [base * (${levelFactor.toFixed(2)} ** i) for i in range(${nLevels})]
neg_levels = [-lvl for lvl in reversed(pos_levels)]

fig, ax = plt.subplots(figsize=(5.0, 5.0), dpi=300)
ax.contour(f2_ppm, f1_ppm, data, levels=pos_levels, colors="#3C5488", linewidths=0.6)
if np.min(data) <= neg_levels[-1]:
    ax.contour(f2_ppm, f1_ppm, data, levels=neg_levels, colors="#E64B35", linewidths=0.6)

ax.set_xlim(${f2Hi}, ${f2Lo})
ax.set_ylim(${f1Hi}, ${f1Lo})
ax.set_xlabel("F2 (${spec2D.f2Nucleus}) δ (ppm)")
ax.set_ylabel("F1 (${spec2D.f1Nucleus}) δ (ppm)")
ax.set_title("2D ${spec2D.experiment}${spec2D.simulated ? ' (simulated demo)' : ''}")
fig.tight_layout()
fig.savefig("nmrmap_2d_${spec2D.experiment.toLowerCase()}.pdf")
`;

  const r = `# PandaLab NMRMap — Reproducible 2D ${spec2D.experiment} Contour Plot (R)
raw <- read.csv("nmr2d_matrix.csv", check.names = FALSE)
f1_ppm <- as.numeric(raw[[1]])
f2_ppm <- as.numeric(colnames(raw)[-1])
mat <- as.matrix(raw[, -1, drop = FALSE])

# Order axes ascending for graphics::contour, then invert xlim/ylim
ord_f2 <- order(f2_ppm)
ord_f1 <- order(f1_ppm)
z <- t(mat[ord_f1, ord_f2])

max_abs <- max(abs(z))
base <- max_abs * ${(baseLevelPct / 100).toFixed(3)}
pos_lvls <- base * (${levelFactor.toFixed(2)} ^ (0:${Math.max(0, nLevels - 1)}))
neg_lvls <- -rev(pos_lvls)

pdf("nmrmap_2d_${spec2D.experiment.toLowerCase()}.pdf", width = 4.8, height = 4.8)
contour(f2_ppm[ord_f2], f1_ppm[ord_f1], z, levels = pos_lvls, col = "#3C5488",
        drawlabels = FALSE, xlim = c(${f2Hi}, ${f2Lo}), ylim = c(${f1Hi}, ${f1Lo}),
        xlab = "F2 (${spec2D.f2Nucleus}) delta (ppm)", ylab = "F1 (${spec2D.f1Nucleus}) delta (ppm)",
        main = "2D ${spec2D.experiment}${spec2D.simulated ? ' (simulated)' : ''}")
if (min(z) <= max(neg_lvls)) {
  contour(f2_ppm[ord_f2], f1_ppm[ord_f1], z, levels = neg_lvls, col = "#E64B35",
          drawlabels = FALSE, add = TRUE)
}
dev.off()
`;

  const params = [
    `PandaLab NMRMap — 2D NMR Parameter Log`,
    `====================================`,
    `Dataset:            ${spec2D.name}`,
    `Experiment:         2D ${spec2D.experiment} (${spec2D.f2Nucleus} F2 × ${spec2D.f1Nucleus} F1)`,
    `Provenance:         ${spec2D.simulated ? 'SIMULATED DEMO MATRIX' : 'Uploaded experimental 2D data'}`,
    `Matrix Dimensions:  ${spec2D.rows} (F1) × ${spec2D.cols} (F2)`,
    `F2 Axis Range:      ${f2Hi} → ${f2Lo} ppm (${spec2D.freqMHzF2} MHz)`,
    `F1 Axis Range:      ${f1Hi} → ${f1Lo} ppm (${spec2D.freqMHzF1} MHz)`,
    `Solvent:            ${spec2D.solvent}`,
    `Contour Algorithm:  16-case Marching Squares (linear edge interpolation + saddle disambiguation)`,
    `Contour Threshold:  ${baseLevelPct}% of max(|Z|), ${nLevels} geometric levels (×${levelFactor.toFixed(2)}), signed +/-`,
    ...(structure ? [`Structure SMILES:   ${structure.smiles} (${structure.formula}, exact mass ${structure.exactMass.toFixed(5)} Da)`] : []),
  ].join('\n');

  return { python, r, params };
}

export function buildLcMsCodeExport(input: LcMsCodegenInput): CodeExportBundle {
  const { dataset, xic, selectedScanIdx, ppmTolerance, structure, adductMatches } = input;
  const scan = dataset.scans[selectedScanIdx] ?? dataset.scans[0];
  const selRt = scan?.rtMin ?? 0;
  const safeFile = dataset.name.replace(/"/g, '\\"');

  const python = `#!/usr/bin/env python3
"""
PandaLab NMRMap — Reproducible LC-MS Analysis (pyteomics)
Dataset: ${dataset.name}
XIC target: m/z ${xic.targetMz.toFixed(4)} ± ${xic.toleranceDa.toFixed(4)} Da | Inspected RT: ${selRt.toFixed(2)} min
"""
import numpy as np
from pyteomics import mzml
import matplotlib.pyplot as plt

MZML_FILE = "${safeFile}"
TARGET_MZ = ${xic.targetMz.toFixed(4)}
TOL_DA = ${xic.toleranceDa.toFixed(4)}
INSPECT_RT = ${selRt.toFixed(3)}
PPM_TOL = ${ppmTolerance}
${structure ? `EXACT_MASS = ${structure.exactMass.toFixed(5)}  # ${structure.formula} (${structure.smiles})` : 'EXACT_MASS = None'}

rts, tics, bpcs, xics = [], [], [], []
selected_mz, selected_int = np.array([]), np.array([])
best_dt = float("inf")

with mzml.read(MZML_FILE) as reader:
    for spec in reader:
        if spec.get("ms level", 1) != 1:
            continue
        rt = float(spec["scanList"]["scan"][0]["scan start time"])
        mz = np.asarray(spec["m/z array"], dtype=float)
        inten = np.asarray(spec["intensity array"], dtype=float)
        rts.append(rt)
        tics.append(float(np.sum(inten)))
        bpcs.append(float(np.max(inten)) if len(inten) else 0.0)
        mask = np.abs(mz - TARGET_MZ) <= TOL_DA
        xics.append(float(np.sum(inten[mask])))
        if abs(rt - INSPECT_RT) < best_dt:
            best_dt = abs(rt - INSPECT_RT)
            selected_mz, selected_int = mz, inten

# Adduct verification
if EXACT_MASS is not None and len(selected_mz):
    adducts = {
        "[M+H]+": EXACT_MASS + 1.00727647,
        "[M+Na]+": EXACT_MASS + 22.989218,
        "[M-H]-": EXACT_MASS - 1.00727647,
    }
    for name, theo in adducts.items():
        idx = int(np.argmin(np.abs(selected_mz - theo)))
        obs = selected_mz[idx]
        ppm = ((obs - theo) / theo) * 1e6
        flag = "MATCH" if abs(ppm) <= PPM_TOL else "no match"
        print(f"{name:8s} theo={theo:.4f} obs={obs:.4f} err={ppm:+.2f} ppm ({flag})")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.8), dpi=300)
ax1.plot(rts, tics, color="#424242", lw=0.8, label="TIC")
ax1.plot(rts, xics, color="#E64B35", lw=1.0, label=f"XIC {TARGET_MZ:.2f}")
ax1.axvline(INSPECT_RT, color="#3C5488", lw=0.7, ls="--")
ax1.set_xlabel("Retention Time (min)")
ax1.set_ylabel("Intensity (counts)")
ax1.legend(frameon=False, fontsize=7)

ax2.vlines(selected_mz, 0, selected_int, color="#3C5488", lw=0.8)
ax2.set_xlabel("m/z")
ax2.set_ylabel("Intensity (counts)")
ax2.set_title(f"MS1 @ RT {INSPECT_RT:.2f} min")
for ax in (ax1, ax2):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
fig.tight_layout()
fig.savefig("nmrmap_lcms.pdf")
`;

  const r = `# PandaLab NMRMap — Reproducible LC-MS Analysis (R / Spectra)
# BiocManager::install("Spectra")
library(Spectra)
library(ggplot2)

mzml_file <- "${safeFile}"
target_mz <- ${xic.targetMz.toFixed(4)}
tol_da    <- ${xic.toleranceDa.toFixed(4)}
inspect_rt <- ${selRt.toFixed(3)}

sps <- Spectra(mzml_file)
sps <- filterMsLevel(sps, 1L)
rt_min <- rtime(sps) / 60
tic_v  <- tic(sps)

# Extracted-Ion Chromatogram (XIC)
xic_v <- vapply(peaksData(sps), function(pk) {
  sum(pk[abs(pk[, "mz"] - target_mz) <= tol_da, "intensity"])
}, numeric(1))

chrom_df <- data.frame(rt = rt_min, TIC = tic_v, XIC = xic_v)
p_chrom <- ggplot(chrom_df, aes(x = rt)) +
  geom_line(aes(y = TIC), color = "#424242", linewidth = 0.4) +
  geom_line(aes(y = XIC), color = "#E64B35", linewidth = 0.5) +
  geom_vline(xintercept = inspect_rt, linetype = "dashed", color = "#3C5488") +
  labs(x = "Retention Time (min)", y = "Intensity", title = sprintf("TIC & XIC m/z %.4f", target_mz)) +
  theme_classic(base_size = 8)

ggsave("nmrmap_lcms_chrom.pdf", p_chrom, width = 120, height = 70, units = "mm")
`;

  const adductLines = adductMatches.map((m) =>
    `  ${m.adduct.name.padEnd(10)} theo=${m.adduct.mz.toFixed(4)}  obs=${
      m.observedMz !== null ? m.observedMz.toFixed(4) : '—'.padStart(8)
    }  err=${m.ppmError !== null ? `${m.ppmError >= 0 ? '+' : ''}${m.ppmError.toFixed(2)} ppm` : '—'}  [${
      m.matched ? 'MATCH' : 'no match'
    }]`,
  );

  const params = [
    `PandaLab NMRMap — LC-MS Parameter Log`,
    `===================================`,
    `Dataset:              ${dataset.name}`,
    `Provenance:           ${dataset.simulated ? 'SIMULATED DEMO LC-MS RUN' : 'Uploaded experimental data'}`,
    `Scans (MS1):          ${dataset.scans.length}`,
    `Ion Polarity:         ${dataset.polarity}`,
    `XIC Target m/z:       ${xic.targetMz.toFixed(4)} ± ${xic.toleranceDa.toFixed(4)} Da`,
    `XIC Peak Apex RT:     ${xic.apexRtMin.toFixed(2)} min (Area: ${xic.area.toExponential(3)})`,
    `Selected Scan RT:     ${selRt.toFixed(2)} min (Base Peak m/z ${scan?.basePeakMz.toFixed(4) ?? '—'})`,
    `Adduct Tolerance:     ±${ppmTolerance} ppm`,
    ...(structure
      ? [
          `Structure SMILES:     ${structure.smiles}`,
          `Molecular Formula:    ${structure.formula}`,
          `Exact Mass (mono):    ${structure.exactMass.toFixed(5)} Da`,
          ``,
          `Adduct Verification @ RT ${selRt.toFixed(2)} min:`,
          ...adductLines,
        ]
      : []),
  ].join('\n');

  return { python, r, params };
}
