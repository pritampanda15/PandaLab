/**
 * BiophysMap Reproducible Code Generator
 * Emits ready-to-run Python (NumPy/SciPy), R (nnls/stats), and a plain-text
 * Supplementary Information parameter log reproducing the active BiophysMap analysis.
 */

import type { CodeExportBundle } from '../../components/shared/CodeExportSheet';
import type { CdAnalysisResult, CdParams } from './cdEngine';
import type { DlsAnalysisResult, DlsPhysicalParams } from './dlsEngine';
import type { SecMalsAnalysisResult, SecMalsParams, SecPeakBound } from './secmalsEngine';

export function buildCdCodeExport(res: CdAnalysisResult, params: CdParams): CodeExportBundle {
  const mreLinePy =
    params.concUnit === 'mg_mL'
      ? `mre_factor = ${params.mrwDa} / (${params.concValue} * ${params.pathLengthMm})  # MRW / (c_mg_mL * l_mm)`
      : `mre_factor = 1e6 / (${params.concValue} * ${params.pathLengthMm} * ${params.nResidues})  # 1e6 / (c_uM * l_mm * N_res)`;

  const mreLineR =
    params.concUnit === 'mg_mL'
      ? `mre_factor <- ${params.mrwDa} / (${params.concValue} * ${params.pathLengthMm})`
      : `mre_factor <- 1e6 / (${params.concValue} * ${params.pathLengthMm} * ${params.nResidues})`;

  const python = `"""
PandaLab BiophysMap — Circular Dichroism (CD) Reproducible Analysis
Dataset: ${res.name}${res.isSimulated ? ' [SIMULATED DEMO]' : ''}
Methods:
  - Mean Residue Ellipticity [theta]_MRW (deg cm^2 dmol^-1)
  - Lawson-Hanson NNLS secondary-structure deconvolution (scipy.optimize.nnls)
  - Chen, Yang & Martinez (1972) [theta]_222 alpha-helix cross-check
  - Two-state Boltzmann thermal melt fit (scipy.optimize.curve_fit)
"""

import numpy as np
import pandas as pd
from scipy.optimize import nnls, curve_fit
from scipy.stats import t as student_t

# 1. Load far-UV CD spectrum (columns: wavelength_nm, cd_mdeg[, ht_v])
spec = pd.read_csv("cd_spectrum.csv")
wl = spec["wavelength_nm"].to_numpy(dtype=float)
cd_mdeg = spec["cd_mdeg"].to_numpy(dtype=float)
ht_v = spec["ht_v"].to_numpy(dtype=float) if "ht_v" in spec.columns else None

# Optional buffer subtraction
if ${params.subtractBuffer ? 'True' : 'False'}:
    buf = pd.read_csv("cd_buffer.csv")
    cd_mdeg = cd_mdeg - np.interp(wl, buf["wavelength_nm"], buf["cd_mdeg"])

# 2. Convert mdeg -> Mean Residue Ellipticity [theta]_MRW (deg cm^2 dmol^-1)
${mreLinePy}
mre = cd_mdeg * mre_factor

# 3. Canonical 4-component analytical far-UV CD basis (190-250 nm)
# Parameterized after Greenfield & Fasman (1969), Brahms & Brahms (1980), Reed & Reed (1997)
def eval_basis(lam):
    g = lambda a, m, s: a * np.exp(-0.5 * ((lam - m) / s) ** 2)
    alpha = g(75000, 192.0, 4.7) + g(-31000, 208.0, 4.6) + g(-34500, 222.2, 6.3)
    beta  = g(31500, 195.5, 5.2) + g(-17200, 217.5, 7.2)
    turn  = g(-14000, 190.0, 4.8) + g(16500, 206.5, 5.6) + g(-5200, 226.0, 6.0)
    coil  = g(-38500, 197.8, 5.6) + g(3800, 218.5, 5.8) + g(-1200, 234.0, 6.0)
    return np.column_stack([alpha, beta, turn, coil])

mask = (wl >= 190) & (wl <= 250)
if ht_v is not None and ${params.excludeAboveHt ? 'True' : 'False'}:
    mask &= ht_v <= ${params.htCutoffV}

B = eval_basis(wl[mask])
weights, _ = nnls(B, mre[mask])
fracs = 100.0 * weights / np.sum(weights)
pred = B @ weights
nrmsd = np.sqrt(np.sum((mre[mask] - pred) ** 2) / np.sum(mre[mask] ** 2))

# Chen, Yang & Martinez (1972) [theta]_222 cross-check
theta_222 = float(np.interp(222.0, wl, mre))
chen_yang_alpha = np.clip(-(theta_222 + 2340.0) / 30300.0 * 100.0, 0.0, 100.0)

print(f"NNLS: alpha={fracs[0]:.1f}%, beta={fracs[1]:.1f}%, turn={fracs[2]:.1f}%, coil={fracs[3]:.1f}%")
print(f"Sum(w)={weights.sum():.3f}, NRMSD={nrmsd:.4f}, Chen-Yang alpha={chen_yang_alpha:.1f}%")

# 4. Thermal denaturation melt (columns: temp_C, mre_222)
melt = pd.read_csv("cd_melt.csv")
T = melt["temp_C"].to_numpy(dtype=float)
y = melt["mre_222"].to_numpy(dtype=float)

def boltzmann(temp, y_n, y_u, tm, k):
    return y_n + (y_u - y_n) / (1.0 + np.exp((tm - temp) / k))

p0 = [y[:3].mean(), y[-3:].mean(), ${res.melt.tmC.toFixed(2)}, ${res.melt.slopeK.toFixed(2)}]
popt, pcov = curve_fit(boltzmann, T, y, p0=p0)
se = np.sqrt(np.diag(pcov))
dof = max(1, len(T) - 4)
tcrit = student_t.ppf(0.975, dof)
tm_ci = (popt[2] - tcrit * se[2], popt[2] + tcrit * se[2])
print(f"Tm = {popt[2]:.2f} °C (95% CI: [{tm_ci[0]:.2f}, {tm_ci[1]:.2f}] °C)")
`;

  const r = `# PandaLab BiophysMap — Circular Dichroism (CD) Reproducible Analysis (R)
# Dataset: ${res.name}${res.isSimulated ? ' [SIMULATED DEMO]' : ''}
# Packages: nnls

library(nnls)

spec <- read.csv("cd_spectrum.csv")  # wavelength_nm, cd_mdeg[, ht_v]
wl <- spec$wavelength_nm
cd_mdeg <- spec$cd_mdeg

if (${params.subtractBuffer ? 'TRUE' : 'FALSE'}) {
  buf <- read.csv("cd_buffer.csv")
  cd_mdeg <- cd_mdeg - approx(buf$wavelength_nm, buf$cd_mdeg, xout = wl, rule = 2)$y
}

${mreLineR}
mre <- cd_mdeg * mre_factor

eval_basis <- function(lam) {
  g <- function(a, m, s) a * exp(-0.5 * ((lam - m) / s)^2)
  cbind(
    alpha = g(75000, 192.0, 4.7) + g(-31000, 208.0, 4.6) + g(-34500, 222.2, 6.3),
    beta  = g(31500, 195.5, 5.2) + g(-17200, 217.5, 7.2),
    turn  = g(-14000, 190.0, 4.8) + g(16500, 206.5, 5.6) + g(-5200, 226.0, 6.0),
    coil  = g(-38500, 197.8, 5.6) + g(3800, 218.5, 5.8) + g(-1200, 234.0, 6.0)
  )
}

keep <- wl >= 190 & wl <= 250
if ("ht_v" %in% names(spec) && ${params.excludeAboveHt ? 'TRUE' : 'FALSE'}) {
  keep <- keep & (spec$ht_v <= ${params.htCutoffV})
}

B <- eval_basis(wl[keep])
fit_nnls <- nnls(B, mre[keep])
w <- coef(fit_nnls)
fracs <- 100 * w / sum(w)
nrmsd <- sqrt(sum((mre[keep] - B %*% w)^2) / sum(mre[keep]^2))
theta222 <- approx(wl, mre, xout = 222)$y
chen_yang <- pmin(100, pmax(0, -(theta222 + 2340) / 30300 * 100))

cat(sprintf("NNLS: alpha=%.1f%% beta=%.1f%% turn=%.1f%% coil=%.1f%% (NRMSD=%.4f, sumW=%.3f)\\n",
            fracs[1], fracs[2], fracs[3], fracs[4], nrmsd, sum(w)))
cat(sprintf("Chen-Yang [theta]_222=%.0f -> alpha=%.1f%%\\n", theta222, chen_yang))

# Two-state Boltzmann thermal melt fit
melt <- read.csv("cd_melt.csv")  # temp_C, mre_222
fit_melt <- nls(
  mre_222 ~ y_n + (y_u - y_n) / (1 + exp((tm - temp_C) / k)),
  data = melt,
  start = list(y_n = ${res.melt.yNative.toFixed(1)}, y_u = ${res.melt.yUnfolded.toFixed(1)}, tm = ${res.melt.tmC.toFixed(2)}, k = ${res.melt.slopeK.toFixed(2)})
)
print(summary(fit_melt))
print(confint.default(fit_melt))
`;

  const paramsLog = [
    `PandaLab BiophysMap — Circular Dichroism Parameter Log`,
    `====================================================`,
    `Dataset:              ${res.name}${res.isSimulated ? ' (SIMULATED DEMO)' : ''}`,
    `Source format:        ${res.sourceFormat}`,
    `Buffer subtracted:    ${res.bufferApplied ? `Yes (${res.bufferName})` : 'No'}`,
    `Concentration:        ${params.concValue} ${params.concUnit === 'mg_mL' ? 'mg/mL' : 'µM'}`,
    params.concUnit === 'mg_mL'
      ? `Mean Residue Weight:  ${params.mrwDa} Da`
      : `Residue count:        ${params.nResidues}`,
    `Path length:          ${params.pathLengthMm} mm`,
    `MRE conversion:       ${res.mreFactor.toFixed(2)} deg cm^2 dmol^-1 per mdeg`,
    `HT cutoff threshold:  ${params.htCutoffV} V (${res.htCutoffNm !== null ? `exceeded below ${res.htCutoffNm.toFixed(1)} nm` : 'not exceeded'})`,
    `Exclude HT > cutoff:  ${params.excludeAboveHt ? 'Yes' : 'No'}`,
    `Fit range used:       ${res.secondary.fitRangeNm[0].toFixed(1)}–${res.secondary.fitRangeNm[1].toFixed(1)} nm (n = ${res.secondary.pointsUsed})`,
    ``,
    `Secondary-Structure Deconvolution (Lawson-Hanson NNLS)`,
    `------------------------------------------------------`,
    `Basis provenance:     ${res.secondary.basisProvenance}`,
    `α-Helix:              ${res.secondary.alphaPct.toFixed(1)}% (raw weight ${res.secondary.rawWeights.alpha.toFixed(3)})`,
    `β-Sheet:              ${res.secondary.betaPct.toFixed(1)}% (raw weight ${res.secondary.rawWeights.beta.toFixed(3)})`,
    `β-Turn:               ${res.secondary.turnPct.toFixed(1)}% (raw weight ${res.secondary.rawWeights.turn.toFixed(3)})`,
    `Random coil:          ${res.secondary.coilPct.toFixed(1)}% (raw weight ${res.secondary.rawWeights.coil.toFixed(3)})`,
    `Sum of raw weights:   ${res.secondary.weightSum.toFixed(3)}`,
    `NRMSD (Mao-Wallace):  ${res.secondary.nrmsd.toFixed(4)}`,
    `R² (spectrum fit):    ${res.secondary.rSquared.toFixed(4)}`,
    `[θ]_222:              ${res.secondary.theta222.toFixed(0)} deg cm^2 dmol^-1`,
    `Chen–Yang α-helix %:  ${res.secondary.chenYangHelixPct.toFixed(1)}% (Chen, Yang & Martinez 1972)`,
    ``,
    `Thermal Denaturation (Two-State Boltzmann Fit)`,
    `----------------------------------------------`,
    `Tm:                   ${res.melt.tmC.toFixed(2)} °C (SE = ${Number.isFinite(res.melt.tmSe) ? res.melt.tmSe.toFixed(2) : 'n/a'} °C)`,
    `Tm 95% CI:            [${res.melt.tmCi95[0].toFixed(2)}, ${res.melt.tmCi95[1].toFixed(2)}] °C (df = ${res.melt.dof})`,
    `Boltzmann width k:    ${res.melt.slopeK.toFixed(2)} °C`,
    `Apparent ΔH_vH(Tm):   ${res.melt.deltaHvHKcalMol.toFixed(1)} kcal mol^-1 (two-state approximation, ΔCp = 0)`,
    `R² (melt fit):        ${res.melt.rSquared.toFixed(4)}`,
  ].join('\n');

  return { python, r, params: paramsLog };
}

export function buildDlsCodeExport(res: DlsAnalysisResult, params: DlsPhysicalParams): CodeExportBundle {
  const python = `"""
PandaLab BiophysMap — Dynamic Light Scattering (DLS) Reproducible Analysis
Dataset: ${res.name}${res.isSimulated ? ' [SIMULATED DEMO]' : ''}
Methods:
  - ISO 22412:2017 cumulants analysis (weighted quadratic fit of 0.5*ln(g2(tau)-1) vs tau)
  - Stokes-Einstein hydrodynamic diameter
  - CONTIN-style Tikhonov second-difference regularized NNLS (scipy.optimize.nnls)
  - Rayleigh / small-sphere Rayleigh-Gans volume (I/d^3) and number (I/d^6) conversion
"""

import numpy as np
import pandas as pd
from scipy.optimize import nnls

K_B = 1.380649e-23  # J / K
T_K = ${params.tempC} + 273.15
ETA = ${params.viscosityMpaS} * 1e-3       # Pa s
N_RI = ${params.refractiveIndex}
LAMBDA_M = ${params.wavelengthNm} * 1e-9   # m
THETA_DEG = ${params.angleDeg}
Q = (4.0 * np.pi * N_RI / LAMBDA_M) * np.sin(np.deg2rad(THETA_DEG) / 2.0)

df = pd.read_csv("dls_correlogram.csv")  # columns: delay_us, g2_minus_1
tau_s = df["delay_us"].to_numpy(dtype=float) * 1e-6
g2m1 = df["g2_minus_1"].to_numpy(dtype=float)

# 1. ISO 22412 Weighted Cumulants Analysis
y_max = np.max(g2m1[:5])
mask = g2m1 >= ${params.cumulantCutoff} * y_max
t_fit = tau_s[mask]
z_fit = 0.5 * np.log(g2m1[mask])
w_fit = g2m1[mask] ** 2  # statistical weights for log transform

# Weighted quadratic regression: z = c0 + c1*tau + c2*tau^2
X = np.column_stack([np.ones_like(t_fit), t_fit, t_fit ** 2])
W_sqrt = np.sqrt(w_fit)[:, None]
coeffs, *_ = np.linalg.lstsq(W_sqrt * X, np.sqrt(w_fit) * z_fit, rcond=None)
beta = float(np.exp(2.0 * coeffs[0]))
gamma_bar = float(-coeffs[1])
mu2 = float(max(0.0, 2.0 * coeffs[2]))
pdi = mu2 / (gamma_bar ** 2)
D_z = gamma_bar / (Q ** 2)
d_z_nm = (K_B * T_K / (3.0 * np.pi * ETA * D_z)) * 1e9
print(f"ISO 22412 Cumulants: Z-avg = {d_z_nm:.2f} nm, PDI = {pdi:.3f}, beta = {beta:.3f}")

# 2. CONTIN-style Tikhonov-regularized NNLS size distribution
d_grid_nm = np.geomspace(0.8, 2500.0, 60)
D_grid = K_B * T_K / (3.0 * np.pi * ETA * (d_grid_nm * 1e-9))
K = np.exp(-np.outer(tau_s, D_grid * (Q ** 2)))
g1_obs = np.sqrt(np.clip(g2m1 / beta, 0.0, None))

# Second-difference smoothness matrix L2
alpha = ${params.regAlpha}
L2 = np.diff(np.eye(len(d_grid_nm)), n=2, axis=0)
a_nnls, _ = nnls(np.vstack([K, alpha * L2]), np.concatenate([g1_obs, np.zeros(len(L2))]))
intensity_pct = 100.0 * a_nnls / np.sum(a_nnls)

# Rayleigh / small-sphere Rayleigh-Gans conversion (approximation for d << lambda/10)
valid = intensity_pct > (0.002 * intensity_pct.max())
vol_raw = np.where(valid, intensity_pct / (d_grid_nm ** 3), 0.0)
num_raw = np.where(valid, intensity_pct / (d_grid_nm ** 6), 0.0)
volume_pct = 100.0 * vol_raw / np.sum(vol_raw)
number_pct = 100.0 * num_raw / np.sum(num_raw)
`;

  const r = `# PandaLab BiophysMap — Dynamic Light Scattering (DLS) Reproducible Analysis (R)
# Dataset: ${res.name}${res.isSimulated ? ' [SIMULATED DEMO]' : ''}
# Packages: nnls

library(nnls)

kB <- 1.380649e-23
T_K <- ${params.tempC} + 273.15
eta <- ${params.viscosityMpaS} * 1e-3
n_ri <- ${params.refractiveIndex}
lambda_m <- ${params.wavelengthNm} * 1e-9
theta_deg <- ${params.angleDeg}
q <- (4 * pi * n_ri / lambda_m) * sin((theta_deg * pi / 180) / 2)

df <- read.csv("dls_correlogram.csv")  # delay_us, g2_minus_1
tau_s <- df$delay_us * 1e-6
g2m1 <- df$g2_minus_1

# 1. ISO 22412 Weighted Cumulants
keep <- g2m1 >= ${params.cumulantCutoff} * max(head(g2m1, 5))
fit_cum <- lm(I(0.5 * log(g2m1[keep])) ~ tau_s[keep] + I(tau_s[keep]^2), weights = g2m1[keep]^2)
cc <- coef(fit_cum)
beta <- exp(2 * cc[1])
gamma_bar <- -cc[2]
mu2 <- max(0, 2 * cc[3])
pdi <- mu2 / gamma_bar^2
d_z_nm <- (kB * T_K * q^2) / (3 * pi * eta * gamma_bar) * 1e9
cat(sprintf("Z-average = %.2f nm, PDI = %.3f, intercept beta = %.3f\\n", d_z_nm, pdi, beta))

# 2. CONTIN-style Tikhonov-regularized NNLS
d_grid <- 10^seq(log10(0.8), log10(2500), length.out = 60)
D_grid <- kB * T_K / (3 * pi * eta * (d_grid * 1e-9))
K <- exp(-outer(tau_s, D_grid * q^2))
g1_obs <- sqrt(pmax(0, g2m1 / beta))
L2 <- diff(diag(length(d_grid)), differences = 2)
alpha <- ${params.regAlpha}
sol <- nnls(rbind(K, alpha * L2), c(g1_obs, rep(0, nrow(L2))))
intensity_pct <- 100 * coef(sol) / sum(coef(sol))
# Rayleigh / small-sphere Rayleigh-Gans conversion (d << lambda/10)
valid <- intensity_pct > 0.002 * max(intensity_pct)
vol_pct <- ifelse(valid, intensity_pct / d_grid^3, 0); vol_pct <- 100 * vol_pct / sum(vol_pct)
num_pct <- ifelse(valid, intensity_pct / d_grid^6, 0); num_pct <- 100 * num_pct / sum(num_pct)
`;

  const paramsLog = [
    `PandaLab BiophysMap — Dynamic Light Scattering Parameter Log`,
    `==========================================================`,
    `Dataset:              ${res.name}${res.isSimulated ? ' (SIMULATED DEMO)' : ''}`,
    `Input mode:           ${res.inputMode === 'correlogram' ? 'Autocorrelation g2(τ) − 1' : 'Precomputed intensity size distribution'}`,
    `Temperature:          ${params.tempC.toFixed(1)} °C (${(params.tempC + 273.15).toFixed(2)} K)`,
    `Solvent viscosity η:  ${params.viscosityMpaS} mPa·s`,
    `Refractive index n:   ${params.refractiveIndex}`,
    `Laser wavelength λ₀:  ${params.wavelengthNm} nm`,
    `Scattering angle θ:   ${params.angleDeg}°`,
    `Scattering vector q:  ${res.qM.toExponential(4)} m^-1`,
    ``,
    `ISO 22412:2017 Cumulants Results`,
    `--------------------------------`,
    `Decay cutoff:         ${(params.cumulantCutoff * 100).toFixed(0)}% of intercept (τ ≤ ${res.cumulants.cutoffTauUs.toFixed(1)} µs, n = ${res.cumulants.pointsUsed})`,
    `Z-average diameter:   ${res.cumulants.zAvgNm.toFixed(2)} ± ${Number.isFinite(res.cumulants.zAvgSeNm) ? res.cumulants.zAvgSeNm.toFixed(2) : 'n/a'} nm`,
    `Polydispersity (PDI): ${res.cumulants.pdi.toFixed(3)}`,
    `Intercept β:          ${res.cumulants.interceptBeta.toFixed(3)}`,
    `Mean decay Γ̄:         ${res.cumulants.gammaBarS.toFixed(1)} s^-1`,
    `Diffusion coeff D_z:  ${res.cumulants.diffusionCoeffM2S.toExponential(3)} m^2 s^-1`,
    `Cumulants R²:         ${res.cumulants.rSquared.toFixed(4)}`,
    ``,
    `CONTIN-Style Regularized NNLS Size Distribution`,
    `-----------------------------------------------`,
    `Regularization α:     ${params.regAlpha}`,
    `NNLS R² (g2 − 1):     ${res.nnlsRSquared.toFixed(4)}`,
    `Volume/Number note:   ${res.conversionAssumption}`,
    ...res.peaks.map(
      (pk) =>
        `${pk.label.padEnd(21)} d_H = ${pk.diameterNm.toFixed(1)} nm (width ±${pk.widthNm.toFixed(1)} nm) | I = ${pk.intensityPct.toFixed(1)}%, V = ${pk.volumePct.toFixed(1)}%, N = ${pk.numberPct.toFixed(1)}%`,
    ),
  ].join('\n');

  return { python, r, params: paramsLog };
}

export function buildSecMalsCodeExport(
  res: SecMalsAnalysisResult,
  params: SecMalsParams,
  peakBounds: SecPeakBound[],
): CodeExportBundle {
  const peakListPy = peakBounds
    .map((p) => `    ("${p.label}", ${p.startMl.toFixed(2)}, ${p.endMl.toFixed(2)}),`)
    .join('\n');
  const peakListR = peakBounds
    .map((p) => `  list(label = "${p.label}", start = ${p.startMl.toFixed(2)}, end = ${p.endMl.toFixed(2)})`)
    .join(',\n');

  const python = `"""
PandaLab BiophysMap — SEC-MALS Reproducible Analysis (Zimm Formalism)
Dataset: ${res.name}${res.isSimulated ? ' [SIMULATED DEMO]' : ''}
Methods:
  - Optical constant K* = 4*pi^2 * n0^2 * (dn/dc)^2 / (lambda0_cm^4 * N_A)
  - Zimm equation in Rayleigh isotropic limit P(theta) = 1: K*c / R = 1/M + 2*A2*c
  - Slice-by-slice Mw, Mn, Mz, and dispersity (Mw / Mn) across selected peak bounds
"""

import numpy as np
import pandas as pd

N_A = 6.02214076e23
DN_DC = ${params.dndcMlG}               # mL / g
N0 = ${params.solventRi}                # solvent refractive index
LAMBDA_CM = ${params.wavelengthNm} * 1e-7  # cm
K_LS = ${params.lsCalibConst}           # cm^-1 / signal unit
K_RI = ${params.riCalibConst}           # RIU / signal unit
A2 = ${params.secondVirialA2}           # mol mL g^-2
CONC_SOURCE = "${res.concSourceUsed}"   # 'ri' or 'uv'
UV_EXT_01 = ${params.uvExtinction01}    # mL mg^-1 cm^-1
UV_PATH_CM = ${params.uvPathLengthCm}   # cm

K_STAR = (4.0 * np.pi ** 2 * N0 ** 2 * DN_DC ** 2) / ((LAMBDA_CM ** 4) * N_A)
print(f"Optical constant K* = {K_STAR:.4e} mol cm^2 g^-2")

df = pd.read_csv("secmals.csv")  # volume_mL, ls_signal, ri_signal[, uv_signal]
vol = df["volume_mL"].to_numpy(dtype=float)
ls = df["ls_signal"].to_numpy(dtype=float)
ri = df["ri_signal"].to_numpy(dtype=float)
uv = df["uv_signal"].to_numpy(dtype=float) if "uv_signal" in df.columns else None

def sub_baseline(x, y):
    edge = max(3, int(len(x) * 0.05))
    xl, yl = x[:edge].mean(), y[:edge].mean()
    xr, yr = x[-edge:].mean(), y[-edge:].mean()
    return y - (yl + (yr - yl) / (xr - xl) * (x - xl))

if ${params.subtractBaseline ? 'True' : 'False'}:
    ls = sub_baseline(vol, ls)
    ri = sub_baseline(vol, ri)
    if uv is not None:
        uv = sub_baseline(vol, uv)

R_theta = ls * K_LS
if CONC_SOURCE == "uv" and uv is not None:
    conc = (uv / (UV_EXT_01 * UV_PATH_CM)) * 1e-3  # g/mL
else:
    conc = (ri * K_RI) / DN_DC                     # g/mL

dv = np.gradient(vol)
peaks = [
${peakListPy}
]

for label, v0, v1 in peaks:
    win = (vol >= v0) & (vol <= v1)
    c_max = conc[win].max() if win.any() else 0.0
    m_mask = win & (conc > 0.05 * c_max) & (R_theta > 0)
    inv_M = (K_STAR * conc[m_mask]) / R_theta[m_mask] - 2.0 * A2 * conc[m_mask]
    valid = inv_M > 0
    M_da = 1.0 / inv_M[valid]
    dm = conc[m_mask][valid] * dv[m_mask][valid]
    Mw = np.sum(dm * M_da) / np.sum(dm)
    Mn = np.sum(dm) / np.sum(dm / M_da)
    print(f"{label} ({v0}-{v1} mL): Mw={Mw/1000:.2f} kDa, Mn={Mn/1000:.2f} kDa, Mw/Mn={Mw/Mn:.4f}, mass={dm.sum()*1e6:.1f} ug")
`;

  const r = `# PandaLab BiophysMap — SEC-MALS Reproducible Analysis (R, Zimm Formalism)
# Dataset: ${res.name}${res.isSimulated ? ' [SIMULATED DEMO]' : ''}

N_A <- 6.02214076e23
dn_dc <- ${params.dndcMlG}
n0 <- ${params.solventRi}
lambda_cm <- ${params.wavelengthNm} * 1e-7
k_ls <- ${params.lsCalibConst}
k_ri <- ${params.riCalibConst}
A2 <- ${params.secondVirialA2}
K_star <- (4 * pi^2 * n0^2 * dn_dc^2) / (lambda_cm^4 * N_A)

df <- read.csv("secmals.csv")  # volume_mL, ls_signal, ri_signal[, uv_signal]
vol <- df$volume_mL
ls <- df$ls_signal
ri <- df$ri_signal
uv <- if ("uv_signal" %in% names(df)) df$uv_signal else NULL

sub_base <- function(x, y) {
  edge <- max(3, floor(length(x) * 0.05))
  xl <- mean(head(x, edge)); yl <- mean(head(y, edge))
  xr <- mean(tail(x, edge)); yr <- mean(tail(y, edge))
  y - (yl + (yr - yl) / (xr - xl) * (x - xl))
}

if (${params.subtractBaseline ? 'TRUE' : 'FALSE'}) {
  ls <- sub_base(vol, ls)
  ri <- sub_base(vol, ri)
  if (!is.null(uv)) uv <- sub_base(vol, uv)
}

R_theta <- ls * k_ls
conc <- if ("${res.concSourceUsed}" == "uv" && !is.null(uv)) {
  (uv / (${params.uvExtinction01} * ${params.uvPathLengthCm})) * 1e-3
} else {
  (ri * k_ri) / dn_dc
}

dv <- c(diff(vol)[1], (vol[-c(1, 2)] - vol[-c(length(vol) - 1, length(vol))]) / 2, tail(diff(vol), 1))

peaks <- list(
${peakListR}
)

for (pk in peaks) {
  win <- vol >= pk$start & vol <= pk$end
  c_max <- max(conc[win], na.rm = TRUE)
  sel <- win & conc > 0.05 * c_max & R_theta > 0
  inv_M <- (K_star * conc[sel]) / R_theta[sel] - 2 * A2 * conc[sel]
  ok <- inv_M > 0
  M_da <- 1 / inv_M[ok]
  dm <- conc[sel][ok] * dv[sel][ok]
  Mw <- sum(dm * M_da) / sum(dm)
  Mn <- sum(dm) / sum(dm / M_da)
  cat(sprintf("%s (%.2f-%.2f mL): Mw=%.2f kDa, Mn=%.2f kDa, Mw/Mn=%.4f, mass=%.1f ug\\n",
              pk$label, pk$start, pk$end, Mw / 1000, Mn / 1000, Mw / Mn, sum(dm) * 1e6))
}
`;

  const paramsLog = [
    `PandaLab BiophysMap — SEC-MALS Zimm Formalism Parameter Log`,
    `=========================================================`,
    `Dataset:              ${res.name}${res.isSimulated ? ' (SIMULATED DEMO)' : ''}`,
    `Concentration source: ${res.concSourceUsed === 'uv' ? `UV 280 nm (E0.1% = ${params.uvExtinction01} mL mg^-1 cm^-1, l = ${params.uvPathLengthCm} cm)` : `dRI (dn/dc = ${params.dndcMlG} mL/g)`}`,
    `dn/dc:                ${params.dndcMlG} mL g^-1`,
    `Solvent RI (n0):      ${params.solventRi}`,
    `Laser wavelength λ₀:  ${params.wavelengthNm} nm`,
    `Optical constant K*:  ${res.kStar.toExponential(4)} mol cm^2 g^-2`,
    `LS calib const k_LS:  ${params.lsCalibConst.toExponential(3)} cm^-1 / unit`,
    `RI calib const k_RI:  ${params.riCalibConst.toExponential(3)} RIU / unit`,
    `2nd virial coeff A2:  ${params.secondVirialA2} mol mL g^-2`,
    `Baseline subtraction: ${params.subtractBaseline ? 'Linear (first/last 5%)' : 'Off'}`,
    `Formalism note:       ${res.zimmAssumption}`,
    ``,
    `Peak Molar-Mass Moments`,
    `-----------------------`,
    ...res.peaks.map(
      (pk) =>
        `${pk.label.padEnd(16)} [${pk.startMl.toFixed(2)}–${pk.endMl.toFixed(2)} mL, apex ${pk.apexMl.toFixed(2)} mL] | Mw = ${Number.isFinite(pk.mwKda) ? pk.mwKda.toFixed(2) : 'n/a'} kDa | Mn = ${Number.isFinite(pk.mnKda) ? pk.mnKda.toFixed(2) : 'n/a'} kDa | Ð(Mw/Mn) = ${Number.isFinite(pk.dispersity) ? pk.dispersity.toFixed(4) : 'n/a'} | Mass = ${pk.massUg.toFixed(1)} µg (${pk.massFractionPct.toFixed(1)}%)`,
    ),
  ].join('\n');

  return { python, r, params: paramsLog };
}
