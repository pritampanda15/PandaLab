/**
 * BindMap Reproducible Code Export Generator
 * Generates runnable R (`drc`, `minpack.lm`, `deSolve`), Python (`scipy.optimize.curve_fit`,
 * `scipy.integrate.solve_ivp`), and plain-text Supplementary Information parameter logs
 * matching the active BindMap modality, model selection, and fitted parameters.
 */

import type { CodeExportBundle } from '../../components/shared/CodeExportSheet';
import {
  BindModality,
  DoseResponseResult,
  DsfResult,
  formatConcNm,
  formatEstimateFixed,
  formatEstimateSci,
  ItcResult,
  SPR_MODEL_META,
  SprModelId,
  SprResult,
} from './kineticsEngine';

function fmtNum(v: number, digits = 4): string {
  if (!Number.isFinite(v)) return 'NA';
  return v.toFixed(digits);
}

function buildSprCode(spr: SprResult): CodeExportBundle {
  const fit = spr.activeFit;
  const concs = spr.traces.map((t) => t.concNm).join(', ');
  const modelId = spr.selectedModel;

  const rModelSnippet: Record<SprModelId, string> = {
    langmuir1to1: `predict_spr <- function(times, conc_M, ln_ka, ln_kd, rmax) {
  ka <- exp(ln_ka); kd <- exp(ln_kd)
  kobs <- ka * conc_M + kd
  req  <- rmax * ka * conc_M / kobs
  r_td <- req * (1 - exp(-kobs * td))
  ifelse(times <= td, req * (1 - exp(-kobs * pmax(0, times))), r_td * exp(-kd * (times - td)))
}
fit <- nlsLM(
  response ~ predict_spr(time, conc_M, ln_ka, ln_kd, rmax),
  data  = df,
  start = list(ln_ka = ${Math.log(fit.ka.value).toFixed(4)}, ln_kd = ${Math.log(fit.kd.value).toFixed(4)}, rmax = ${fit.rmax.value.toFixed(2)})
)`,
    massTransport: `library(deSolve)
# Two-compartment mass-transport model (rapid-equilibration inner compartment, Myszka 1998)
predict_mtl_trace <- function(times, conc_M, ka, kd, rmax, km) {
  ode_fn <- function(t, state, parms) {
    R <- state[1]; C <- if (t <= td) conc_M else 0
    freeB <- max(0, rmax - R)
    dR <- km * (ka * C * freeB - kd * R) / (km + ka * freeB)
    list(c(dR))
  }
  out <- ode(y = c(R = 0), times = sort(unique(c(0, times, td))), func = ode_fn, method = "rk4")
  approx(out[, "time"], out[, "R"], xout = times)$y
}
predict_spr <- function(df, ln_ka, ln_kd, rmax, ln_km) {
  ka <- exp(ln_ka); kd <- exp(ln_kd); km <- exp(ln_km)
  ave(seq_len(nrow(df)), df$conc_M, FUN = function(idx) {
    predict_mtl_trace(df$time[idx], df$conc_M[idx[1]], ka, kd, rmax, km)
  })
}
fit <- nlsLM(
  response ~ predict_spr(df, ln_ka, ln_kd, rmax, ln_km),
  data  = df,
  start = list(ln_ka = ${Math.log(fit.ka.value).toFixed(4)}, ln_kd = ${Math.log(fit.kd.value).toFixed(4)}, rmax = ${fit.rmax.value.toFixed(2)}, ln_km = ${Math.log(fit.km?.value ?? 1e8).toFixed(4)})
)`,
    bivalent: `library(deSolve)
# Coupled 2-state Bivalent Analyte ODE (AB = R1, AB2 = R2; R_total = R1 + R2)
predict_biv_trace <- function(times, conc_M, ka1, kd1, ka2, kd2, rmax) {
  ode_fn <- function(t, state, parms) {
    R1 <- state[1]; R2 <- state[2]; C <- if (t <= td) conc_M else 0
    B <- max(0, rmax - R1 - 2 * R2)
    dR1 <- 2 * ka1 * C * B - kd1 * R1 - ka2 * R1 * B + 2 * kd2 * R2
    dR2 <- ka2 * R1 * B - 2 * kd2 * R2
    list(c(dR1, dR2))
  }
  out <- ode(y = c(R1 = 0, R2 = 0), times = sort(unique(c(0, times, td))), func = ode_fn, method = "rk4")
  approx(out[, "time"], out[, "R1"] + out[, "R2"], xout = times)$y
}
predict_spr <- function(df, ln_ka1, ln_kd1, ln_ka2, ln_kd2, rmax) {
  ka1 <- exp(ln_ka1); kd1 <- exp(ln_kd1); ka2 <- exp(ln_ka2); kd2 <- exp(ln_kd2)
  ave(seq_len(nrow(df)), df$conc_M, FUN = function(idx) {
    predict_biv_trace(df$time[idx], df$conc_M[idx[1]], ka1, kd1, ka2, kd2, rmax)
  })
}
fit <- nlsLM(
  response ~ predict_spr(df, ln_ka1, ln_kd1, ln_ka2, ln_kd2, rmax),
  data  = df,
  start = list(ln_ka1 = ${Math.log(fit.ka.value).toFixed(4)}, ln_kd1 = ${Math.log(fit.kd.value).toFixed(4)}, ln_ka2 = ${Math.log(fit.ka2?.value ?? 1e-4).toFixed(4)}, ln_kd2 = ${Math.log(fit.kd2?.value ?? 1e-3).toFixed(4)}, rmax = ${fit.rmax.value.toFixed(2)})
)`,
    heterogeneous: `langmuir <- function(times, conc_M, ka, kd, rmax) {
  kobs <- ka * conc_M + kd
  req  <- rmax * ka * conc_M / kobs
  r_td <- req * (1 - exp(-kobs * td))
  ifelse(times <= td, req * (1 - exp(-kobs * pmax(0, times))), r_td * exp(-kd * (times - td)))
}
predict_spr <- function(times, conc_M, ln_ka1, ln_kd1, rmax1, ln_ka2, ln_kd2, rmax2) {
  langmuir(times, conc_M, exp(ln_ka1), exp(ln_kd1), rmax1) +
    langmuir(times, conc_M, exp(ln_ka2), exp(ln_kd2), rmax2)
}
fit <- nlsLM(
  response ~ predict_spr(time, conc_M, ln_ka1, ln_kd1, rmax1, ln_ka2, ln_kd2, rmax2),
  data  = df,
  start = list(ln_ka1 = ${Math.log(fit.ka.value).toFixed(4)}, ln_kd1 = ${Math.log(fit.kd.value).toFixed(4)}, rmax1 = ${(fit.rmax1?.value ?? fit.rmax.value * 0.5).toFixed(2)}, ln_ka2 = ${Math.log(fit.ka2?.value ?? fit.ka.value).toFixed(4)}, ln_kd2 = ${Math.log(fit.kd2?.value ?? fit.kd.value).toFixed(4)}, rmax2 = ${(fit.rmax2?.value ?? fit.rmax.value * 0.5).toFixed(2)})
)`,
  };

  const r = `# PandaLab BindMap — Reproducible SPR/BLI Global Kinetic Fit (R)
# Dataset: ${spr.name} | Model: ${fit.modelLabel} (${SPR_MODEL_META[modelId].mechanism})
# Dissociation time td = ${spr.dissocTime} s | Concentrations (nM): ${concs}
# Packages: minpack.lm${modelId === 'massTransport' || modelId === 'bivalent' ? ', deSolve' : ''}

library(minpack.lm)

# Wide CSV format: Time_s, 1.25nM, 2.5nM, ...
raw <- read.csv("${spr.name}", check.names = FALSE)
td  <- ${spr.dissocTime}

# Reshape wide sensorgram table to long format (time, conc_M, response)
conc_cols <- names(raw)[-1]
parse_nm <- function(h) {
  val <- as.numeric(sub("([0-9.]+).*", "\\\\1", h))
  if (grepl("uM|µM", h, ignore.case = TRUE)) val * 1e3 else if (grepl("pM", h, ignore.case = TRUE)) val * 1e-3 else val
}
df <- do.call(rbind, lapply(conc_cols, function(col) {
  data.frame(time = raw[[1]], conc_M = parse_nm(col) * 1e-9, response = raw[[col]])
}))

${rModelSnippet[modelId]}

print(summary(fit))
V   <- vcov(fit)
est <- coef(fit)
dof <- df.residual(fit)
tq  <- qt(0.975, dof)

# Delta-method & log-backtransformed 95% CIs (matching PandaLab nonlinearParamUncertainty)
ln_ka <- est[1]; ln_kd <- est[2]
se_ln_kd_ratio <- sqrt(V[1, 1] + V[2, 2] - 2 * V[1, 2])
kd_nM <- exp(ln_kd - ln_ka) * 1e9
kd_ci <- exp((ln_kd - ln_ka) + c(-1, 1) * tq * se_ln_kd_ratio) * 1e9
cat(sprintf("kon  = %.3e M^-1 s^-1 (95%% CI: %.3e - %.3e)\\n", exp(ln_ka), exp(ln_ka - tq*sqrt(V[1,1])), exp(ln_ka + tq*sqrt(V[1,1]))))
cat(sprintf("koff = %.3e s^-1      (95%% CI: %.3e - %.3e)\\n", exp(ln_kd), exp(ln_kd - tq*sqrt(V[2,2])), exp(ln_kd + tq*sqrt(V[2,2]))))
cat(sprintf("KD   = %.3f nM        (95%% CI: %.3f - %.3f nM)\\n", kd_nM, kd_ci[1], kd_ci[2]))
cat(sprintf("AIC = %.2f | BIC = %.2f\\n", AIC(fit), BIC(fit)))
`;

  const pyModelDef: Record<SprModelId, { fn: string; p0: string; names: string }> = {
    langmuir1to1: {
      fn: `def model_global(X, ln_ka, ln_kd, rmax):
    t, c = X
    ka, kd = np.exp(ln_ka), np.exp(ln_kd)
    kobs = ka * c + kd
    req  = rmax * ka * c / kobs
    r_td = req * (1.0 - np.exp(-kobs * TD))
    return np.where(t <= TD, req * (1.0 - np.exp(-kobs * np.maximum(0.0, t))), r_td * np.exp(-kd * (t - TD)))`,
      p0: `[${Math.log(fit.ka.value).toFixed(4)}, ${Math.log(fit.kd.value).toFixed(4)}, ${fit.rmax.value.toFixed(2)}]`,
      names: `["ln_ka", "ln_kd", "Rmax"]`,
    },
    massTransport: {
      fn: `from scipy.integrate import solve_ivp

def _mtl_trace(times, conc_M, ka, kd, rmax, km):
    def rhs(t, y):
        r = y[0]
        c = conc_M if t <= TD else 0.0
        free_b = max(0.0, rmax - r)
        return [km * (ka * c * free_b - kd * r) / (km + ka * free_b)]
    t_assoc = times[times <= TD]
    t_diss  = times[times > TD]
    sol1 = solve_ivp(rhs, (0.0, TD), [0.0], t_eval=t_assoc, method="RK45", rtol=1e-7, atol=1e-9)
    r_td = sol1.y[0, -1] if len(t_assoc) and t_assoc[-1] == TD else solve_ivp(rhs, (0.0, TD), [0.0]).y[0, -1]
    if len(t_diss):
        sol2 = solve_ivp(rhs, (TD, times[-1]), [r_td], t_eval=t_diss, method="RK45", rtol=1e-7, atol=1e-9)
        return np.concatenate([sol1.y[0], sol2.y[0]])
    return sol1.y[0]

def model_global(X, ln_ka, ln_kd, rmax, ln_km):
    t_all, c_all = X
    ka, kd, km = np.exp(ln_ka), np.exp(ln_kd), np.exp(ln_km)
    out = np.empty_like(t_all)
    for c_val in np.unique(c_all):
        m = c_all == c_val
        out[m] = _mtl_trace(t_all[m], c_val, ka, kd, rmax, km)
    return out`,
      p0: `[${Math.log(fit.ka.value).toFixed(4)}, ${Math.log(fit.kd.value).toFixed(4)}, ${fit.rmax.value.toFixed(2)}, ${Math.log(fit.km?.value ?? 1e8).toFixed(4)}]`,
      names: `["ln_ka", "ln_kd", "Rmax", "ln_km"]`,
    },
    bivalent: {
      fn: `from scipy.integrate import solve_ivp

def _biv_trace(times, conc_M, ka1, kd1, ka2, kd2, rmax):
    def rhs(t, y):
        r1, r2 = y
        c = conc_M if t <= TD else 0.0
        b = max(0.0, rmax - r1 - 2.0 * r2)
        dr1 = 2.0 * ka1 * c * b - kd1 * r1 - ka2 * r1 * b + 2.0 * kd2 * r2
        dr2 = ka2 * r1 * b - 2.0 * kd2 * r2
        return [dr1, dr2]
    t_assoc = times[times <= TD]
    t_diss  = times[times > TD]
    sol1 = solve_ivp(rhs, (0.0, TD), [0.0, 0.0], t_eval=t_assoc, method="RK45", rtol=1e-7, atol=1e-9)
    y_td = solve_ivp(rhs, (0.0, TD), [0.0, 0.0]).y[:, -1]
    if len(t_diss):
        sol2 = solve_ivp(rhs, (TD, times[-1]), y_td, t_eval=t_diss, method="RK45", rtol=1e-7, atol=1e-9)
        return np.concatenate([sol1.y[0] + sol1.y[1], sol2.y[0] + sol2.y[1]])
    return sol1.y[0] + sol1.y[1]

def model_global(X, ln_ka1, ln_kd1, ln_ka2, ln_kd2, rmax):
    t_all, c_all = X
    ka1, kd1, ka2, kd2 = np.exp([ln_ka1, ln_kd1, ln_ka2, ln_kd2])
    out = np.empty_like(t_all)
    for c_val in np.unique(c_all):
        m = c_all == c_val
        out[m] = _biv_trace(t_all[m], c_val, ka1, kd1, ka2, kd2, rmax)
    return out`,
      p0: `[${Math.log(fit.ka.value).toFixed(4)}, ${Math.log(fit.kd.value).toFixed(4)}, ${Math.log(fit.ka2?.value ?? 1e-4).toFixed(4)}, ${Math.log(fit.kd2?.value ?? 1e-3).toFixed(4)}, ${fit.rmax.value.toFixed(2)}]`,
      names: `["ln_ka1", "ln_kd1", "ln_ka2", "ln_kd2", "Rmax"]`,
    },
    heterogeneous: {
      fn: `def _langmuir(t, c, ka, kd, rmax):
    kobs = ka * c + kd
    req  = rmax * ka * c / kobs
    r_td = req * (1.0 - np.exp(-kobs * TD))
    return np.where(t <= TD, req * (1.0 - np.exp(-kobs * np.maximum(0.0, t))), r_td * np.exp(-kd * (t - TD)))

def model_global(X, ln_ka1, ln_kd1, rmax1, ln_ka2, ln_kd2, rmax2):
    t, c = X
    return (_langmuir(t, c, np.exp(ln_ka1), np.exp(ln_kd1), rmax1) +
            _langmuir(t, c, np.exp(ln_ka2), np.exp(ln_kd2), rmax2))`,
      p0: `[${Math.log(fit.ka.value).toFixed(4)}, ${Math.log(fit.kd.value).toFixed(4)}, ${(fit.rmax1?.value ?? fit.rmax.value * 0.5).toFixed(2)}, ${Math.log(fit.ka2?.value ?? fit.ka.value).toFixed(4)}, ${Math.log(fit.kd2?.value ?? fit.kd.value).toFixed(4)}, ${(fit.rmax2?.value ?? fit.rmax.value * 0.5).toFixed(2)}]`,
      names: `["ln_ka1", "ln_kd1", "Rmax1", "ln_ka2", "ln_kd2", "Rmax2"]`,
    },
  };

  const pm = pyModelDef[modelId];
  const python = `# PandaLab BindMap — Reproducible SPR/BLI Global Kinetic Fit (Python)
# Dataset: ${spr.name} | Model: ${fit.modelLabel}
# Dissociation time TD = ${spr.dissocTime} s

import re
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.stats import t as student_t

TD = ${spr.dissocTime}
raw = pd.read_csv("${spr.name}")

def parse_conc_M(col):
    m = re.search(r"([\\d.]+)\\s*(pM|nM|uM|µM|mM)?", col, re.I)
    val = float(m.group(1))
    u = (m.group(2) or "nM").lower()
    mult = {"pm": 1e-12, "nm": 1e-9, "um": 1e-6, "µm": 1e-6, "mm": 1e-3}.get(u, 1e-9)
    return val * mult

t_col = raw.columns[0]
t_list, c_list, y_list = [], [], []
for col in raw.columns[1:]:
    t_list.append(raw[t_col].to_numpy(float))
    c_list.append(np.full(len(raw), parse_conc_M(col)))
    y_list.append(raw[col].to_numpy(float))

t_all = np.concatenate(t_list)
c_all = np.concatenate(c_list)
y_all = np.concatenate(y_list)

${pm.fn}

popt, pcov = curve_fit(model_global, (t_all, c_all), y_all, p0=${pm.p0}, maxfev=15000)
resid = y_all - model_global((t_all, c_all), *popt)
n, k = len(y_all), len(popt)
dof = max(1, n - k)
tq  = student_t.ppf(0.975, dof)
se  = np.sqrt(np.diag(pcov))

for name, val, s in zip(${pm.names}, popt, se):
    print(f"{name:8s} = {val:.5f} +/- {s:.5f}  (95% CI: [{val - tq*s:.5f}, {val + tq*s:.5f}])")

ln_kd_ratio = popt[1] - popt[0]
se_kd_ratio = np.sqrt(pcov[0, 0] + pcov[1, 1] - 2.0 * pcov[0, 1])
kd_nM = np.exp(ln_kd_ratio) * 1e9
print(f"KD = {kd_nM:.3f} nM (95% CI: {np.exp(ln_kd_ratio - tq*se_kd_ratio)*1e9:.3f} - {np.exp(ln_kd_ratio + tq*se_kd_ratio)*1e9:.3f} nM)")
sse = float(np.sum(resid ** 2))
p_ll = k + 1
print(f"SSE = {sse:.3f} | AIC = {n*np.log(sse/n) + 2*p_ll:.2f} | BIC = {n*np.log(sse/n) + p_ll*np.log(n):.2f}")
`;

  const modelRows = (['langmuir1to1', 'massTransport', 'bivalent', 'heterogeneous'] as SprModelId[])
    .map((id) => {
      const m = spr.models[id];
      const tag = m.recommended ? ' [RECOMMENDED]' : '';
      return `  ${m.modelLabel.padEnd(22)} k=${m.k}  R2=${fmtNum(m.rSquared, 4)}  chi2=${fmtNum(m.chi2, 2)}  AICc=${fmtNum(m.aicc, 1)}  BIC=${fmtNum(m.bic, 1)}  wAIC=${fmtNum(m.akaikeWeight, 3)}${tag}`;
    })
    .join('\n');

  const extraParams: string[] = [];
  if (fit.km) extraParams.push(`  km (mass transport) = ${formatEstimateSci(fit.km, 2, `${spr.unit}·M^-1·s^-1`)}`);
  if (fit.ka2 && modelId === 'bivalent') {
    extraParams.push(`  ka2 (cross-link)    = ${formatEstimateSci(fit.ka2, 2, `${spr.unit}^-1·s^-1`)}`);
    if (fit.kd2) extraParams.push(`  kd2 (arm release)   = ${formatEstimateSci(fit.kd2, 2, 's^-1')}`);
  }
  if (fit.ka2 && modelId === 'heterogeneous') {
    extraParams.push(`  kon,2 (site 2)      = ${formatEstimateSci(fit.ka2, 2, 'M^-1·s^-1')}`);
    if (fit.kd2) extraParams.push(`  koff,2 (site 2)     = ${formatEstimateSci(fit.kd2, 2, 's^-1')}`);
    if (fit.kd2Nm) extraParams.push(`  KD,2 (site 2)       = ${formatEstimateFixed(fit.kd2Nm, 2, 'nM')}`);
    if (fit.rmax1) extraParams.push(`  Rmax,1 (site 1)     = ${formatEstimateFixed(fit.rmax1, 2, spr.unit)}`);
    if (fit.rmax2) extraParams.push(`  Rmax,2 (site 2)     = ${formatEstimateFixed(fit.rmax2, 2, spr.unit)}`);
  }

  const params = `PandaLab BindMap — SPR/BLI Kinetic Parameter Log (SI)
====================================================================
Dataset:           ${spr.name}
Response unit:     ${spr.unit}
Concentrations:    ${spr.traces.map((t) => t.label).join(', ')}
Dissociation time: ${spr.dissocTime} s
Active model:      ${fit.modelLabel} (${SPR_MODEL_META[modelId].mechanism})
Recommended model: ${SPR_MODEL_META[spr.recommendedModel].label} (lowest BIC)
Uncertainty:       Asymptotic Jacobian covariance sigma^2*(J^T J)^-1, Student-t 95% CI (dof = ${Math.max(1, fit.nPts - fit.k)})

Fitted Kinetic Parameters (${fit.modelLabel}):
  kon  = ${formatEstimateSci(fit.ka, 2, 'M^-1·s^-1')}
  koff = ${formatEstimateSci(fit.kd, 2, 's^-1')}
  KD   = ${formatEstimateFixed(fit.kdNm, 2, 'nM')}
  Rmax = ${formatEstimateFixed(fit.rmax, 2, spr.unit)}
${extraParams.length ? extraParams.join('\n') + '\n' : ''}  Steady-state KD   = ${formatEstimateFixed(spr.steadyStateKdNmEst, 2, 'nM')}
  Steady-state Rmax = ${formatEstimateFixed(spr.steadyStateRmaxEst, 2, spr.unit)}
  Goodness of fit:    R^2 = ${fmtNum(fit.rSquared, 5)}, chi^2 = ${fmtNum(fit.chi2, 3)}, RMSE = ${fmtNum(fit.rmsePct, 2)}% Rmax

Model Comparison (AICc / BIC):
${modelRows}

QC Diagnostics:
${spr.qcFlags.map((q) => `  [${q.status.toUpperCase()}] ${q.label}: ${q.detail}`).join('\n')}
`;

  return { r, python, params };
}

function buildItcCode(itc: ItcResult): CodeExportBundle {
  const fit = itc.activeFit;
  const p = itc.params;
  const isTwo = itc.selectedModel === 'twoSite';

  const r = `# PandaLab BindMap — Reproducible ITC Thermodynamic Analysis (R)
# Dataset: ${itc.name} | Model: ${fit.modelLabel}
# Experimental parameters: [Cell] = ${p.cellConcUm} uM, [Syringe] = ${p.syringeConcUm} uM,
#   T = ${p.tempK} K, V_inj = ${p.injVolUl} uL, V_cell = ${p.cellVolUl} uL

library(minpack.lm)

M0 <- ${p.cellConcUm}e-6   # M (macromolecule in cell)
Ls <- ${p.syringeConcUm}e-6 # M (ligand in syringe)
T_K <- ${p.tempK}          # K
V0 <- ${p.cellVolUl}e-6    # L (active cell volume)
v_inj <- ${p.injVolUl}e-6  # L (injection volume)
R_gas <- 1.987204e-3       # kcal/(mol*K)

df <- read.csv("${itc.name}")
# Expects columns: MolarRatio, Heat_kcal_mol (or integrate raw thermogram first)
X <- df[[1]]; q_obs <- df[[2]]

schedule <- function(X) {
  f  <- ((M0 / Ls) * X) / (1 + (M0 / Ls) * X)
  Mt <- M0 * (1 - f); Lt <- Ls * f
  f_prev <- c(0, head(f, -1))
  dv <- V0 * log((1 - f_prev) / (1 - f))
  list(Mt = Mt, Lt = Lt, dv = dv)
}
sc <- schedule(X)

${
  isTwo
    ? `solve_L <- function(Mt, Lt, N1, KD1, N2, KD2) {
  uniroot(function(L) L + Mt * (N1 * L / (KD1 + L) + N2 * L / (KD2 + L)) - Lt,
          interval = c(0, Lt), tol = 1e-14)$root
}
predict_itc <- function(N1, ln_KD1, dH1, N2, ln_KD2, dH2) {
  KD1 <- exp(ln_KD1); KD2 <- exp(ln_KD2)
  Q <- mapply(function(Mt, Lt) {
    L <- solve_L(Mt, Lt, N1, KD1, N2, KD2)
    Mt * V0 * (N1 * L / (KD1 + L) * dH1 + N2 * L / (KD2 + L) * dH2)
  }, sc$Mt, sc$Lt)
  Q_prev <- c(0, head(Q, -1))
  (Q + (sc$dv / V0) * 0.5 * (Q + Q_prev) - Q_prev) / (sc$dv * Ls)
}
fit <- nlsLM(
  q_obs ~ predict_itc(N1, ln_KD1, dH1, N2, ln_KD2, dH2),
  start = list(
    N1 = ${fit.site1.nStoich.value.toFixed(3)}, ln_KD1 = ${Math.log(fit.site1.kdNm.value * 1e-9).toFixed(4)}, dH1 = ${fit.site1.deltaH.value.toFixed(3)},
    N2 = ${(fit.site2?.nStoich.value ?? 1.0).toFixed(3)}, ln_KD2 = ${Math.log((fit.site2?.kdNm.value ?? 1000) * 1e-9).toFixed(4)}, dH2 = ${(fit.site2?.deltaH.value ?? -3).toFixed(3)}
  )
)`
    : `predict_itc <- function(N, ln_KD, dH) {
  KD <- exp(ln_KD)
  nm <- N * sc$Mt
  b  <- 1 + sc$Lt / nm + KD / nm
  theta <- 0.5 * (b - sqrt(pmax(0, b^2 - 4 * sc$Lt / nm)))
  Q <- N * theta * sc$Mt * V0 * dH
  Q_prev <- c(0, head(Q, -1))
  (Q + (sc$dv / V0) * 0.5 * (Q + Q_prev) - Q_prev) / (sc$dv * Ls)
}
fit <- nlsLM(
  q_obs ~ predict_itc(N, ln_KD, dH),
  start = list(N = ${fit.site1.nStoich.value.toFixed(3)}, ln_KD = ${Math.log(fit.site1.kdNm.value * 1e-9).toFixed(4)}, dH = ${fit.site1.deltaH.value.toFixed(3)})
)`
}

print(summary(fit))
V <- vcov(fit); est <- coef(fit); tq <- qt(0.975, df.residual(fit))
cat(sprintf("KD1 = %.2f nM (95%% CI: %.2f - %.2f nM)\\n",
  exp(est["ln_KD${isTwo ? '1' : ''}"]) * 1e9,
  exp(est["ln_KD${isTwo ? '1' : ''}"] - tq * sqrt(V["ln_KD${isTwo ? '1' : ''}", "ln_KD${isTwo ? '1' : ''}"])) * 1e9,
  exp(est["ln_KD${isTwo ? '1' : ''}"] + tq * sqrt(V["ln_KD${isTwo ? '1' : ''}", "ln_KD${isTwo ? '1' : ''}"])) * 1e9))
cat(sprintf("dG1 = %.2f kcal/mol | -TdS1 = %.2f kcal/mol\\n",
  R_gas * T_K * est["ln_KD${isTwo ? '1' : ''}"],
  R_gas * T_K * est["ln_KD${isTwo ? '1' : ''}"] - est["dH${isTwo ? '1' : ''}"]))
`;

  const python = `# PandaLab BindMap — Reproducible ITC Thermodynamic Analysis (Python)
# Dataset: ${itc.name} | Model: ${fit.modelLabel}

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit, brentq
from scipy.stats import t as student_t

M0, Ls = ${p.cellConcUm}e-6, ${p.syringeConcUm}e-6   # M
T_K, V0, V_INJ = ${p.tempK}, ${p.cellVolUl}e-6, ${p.injVolUl}e-6
R_GAS = 1.987204e-3  # kcal/(mol*K)

df = pd.read_csv("${itc.name}")
X = df.iloc[:, 0].to_numpy(float)
q_obs = df.iloc[:, 1].to_numpy(float)

f = ((M0 / Ls) * X) / (1.0 + (M0 / Ls) * X)
Mt = M0 * (1.0 - f)
Lt = Ls * f
f_prev = np.concatenate([[0.0], f[:-1]])
dv = V0 * np.log((1.0 - f_prev) / (1.0 - f))

${
  isTwo
    ? `def _solve_free_L(mt, lt, n1, kd1, n2, kd2):
    return brentq(lambda L: L + mt * (n1 * L / (kd1 + L) + n2 * L / (kd2 + L)) - lt, 0.0, lt, rtol=1e-13)

def itc_model(_, n1, ln_kd1, dh1, n2, ln_kd2, dh2):
    kd1, kd2 = np.exp(ln_kd1), np.exp(ln_kd2)
    Q = np.array([
        mt * V0 * (n1 * (L := _solve_free_L(mt, lt, n1, kd1, n2, kd2)) / (kd1 + L) * dh1 + n2 * L / (kd2 + L) * dh2)
        for mt, lt in zip(Mt, Lt)
    ])
    Q_prev = np.concatenate([[0.0], Q[:-1]])
    return (Q + (dv / V0) * 0.5 * (Q + Q_prev) - Q_prev) / (dv * Ls)

p0 = [${fit.site1.nStoich.value.toFixed(3)}, ${Math.log(fit.site1.kdNm.value * 1e-9).toFixed(4)}, ${fit.site1.deltaH.value.toFixed(3)}, ${(fit.site2?.nStoich.value ?? 1).toFixed(3)}, ${Math.log((fit.site2?.kdNm.value ?? 1000) * 1e-9).toFixed(4)}, ${(fit.site2?.deltaH.value ?? -3).toFixed(3)}]
names = ["N1", "ln_KD1", "dH1", "N2", "ln_KD2", "dH2"]`
    : `def itc_model(_, n, ln_kd, dh):
    kd = np.exp(ln_kd)
    nm = n * Mt
    b = 1.0 + Lt / nm + kd / nm
    theta = 0.5 * (b - np.sqrt(np.maximum(0.0, b**2 - 4.0 * Lt / nm)))
    Q = n * theta * Mt * V0 * dh
    Q_prev = np.concatenate([[0.0], Q[:-1]])
    return (Q + (dv / V0) * 0.5 * (Q + Q_prev) - Q_prev) / (dv * Ls)

p0 = [${fit.site1.nStoich.value.toFixed(3)}, ${Math.log(fit.site1.kdNm.value * 1e-9).toFixed(4)}, ${fit.site1.deltaH.value.toFixed(3)}]
names = ["N", "ln_KD", "dH"]`
}

popt, pcov = curve_fit(itc_model, X, q_obs, p0=p0, maxfev=15000)
dof = max(1, len(q_obs) - len(popt))
tq = student_t.ppf(0.975, dof)
se = np.sqrt(np.diag(pcov))
for name, val, s in zip(names, popt, se):
    print(f"{name:7s} = {val:.4f} +/- {s:.4f}  (95% CI: [{val - tq*s:.4f}, {val + tq*s:.4f}])")
print(f"KD1 = {np.exp(popt[1])*1e9:.2f} nM (95% CI: {np.exp(popt[1]-tq*se[1])*1e9:.2f} - {np.exp(popt[1]+tq*se[1])*1e9:.2f} nM)")
`;

  const s1 = fit.site1;
  const s2 = fit.site2;
  const params = `PandaLab BindMap — ITC Thermodynamic Parameter Log (SI)
====================================================================
Dataset:           ${itc.name}
Input source:      ${itc.sourceMode === 'raw_power' && !itc.rawPowerIsSchematic ? `Raw differential power (${itc.peakWindows.length || itc.molarRatios.length} integrated peaks)` : 'Pre-integrated isotherm (schematic thermogram)'}
Cell conc [M]0:    ${p.cellConcUm} µM
Syringe conc [L]s: ${p.syringeConcUm} µM
Temperature T:     ${p.tempK} K (${(p.tempK - 273.15).toFixed(2)} °C)
Injection volume:  ${p.injVolUl} µL | Cell volume: ${p.cellVolUl} µL
Active model:      ${fit.modelLabel} (recommended by BIC: ${itc.models[itc.recommendedModel].modelLabel})
Uncertainty:       Asymptotic Jacobian covariance sigma^2*(J^T J)^-1, Student-t 95% CI

Site 1 Parameters:
  N1     = ${formatEstimateFixed(s1.nStoich, 3)}
  KD1    = ${formatEstimateFixed(s1.kdNm, 2, 'nM')}  (Wiseman c = ${fmtNum(s1.cValue, 1)})
  ΔH1    = ${formatEstimateFixed(s1.deltaH, 2, 'kcal/mol')}
  ΔG1    = ${formatEstimateFixed(s1.deltaG, 2, 'kcal/mol')}
  −TΔS1  = ${formatEstimateFixed(s1.negTdeltaS, 2, 'kcal/mol')}
${
  s2
    ? `
Site 2 Parameters:
  N2     = ${formatEstimateFixed(s2.nStoich, 3)}
  KD2    = ${formatEstimateFixed(s2.kdNm, 2, 'nM')}  (Wiseman c = ${fmtNum(s2.cValue, 1)})
  ΔH2    = ${formatEstimateFixed(s2.deltaH, 2, 'kcal/mol')}
  ΔG2    = ${formatEstimateFixed(s2.deltaG, 2, 'kcal/mol')}
  −TΔS2  = ${formatEstimateFixed(s2.negTdeltaS, 2, 'kcal/mol')}
`
    : ''
}
Model Comparison:
  Single-Site Wiseman: k=3  R^2=${fmtNum(itc.models.singleSite.rSquared, 4)}  AICc=${fmtNum(itc.models.singleSite.aicc, 2)}  BIC=${fmtNum(itc.models.singleSite.bic, 2)}
  Two Sets of Sites:   k=6  R^2=${fmtNum(itc.models.twoSite.rSquared, 4)}  AICc=${fmtNum(itc.models.twoSite.aicc, 2)}  BIC=${fmtNum(itc.models.twoSite.bic, 2)}
`;

  return { r, python, params };
}

function buildDsfCode(dsf: DsfResult): CodeExportBundle {
  const tRef = dsf.curves[0]?.tRef ?? 60;

  const r = `# PandaLab BindMap — Reproducible NanoDSF Boltzmann & Thermal-Shift Analysis (R)
# Dataset: ${dsf.name} | Conditions: ${dsf.curves.map((c) => c.label).join(', ')}

library(minpack.lm)
${dsf.titration ? 'library(drc)\n' : ''}
df <- read.csv("${dsf.name}", check.names = FALSE)
T_col <- df[[1]]
T_ref <- ${tRef.toFixed(2)}

# Two-state Boltzmann unfolding with sloped pre/post baselines (Santoro & Bolen 1988)
fit_boltzmann <- function(y) {
  dy <- c(diff(y) / diff(T_col), NA)
  tm0 <- T_col[which.max(dy)]
  fit <- nlsLM(
    y ~ ((yN + mN * (T_col - T_ref)) + (yU + mU * (T_col - T_ref)) * exp((T_col - Tm) / s)) /
        (1 + exp((T_col - Tm) / s)),
    start = list(Tm = tm0, s = 2.2, yN = min(y), mN = 0, yU = max(y), mU = 0)
  )
  est <- coef(fit)["Tm"]
  se  <- sqrt(vcov(fit)["Tm", "Tm"])
  tq  <- qt(0.975, df.residual(fit))
  c(Tm_Boltz = unname(est), SE = se, CI_low = est - tq * se, CI_high = est + tq * se, Tm_deriv = tm0)
}

res <- t(sapply(df[-1], fit_boltzmann))
print(round(res, 3))
${
  dsf.titration
    ? `
# Multi-concentration Tm vs [Ligand] thermal-shift fit
concs_uM <- c(${dsf.titration.points.map((pt) => pt.concUm).join(', ')})
tm_vals  <- res[, "Tm_Boltz"]
shift_fit <- nlsLM(
  tm_vals ~ Tm0 + dTmMax * concs_uM / (EC50 + concs_uM),
  start = list(Tm0 = ${dsf.titration.tm0.value.toFixed(2)}, dTmMax = ${dsf.titration.deltaTmMax.value.toFixed(2)}, EC50 = ${dsf.titration.ec50Um.value.toFixed(3)})
)
print(summary(shift_fit))
`
    : ''
}`;

  const python = `# PandaLab BindMap — Reproducible NanoDSF Boltzmann & Thermal-Shift Analysis (Python)
# Dataset: ${dsf.name}

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.signal import savgol_filter
from scipy.stats import t as student_t

df = pd.read_csv("${dsf.name}")
T = df.iloc[:, 0].to_numpy(float)
T_REF = ${tRef.toFixed(2)}

def boltzmann_sloped(temp, tm, s, yN, mN, yU, mU):
    fU = 1.0 / (1.0 + np.exp(-(temp - tm) / s))
    dt = temp - T_REF
    return (1.0 - fU) * (yN + mN * dt) + fU * (yU + mU * dt)

tm_list = []
for col in df.columns[1:]:
    y = df[col].to_numpy(float)
    dydt = savgol_filter(y, window_length=min(7, len(y) | 1), polyorder=2, deriv=1, delta=float(np.median(np.diff(T))))
    tm_deriv = float(T[np.argmax(dydt)])
    p0 = [tm_deriv, 2.2, float(y[:5].mean()), 0.0, float(y[-5:].mean()), 0.0]
    popt, pcov = curve_fit(boltzmann_sloped, T, y, p0=p0, maxfev=10000)
    se_tm = float(np.sqrt(pcov[0, 0]))
    tq = student_t.ppf(0.975, max(1, len(T) - 6))
    tm_list.append(popt[0])
    print(f"{col:14s} | Tm(Boltz) = {popt[0]:.2f} +/- {se_tm:.2f} °C (95% CI: {popt[0]-tq*se_tm:.2f}-{popt[0]+tq*se_tm:.2f}) | Tm(deriv) = {tm_deriv:.2f} °C")
${
  dsf.titration
    ? `
# Multi-concentration thermal-shift saturation curve
concs_uM = np.array([${dsf.titration.points.map((pt) => pt.concUm).join(', ')}], float)
tm_arr   = np.array(tm_list, float)
shift_p, shift_cov = curve_fit(lambda c, tm0, dtm, ec50: tm0 + dtm * c / (ec50 + c), concs_uM, tm_arr,
                               p0=[${dsf.titration.tm0.value.toFixed(2)}, ${dsf.titration.deltaTmMax.value.toFixed(2)}, ${dsf.titration.ec50Um.value.toFixed(3)}])
print(f"Thermal shift: ΔTm_max = {shift_p[1]:.2f} °C, apparent EC50_DSF = {shift_p[2]:.2f} µM")
`
    : ''
}`;

  const curveLines = dsf.curves
    .map(
      (c) =>
        `  ${c.label.padEnd(14)} Tm(Boltz) = ${formatEstimateFixed(c.tmBoltzmann, 2, '°C')} | Tm(1st-deriv) = ${c.tmDeriv.toFixed(2)} °C | R^2 = ${c.rSquared.toFixed(4)}`,
    )
    .join('\n');

  const params = `PandaLab BindMap — NanoDSF Thermal Unfolding Parameter Log (SI)
====================================================================
Dataset:          ${dsf.name}
Model:            Two-state Boltzmann sigmoid with sloped pre/post baselines (Santoro & Bolen 1988)
                  + 5-point Savitzky-Golay first derivative with parabolic peak interpolation
Uncertainty:      Asymptotic Jacobian covariance sigma^2*(J^T J)^-1, Student-t 95% CI

Primary Shift Summary:
  Tm (Apo, Boltz)     = ${formatEstimateFixed(dsf.tmApoEst, 2, '°C')}  (1st-deriv: ${dsf.tmApoDeriv.toFixed(2)} °C)
  Tm (+Ligand, Boltz) = ${formatEstimateFixed(dsf.tmLigEst, 2, '°C')}  (1st-deriv: ${dsf.tmLigDeriv.toFixed(2)} °C)
  ΔTm (Boltz)         = ${formatEstimateFixed(dsf.deltaTmEst, 2, '°C')}  (1st-deriv: ${dsf.deltaTmDeriv >= 0 ? '+' : ''}${dsf.deltaTmDeriv.toFixed(2)} °C)

Per-Condition Unfolding Fits:
${curveLines}
${
  dsf.titration
    ? `
Multi-Concentration Thermal-Shift Fit (Tm([L]) = Tm0 + ΔTm_max * [L] / (EC50_DSF + [L])):
  Tm0       = ${formatEstimateFixed(dsf.titration.tm0, 2, '°C')}
  ΔTm_max   = ${formatEstimateFixed(dsf.titration.deltaTmMax, 2, '°C')}
  EC50_DSF  = ${formatEstimateFixed(dsf.titration.ec50Um, 2, 'µM')} (apparent midpoint at Tm; not isothermal KD at 25 °C)
  R^2       = ${dsf.titration.rSquared.toFixed(4)}
`
    : ''
}`;

  return { r, python, params };
}

function buildDoseResponseCode(dr: DoseResponseResult): CodeExportBundle {
  const is5pl = dr.selectedModel === '5pl';
  const fctName = is5pl ? 'LL.5()' : 'LL.4()';

  const r = `# PandaLab BindMap — Reproducible ${dr.selectedModel.toUpperCase()} Dose-Response Analysis (R)
# Dataset: ${dr.name} | Compounds: ${dr.compounds.map((c) => c.compound).join(', ')}
# Packages: drc (log-logistic 4PL/5PL regression), minpack.lm

library(drc)

# Expected columns: compound, concentration (nM), response[, replicate]
df <- read.csv("${dr.name}")

for (comp in unique(df$compound)) {
  sub <- df[df$compound == comp, ]
  fit <- drm(response ~ concentration, data = sub, fct = ${fctName})
  cat("\\n===", comp, "(${dr.selectedModel.toUpperCase()}) ===\\n")
  print(summary(fit))
  # Exact delta-method IC50/EC50 with 95% confidence interval
  print(ED(fit, 50, interval = "delta", level = 0.95))
  print(confint(fit, level = 0.95))
  cat(sprintf("AIC = %.2f | BIC = %.2f\\n", AIC(fit), BIC(fit)))
}
`;

  const python = `# PandaLab BindMap — Reproducible ${dr.selectedModel.toUpperCase()} Dose-Response Analysis (Python)
# Dataset: ${dr.name}

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.stats import t as student_t

df = pd.read_csv("${dr.name}")

${
  is5pl
    ? `def model_5pl(c, ln_ic50, hill, bottom, top, ln_s):
    s = np.exp(ln_s)
    u = np.clip(hill * (np.log(np.maximum(c, 1e-12)) - ln_ic50), -50.0, 50.0)
    alpha = (2.0 ** (1.0 / s)) - 1.0
    return bottom + (top - bottom) * np.power(1.0 + alpha * np.exp(u), -s)`
    : `def model_4pl(c, ln_ic50, hill, bottom, top):
    u = np.clip(hill * (np.log(np.maximum(c, 1e-12)) - ln_ic50), -60.0, 60.0)
    return bottom + (top - bottom) / (1.0 + np.exp(u))`
}

for comp, grp in df.groupby("compound", sort=False):
    c = grp["concentration"].to_numpy(float)
    y = grp["response"].to_numpy(float)
    p0 = [np.log(np.median(c[c > 0])), 1.0, float(y.min()), float(y.max())${is5pl ? ', 0.0' : ''}]
    popt, pcov = curve_fit(${is5pl ? 'model_5pl' : 'model_4pl'}, c, y, p0=p0, maxfev=15000)
    dof = max(1, len(y) - len(popt))
    tq  = student_t.ppf(0.975, dof)
    se  = np.sqrt(np.diag(pcov))
    ic50 = np.exp(popt[0])
    ci_lo, ci_hi = np.exp(popt[0] - tq * se[0]), np.exp(popt[0] + tq * se[0])
    print(f"{comp:20s} | IC50 = {ic50:.2f} nM (95% CI: {ci_lo:.2f}-{ci_hi:.2f}) | Hill = {popt[1]:.2f} +/- {se[1]:.2f} | Bottom = {popt[2]:.1f} | Top = {popt[3]:.1f}")
`;

  const compRows = dr.compounds
    .map((c) => {
      const f = dr.selectedModel === '5pl' ? c.fit5pl : c.fit4pl;
      const potLbl = f.direction === 'inhibition' ? 'IC50' : 'EC50';
      const asymStr = f.asymmetry ? ` | s = ${formatEstimateFixed(f.asymmetry, 2)}` : '';
      return [
        `  ${c.compound} (${f.modelId.toUpperCase()}, recommended: ${c.recommendedModel.toUpperCase()}):`,
        `    ${potLbl}    = ${formatConcNm(f.ic50Nm.value)} ± ${formatConcNm(f.ic50Nm.se)} (95% CI: ${formatConcNm(f.ic50Nm.ci95[0])}–${formatConcNm(f.ic50Nm.ci95[1])})`,
        `    p${potLbl}   = ${formatEstimateFixed(f.pIc50, 2)}`,
        `    Hill    = ${formatEstimateFixed(f.hill, 2)}${asymStr}`,
        `    Top     = ${formatEstimateFixed(f.top, 1)} | Bottom = ${formatEstimateFixed(f.bottom, 1)}`,
        `    Fit QC  = R^2 ${fmtNum(f.rSquared, 4)} | AICc(4PL)=${fmtNum(c.fit4pl.aicc, 1)} vs AICc(5PL)=${fmtNum(c.fit5pl.aicc, 1)} | BIC(4PL)=${fmtNum(c.fit4pl.bic, 1)} vs BIC(5PL)=${fmtNum(c.fit5pl.bic, 1)}`,
      ].join('\n');
    })
    .join('\n\n');

  const params = `PandaLab BindMap — Dose-Response (${dr.selectedModel.toUpperCase()}) Parameter Log (SI)
====================================================================
Dataset:      ${dr.name}
Response:     ${dr.responseLabel}
Active model: ${is5pl ? '5-Parameter Richards Asymmetric Logistic (parameterized in true XC50)' : '4-Parameter Logistic (Hill-Langmuir)'}
Uncertainty:  Asymptotic Jacobian covariance sigma^2*(J^T J)^-1, Student-t 95% CI

Compound Fits:
${compRows}
`;

  return { r, python, params };
}

export function buildBindMapCodeExport(
  modality: BindModality,
  data: { spr: SprResult; itc: ItcResult; dsf: DsfResult; ic50: DoseResponseResult },
): CodeExportBundle {
  if (modality === 'spr') return buildSprCode(data.spr);
  if (modality === 'itc') return buildItcCode(data.itc);
  if (modality === 'dsf') return buildDsfCode(data.dsf);
  return buildDoseResponseCode(data.ic50);
}
