/**
 * BindMap Engine — Unified Facade & Instrument CSV/TSV/TXT Parser
 * Re-exports all biophysical engines:
 *  - Optimizer, `nonlinearParamUncertainty` error propagation, AIC/AICc/BIC (`./optimizer`)
 *  - SPR / BLI 4-model global ODE kinetics & model comparison (`./sprModels`)
 *  - ITC single-site Wiseman, two-sets-of-sites, & raw power peak integration (`./itcEngine`)
 *  - NanoDSF two-state Boltzmann sigmoid + 1st derivative + multi-conc shift (`./dsfEngine`)
 *  - Dose-Response 4PL & 5PL Richards nonlinear regression (`./doseResponseEngine`)
 */

export * from './optimizer';
export * from './sprModels';
export * from './itcEngine';
export * from './dsfEngine';
export * from './doseResponseEngine';

import { fitSprGlobal, SprModelId, SprResult } from './sprModels';
import {
  DEFAULT_ITC_PARAMS,
  fitItcData,
  fitItcFromRawThermogram,
  ItcExperimentParams,
  ItcModelId,
  ItcResult,
} from './itcEngine';
import { analyzeDsfSeries, DsfCurveInput, DsfResult } from './dsfEngine';
import {
  DoseResponseModelId,
  DoseResponseResult,
  parseDoseResponseCsv,
} from './doseResponseEngine';

export type BindModality = 'spr' | 'itc' | 'dsf' | 'ic50';

export interface ParseBindingOptions {
  sprModel?: SprModelId;
  itcParams?: ItcExperimentParams;
  itcModel?: ItcModelId;
  doseModel?: DoseResponseModelId;
}

/** Extract concentration in µM from a NanoDSF column header, or null if not parseable */
function parseDsfHeaderConcUm(header: string, colIndex: number): number | null {
  const h = header.trim();
  if (/^(apo|buffer|dmso|vehicle|ctrl|control|0\s*(nm|um|µm|mm)?)$/i.test(h)) return 0;
  if (/\bapo\b/i.test(h) && !/[1-9]/.test(h)) return 0;
  const m = h.match(/([\d.]+)\s*(pM|nM|uM|µM|mM)/i);
  if (m) {
    const val = parseFloat(m[1]);
    if (!Number.isFinite(val)) return null;
    const u = m[2].toLowerCase();
    if (u === 'pm') return val * 1e-6;
    if (u === 'nm') return val * 1e-3;
    if (u === 'um' || u === 'µm') return val;
    if (u === 'mm') return val * 1e3;
  }
  // If header is purely a number (e.g. "0", "2.5", "10") assume µM
  if (/^[\d.]+$/.test(h)) {
    const v = parseFloat(h);
    return Number.isFinite(v) ? v : null;
  }
  return colIndex === 0 ? 0 : null;
}

/**
 * Parse uploaded CSV/TSV/TXT for SPR/BLI, ITC (raw power OR integrated isotherm),
 * NanoDSF (2-curve OR multi-concentration titration), or Dose-Response (4PL/5PL).
 */
export function parseBindingCsv(
  text: string,
  filename: string,
  modality: BindModality,
  options?: ParseBindingOptions,
): { spr?: SprResult; itc?: ItcResult; dsf?: DsfResult; ic50?: DoseResponseResult } {
  if (modality === 'ic50') {
    return {
      ic50: parseDoseResponseCsv(text, filename, options?.doseModel ?? '4pl'),
    };
  }

  const lines = text
    .trim()
    .split(/\r?\n/)
    .filter((l) => l.trim() && !l.trim().startsWith('#'));
  if (lines.length < 5) throw new Error('Uploaded file has fewer than 5 data rows.');
  const sep = lines[0].includes('\t') ? '\t' : ',';
  const headers = lines[0].split(sep).map((h) => h.trim().replace(/^"|"$/g, ''));
  const cols: number[][] = headers.map(() => []);

  for (let i = 1; i < lines.length; i++) {
    const cells = lines[i].split(sep);
    if (cells.length < 2) continue;
    const x = parseFloat(cells[0]);
    if (!Number.isFinite(x)) continue;
    for (let c = 0; c < headers.length; c++) {
      const v = parseFloat(cells[c]);
      cols[c].push(Number.isFinite(v) ? v : 0);
    }
  }

  if (cols[0].length < 4) {
    throw new Error('Uploaded file has fewer than 4 numeric rows.');
  }

  if (modality === 'dsf') {
    if (cols.length < 2) {
      throw new Error('NanoDSF CSV needs Temp_C and at least one F350/F330 column.');
    }
    const temps = cols[0];
    const inputs: DsfCurveInput[] = [];
    if (cols.length === 2) {
      inputs.push({ label: headers[1] || 'Apo', concUm: parseDsfHeaderConcUm(headers[1] || 'Apo', 0), ratio: cols[1] });
      inputs.push({ label: headers[1] || 'Apo', concUm: null, ratio: [...cols[1]] });
    } else {
      for (let c = 1; c < headers.length; c++) {
        const lbl = headers[c] || (c === 1 ? 'Apo' : `Cond ${c}`);
        inputs.push({
          label: lbl,
          concUm: parseDsfHeaderConcUm(lbl, c - 1),
          ratio: cols[c],
        });
      }
    }
    return { dsf: analyzeDsfSeries(filename, temps, inputs) };
  }

  if (modality === 'itc') {
    const itcParams = options?.itcParams ?? DEFAULT_ITC_PARAMS;
    const h0 = (headers[0] || '').toLowerCase();
    const h1 = (headers[1] || '').toLowerCase();
    const xMax = Math.max(...cols[0]);
    const isRawPowerHeader =
      /time|min|sec/.test(h0) || /power|dp|ucal|µcal|uw|µw|rate|signal/.test(h1);
    const isRawPowerShape = cols[0].length >= 60 && xMax > 10;

    if (isRawPowerHeader || isRawPowerShape) {
      // Raw differential power thermogram -> integrate peaks directly
      const isSeconds = /\(s\)|_s\b|\bsec/.test(h0) || (!/min/.test(h0) && xMax > 240);
      const timeMin = isSeconds ? cols[0].map((t) => t / 60) : cols[0];
      const isMicroWatt = /uw|µw|microwatt/.test(h1);
      // 1 µcal/s = 4.184 µW
      const powerUcal = isMicroWatt ? cols[1].map((p) => p / 4.184) : cols[1];
      return {
        itc: fitItcFromRawThermogram(filename, timeMin, powerUcal, itcParams, options?.itcModel),
      };
    }

    // Integrated isotherm CSV (MolarRatio, Heat_kcal_mol)
    return {
      itc: fitItcData(filename, cols[0], cols[1], itcParams, {
        selectedModel: options?.itcModel,
        sourceMode: 'isotherm',
        rawPowerIsSchematic: true,
      }),
    };
  }

  // SPR / BLI multi-concentration columns
  const times = cols[0];
  const rawTraces = headers.slice(1).map((h, idx) => {
    const m = h.match(/([\d.]+)\s*(pM|nM|uM|µM|mM)?/i);
    let concNm = m ? parseFloat(m[1]) : Math.pow(2, idx) * 2.5;
    const u = (m?.[2] || 'nM').toLowerCase();
    if (u === 'pm') concNm /= 1000;
    else if (u === 'um' || u === 'µm') concNm *= 1000;
    else if (u === 'mm') concNm *= 1e6;
    return { concNm, times, responses: cols[idx + 1] };
  });

  // Detect BLI nm unit if header mentions nm shift
  const isBli = /bli|octet|shift.*nm/i.test(filename) || headers.some((h) => /shift/i.test(h));
  const unit: 'RU' | 'nm' = isBli ? 'nm' : 'RU';

  // Estimate dissociation inflection at peak of highest concentration trace
  const topResp = rawTraces[rawTraces.length - 1]?.responses || [];
  let peakIdx = Math.floor(times.length * 0.45);
  let maxV = -Infinity;
  for (let i = 0; i < topResp.length; i++) {
    if (topResp[i] > maxV) {
      maxV = topResp[i];
      peakIdx = i;
    }
  }
  const dissocTime = times[peakIdx] || times[times.length - 1] * 0.45;
  return {
    spr: fitSprGlobal(filename, unit, dissocTime, rawTraces, options?.sprModel),
  };
}
