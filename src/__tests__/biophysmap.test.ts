import { describe, expect, it } from 'vitest';
import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { buildFigureConfig, DEFAULT_STYLE_OVERRIDES } from '../lib/journalPresets';
import { runNatureQCAudit } from '../lib/figureExporter';
import type { FigureLabelController } from '../components/shared/InlineFigureEditor';
import {
  CdFigureSvg,
  DlsFigureSvg,
  SecMalsFigureSvg,
} from '../modules/biophysmap/BiophysFigures';
import {
  lawsonHansonNnls,
  levenbergMarquardt,
  linearInterpolate,
  solveLeastSquaresQR,
  tikhonovNnls,
  weightedPolyFit,
} from '../modules/biophysmap/math';
import {
  analyzeCdData,
  chenYangHelixPercent,
  computeMreFactor,
  deconvolveCdNnls,
  evalBoltzmannMelt,
  evalCdBasisAt,
  fitCdThermalMelt,
  generateDemoCd,
  getCanonicalCdBasis,
  looksLikeCdMelt,
  mdegToMre,
  parseCdMelt,
  parseCdSpectrum,
} from '../modules/biophysmap/cdEngine';
import {
  analyzeDlsData,
  computeScatteringVector,
  convertIntensityToVolumeNumber,
  diameterFromDiffusion,
  fitIso22412Cumulants,
  generateDemoDls,
  parseDlsCsv,
  stokesEinsteinDiffusion,
  waterViscosityMpaS,
} from '../modules/biophysmap/dlsEngine';
import {
  analyzeSecMals,
  autoDetectSecPeaks,
  computeOpticalConstantKStar,
  generateDemoSecMals,
  parseSecMalsCsv,
} from '../modules/biophysmap/secmalsEngine';
import {
  buildCdCodeExport,
  buildDlsCodeExport,
  buildSecMalsCodeExport,
} from '../modules/biophysmap/codegen';

describe('BiophysMap Numerical Primitives (math.ts)', () => {
  it('solves overdetermined linear systems accurately via Householder QR', () => {
    // Exact line y = 2.5 + 1.5 x
    const A = [
      [1, 0],
      [1, 1],
      [1, 2],
      [1, 3],
      [1, 4],
    ];
    const b = [2.5, 4.0, 5.5, 7.0, 8.5];
    const x = solveLeastSquaresQR(A, b);
    expect(x[0]).toBeCloseTo(2.5, 8);
    expect(x[1]).toBeCloseTo(1.5, 8);
  });

  it('enforces exact KKT non-negativity in Lawson–Hanson NNLS', () => {
    // True unconstrained solution is [2, -1, 3], so NNLS must clamp index 1 to 0
    const A = [
      [1, 0, 0],
      [0, 1, 0],
      [0, 0, 1],
      [1, 1, 0],
    ];
    const b = [2, -1, 3, 1];
    const sol = lawsonHansonNnls(A, b);
    expect(sol.x[0]).toBeGreaterThan(0);
    expect(sol.x[1]).toBe(0);
    expect(sol.x[2]).toBeCloseTo(3, 6);
    expect(sol.x.every((v) => v >= 0)).toBe(true);

    // Non-negative ground truth exact recovery
    const M = [
      [2, 1, 0.5],
      [0.5, 3, 1],
      [1, 0.2, 4],
      [3, 1.5, 0.5],
    ];
    const truth = [0.6, 0.25, 0.15];
    const y = M.map((r) => r[0] * truth[0] + r[1] * truth[1] + r[2] * truth[2]);
    const rec = lawsonHansonNnls(M, y);
    expect(rec.x[0]).toBeCloseTo(0.6, 6);
    expect(rec.x[1]).toBeCloseTo(0.25, 6);
    expect(rec.x[2]).toBeCloseTo(0.15, 6);
    expect(rec.residualNorm).toBeLessThan(1e-8);
  });

  it('smooths solutions via Tikhonov-regularized NNLS while keeping non-negativity', () => {
    const n = 20;
    const K = Array.from({ length: n }, (_, i) =>
      Array.from({ length: n }, (_, j) => Math.exp(-Math.abs(i - j) * 0.5)),
    );
    const y = Array.from({ length: n }, (_, i) => (i === 10 ? 1.0 : 0.05));
    const unreg = tikhonovNnls(K, y, 0, 2);
    const smooth = tikhonovNnls(K, y, 0.5, 2);

    expect(smooth.x.every((v) => v >= 0)).toBe(true);
    const roughness = (v: number[]) =>
      v.slice(0, -2).reduce((acc, _, i) => acc + (v[i] - 2 * v[i + 1] + v[i + 2]) ** 2, 0);
    expect(roughness(smooth.x)).toBeLessThan(roughness(unreg.x));
  });

  it('recovers microsecond-scale quadratic coefficients via scaled weightedPolyFit', () => {
    const taus = Array.from({ length: 25 }, (_, i) => (i + 1) * 2e-6); // 2 to 50 us
    const c0 = -0.07;
    const c1 = -3.2e4;
    const c2 = 1.8e8;
    const y = taus.map((t) => c0 + c1 * t + c2 * t * t);
    const w = taus.map((t) => Math.exp(-6.4e4 * t));
    const fit = weightedPolyFit(taus, y, w, 2);
    expect(fit.coeffs[0]).toBeCloseTo(c0, 6);
    expect(fit.coeffs[1] / c1).toBeCloseTo(1, 5);
    expect(fit.coeffs[2] / c2).toBeCloseTo(1, 4);
    expect(fit.rSquared).toBeGreaterThan(0.99999);
  });

  it('converges accurately via bounded Levenberg–Marquardt and interpolates linearly', () => {
    const xs = Array.from({ length: 30 }, (_, i) => 20 + i * 2.5);
    const truth = [-25000, -3000, 62.5, 3.1];
    const ys = xs.map((x) => evalBoltzmannMelt(x, truth));
    const fit = levenbergMarquardt(evalBoltzmannMelt, xs, ys, [-22000, -5000, 55, 5], {
      lower: [-Infinity, -Infinity, 10, 0.2],
      upper: [Infinity, Infinity, 100, 25],
    });
    expect(fit.params[2]).toBeCloseTo(62.5, 3);
    expect(fit.params[3]).toBeCloseTo(3.1, 3);
    expect(linearInterpolate([10, 20, 30], [100, 200, 400], 25)).toBeCloseTo(300, 6);
    expect(linearInterpolate([10, 20], [100, 200], 5)).toBe(100);
  });
});

describe('BiophysMap Circular Dichroism (CD) Engine', () => {
  it('converts mdeg to Mean Residue Ellipticity [theta]_MRW accurately for mg/mL and uM', () => {
    // Greenfield (2006) textbook check: 0.2 mg/mL, MRW 110 Da, 1 mm cell, -45.4545 mdeg => -25,000 deg cm^2 dmol^-1
    const factorMg = computeMreFactor({
      concValue: 0.2,
      concUnit: 'mg_mL',
      pathLengthMm: 1.0,
      mrwDa: 110,
      nResidues: 150,
    });
    expect(factorMg).toBeCloseTo(550, 6);
    expect(mdegToMre([-45.454545], { concValue: 0.2, concUnit: 'mg_mL', pathLengthMm: 1.0, mrwDa: 110, nResidues: 150 })[0]).toBeCloseTo(-25000, 0);

    // Equivalent molar check: 0.2 mg/mL of 16,500 Da (150 * 110) = 12.1212 uM, 150 residues
    const factorUm = computeMreFactor({
      concValue: 200 / 16.5, // 12.1212 uM
      concUnit: 'uM',
      pathLengthMm: 1.0,
      mrwDa: 110,
      nResidues: 150,
    });
    expect(factorUm).toBeCloseTo(550, 4);
  });

  it('computes exact Chen, Yang & Martinez (1972) alpha-helix percentage', () => {
    expect(chenYangHelixPercent(-32640)).toBeCloseTo(100, 2);
    expect(chenYangHelixPercent(-2340)).toBeCloseTo(0, 2);
    expect(chenYangHelixPercent(-17490)).toBeCloseTo(50, 2);
    expect(chenYangHelixPercent(5000)).toBe(0);
    expect(chenYangHelixPercent(-50000)).toBe(100);
  });

  it('deconvolves synthetic 4-state CD spectra via Lawson–Hanson NNLS and respects HT cutoff masking', () => {
    const basis = getCanonicalCdBasis();
    expect(basis.wavelengthNm[0]).toBe(190);
    expect(basis.wavelengthNm[basis.wavelengthNm.length - 1]).toBe(250);
    expect(evalCdBasisAt(222).alpha).toBeLessThan(-30000);
    expect(evalCdBasisAt(217.5).beta).toBeLessThan(-15000);

    // Construct exact 55% alpha, 20% beta, 10% turn, 15% coil spectrum + corrupt 190-194 nm where HT > 600 V
    const wls = basis.wavelengthNm;
    const mre = wls.map((lam) => {
      const b = evalCdBasisAt(lam);
      const clean = 0.55 * b.alpha + 0.20 * b.beta + 0.10 * b.turn + 0.15 * b.coil;
      return lam < 195 ? clean + 40000 : clean; // severe low-UV HT artifact
    });
    const ht = wls.map((lam) => (lam < 195 ? 720 : 320));

    const masked = deconvolveCdNnls(wls, mre, ht, 600, true);
    expect(masked.alphaPct).toBeCloseTo(55, 1);
    expect(masked.betaPct).toBeCloseTo(20, 1);
    expect(masked.turnPct).toBeCloseTo(10, 1);
    expect(masked.coilPct).toBeCloseTo(15, 1);
    expect(masked.weightSum).toBeCloseTo(1.0, 2);
    expect(masked.nrmsd).toBeLessThan(0.001);
    expect(masked.fitRangeNm[0]).toBe(195);
  });

  it('fits two-state Boltzmann thermal melt with accurate Tm and enclosing 95% CI', () => {
    const trueTm = 66.2;
    const temps = Array.from({ length: 36 }, (_, i) => 20 + i * 2);
    const mre = temps.map((t, i) => evalBoltzmannMelt(t, [-24000, -3500, trueTm, 2.8]) + ((i % 2 ? 1 : -1) * 180));
    const fit = fitCdThermalMelt(temps, mre, 'test_melt');
    expect(fit.tmC).toBeCloseTo(trueTm, 1);
    expect(fit.tmSe).toBeGreaterThan(0);
    expect(fit.tmCi95[0]).toBeLessThan(trueTm);
    expect(fit.tmCi95[1]).toBeGreaterThan(trueTm);
    expect(fit.rSquared).toBeGreaterThan(0.99);
    expect(fit.deltaHvHKcalMol).toBeGreaterThan(50);
  });

  it('parses Jasco XYDATA, Chirascan multi-section, and thermal melt text files', () => {
    const jasco = [
      'TITLE       BSA_PBS',
      'DATA TYPE   CD SPECTRUM',
      'ORIGIN      JASCO',
      'YUNITS      CD [mdeg]',
      'Y2UNITS     HT [V]',
      'XYDATA',
      '250.0  -0.1  220',
      '230.0  -18.5 240',
      '222.0  -38.2 260',
      '208.0  -35.4 330',
      '195.0  42.0  580',
      '190.0  51.0  690',
    ].join('\n');
    const parsedJasco = parseCdSpectrum(jasco, 'bsa.txt');
    expect(parsedJasco.sourceFormat).toBe('jasco');
    expect(parsedJasco.name).toBe('BSA_PBS');
    expect(parsedJasco.wavelengthNm[0]).toBe(190); // sorted ascending
    expect(parsedJasco.htV![0]).toBe(690);

    const chirascan = [
      'Pro-Data Converter, Chirascan',
      'CircularDichroism',
      'Wavelength,0',
      '195,28.5',
      '208,-22.1',
      '215,-19.8',
      '222,-24.0',
      '240,-1.2',
      'HV',
      'Wavelength,0',
      '195,540',
      '208,350',
      '215,310',
      '222,285',
      '240,230',
    ].join('\n');
    const parsedChira = parseCdSpectrum(chirascan, 'chira.csv');
    expect(parsedChira.sourceFormat).toBe('chirascan');
    expect(parsedChira.wavelengthNm.length).toBe(5);
    expect(parsedChira.htV![0]).toBe(540);

    const meltCsv = 'temp_C,cd_mdeg\n20,-32.0\n30,-31.8\n40,-31.2\n50,-28.5\n60,-18.0\n70,-7.5\n80,-5.2\n90,-5.0';
    expect(looksLikeCdMelt(meltCsv)).toBe(true);
    const parsedMelt = parseCdMelt(meltCsv, 'melt.csv');
    expect(parsedMelt.tempC.length).toBe(8);
    expect(parsedMelt.isAlreadyMre).toBe(false);
  });

  it('runs full simulated CD demo pipeline with buffer subtraction and HT cutoff detection', () => {
    const demo = generateDemoCd('myoglobin');
    const res = analyzeCdData(demo.spectrum, demo.buffer, demo.melt, demo.defaultParams);
    expect(res.isSimulated).toBe(true);
    expect(res.bufferApplied).toBe(true);
    expect(res.htCutoffNm).not.toBeNull();
    expect(res.secondary.alphaPct).toBeGreaterThan(65);
    expect(res.secondary.chenYangHelixPct).toBeGreaterThan(60);
    expect(res.secondary.nrmsd).toBeLessThan(0.08);
    expect(res.melt.tmC).toBeCloseTo(68.4, 0);
  });
});

describe('BiophysMap Dynamic Light Scattering (DLS) Engine', () => {
  it('computes accurate water viscosity, scattering vector q, and Stokes–Einstein conversions', () => {
    expect(waterViscosityMpaS(25)).toBeCloseTo(0.890, 2);
    expect(waterViscosityMpaS(20)).toBeCloseTo(1.002, 2);
    const q = computeScatteringVector(1.33, 632.8, 173);
    expect(q).toBeCloseTo(2.636e7, -5); // ~2.636e7 m^-1

    const D = stokesEinsteinDiffusion(10, 25, 0.89);
    expect(D).toBeCloseTo(4.907e-11, 13);
    expect(diameterFromDiffusion(D, 25, 0.89)).toBeCloseTo(10.0, 5);
  });

  it('recovers monodisperse Z-average diameter and low PDI via ISO 22412 cumulants', () => {
    const params = {
      tempC: 25,
      viscosityMpaS: 0.89,
      refractiveIndex: 1.33,
      wavelengthNm: 632.8,
      angleDeg: 173,
      cumulantCutoff: 0.1,
      regAlpha: 0.03,
    };
    const q = computeScatteringVector(params.refractiveIndex, params.wavelengthNm, params.angleDeg);
    const gamma = stokesEinsteinDiffusion(24.0, params.tempC, params.viscosityMpaS) * q * q;
    const delayUs = Array.from({ length: 65 }, (_, i) => Math.pow(10, -0.2 + (i / 64) * 4.5));
    const g2Minus1 = delayUs.map((tUs) => 0.88 * Math.exp(-2 * gamma * tUs * 1e-6));

    const cum = fitIso22412Cumulants(delayUs, g2Minus1, params);
    expect(cum.zAvgNm).toBeCloseTo(24.0, 1);
    expect(cum.pdi).toBeLessThan(0.01);
    expect(cum.interceptBeta).toBeCloseTo(0.88, 2);
    expect(cum.rSquared).toBeGreaterThan(0.999);
  });

  it('resolves bimodal monomer + aggregate via CONTIN-style Tikhonov NNLS and Rayleigh–Gans conversion', () => {
    const demo = generateDemoDls('bimodal_agg');
    const res = analyzeDlsData(demo.raw, demo.defaultParams);
    expect(res.isSimulated).toBe(true);
    expect(res.cumulants.pdi).toBeGreaterThan(0.15);
    expect(res.nnlsRSquared).toBeGreaterThan(0.99);
    expect(res.peaks.length).toBeGreaterThanOrEqual(2);

    // Direct Rayleigh-Gans volume/number conversion verification
    const conv = convertIntensityToVolumeNumber([10, 100], [50, 50]);
    expect(conv.volumePct[0]).toBeGreaterThan(99.5); // 1000x ratio
    expect(conv.numberPct[0]).toBeGreaterThan(99.99); // 1e6x ratio
  });

  it('parses g2(tau) raw vs g2-1 correlograms and precomputed size-distribution tables', () => {
    // Raw g2(tau) with tail near 1.0 and ms lag column
    const rawG2Csv = 'delay_ms,g2\n0.001,1.85\n0.005,1.72\n0.01,1.58\n0.02,1.38\n0.05,1.12\n0.1,1.02\n0.5,1.00\n1.0,1.00';
    const parsedG2 = parseDlsCsv(rawG2Csv, 'raw_g2.csv');
    expect(parsedG2.inputMode).toBe('correlogram');
    expect(parsedG2.delayUs![0]).toBeCloseTo(1.0, 3); // 0.001 ms = 1 us
    expect(parsedG2.g2Minus1![0]).toBeCloseTo(0.85, 3);

    // Precomputed size distribution CSV
    const distCsv = 'diameter_nm,intensity_pct\n5,2\n8,18\n10,55\n12,20\n16,5\n50,0';
    const parsedDist = parseDlsCsv(distCsv, 'zetasizer_dist.csv');
    expect(parsedDist.inputMode).toBe('size_distribution');
    const analyzed = analyzeDlsData(parsedDist, generateDemoDls('monodisperse_mab').defaultParams);
    expect(analyzed.cumulants.zAvgNm).toBeGreaterThan(8);
    expect(analyzed.cumulants.zAvgNm).toBeLessThan(12);
  });
});

describe('BiophysMap SEC-MALS Engine', () => {
  it('computes exact Wyatt optical constant K* for proteins at 658 nm', () => {
    const kStar = computeOpticalConstantKStar(1.331, 0.185, 658);
    expect(kStar).toBeCloseTo(2.12e-7, 9);
  });

  it('recovers Mw, Mn, and dispersity across selectable peaks in both dRI and UV modes', () => {
    const demo = generateDemoSecMals('bsa_oligomer');
    const resRi = analyzeSecMals(demo.raw, demo.defaultParams, demo.raw.suggestedPeaks);
    expect(resRi.isSimulated).toBe(true);
    expect(resRi.peaks.length).toBe(3);

    const monomer = resRi.peaks.find((p) => p.label === 'Monomer')!;
    const dimer = resRi.peaks.find((p) => p.label === 'Dimer')!;
    const trimer = resRi.peaks.find((p) => p.label === 'Trimer')!;

    expect(monomer.mwKda).toBeCloseTo(66.43, 0);
    expect(monomer.dispersity).toBeGreaterThanOrEqual(1.0);
    expect(monomer.dispersity).toBeLessThan(1.02);
    // Slight trailing trimer overlap shifts BSA dimer Mw slightly above 132.9 kDa
    expect(dimer.mwKda).toBeGreaterThan(131.0);
    expect(dimer.mwKda).toBeLessThan(135.0);
    expect(trimer.mwKda).toBeGreaterThan(185);
    expect(trimer.mwKda).toBeLessThan(215);

    // Exact noiseless Zimm + A2 verification
    const kStar = computeOpticalConstantKStar(1.331, 0.185, 658);
    const trueMwDa = 150000;
    const a2 = 1e-4;
    const vols = Array.from({ length: 41 }, (_, i) => 10 + i * 0.1);
    const riSig = vols.map((v) => {
      const cGmL = 5e-4 * Math.exp(-0.5 * ((v - 12) / 0.3) ** 2);
      return (cGmL * 0.185) / 1e-4;
    });
    const lsSig = vols.map((v) => {
      const cGmL = 5e-4 * Math.exp(-0.5 * ((v - 12) / 0.3) ** 2);
      const R = (kStar * cGmL) / (1 / trueMwDa + 2 * a2 * cGmL);
      return R / 5e-5;
    });
    const exactRes = analyzeSecMals(
      { name: 'exact', isSimulated: false, volumeMl: vols, lsSignal: lsSig, riSignal: riSig, uvSignal: null, suggestedPeaks: [] },
      { ...demo.defaultParams, secondVirialA2: a2, subtractBaseline: false },
      [{ id: 'p1', label: 'Exact', startMl: 11.2, endMl: 12.8 }],
    );
    expect(exactRes.peaks[0].mwKda).toBeCloseTo(150.0, 2);
    expect(exactRes.peaks[0].mnKda).toBeCloseTo(150.0, 2);
    expect(exactRes.peaks[0].dispersity).toBeCloseTo(1.0, 4);

    // Switch concentration source to UV 280 nm — should recover consistent monomer Mw!
    const resUv = analyzeSecMals(
      demo.raw,
      { ...demo.defaultParams, concSource: 'uv' },
      demo.raw.suggestedPeaks,
    );
    expect(resUv.concSourceUsed).toBe('uv');
    const monomerUv = resUv.peaks.find((p) => p.label === 'Monomer')!;
    expect(monomerUv.mwKda).toBeCloseTo(66.43, 0);
  });

  it('parses uploaded SEC-MALS CSV and auto-detects peaks', () => {
    const demo = generateDemoSecMals('heterodimer_complex');
    const csvLines = ['volume_mL,ls_signal,ri_signal,uv_signal'];
    for (let i = 0; i < demo.raw.volumeMl.length; i++) {
      csvLines.push(
        `${demo.raw.volumeMl[i]},${demo.raw.lsSignal[i]},${demo.raw.riSignal[i]},${demo.raw.uvSignal![i]}`,
      );
    }
    const parsed = parseSecMalsCsv(csvLines.join('\n'), 'complex.csv');
    expect(parsed.isSimulated).toBe(false);
    expect(parsed.uvSignal).not.toBeNull();
    const detected = autoDetectSecPeaks(parsed.volumeMl, parsed.riSignal);
    expect(detected.length).toBe(2);
    const analyzed = analyzeSecMals(parsed, demo.defaultParams, detected);
    expect(analyzed.peaks[0].mwKda).toBeCloseTo(96.2, 0);
    expect(analyzed.peaks[1].mwKda).toBeCloseTo(41.8, 0);
  });
});

describe('BiophysMap Reproducible Code Export (codegen.ts)', () => {
  it('generates executable Python, R, and SI parameter logs for all 3 modalities', () => {
    const cdDemo = generateDemoCd('myoglobin');
    const cdRes = analyzeCdData(cdDemo.spectrum, cdDemo.buffer, cdDemo.melt, cdDemo.defaultParams);
    const cdCode = buildCdCodeExport(cdRes, cdDemo.defaultParams);
    expect(cdCode.python).toContain('scipy.optimize');
    expect(cdCode.python).toContain('nnls');
    expect(cdCode.r).toContain('library(nnls)');
    expect(cdCode.params).toContain('Chen–Yang');

    const dlsDemo = generateDemoDls('monodisperse_mab');
    const dlsRes = analyzeDlsData(dlsDemo.raw, dlsDemo.defaultParams);
    const dlsCode = buildDlsCodeExport(dlsRes, dlsDemo.defaultParams);
    expect(dlsCode.python).toContain('ISO 22412');
    expect(dlsCode.python).toContain('nnls');
    expect(dlsCode.r).toContain('library(nnls)');
    expect(dlsCode.params).toContain('Rayleigh–Gans');

    const secDemo = generateDemoSecMals('bsa_oligomer');
    const secRes = analyzeSecMals(secDemo.raw, secDemo.defaultParams, secDemo.raw.suggestedPeaks);
    const secCode = buildSecMalsCodeExport(secRes, secDemo.defaultParams, secDemo.raw.suggestedPeaks);
    expect(secCode.python).toContain('K_STAR');
    expect(secCode.r).toContain('K_star');
    expect(secCode.params).toContain('Zimm');
  });
});

describe('BiophysMap Publication SVG Figures & Nature QC Audit', () => {
  const stubLabels: FigureLabelController = {
    overrides: {},
    offsets: {},
    activeEdit: null,
    get: (_k, fb) => fb,
    set: () => {},
    setOffset: () => {},
    startEdit: () => {},
    closeEdit: () => {},
    resetAll: () => {},
    hasCustom: false,
    bindSvgText: () => ({
      onClick: () => {},
      onPointerDown: () => {},
      dx: undefined,
      dy: undefined,
      style: {},
      className: 'wet-editable-svg-text',
    }),
  };

  function parseRenderedSvg(el: React.ReactElement): SVGSVGElement {
    const markup = renderToStaticMarkup(el);
    const container = document.createElement('div');
    container.innerHTML = markup;
    const svg = container.querySelector('svg');
    if (!svg) throw new Error('Expected <svg> element');
    return svg;
  }

  it('passes 6/6 Nature QC checks for CD, DLS, and SEC-MALS plates and honors config.heightScale', () => {
    const cfgDefault = buildFigureConfig({ ...DEFAULT_STYLE_OVERRIDES, journalId: 'nature', column: 'double', heightScale: 1.0 });
    const cfgTall = buildFigureConfig({ ...DEFAULT_STYLE_OVERRIDES, journalId: 'nature', column: 'double', heightScale: 1.35 });
    const cfgSingle = buildFigureConfig({ ...DEFAULT_STYLE_OVERRIDES, journalId: 'nature', column: 'single', heightScale: 1.0 });
    const dummyRef = { current: null } as React.RefObject<SVGSVGElement | null>;

    const cdDemo = generateDemoCd('igg_beta');
    const cdRes = analyzeCdData(cdDemo.spectrum, cdDemo.buffer, cdDemo.melt, cdDemo.defaultParams);
    const cdSvg = parseRenderedSvg(React.createElement(CdFigureSvg, { svgRef: dummyRef, config: cfgDefault, labels: stubLabels, cd: cdRes }));
    const cdTallSvg = parseRenderedSvg(React.createElement(CdFigureSvg, { svgRef: dummyRef, config: cfgTall, labels: stubLabels, cd: cdRes }));
    const cdSingleSvg = parseRenderedSvg(React.createElement(CdFigureSvg, { svgRef: dummyRef, config: cfgSingle, labels: stubLabels, cd: cdRes }));

    expect(runNatureQCAudit(cdSvg, cfgDefault).passedAll).toBe(true);
    expect(runNatureQCAudit(cdSingleSvg, cfgSingle).passedAll).toBe(true);
    const cdH1 = Number(cdSvg.getAttribute('viewBox')!.split(' ')[3]);
    const cdH2 = Number(cdTallSvg.getAttribute('viewBox')!.split(' ')[3]);
    expect(cdH2).toBeGreaterThan(cdH1);

    const dlsDemo = generateDemoDls('lnp_vesicle');
    const dlsRes = analyzeDlsData(dlsDemo.raw, dlsDemo.defaultParams);
    const dlsSvg = parseRenderedSvg(React.createElement(DlsFigureSvg, { svgRef: dummyRef, config: cfgDefault, labels: stubLabels, dls: dlsRes, distMode: 'overlay' }));
    const dlsTallSvg = parseRenderedSvg(React.createElement(DlsFigureSvg, { svgRef: dummyRef, config: cfgTall, labels: stubLabels, dls: dlsRes, distMode: 'overlay' }));
    expect(runNatureQCAudit(dlsSvg, cfgDefault).passedAll).toBe(true);
    expect(Number(dlsTallSvg.getAttribute('viewBox')!.split(' ')[3])).toBeGreaterThan(Number(dlsSvg.getAttribute('viewBox')!.split(' ')[3]));

    const secDemo = generateDemoSecMals('mab_agg');
    const secRes = analyzeSecMals(secDemo.raw, secDemo.defaultParams, secDemo.raw.suggestedPeaks);
    const secSvg = parseRenderedSvg(React.createElement(SecMalsFigureSvg, { svgRef: dummyRef, config: cfgDefault, labels: stubLabels, sec: secRes, showUvOverlay: true }));
    const secTallSvg = parseRenderedSvg(React.createElement(SecMalsFigureSvg, { svgRef: dummyRef, config: cfgTall, labels: stubLabels, sec: secRes, showUvOverlay: true }));
    expect(runNatureQCAudit(secSvg, cfgDefault).passedAll).toBe(true);
    expect(Number(secTallSvg.getAttribute('viewBox')!.split(' ')[3])).toBeGreaterThan(Number(secSvg.getAttribute('viewBox')!.split(' ')[3]));
  });
});
