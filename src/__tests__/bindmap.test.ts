import { describe, expect, it } from 'vitest';
import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { buildFigureConfig, DEFAULT_STYLE_OVERRIDES } from '../lib/journalPresets';
import { runNatureQCAudit } from '../lib/figureExporter';
import { setProjectSlice } from '../lib/projectStore';
import { BindMapStudio } from '../modules/bindmap/BindMapStudio';
import {
  akaikeWeights,
  analyzeDsfSeries,
  computeModelCriteria,
  computeSmoothDerivative,
  DEFAULT_ITC_PARAMS,
  eval4PL,
  eval5PL,
  evalBivalentTrace,
  evalDoseFit,
  evalDsfBoltzmann,
  evalHeterogeneousTrace,
  evalItcSingleSite,
  evalItcTwoSite,
  evalLangmuir1to1,
  evalMassTransportTrace,
  evalWiseman,
  fitCompoundDoseResponse,
  fitDoseResponseDataset,
  fitDsfCurve,
  fitDsfTitration,
  fitItcData,
  fitItcFromRawThermogram,
  fitNonlinearLeastSquares,
  fitSprGlobal,
  formatConcNm,
  formatEstimateFixed,
  formatEstimateSci,
  generateDemoDoseResponse,
  generateDemoDsf,
  generateDemoItc,
  generateDemoSpr,
  integrateItcThermogram,
  levenbergMarquardt,
  nelderMead,
  ParameterEstimate,
  parseBindingCsv,
  parseDoseResponseCsv,
  refitItcResult,
  selectItcModel,
  selectSprModel,
  solveTwoSiteFreeLigand,
} from '../modules/bindmap/kineticsEngine';
import { buildBindMapCodeExport } from '../modules/bindmap/codegen';

function expectValidEstimate(est: ParameterEstimate, positiveOnly = false) {
  expect(Number.isFinite(est.value)).toBe(true);
  expect(Number.isFinite(est.se)).toBe(true);
  expect(est.se).toBeGreaterThanOrEqual(0);
  expect(Number.isFinite(est.ci95[0])).toBe(true);
  expect(Number.isFinite(est.ci95[1])).toBe(true);
  expect(est.ci95[0]).toBeLessThanOrEqual(est.value);
  expect(est.ci95[1]).toBeGreaterThanOrEqual(est.value);
  if (positiveOnly) {
    expect(est.ci95[0]).toBeGreaterThan(0);
  }
}

describe('BindMap Optimizer, Uncertainty & Model Selection Core', () => {
  it('converges accurately with Nelder-Mead, Levenberg-Marquardt, and hybrid solver', () => {
    const nm = nelderMead((p) => (p[0] - 2.5) ** 2 + (p[1] + 1.2) ** 2, [0, 0], [0.5, 0.5], 200);
    expect(nm[0]).toBeCloseTo(2.5, 3);
    expect(nm[1]).toBeCloseTo(-1.2, 3);

    const xs = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
    const ys = xs.map((x) => 3.5 * Math.exp(-0.4 * x));
    const lm = levenbergMarquardt(
      (p) => xs.map((x, i) => ys[i] - p[0] * Math.exp(-p[1] * x)),
      [2.0, 0.1],
      [{ min: 0.1, max: 20 }, { min: 0.01, max: 5 }],
    );
    expect(lm[0]).toBeCloseTo(3.5, 4);
    expect(lm[1]).toBeCloseTo(0.4, 4);

    const noisyYs = xs.map((x, i) => 3.5 * Math.exp(-0.4 * x) + (i % 2 === 0 ? 0.05 : -0.05));
    const fit = fitNonlinearLeastSquares(
      (p) => xs.map((x, i) => noisyYs[i] - p[0] * Math.exp(-p[1] * x)),
      [{ initial: [2.0, 0.1], steps: [0.5, 0.1] }],
      [{ min: 0.1, max: 20 }, { min: 0.01, max: 5 }],
    );
    expect(fit.params[0]).toBeCloseTo(3.5, 1);
    expect(fit.params[1]).toBeCloseTo(0.4, 1);
    expect(fit.uncertainty.covariance).not.toBeNull();
    expect(fit.uncertainty.se[0]).toBeGreaterThan(0);
    expect(fit.uncertainty.ci95[0][0]).toBeLessThan(fit.params[0]);
    expect(fit.uncertainty.ci95[0][1]).toBeGreaterThan(fit.params[0]);
  });

  it('computes AIC, AICc, BIC, and normalized Akaike weights correctly', () => {
    const obs = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
    const predGood = obs.map((v, i) => v + (i % 2 === 0 ? 0.05 : -0.05));
    const predBad = obs.map((v, i) => v + (i % 2 === 0 ? 0.5 : -0.5));
    const c1 = computeModelCriteria(obs, predGood, 2);
    const c2 = computeModelCriteria(obs, predBad, 2);
    expect(c1.aicc).toBeLessThan(c2.aicc);
    expect(c1.bic).toBeLessThan(c2.bic);
    const w = akaikeWeights([c1.aicc, c2.aicc]);
    expect(w[0] + w[1]).toBeCloseTo(1, 6);
    expect(w[0]).toBeGreaterThan(0.99);
    expect(formatConcNm(0.25)).toContain('pM');
    expect(formatConcNm(12.5)).toContain('nM');
    expect(formatConcNm(2500)).toContain('µM');
    expect(formatEstimateFixed({ value: 5, se: 0.2, ci95: [4.6, 5.4] }, 2, 'nM')).toContain('95% CI');
    expect(formatEstimateSci({ value: 1e5, se: 1e4, ci95: [8e4, 1.2e5] }, 2)).toContain('95% CI');
  });
});

describe('BindMap SPR / BLI Multi-Model Global ODE Kinetics & AIC/BIC Selection', () => {
  it('converges mass-transport RK4 limit to exact 1:1 Langmuir when km -> infinity', () => {
    const times = [0, 10, 30, 60, 120, 180, 220, 300];
    const ka = 4e5, kd = 2e-3, rmax = 100, td = 180, cM = 10e-9;
    const lang = times.map((t) => evalLangmuir1to1(t, cM, ka, kd, rmax, td));
    const mtlHighKm = evalMassTransportTrace(times, cM, ka, kd, rmax, 1e14, td);
    for (let i = 0; i < times.length; i++) {
      expect(mtlHighKm[i]).toBeCloseTo(lang[i], 3);
    }
    // Strong mass transport slows initial association and slows dissociation via rebinding
    const mtlLowKm = evalMassTransportTrace(times, cM, ka, kd, rmax, 2e7, td);
    expect(mtlLowKm[2]).toBeLessThan(lang[2] * 0.85);
  });

  it('produces avidity-stabilized dissociation in Bivalent Analyte RK4 ODE and additive response in Heterogeneous Ligand', () => {
    const times = [0, 20, 60, 120, 160, 220, 300, 380];
    const biv = evalBivalentTrace(times, 20e-9, 2.5e5, 2e-2, 8e-4, 1e-3, 120, 160);
    // Bound analyte stays positive, peaks near dissociation, then decays slower than rapid monovalent kd1=2e-2
    expect(biv[4]).toBeGreaterThan(20);
    expect(biv[7]).toBeLessThan(biv[4]);
    // Pure monovalent kd1=2e-2 over 220 s would decay by exp(-4.4) = 0.012; avidity retains much more
    expect(biv[7] / biv[4]).toBeGreaterThan(0.15);

    const het = evalHeterogeneousTrace(times, 20e-9, 5e5, 1e-3, 50, 1e5, 2e-2, 50, 160);
    const sum = times.map(
      (t) => evalLangmuir1to1(t, 20e-9, 5e5, 1e-3, 50, 160) + evalLangmuir1to1(t, 20e-9, 1e5, 2e-2, 50, 160),
    );
    for (let i = 0; i < times.length; i++) {
      expect(het[i]).toBeCloseTo(sum[i], 6);
    }
  });

  it('fits 1:1 Langmuir demo with exact 95% CIs and recommends 1:1 Langmuir by BIC', () => {
    const spr = generateDemoSpr('antibody');
    expect(spr.recommendedModel).toBe('langmuir1to1');
    expect(spr.models.langmuir1to1.recommended).toBe(true);
    expect(spr.rSquared).toBeGreaterThan(0.99);
    // True params: ka=4.8e5, kd=1.6e-3 -> KD=3.33 nM, Rmax=112
    expect(spr.kdNm).toBeGreaterThan(2.5);
    expect(spr.kdNm).toBeLessThan(4.5);
    expect(spr.rmax).toBeGreaterThan(105);
    expect(spr.rmax).toBeLessThan(118);

    expectValidEstimate(spr.kaEst, true);
    expectValidEstimate(spr.kdEst, true);
    expectValidEstimate(spr.kdNmEst, true);
    expectValidEstimate(spr.rmaxEst, true);
    expectValidEstimate(spr.steadyStateKdNmEst, true);
    expectValidEstimate(spr.steadyStateRmaxEst, true);

    // Switching active model works cleanly without refitting
    const switched = selectSprModel(spr, 'massTransport');
    expect(switched.selectedModel).toBe('massTransport');
    expect(switched.activeFit.km).toBeDefined();
  });

  it('recommends Mass-Transport, Bivalent, and Heterogeneous models on matching mechanistic datasets', () => {
    const mtl = generateDemoSpr('mtl');
    expect(mtl.models.massTransport.bic).toBeLessThan(mtl.models.langmuir1to1.bic - 10);
    expect(mtl.recommendedModel).toBe('massTransport');
    expectValidEstimate(mtl.models.massTransport.km!, true);
    expect(mtl.models.massTransport.rSquared).toBeGreaterThan(0.995);

    const biv = generateDemoSpr('bivalent');
    expect(biv.models.bivalent.bic).toBeLessThan(biv.models.langmuir1to1.bic - 10);
    expect(biv.models.bivalent.rSquared).toBeGreaterThan(0.995);
    expectValidEstimate(biv.models.bivalent.ka2!, true);
    expectValidEstimate(biv.models.bivalent.kd2!, true);

    const het = generateDemoSpr('heterogeneous');
    expect(het.models.heterogeneous.bic).toBeLessThan(het.models.langmuir1to1.bic - 10);
    expect(het.models.heterogeneous.rSquared).toBeGreaterThan(0.995);
    expectValidEstimate(het.models.heterogeneous.kd2Nm!, true);
    expect(het.models.heterogeneous.kdNm.value).toBeLessThanOrEqual(het.models.heterogeneous.kd2Nm!.value);
  });

  it('supports direct fitSprGlobal on custom traces', () => {
    const times = [0, 20, 40, 60, 80, 100, 120, 160, 200];
    const traces = [5, 20, 80].map((c) => ({
      concNm: c,
      times,
      responses: times.map((t) => evalLangmuir1to1(t, c * 1e-9, 2e5, 5e-3, 80, 100) + 0.1 * Math.sin(t)),
    }));
    const res = fitSprGlobal('synthetic.csv', 'nm', 100, traces, 'langmuir1to1');
    expect(res.unit).toBe('nm');
    expect(res.kdNm).toBeGreaterThan(15);
    expect(res.kdNm).toBeLessThan(35);
    expectValidEstimate(res.kdNmEst, true);
  });
});

describe('BindMap ITC Single-Site, Two-Sets-of-Sites, User Params & Raw Peak Integration', () => {
  it('solves two-site free ligand mass balance to machine precision', () => {
    const mt = 25e-6;
    const lt = 40e-6;
    const n1 = 1.0, kd1 = 30e-9, n2 = 1.0, kd2 = 2e-6;
    const L = solveTwoSiteFreeLigand(mt, lt, n1, kd1, n2, kd2);
    const totalCheck = L + mt * ((n1 * L) / (kd1 + L) + (n2 * L) / (kd2 + L));
    expect(totalCheck).toBeCloseTo(lt, 12);
    expect(evalWiseman(0.1, 1.0, 100, -10)).toBeLessThan(-9);
  });

  it('fits single-site ITC with exact SE/95% CI and responds to edited experimental concentrations/temperature', () => {
    const itc = generateDemoItc('single');
    expect(itc.recommendedModel).toBe('singleSite');
    expect(itc.rSquared).toBeGreaterThan(0.99);
    // True params: N=0.98, KD=85 nM, dH=-12.4 kcal/mol
    expect(itc.nStoich).toBeCloseTo(0.98, 1);
    expect(itc.kdNm).toBeGreaterThan(50);
    expect(itc.kdNm).toBeLessThan(130);
    expect(itc.deltaH).toBeCloseTo(-12.4, 0);

    expectValidEstimate(itc.nStoichEst, true);
    expectValidEstimate(itc.kdNmEst, true);
    expectValidEstimate(itc.deltaHEst);
    expectValidEstimate(itc.deltaGEst);
    expectValidEstimate(itc.negTdeltaSEst);

    // Changing cell concentration from 20 µM to 40 µM on isotherm data scales fitted KD proportionally (~2x)
    const isoOnly = fitItcData('iso.csv', itc.molarRatios, itc.heatsKcalMol, DEFAULT_ITC_PARAMS, {
      sourceMode: 'isotherm',
      rawPowerIsSchematic: true,
    });
    const refit40 = refitItcResult(isoOnly, { ...DEFAULT_ITC_PARAMS, cellConcUm: 40, tempK: 310.15 }, 'singleSite');
    expect(refit40.kdNm).toBeGreaterThan(isoOnly.kdNm * 1.5);
    expect(refit40.tempK).toBeCloseTo(310.15, 2);
    expect(refit40.rawPowerIsSchematic).toBe(true);
  });

  it('fits biphasic two-sets-of-sites ITC and recommends twoSite over singleSite by BIC', () => {
    const two = generateDemoItc('twosite');
    expect(two.recommendedModel).toBe('twoSite');
    expect(two.models.twoSite.bic).toBeLessThan(two.models.singleSite.bic - 15);
    expect(two.models.twoSite.rSquared).toBeGreaterThan(0.99);
    expect(two.activeFit.site2).toBeDefined();
    expect(two.activeFit.site1.deltaH.value).toBeLessThan(-10);
    expect(two.activeFit.site2!.deltaH.value).toBeGreaterThan(1.5);
    expectValidEstimate(two.activeFit.site1.kdNm, true);
    expectValidEstimate(two.activeFit.site2!.kdNm, true);

    const switched = selectItcModel(two, 'singleSite');
    expect(switched.selectedModel).toBe('singleSite');
    expect(switched.activeFit.site2).toBeUndefined();
  });

  it('integrates raw differential power peaks from uploaded raw time/power CSV accurately', () => {
    const demo = generateDemoItc('single');
    // Build raw time/power CSV directly from demo's physically self-consistent thermogram
    const lines = ['Time_min,Power_ucal_s'];
    for (let i = 0; i < demo.rawTimeMin.length; i++) {
      lines.push(`${demo.rawTimeMin[i]},${demo.rawPowerUcal[i].toFixed(6)}`);
    }
    const integ = integrateItcThermogram(demo.rawTimeMin, demo.rawPowerUcal, demo.params);
    expect(integ.peakWindows.length).toBeGreaterThanOrEqual(15);
    // First integrated peak should accurately recover initial exothermic binding enthalpy (~ -12.4 kcal/mol)
    expect(integ.heatsKcalMol[0]).toBeLessThan(-10.5);
    expect(integ.heatsKcalMol[0]).toBeGreaterThan(-14.5);

    const parsed = parseBindingCsv(lines.join('\n'), 'raw_thermogram.csv', 'itc', { itcParams: demo.params });
    expect(parsed.itc).toBeDefined();
    expect(parsed.itc!.sourceMode).toBe('raw_power');
    expect(parsed.itc!.rawPowerIsSchematic).toBe(false);
    expect(parsed.itc!.peakWindows.length).toBeGreaterThanOrEqual(15);
    expect(parsed.itc!.rSquared).toBeGreaterThan(0.97);
    expect(parsed.itc!.deltaH).toBeCloseTo(-12.4, 0);

    // Direct entry point also works
    const direct = fitItcFromRawThermogram('raw.csv', demo.rawTimeMin, demo.rawPowerUcal, demo.params);
    expect(direct.rSquared).toBeGreaterThan(0.97);
  });

  it('evaluates single-site and two-site discrete ITC models consistently', () => {
    const ratios = [0.15, 0.3, 0.5, 0.75, 1.0, 1.3, 1.7, 2.2];
    const h1 = evalItcSingleSite(ratios, DEFAULT_ITC_PARAMS, 1.0, 100e-9, -10);
    const h2 = evalItcTwoSite(ratios, DEFAULT_ITC_PARAMS, 1.0, 100e-9, -10, 0.0, 1e-6, 0);
    for (let i = 0; i < ratios.length; i++) {
      expect(h2[i]).toBeCloseTo(h1[i], 4);
    }
  });
});

describe('BindMap NanoDSF Boltzmann Sloped-Baseline & Multi-Concentration Thermal Shift', () => {
  it('recovers true Tm with exact SE/95% CI alongside first-derivative peak under sloped baselines', () => {
    const temps: number[] = [];
    for (let T = 30; T <= 90; T += 0.5) temps.push(T);
    const ratio = temps.map(
      (T, i) => evalDsfBoltzmann(T, 58.3, 2.1, 0.55, -0.0015, 0.90, -0.0012, 60) + (i % 2 === 0 ? 0.001 : -0.001),
    );
    const deriv = computeSmoothDerivative(temps, ratio);
    expect(deriv.length).toBe(temps.length);

    const fit = fitDsfCurve(temps, { label: 'Test', concUm: 10, ratio });
    expect(fit.tmBoltzmann.value).toBeCloseTo(58.3, 1);
    expect(fit.tmDeriv).toBeGreaterThan(57.5);
    expect(fit.tmDeriv).toBeLessThan(59.0);
    expect(fit.rSquared).toBeGreaterThan(0.999);
    expectValidEstimate(fit.tmBoltzmann, true);
  });

  it('fits multi-concentration thermal-shift titration demo and parses multi-conc DSF CSV', () => {
    const dsf = generateDemoDsf();
    expect(dsf.curves.length).toBe(7);
    expect(dsf.titration).not.toBeNull();
    expect(dsf.deltaTm).toBeGreaterThan(7);
    expect(dsf.deltaTmDeriv).toBeGreaterThan(7);
    expectValidEstimate(dsf.tmApoEst, true);
    expectValidEstimate(dsf.tmLigEst, true);
    expectValidEstimate(dsf.deltaTmEst);
    expectValidEstimate(dsf.titration!.ec50Um, true);
    expectValidEstimate(dsf.titration!.deltaTmMax);
    expect(dsf.titration!.ec50Um.value).toBeGreaterThan(1.5);
    expect(dsf.titration!.ec50Um.value).toBeLessThan(6.0);

    // Build CSV from multi-concentration curves and round-trip through parseBindingCsv
    const header = ['Temp_C', ...dsf.curves.map((c) => (c.concUm === 0 ? 'Apo' : `${c.concUm}uM`))].join(',');
    const rows = dsf.temps.map((T, i) => [T, ...dsf.curves.map((c) => c.ratio[i].toFixed(4))].join(','));
    const parsed = parseBindingCsv([header, ...rows].join('\n'), 'titr_dsf.csv', 'dsf');
    expect(parsed.dsf).toBeDefined();
    expect(parsed.dsf!.curves.length).toBe(7);
    expect(parsed.dsf!.titration).not.toBeNull();
    expect(fitDsfTitration(parsed.dsf!.curves)).not.toBeNull();

    // Also test 2-curve analysis (no titration curve)
    const pair = analyzeDsfSeries('pair.csv', dsf.temps, [
      { label: 'Apo', concUm: 0, ratio: dsf.apoRatio },
      { label: '+Ligand', concUm: null, ratio: dsf.ligRatio },
    ]);
    expect(pair.titration).toBeNull();
    expect(pair.deltaTm).toBeGreaterThan(7);
  });
});

describe('BindMap Dose-Response (4PL & 5PL Richards) & CSV Upload', () => {
  it('evaluates 4PL and 5PL with exact midpoint property y(XC50) = (Top + Bottom)/2', () => {
    expect(eval4PL(50, 50, 1.2, 10, 100, 'inhibition')).toBeCloseTo(55, 6);
    expect(eval4PL(50, 50, 1.2, 10, 100, 'activation')).toBeCloseTo(55, 6);
    // 5PL must satisfy y(XC50) == (Top + Bottom)/2 for arbitrary asymmetry s
    for (const s of [0.25, 0.5, 1.0, 2.5, 5.0]) {
      expect(eval5PL(50, 50, 1.4, 10, 100, s, 'inhibition')).toBeCloseTo(55, 6);
      expect(eval5PL(50, 50, 1.4, 10, 100, s, 'activation')).toBeCloseTo(55, 6);
    }
    // 5PL reduces identically to 4PL when s = 1
    expect(eval5PL(12, 50, 1.3, 5, 98, 1.0, 'inhibition')).toBeCloseTo(
      eval4PL(12, 50, 1.3, 5, 98, 'inhibition'),
      6,
    );
  });

  it('fits realistic 3-compound demo with 4PL & 5PL, exact 95% CIs, and detects asymmetric 5PL curve', () => {
    const dr = generateDemoDoseResponse('4pl');
    expect(dr.compounds.length).toBe(3);

    // Lead: true IC50 = 14.5 nM, Hill = 1.08
    const lead = dr.compounds[0];
    expect(lead.fit4pl.ic50Nm.value).toBeGreaterThan(10);
    expect(lead.fit4pl.ic50Nm.value).toBeLessThan(22);
    expect(lead.fit4pl.hill.value).toBeGreaterThan(0.8);
    expect(lead.fit4pl.hill.value).toBeLessThan(1.4);
    expect(lead.fit4pl.rSquared).toBeGreaterThan(0.98);
    expectValidEstimate(lead.fit4pl.ic50Nm, true);
    expectValidEstimate(lead.fit4pl.pIc50);
    expectValidEstimate(lead.fit4pl.hill, true);
    expectValidEstimate(lead.fit4pl.bottom);
    expectValidEstimate(lead.fit4pl.top);
    expect(evalDoseFit(lead.fit4pl, lead.fit4pl.ic50Nm.value)).toBeCloseTo(
      0.5 * (lead.fit4pl.top.value + lead.fit4pl.bottom.value),
      4,
    );

    // Analog-17 (generated with 5PL s=0.42): 5PL fit has lower SSE and valid asymmetry CI
    const asym = dr.compounds[2];
    expect(asym.fit5pl.sse).toBeLessThan(asym.fit4pl.sse);
    expectValidEstimate(asym.fit5pl.asymmetry!, true);
    expect(asym.fit5pl.asymmetry!.value).toBeLessThan(0.85);
    expect(evalDoseFit(asym.fit5pl, asym.fit5pl.ic50Nm.value)).toBeCloseTo(
      0.5 * (asym.fit5pl.top.value + asym.fit5pl.bottom.value),
      4,
    );

    // Replicate summaries compute mean and SD per concentration
    expect(lead.concSummaries.length).toBe(10);
    expect(lead.concSummaries[0].n).toBe(3);
    expect(lead.concSummaries[0].sd).toBeGreaterThan(0);
  });

  it('parses compound, concentration, response[, replicate] CSV and fits activation EC50 curves', () => {
    const concs = [0.1, 1, 10, 100, 1000, 10000];
    const rows = ['compound,concentration_nM,response,replicate'];
    for (const c of concs) {
      const yInh = eval4PL(c, 35, 1.1, 5, 100, 'inhibition');
      const yAct = eval4PL(c, 120, 1.0, 2, 95, 'activation');
      rows.push(`InhibA,${c},${(yInh + 1.2).toFixed(2)},R1`);
      rows.push(`InhibA,${c},${(yInh - 1.2).toFixed(2)},R2`);
      rows.push(`AgonistB,${c},${(yAct + 1.0).toFixed(2)},R1`);
      rows.push(`AgonistB,${c},${(yAct - 1.0).toFixed(2)},R2`);
    }

    const parsed = parseDoseResponseCsv(rows.join('\n'), 'assay.csv', '4pl');
    expect(parsed.compounds.length).toBe(2);
    expect(parsed.compounds[0].direction).toBe('inhibition');
    expect(parsed.compounds[0].fit4pl.ic50Nm.value).toBeCloseTo(35, 0);
    expect(parsed.compounds[1].direction).toBe('activation');
    expect(parsed.compounds[1].fit4pl.ic50Nm.value).toBeCloseTo(120, -1);
    expectValidEstimate(parsed.compounds[0].fit4pl.ic50Nm, true);
    expectValidEstimate(parsed.compounds[1].fit4pl.ic50Nm, true);

    // Also works via unified parseBindingCsv(..., 'ic50') and direct helpers
    const viaUnified = parseBindingCsv(rows.join('\n'), 'assay.csv', 'ic50', { doseModel: '5pl' });
    expect(viaUnified.ic50?.selectedModel).toBe('5pl');
    const directSingle = fitCompoundDoseResponse('InhibA', parsed.compounds[0].points);
    expect(directSingle.fit4pl.rSquared).toBeGreaterThan(0.99);
    const directDataset = fitDoseResponseDataset('ds', parsed.compounds[0].points);
    expect(directDataset.compounds.length).toBe(1);
  });
});

describe('BindMap Reproducible Code Export (R / Python / Parameter Log)', () => {
  it('generates runnable R, Python, and SI parameter logs for all 4 modalities', () => {
    const spr = generateDemoSpr('antibody');
    const itc = generateDemoItc('single');
    const dsf = generateDemoDsf();
    const ic50 = generateDemoDoseResponse('4pl');

    const sprCode = buildBindMapCodeExport('spr', { spr, itc, dsf, ic50 });
    expect(sprCode.r).toContain('minpack.lm');
    expect(sprCode.python).toContain('scipy.optimize');
    expect(sprCode.params).toContain('95% CI');
    expect(sprCode.params).toContain('Model Comparison');

    const sprMtlCode = buildBindMapCodeExport('spr', { spr: selectSprModel(spr, 'massTransport'), itc, dsf, ic50 });
    expect(sprMtlCode.r).toContain('deSolve');
    expect(sprMtlCode.python).toContain('solve_ivp');

    const itcCode = buildBindMapCodeExport('itc', { spr, itc, dsf, ic50 });
    expect(itcCode.r).toContain('nlsLM');
    expect(itcCode.python).toContain('curve_fit');
    expect(itcCode.params).toContain('Cell conc');
    expect(itcCode.params).toContain('95% CI');

    const dsfCode = buildBindMapCodeExport('dsf', { spr, itc, dsf, ic50 });
    expect(dsfCode.r).toContain('nlsLM');
    expect(dsfCode.python).toContain('savgol_filter');
    expect(dsfCode.params).toContain('Tm(Boltz)');
    expect(dsfCode.params).toContain('Tm(1st-deriv)');

    const drCode = buildBindMapCodeExport('ic50', { spr, itc, dsf, ic50 });
    expect(drCode.r).toContain('library(drc)');
    expect(drCode.r).toContain('LL.4()');
    expect(drCode.python).toContain('curve_fit');
    expect(drCode.params).toContain('95% CI');

    const dr5Code = buildBindMapCodeExport('ic50', {
      spr,
      itc,
      dsf,
      ic50: { ...ic50, selectedModel: '5pl' },
    });
    expect(dr5Code.r).toContain('LL.5()');
    expect(dr5Code.python).toContain('model_5pl');
  });
});

describe('BindMap Sample Data, Edge Cases & Nature Publication SVG QC', () => {
  it('parses Biacore-style wide SPR CSV with valid 95% CIs and model comparison', () => {
    const csv = [
      'Time_s,2.5nM,5nM,10nM,20nM,40nM',
      '0,0.000,0.000,0.000,0.000,0.000',
      '20,1.780,3.531,6.988,13.913,27.167',
      '40,3.460,6.850,13.651,26.698,44.471',
      '60,5.056,10.042,20.074,35.662,57.451',
      '80,6.584,13.148,25.794,43.008,66.803',
      '100,8.056,16.162,30.365,50.374,71.783',
      '120,9.481,19.040,33.898,54.860,76.090',
      '140,10.865,21.712,37.017,58.709,79.718',
      '160,12.212,24.113,40.282,63.142,80.738',
      '200,11.511,22.347,38.337,57.578,75.730',
      '240,10.955,20.199,34.909,53.536,69.243',
      '280,10.455,18.222,32.005,50.407,64.405',
      '320,9.924,16.915,30.652,45.839,60.362',
      '360,9.299,16.202,27.719,42.483,54.913',
    ].join('\n');
    const parsed = parseBindingCsv(csv, 'sample_SPR_sensorgram.csv', 'spr');
    expect(parsed.spr).toBeDefined();
    expect(parsed.spr!.traces.length).toBe(5);
    expect(parsed.spr!.rSquared).toBeGreaterThan(0.98);
    expectValidEstimate(parsed.spr!.kdNmEst, true);
    expectValidEstimate(parsed.spr!.kaEst, true);
    expectValidEstimate(parsed.spr!.kdEst, true);
    expectValidEstimate(parsed.spr!.rmaxEst, true);
  });

  it('integrates raw ITC CSV in seconds & µW units and parses wide-format Dose-Response with vehicle (0 nM)', () => {
    const demo = generateDemoItc('single');
    const lines = ['Time_s,DP_uW'];
    for (let i = 0; i < demo.rawTimeMin.length; i++) {
      lines.push(`${(demo.rawTimeMin[i] * 60).toFixed(2)},${(demo.rawPowerUcal[i] * 4.184).toFixed(5)}`);
    }
    const parsedItc = parseBindingCsv(lines.join('\n'), 'peaq_uW.csv', 'itc', { itcParams: demo.params });
    expect(parsedItc.itc).toBeDefined();
    expect(parsedItc.itc!.sourceMode).toBe('raw_power');
    expect(parsedItc.itc!.deltaH).toBeCloseTo(-12.4, 0);

    const wideCsv = [
      'conc_nM,DrugX,DrugY',
      '0,100,99',
      '1,96,98',
      '10,75,93',
      '100,25,68',
      '1000,7,18',
      '10000,5,6',
    ].join('\n');
    const parsedWide = parseDoseResponseCsv(wideCsv, 'wide.csv', '4pl');
    expect(parsedWide.compounds.length).toBe(2);
    expect(parsedWide.compounds[0].concSummaries[0].concNm).toBe(0);
    expect(parsedWide.compounds[0].fit4pl.ic50Nm.value).toBeLessThan(parsedWide.compounds[1].fit4pl.ic50Nm.value);
  });

  it('renders Nature-QC-passing SVG plates across all 4 modalities and respects config.heightScale', () => {
    const cfgBase = buildFigureConfig({ ...DEFAULT_STYLE_OVERRIDES, heightScale: 1.0 });
    const cfgTall = buildFigureConfig({ ...DEFAULT_STYLE_OVERRIDES, heightScale: 1.4 });

    for (const mod of ['spr', 'itc', 'dsf', 'ic50'] as const) {
      setProjectSlice('bindmap.modality', mod);
      const htmlBase = renderToStaticMarkup(
        React.createElement(BindMapStudio, {
          config: cfgBase,
          styleState: { ...DEFAULT_STYLE_OVERRIDES, heightScale: 1.0 },
          onUpdateStyle: () => {},
        }),
      );
      const htmlTall = renderToStaticMarkup(
        React.createElement(BindMapStudio, {
          config: cfgTall,
          styleState: { ...DEFAULT_STYLE_OVERRIDES, heightScale: 1.4 },
          onUpdateStyle: () => {},
        }),
      );

      const findPlateSvg = (html: string, widthPt: number): SVGSVGElement => {
        const doc = new DOMParser().parseFromString(html, 'text/html');
        const svgs = Array.from(doc.querySelectorAll('svg')).filter((s) =>
          (s.getAttribute('viewBox') || '').startsWith(`0 0 ${widthPt}`),
        );
        expect(svgs.length).toBe(1);
        return svgs[0] as unknown as SVGSVGElement;
      };

      const mainSvgBase = findPlateSvg(htmlBase, cfgBase.widthPt);
      const qc = runNatureQCAudit(mainSvgBase, cfgBase);
      expect(qc.passedAll, `Nature QC failed for ${mod}: ${JSON.stringify(qc.items)}`).toBe(true);

      const mainSvgTall = findPlateSvg(htmlTall, cfgTall.widthPt);
      const hBase = Number((mainSvgBase.getAttribute('viewBox') || '').split(/\s+/)[3]);
      const hTall = Number((mainSvgTall.getAttribute('viewBox') || '').split(/\s+/)[3]);
      expect(hTall).toBeGreaterThan(hBase * 1.3);

      // Also verify single-column + smallest fontScale still passes all Nature QC checks (>= 5 pt, <= maxHeightMm)
      const cfgSingleMin = buildFigureConfig({
        ...DEFAULT_STYLE_OVERRIDES,
        column: 'single',
        fontScale: 0.85,
        heightScale: 1.2,
      });
      const htmlSingle = renderToStaticMarkup(
        React.createElement(BindMapStudio, {
          config: cfgSingleMin,
          styleState: { ...DEFAULT_STYLE_OVERRIDES, column: 'single', fontScale: 0.85, heightScale: 1.2 },
          onUpdateStyle: () => {},
        }),
      );
      const svgSingle = findPlateSvg(htmlSingle, cfgSingleMin.widthPt);
      const qcSingle = runNatureQCAudit(svgSingle, cfgSingleMin);
      expect(qcSingle.passedAll, `Single-column Nature QC failed for ${mod}: ${JSON.stringify(qcSingle.items)}`).toBe(true);
    }
    setProjectSlice('bindmap.modality', 'spr');
  });
});
