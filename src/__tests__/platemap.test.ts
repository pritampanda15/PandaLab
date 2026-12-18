import React from 'react';
import { act } from 'react';
import { createRoot } from 'react-dom/client';
import { describe, expect, it } from 'vitest';
import { buildFigureConfig, DEFAULT_STYLE_OVERRIDES } from '../lib/journalPresets';
import { buildVectorEps, runNatureQCAudit } from '../lib/figureExporter';
import {
  analyzePlate,
  applyBlankSubtraction,
  applySerialDilution,
  computeBlankSummary,
  computeScreeningQc,
  createDemoElisa96,
  createDemoScreen384,
  createEmptyGrid,
  eval4PL,
  eval5PL,
  fitStandardCurve,
  getPlateDimensions,
  invertLogistic,
  parsePlateText,
  parseWellId,
  subtractWavelengths,
  wellId,
} from '../modules/platemap/plateEngine';
import { buildPlateCodeExport } from '../modules/platemap/codegen';
import { PlateMapStudio } from '../modules/platemap/PlateMapStudio';

describe('PlateMap Coordinate Helpers & Serial Dilution', () => {
  it('resolves plate dimensions and round-trips canonical well IDs', () => {
    expect(getPlateDimensions(96)).toEqual({ rows: 8, cols: 12 });
    expect(getPlateDimensions(384)).toEqual({ rows: 16, cols: 24 });
    expect(wellId(0, 0)).toBe('A1');
    expect(wellId(7, 11)).toBe('H12');
    expect(wellId(15, 23)).toBe('P24');

    expect(parseWellId('A01')).toEqual({ row: 0, col: 0 });
    expect(parseWellId('h12')).toEqual({ row: 7, col: 11 });
    expect(parseWellId('P24')).toEqual({ row: 15, col: 23 });
    expect(parseWellId('Q1')).toBeNull();
    expect(parseWellId('A25')).toBeNull();
  });

  it('auto-fills serial dilutions downwards and rightwards with replicates and bounds checks', () => {
    const down = applySerialDilution(
      {},
      {
        startRow: 0,
        startCol: 0,
        direction: 'down',
        topConc: 1000,
        dilutionFactor: 2,
        steps: 8,
        replicates: 2,
        role: 'standard',
        format: 96,
      },
    );
    expect(Object.keys(down).length).toBe(16);
    expect(down.A1.conc).toBe(1000);
    expect(down.A2.conc).toBe(1000);
    expect(down.H1.conc).toBeCloseTo(7.8125, 4);

    const right = applySerialDilution(
      {},
      {
        startRow: 0,
        startCol: 2,
        direction: 'right',
        topConc: 30000,
        dilutionFactor: 3,
        steps: 10,
        replicates: 1,
        role: 'unknown',
        sampleName: 'WM-01',
        format: 384,
      },
    );
    expect(right.A3.sampleName).toBe('WM-01');
    expect(right.A3.conc).toBe(30000);
    expect(right.A4.conc).toBe(10000);
    expect(right.A12.conc).toBeCloseTo(30000 / Math.pow(3, 9), 2);
  });
});

describe('PlateMap Universal Parsers (SoftMax Pro, Gen5, Tecan, BMG, Long CSV)', () => {
  it('parses dual-wavelength SoftMax Pro 96-well plate blocks and auto-pairs 450 - 570 nm', () => {
    const mkRow = (letter: string, base: number) =>
      `${letter}\t${Array.from({ length: 12 }, (_, c) => (base + c * 0.05).toFixed(3)).join('\t')}`;
    const softmaxTxt = [
      '##BLOCKS= 2',
      'Plate:\tPlate1',
      'Wavelength: 450 nm',
      '\t1\t2\t3\t4\t5\t6\t7\t8\t9\t10\t11\t12',
      ...'ABCDEFGH'.split('').map((l, i) => mkRow(l, 0.2 + i * 0.1)),
      '~End',
      'Wavelength: 570 nm',
      '\t1\t2\t3\t4\t5\t6\t7\t8\t9\t10\t11\t12',
      ...'ABCDEFGH'.split('').map((l) => mkRow(l, 0.04)),
      '~End',
    ].join('\n');

    const parsed = parsePlateText(softmaxTxt, 'elisa_softmax.txt');
    expect(parsed.format).toBe(96);
    expect(parsed.sourceFormat).toBe('softmax');
    expect(parsed.wavelengths.length).toBe(2);
    expect(parsed.wavelengths[0].nm).toBe(450);
    expect(parsed.wavelengths[1].nm).toBe(570);
    expect(parsed.defaultPrimaryId).toBe(parsed.wavelengths[0].id);
    expect(parsed.defaultReferenceId).toBe(parsed.wavelengths[1].id);
    expect(parsed.wavelengths[0].grid[0][0]).toBeCloseTo(0.2, 4);
    expect(parsed.wavelengths[1].grid[0][0]).toBeCloseTo(0.04, 4);

    const diff = subtractWavelengths(parsed.wavelengths[0].grid, parsed.wavelengths[1].grid);
    expect(diff[0][0]).toBeCloseTo(0.16, 4);
  });

  it('parses BioTek Gen5 interleaved dual-wavelength CSV blocks', () => {
    const cols = Array.from({ length: 12 }, (_, i) => String(i + 1)).join(',');
    const gen5Csv = [
      'BioTek Gen5 Export,Synergy H1',
      `,${cols},`,
      `A,${Array(12).fill('1.450').join(',')},450`,
      `,${Array(12).fill('0.050').join(',')},570`,
      `B,${Array(12).fill('0.850').join(',')},450`,
      `,${Array(12).fill('0.045').join(',')},570`,
      `C,${Array(12).fill('0.350').join(',')},450`,
      `,${Array(12).fill('0.040').join(',')},570`,
    ].join('\n');

    const parsed = parsePlateText(gen5Csv, 'gen5_dual.csv');
    expect(parsed.sourceFormat).toBe('gen5');
    expect(parsed.format).toBe(96);
    expect(parsed.wavelengths.length).toBe(2);
    expect(parsed.wavelengths[0].grid[0][0]).toBeCloseTo(1.45, 3);
    expect(parsed.wavelengths[1].grid[0][0]).toBeCloseTo(0.05, 3);
    expect(parsed.wavelengths[0].grid[2][11]).toBeCloseTo(0.35, 3);
  });

  it('parses Tecan/BMG 384-well grid blocks cleanly', () => {
    const colHdr = `<>;${Array.from({ length: 24 }, (_, c) => c + 1).join(';')}`;
    const rows = 'ABCDEFGHIJKLMNOP'.split('').map(
      (l, r) => `${l};${Array.from({ length: 24 }, (_, c) => String(1000 + r * 100 + c * 10)).join(';')}`,
    );
    const tecanTxt = ['Tecan Spark 384-well Luminescence RLU', colHdr, ...rows].join('\n');

    const parsed = parsePlateText(tecanTxt, 'spark_384.csv');
    expect(parsed.format).toBe(384);
    expect(parsed.sourceFormat).toBe('tecan');
    expect(parsed.rows).toBe(16);
    expect(parsed.cols).toBe(24);
    expect(parsed.signalUnit).toBe('RLU');
    expect(parsed.wavelengths[0].grid[15][23]).toBe(1000 + 1500 + 230);
  });

  it('parses long-format CSV (Well, Value, Wavelength) including dual-wavelength subtraction', () => {
    const longCsv = [
      'Well,Value,Wavelength',
      'A01,2.450,450 nm',
      'A01,0.050,570 nm',
      'B01,1.250,450 nm',
      'B01,0.048,570 nm',
      'C01,0.520,450 nm',
      'C01,0.046,570 nm',
      'D01,0.110,450 nm',
      'D01,0.045,570 nm',
    ].join('\n');

    const parsed = parsePlateText(longCsv, 'long_elisa.csv');
    expect(parsed.sourceFormat).toBe('long-csv');
    expect(parsed.format).toBe(96);
    expect(parsed.wavelengths.length).toBe(2);
    expect(parsed.wavelengths[0].grid[0][0]).toBeCloseTo(2.45, 4);
    expect(parsed.wavelengths[1].grid[0][0]).toBeCloseTo(0.05, 4);
  });

  it('parses BMG long-format CSV with Well Row & Well Col columns and ignores OVRFLW', () => {
    const bmgCsv = [
      'Well Row,Well Col,Raw Data (450)',
      'A,1,1.82',
      'A,2,OVRFLW',
      'B,1,0.95',
      'C,1,0.44',
      'D,1,0.12',
      'P,24,0.09',
    ].join('\n');

    const parsed = parsePlateText(bmgCsv, 'clariostar.csv');
    expect(parsed.format).toBe(384);
    expect(parsed.wavelengths[0].grid[0][0]).toBeCloseTo(1.82, 3);
    expect(parsed.wavelengths[0].grid[0][1]).toBeNull();
    expect(parsed.wavelengths[0].grid[15][23]).toBeCloseTo(0.09, 3);
  });
});

describe('PlateMap Blank Subtraction, 4PL/5PL/Linear/Log-Log Fitting & Inversion', () => {
  it('computes exact blank summary and blank-subtracted grids', () => {
    const g = createEmptyGrid(8, 12);
    g[0][2] = 0.05;
    g[1][2] = 0.06;
    g[2][2] = 0.04;
    g[0][0] = 1.55;
    const layout = {
      A3: { role: 'blank' as const },
      B3: { role: 'blank' as const },
      C3: { role: 'blank' as const },
    };
    const bs = computeBlankSummary(g, layout);
    expect(bs.n).toBe(3);
    expect(bs.mean).toBeCloseTo(0.05, 6);
    expect(bs.sd).toBeCloseTo(0.01, 6);

    const sub = applyBlankSubtraction(g, bs.mean, true);
    expect(sub[0][0]).toBeCloseTo(1.5, 6);
    expect(sub[0][2]).toBeCloseTo(0, 6);
  });

  it('recovers exact 4PL parameters, exact inverse, and finite SE / 95% CIs via nonlinearParamUncertainty', () => {
    const trueBot = 0.02;
    const trueTop = 2.8;
    const trueEc50 = 120;
    const trueHill = 1.15;
    const concs = [1000, 500, 250, 125, 62.5, 31.25, 15.625, 7.8125];
    const pts = concs.flatMap((c, i) => [
      { x: c, y: eval4PL(c, trueBot, trueTop, trueEc50, trueHill) + (i % 2 === 0 ? 0.008 : -0.006) },
      { x: c, y: eval4PL(c, trueBot, trueTop, trueEc50, trueHill) - (i % 2 === 0 ? 0.005 : -0.007) },
    ]);

    const fit = fitStandardCurve(pts, '4pl', 'none');
    expect(fit).not.toBeNull();
    expect(fit!.r2).toBeGreaterThan(0.999);
    expect(fit!.bottom).toBeCloseTo(trueBot, 1);
    expect(fit!.top).toBeCloseTo(trueTop, 1);
    expect(fit!.ec50).toBeCloseTo(trueEc50, 0);
    expect(fit!.hill).toBeCloseTo(trueHill, 1);
    expect(fit!.ec50Se).toBeGreaterThan(0);
    expect(fit!.ec50Ci95[0]).toBeLessThan(fit!.ec50);
    expect(fit!.ec50Ci95[1]).toBeGreaterThan(fit!.ec50);
    expect(fit!.ec50LogCi95[0]).toBeGreaterThan(0);

    // Analytical round-trip inversion check
    const yTest = fit!.predict(200);
    expect(fit!.invert(yTest)).toBeCloseTo(200, 4);
    expect(invertLogistic(eval5PL(250, 0.05, 3.0, 100, 1.2, 1.6), 0.05, 3.0, 100, 1.2, 1.6)).toBeCloseTo(250, 6);
  });

  it('recovers 5PL asymmetric curve and supports 1/y2 weighting, linear, and log-log models', () => {
    const concs = [2000, 1000, 500, 250, 125, 62.5, 31.25, 15.625, 7.8125];
    const pts5 = concs.flatMap((c) => [
      { x: c, y: eval5PL(c, 0.02, 3.0, 110, 1.3, 1.8) + 0.004 },
      { x: c, y: eval5PL(c, 0.02, 3.0, 110, 1.3, 1.8) - 0.004 },
    ]);
    const fit5 = fitStandardCurve(pts5, '5pl', 'none');
    expect(fit5).not.toBeNull();
    expect(fit5!.r2).toBeGreaterThan(0.999);
    expect(fit5!.asym).toBeGreaterThan(1.2);
    expect(fit5!.invert(fit5!.predict(180))).toBeCloseTo(180, 4);

    const fitW = fitStandardCurve(pts5, '4pl', '1/y2');
    expect(fitW).not.toBeNull();
    expect(fitW!.r2).toBeGreaterThan(0.99);

    const linPts = [10, 20, 40, 80, 160].map((x) => ({ x, y: 0.05 + 0.015 * x }));
    const fitLin = fitStandardCurve(linPts, 'linear', 'none');
    expect(fitLin).not.toBeNull();
    expect(fitLin!.slope).toBeCloseTo(0.015, 5);
    expect(fitLin!.intercept).toBeCloseTo(0.05, 5);
    expect(fitLin!.invert(0.65)).toBeCloseTo(40, 4);

    const logPts = [10, 30, 100, 300, 1000].map((x) => ({ x, y: 0.02 * Math.pow(x, 0.75) }));
    const fitLog = fitStandardCurve(logPts, 'log-log', 'none');
    expect(fitLog).not.toBeNull();
    expect(fitLog!.slope).toBeCloseTo(0.75, 4);
    expect(fitLog!.invert(fitLog!.predict(150))).toBeCloseTo(150, 3);
  });
});

describe('PlateMap Demos, Unknown Quantification, Screening QC & Code Export', () => {
  it('analyzes the 96-well Sandwich ELISA demo with 4PL recovery, dilution back-calc & LLOQ/ULOQ flags', () => {
    const { dataset, layout } = createDemoElisa96();
    expect(dataset.format).toBe(96);
    expect(dataset.wavelengths.length).toBe(2);

    const res = analyzePlate(dataset, layout, {
      primaryWavelengthId: dataset.defaultPrimaryId,
      referenceWavelengthId: dataset.defaultReferenceId,
      subtractBlank: true,
      model: '4pl',
      weighting: 'none',
    });

    expect(res.blankSummary.n).toBe(4);
    expect(res.standardLevels.length).toBe(8);
    expect(res.standardCurve).not.toBeNull();
    expect(res.standardCurve!.r2).toBeGreaterThan(0.995);
    expect(res.meanRecoveryPct).toBeGreaterThan(90);
    expect(res.meanRecoveryPct).toBeLessThan(110);

    // Check dilution-adjusted unknown quantification & LLOQ/ULOQ flagging
    const donorC = res.unknownGroups.find((g) => g.sampleName === 'Donor C (Acute)');
    expect(donorC).toBeDefined();
    expect(donorC!.dilution).toBe(10);
    expect(donorC!.flag).toBe('in_range');
    expect(donorC!.concMean).toBeGreaterThan(3800);
    expect(donorC!.concMean).toBeLessThan(5600);
    expect(donorC!.concCvPct).toBeLessThan(15);

    const lowSample = res.unknownGroups.find((g) => g.sampleName === 'Low (<LLOQ)');
    expect(lowSample?.flag).toBe('below_lloq');

    const highSample = res.unknownGroups.find((g) => g.sampleName === 'High (>ULOQ)');
    expect(highSample?.flag).toBe('above_uloq');

    // Code export contains R drc, Python curve_fit, and parameter log
    const code = buildPlateCodeExport(
      dataset,
      layout,
      {
        primaryWavelengthId: dataset.defaultPrimaryId,
        referenceWavelengthId: dataset.defaultReferenceId,
        subtractBlank: true,
        model: '4pl',
        weighting: 'none',
      },
      res,
      'elisa',
    );
    expect(code.r).toContain('library(drc)');
    expect(code.r).toContain('LL.4');
    expect(code.python).toContain('scipy.optimize');
    expect(code.python).toContain('curve_fit');
    expect(code.params).toContain('LLOQ');
  });

  it('analyzes the 384-well compound screen demo with Z-prime, S/B ratio, and per-compound IC50s', () => {
    const { dataset, layout } = createDemoScreen384();
    expect(dataset.format).toBe(384);

    const qc = computeScreeningQc(dataset.wavelengths[0].grid, layout);
    expect(qc).not.toBeNull();
    expect(qc!.posSummary.n).toBe(32);
    expect(qc!.negSummary.n).toBe(32);
    expect(qc!.zPrime).toBeGreaterThan(0.75);
    expect(qc!.tier).toBe('excellent');
    expect(qc!.sbRatio).toBeGreaterThan(20);

    const res = analyzePlate(dataset, layout, {
      primaryWavelengthId: dataset.defaultPrimaryId,
      referenceWavelengthId: null,
      subtractBlank: false,
      model: '4pl',
      weighting: 'none',
    });

    expect(res.recommendedView).toBe('screening');
    expect(res.compoundFits.length).toBe(16);

    const stauro = res.compoundFits.find((c) => c.name === 'Staurosporine');
    expect(stauro).toBeDefined();
    expect(stauro!.status).toBe('active');
    expect(stauro!.ic50).toBeGreaterThan(8);
    expect(stauro!.ic50).toBeLessThan(24);
    expect(stauro!.r2).toBeGreaterThan(0.96);
    expect(stauro!.pIC50).toBeGreaterThan(7.5);

    const partial = res.compoundFits.find((c) => c.name === 'WM-111 (Partial)');
    expect(partial?.status).toBe('partial');

    const inactive = res.compoundFits.find((c) => c.name === 'WM-114 (Inactive)');
    expect(inactive?.status).toBe('inactive');

    const code = buildPlateCodeExport(
      dataset,
      layout,
      {
        primaryWavelengthId: dataset.defaultPrimaryId,
        referenceWavelengthId: null,
        subtractBlank: false,
        model: '4pl',
        weighting: 'none',
      },
      res,
      'screening',
      'Staurosporine',
    );
    expect(code.r).toContain('z_prime');
    expect(code.python).toContain('z_prime');
    expect(code.params).toContain("Z'-factor");
  });

  it('parses multi-column wavelength long CSV, headerless 8x12 grids, and rejects malformed text', () => {
    const multiCol = [
      'Well,OD450,OD570',
      'A1,2.10,0.05',
      'B1,1.15,0.04',
      'C1,0.52,0.04',
      'D1,0.12,0.05',
    ].join('\n');
    const parsed = parsePlateText(multiCol, 'multi.csv');
    expect(parsed.wavelengths.length).toBe(2);
    expect(parsed.defaultReferenceId).toBe(parsed.wavelengths[1].id);
    expect(parsed.wavelengths[0].grid[0][0]).toBeCloseTo(2.1, 3);
    expect(parsed.wavelengths[1].grid[0][0]).toBeCloseTo(0.05, 3);

    const headerless = Array.from({ length: 8 }, (_, r) =>
      Array.from({ length: 12 }, (_, c) => (0.1 + r * 0.1 + c * 0.01).toFixed(3)).join(','),
    ).join('\n');
    const parsedRaw = parsePlateText(headerless, 'raw96.csv');
    expect(parsedRaw.format).toBe(96);
    expect(parsedRaw.wavelengths[0].grid[7][11]).toBeCloseTo(0.91, 3);

    expect(() => parsePlateText('not a plate file\njust text')).toThrow();
  });
});

describe('PlateMapStudio Nature QC Audit, heightScale & Vector EPS Export', () => {
  it('renders PlateMapStudio SVG passing 6/6 Nature QC checks and scales height with config.heightScale', async () => {
    (globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
    const host = document.createElement('div');
    document.body.appendChild(host);
    const root = createRoot(host);

    const cfg1 = buildFigureConfig({ ...DEFAULT_STYLE_OVERRIDES, heightScale: 1.0 });
    await act(async () => {
      root.render(
        React.createElement(PlateMapStudio, {
          config: cfg1,
          styleState: DEFAULT_STYLE_OVERRIDES,
          onUpdateStyle: () => {},
        }),
      );
    });

    const pubSvg = Array.from(host.querySelectorAll('svg')).find(
      (s) => s.querySelector('text[data-panel-label="true"]') !== null,
    );
    expect(pubSvg).toBeDefined();
    const qc1 = runNatureQCAudit(pubSvg!, cfg1);
    expect(qc1.items.filter((i) => !i.passed)).toEqual([]);
    expect(qc1.passedAll).toBe(true);
    expect(qc1.score).toBe('6/6');

    const vb1 = pubSvg!.getAttribute('viewBox')!.split(/\s+/).map(Number);
    const eps = buildVectorEps(pubSvg!, cfg1);
    expect(eps).toContain('%!PS-Adobe-3.0 EPSF-3.0');
    expect(eps).toContain('/Helvetica-Bold findfont');

    // Verify heightScale increases SVG height cleanly while still passing 6/6 QC
    const cfg2 = buildFigureConfig({ ...DEFAULT_STYLE_OVERRIDES, heightScale: 1.35 });
    await act(async () => {
      root.render(
        React.createElement(PlateMapStudio, {
          config: cfg2,
          styleState: { ...DEFAULT_STYLE_OVERRIDES, heightScale: 1.35 },
          onUpdateStyle: () => {},
        }),
      );
    });
    const vb2 = pubSvg!.getAttribute('viewBox')!.split(/\s+/).map(Number);
    expect(vb2[3]).toBeGreaterThan(vb1[3]);
    expect(runNatureQCAudit(pubSvg!, cfg2).passedAll).toBe(true);

    // Switch to 384-Well Screen demo and verify 4-panel Nature QC (a, b, c, d) passes 6/6
    const screenBtn = Array.from(host.querySelectorAll('button')).find((b) =>
      b.textContent?.includes('384-Well Screen'),
    );
    expect(screenBtn).toBeDefined();
    await act(async () => {
      screenBtn!.click();
    });
    const qc384 = runNatureQCAudit(pubSvg!, cfg2);
    expect(qc384.items.filter((i) => !i.passed)).toEqual([]);
    expect(qc384.passedAll).toBe(true);
    expect(qc384.score).toBe('6/6');
    const panelLetters = Array.from(pubSvg!.querySelectorAll('text[data-panel-label="true"]')).map(
      (t) => t.textContent?.trim(),
    );
    expect(panelLetters).toEqual(['a', 'b', 'c', 'd']);

    await act(async () => {
      root.unmount();
    });
    host.remove();
  });
});
