import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { buildFigureConfig, DEFAULT_STYLE_OVERRIDES } from '../lib/journalPresets';
import { buildVectorEps, runNatureQCAudit } from '../lib/figureExporter';
import { holmCorrection, linearRegression, oneWayAnova, welchTTest } from '../lib/stats';
import {
  analyzeQpcrDataset,
  buildDatasetFromAmplification,
  callCqFromTrace,
  computeNegativeMeltDerivative,
  createDemoQpcrDataset,
  detectDefaultCalibrator,
  detectDefaultRefGenes,
  detectMeltPeaks,
  fitStandardCurve,
  formatWell,
  inferConditionAndBioRep,
  parseAmplificationCurves,
  parseMeltCurves,
  parseQpcrCqTable,
  parseQpcrFile,
  parseWellCoordinate,
  QpcrDataset,
  QpcrWell,
} from '../modules/qpcrmap/qpcrEngine';
import { buildMiqeMethodsText, buildQpcrCodeExport } from '../modules/qpcrmap/codegen';
import QpcrMapDefault, { QpcrMapStudio } from '../modules/qpcrmap/QpcrMapStudio';

describe('qPCRMap Coordinate & Metadata Helpers', () => {
  it('normalizes alphanumeric and numeric well coordinates accurately', () => {
    expect(formatWell(0, 0)).toBe('A01');
    expect(formatWell(7, 11)).toBe('H12');
    expect(parseWellCoordinate('A1')).toEqual({ well: 'A01', row: 0, col: 0 });
    expect(parseWellCoordinate('h12')).toEqual({ well: 'H12', row: 7, col: 11 });
    expect(parseWellCoordinate('1')).toEqual({ well: 'A01', row: 0, col: 0 });
    expect(parseWellCoordinate('96')).toEqual({ well: 'H12', row: 7, col: 11 });
    expect(parseWellCoordinate('ZZ99')).toBeNull();
  });

  it('infers condition and biological replicate from common sample naming patterns', () => {
    expect(inferConditionAndBioRep('Control_1')).toEqual({ condition: 'Control', bioRep: '1' });
    expect(inferConditionAndBioRep('Treated-Rep2')).toEqual({ condition: 'Treated', bioRep: '2' });
    expect(inferConditionAndBioRep('Drug B3')).toEqual({ condition: 'Drug', bioRep: '3' });
    expect(inferConditionAndBioRep('Ctrl1')).toEqual({ condition: 'Ctrl', bioRep: '1' });
    expect(inferConditionAndBioRep('S1', 'Hypoxia', 'Bio2')).toEqual({ condition: 'Hypoxia', bioRep: 'Bio2' });
  });

  it('detects common housekeeping genes and calibrator conditions', () => {
    expect(detectDefaultRefGenes(['VEGFA', 'ACTB', 'GAPDH', 'MYC'])).toEqual(['ACTB', 'GAPDH']);
    expect(detectDefaultCalibrator(['Treated', 'Vehicle', 'HighDose'])).toBe('Vehicle');
  });
});

describe('qPCRMap Instrument & Generic Parsers', () => {
  it('parses generic CSV and TSV (Well, Sample, Target, Cq) including Undetermined wells', () => {
    const csv = [
      'Well,Sample,Target,Cq',
      'A1,Control_1,ACTB,18.42',
      'A2,Control_1,VEGFA,25.10',
      'A3,Treated_1,VEGFA,22.65',
      'H12,NTC,VEGFA,Undetermined',
    ].join('\n');

    const res = parseQpcrCqTable(csv, 'generic.csv');
    expect(res.format).toBe('generic-cq');
    expect(res.wells.length).toBe(4);
    expect(res.wells[0].well).toBe('A01');
    expect(res.wells[0].condition).toBe('Control');
    expect(res.wells[0].bioRep).toBe('1');
    expect(res.wells[3].task).toBe('NTC');
    expect(res.wells[3].cq).toBeNull();

    const tsv = 'Well\tSample\tTarget\tCq\nB1\tWT_1\tGAPDH\t19.25\nB2\tKO_1\tGAPDH\t19.31';
    const resTsv = parseQpcrCqTable(tsv, 'generic.tsv');
    expect(resTsv.wells.length).toBe(2);
    expect(resTsv.wells[1].well).toBe('B02');
    expect(resTsv.wells[1].cq).toBeCloseTo(19.31, 2);
  });

  it('parses Bio-Rad CFX Quantification Cq Results CSV with leading empty column and SQ values', () => {
    const cfx = [
      ',Well,Fluor,Target,Content,Sample,Biological Set Name,Cq,Cq Mean,Cq Std. Dev,Starting Quantity (SQ),Log Starting Quantity',
      ',A01,SYBR,VEGFA,Unkn-01,Ctrl_1,Control,25.12,25.10,0.04,NaN,NaN',
      ',A02,SYBR,VEGFA,Unkn-02,Trt_1,Treated,22.58,22.60,0.03,NaN,NaN',
      ',H07,SYBR,VEGFA,Std-01,Std_1e5,,17.40,17.40,0.00,100000,5.00',
      ',H12,SYBR,VEGFA,NTC-01,NTC,,36.85,36.85,0.00,NaN,NaN',
    ].join('\n');

    const res = parseQpcrCqTable(cfx, 'CFX_Quantification_Cq_Results.csv');
    expect(res.format).toBe('biorad-cfx-cq');
    expect(res.wells.length).toBe(4);
    expect(res.wells[0].condition).toBe('Control');
    expect(res.wells[2].task).toBe('Standard');
    expect(res.wells[2].quantity).toBe(100000);
    expect(res.wells[3].task).toBe('NTC');
    expect(res.wells[3].cq).toBeCloseTo(36.85, 2);
  });

  it('parses QuantStudio / Applied Biosystems text export by skipping * metadata header until Well table', () => {
    const qs = [
      '* Block Type = 96-Well 0.2-mL Block',
      '* Chemistry = SYBR_GREEN',
      '* Experiment Name = Hypoxia_QS5',
      '* Instrument Name = QuantStudio 5 System',
      '',
      'Well\tWell Position\tOmit\tSample Name\tTarget Name\tTask\tReporter\tCT\tCt Mean\tQuantity',
      '1\tA1\tFALSE\tControl_1\tACTB\tUNKNOWN\tSYBR\t18.51\t18.50\t',
      '2\tA2\tTRUE\tControl_1\tACTB\tUNKNOWN\tSYBR\t29.99\t18.50\t',
      '91\tH7\tFALSE\tStd_1e4\tVEGFA\tSTANDARD\tSYBR\t20.75\t20.75\t10000',
      '96\tH12\tFALSE\tWater\tVEGFA\tNTC\tSYBR\tUndetermined\t\t',
    ].join('\n');

    const res = parseQpcrCqTable(qs, 'QuantStudio_Results.txt');
    expect(res.format).toBe('quantstudio-cq');
    expect(res.instrument).toContain('QuantStudio 5');
    expect(res.wells.length).toBe(4);
    expect(res.wells[0].well).toBe('A01');
    expect(res.wells[0].cq).toBeCloseTo(18.51, 2);
    expect(res.wells[1].omit).toBe(true);
    expect(res.wells[2].well).toBe('H07');
    expect(res.wells[2].task).toBe('Standard');
    expect(res.wells[2].quantity).toBe(10000);
    expect(res.wells[3].well).toBe('H12');
    expect(res.wells[3].task).toBe('NTC');
    expect(res.wells[3].cq).toBeNull();
  });

  it('parses wide & QuantStudio tidy amplification curves and calls Cq from threshold accurately', () => {
    const cycles = Array.from({ length: 40 }, (_, i) => i + 1);
    const k = Math.log(2);
    const fBase = 10;
    const fMax = 2000;
    const th = 200;
    const targetCq = 23.4;
    const cInf = targetCq + Math.log(fMax / (th - fBase) - 1) / k;
    const rows = [
      'Cycle,A01,A02',
      ...cycles.map((c) => {
        const y1 = fBase + fMax / (1 + Math.exp(-k * (c - cInf)));
        const y2 = fBase; // flat NTC
        return `${c},${y1.toFixed(2)},${y2.toFixed(2)}`;
      }),
    ].join('\n');

    const dispatched = parseQpcrFile(rows, 'amp_wide.csv');
    expect(dispatched.kind).toBe('amplification');
    const parsed = parseAmplificationCurves(rows, 'amp_wide.csv');
    expect(parsed.amplification.cycles.length).toBe(40);
    const calledA01 = callCqFromTrace(parsed.amplification.cycles, parsed.amplification.traces['A01'], th);
    const calledA02 = callCqFromTrace(parsed.amplification.cycles, parsed.amplification.traces['A02'], th);
    expect(calledA01).not.toBeNull();
    expect(calledA01!).toBeCloseTo(targetCq, 1);
    expect(calledA02).toBeNull();

    // Standalone dataset derivation from amplification curves
    const ds = buildDatasetFromAmplification({ ...parsed.amplification, threshold: th }, 'amp_wide.csv');
    expect(ds.wells.length).toBe(2);
    expect(ds.wells.find((w) => w.well === 'A01')?.cq).toBeCloseTo(targetCq, 1);

    // Tidy QuantStudio amplification format
    const qsAmp = [
      '* Instrument Name = QuantStudio 6',
      'Well\tWell Position\tCycle\tTarget Name\tRn\tDelta Rn',
      '1\tA1\t1\tVEGFA\t0.12\t0.01',
      '1\tA1\t20\tVEGFA\t0.42\t0.31',
      '1\tA1\t30\tVEGFA\t2.40\t2.29',
    ].join('\n');
    const parsedQs = parseAmplificationCurves(qsAmp, 'qs_amp.txt');
    expect(parsedQs.amplification.cycles).toEqual([1, 20, 30]);
    expect(parsedQs.amplification.traces['A01']).toEqual([0.01, 0.31, 2.29]);
  });

  it('parses raw and pre-derived melt curves and detects primary Tm and primer-dimer multi-peaks', () => {
    const temps = Array.from({ length: 71 }, (_, i) => Number((60 + i * 0.5).toFixed(1)));
    // Construct clean single-transition melt (Tm = 84.0 °C) and bimodal primer-dimer melt (73.5 °C + 84.0 °C)
    const sigmoidDrop = (T: number, tm: number, w: number) => 1 / (1 + Math.exp((T - tm) / w));
    const cleanFluor = temps.map((T) => 100 + 2200 * sigmoidDrop(T, 84.0, 0.8));
    const dimerFluor = temps.map(
      (T) => 100 + 1500 * sigmoidDrop(T, 84.0, 0.8) + 850 * sigmoidDrop(T, 73.5, 0.8),
    );

    const csv = [
      'Temperature,A01,F12',
      ...temps.map((T, i) => `${T},${cleanFluor[i].toFixed(2)},${dimerFluor[i].toFixed(2)}`),
    ].join('\n');

    const dispatched = parseQpcrFile(csv, 'melt.csv');
    expect(dispatched.kind).toBe('melt');

    const parsed = parseMeltCurves(csv, 'melt.csv');
    expect(parsed.melt.temperatures.length).toBe(71);
    const dClean = computeNegativeMeltDerivative(temps, parsed.melt.fluorescence['A01']);
    const dDimer = computeNegativeMeltDerivative(temps, parsed.melt.fluorescence['F12']);

    const peaksClean = detectMeltPeaks(temps, dClean);
    const peaksDimer = detectMeltPeaks(temps, dDimer);
    expect(peaksClean.length).toBe(1);
    expect(peaksClean[0].tm).toBeCloseTo(84.0, 0);

    expect(peaksDimer.length).toBe(2);
    const tmsSorted = peaksDimer.map((p) => p.tm).sort((a, b) => a - b);
    expect(tmsSorted[0]).toBeCloseTo(73.5, 0);
    expect(tmsSorted[1]).toBeCloseTo(84.0, 0);
    expect(peaksDimer.some((p) => p.isPrimerDimerCandidate)).toBe(true);
  });
});

describe('qPCRMap Demo Dataset & MIQE Quantification Engine', () => {
  it('loads the 96-well MIQE demo with exact experimental design and QC flags', () => {
    const demo = createDemoQpcrDataset();
    expect(demo.wells.length).toBe(96);
    expect(demo.amplification?.cycles.length).toBe(40);
    expect(demo.melt?.temperatures.length).toBe(71);

    const res = analyzeQpcrDataset(demo);
    expect(res.refGenesUsed).toEqual(['ACTB', 'GAPDH']);
    expect(res.targetGenesAnalyzed).toEqual(['VEGFA', 'MYC', 'CDKN1A']);
    expect(res.allConditions).toEqual(['Control', 'Treated']);
    expect(res.plateGrid.length).toBe(96);

    // Technical replicate outlier in F12 flagged at default 0.5 cutoff, unflagged at 1.2
    expect(res.flaggedOutlierWells.has('F12')).toBe(true);
    const relaxed = analyzeQpcrDataset(demo, { outlierThreshold: 1.2 });
    expect(relaxed.flaggedOutlierWells.has('F12')).toBe(false);

    // NTC contamination + Cq > 35 warning on H12
    expect(res.ntcContaminatedWells.map((w) => w.well)).toEqual(['H12']);
    expect(res.lateCqWells.map((w) => w.well)).toEqual(['H12']);

    // Exactly one multi-peak primer-dimer melt well (F12)
    expect(res.primerDimerWells.length).toBe(1);
    expect(res.primerDimerWells[0].well).toBe('F12');
    expect(res.primerDimerWells[0].multiPeak).toBe(true);

    // Standard curve for VEGFA: 5-point 10-fold, E ~98%, R^2 > 0.998, MIQE pass
    expect(res.standardCurves.length).toBe(1);
    const sc = res.standardCurves[0];
    expect(sc.target).toBe('VEGFA');
    expect(sc.points.length).toBe(5);
    expect(sc.efficiency).toBeGreaterThan(0.95);
    expect(sc.efficiency).toBeLessThan(1.02);
    expect(sc.fit.r2).toBeGreaterThan(0.998);
    expect(sc.efficiencyCi95[0]).toBeLessThan(sc.efficiency);
    expect(sc.efficiencyCi95[1]).toBeGreaterThan(sc.efficiency);
    expect(sc.miqePass).toBe(true);

    // Expected biological regulation directions + significant Holm-adjusted P values
    const vegfa = res.targetResults.find((t) => t.target === 'VEGFA')!;
    const myc = res.targetResults.find((t) => t.target === 'MYC')!;
    const cdkn1a = res.targetResults.find((t) => t.target === 'CDKN1A')!;
    expect(vegfa.comparisons[0].foldChangeRatio).toBeGreaterThan(4.5);
    expect(myc.comparisons[0].foldChangeRatio).toBeLessThan(0.45);
    expect(cdkn1a.comparisons[0].foldChangeRatio).toBeGreaterThan(2.3);
    expect(vegfa.comparisons[0].pAdjusted).toBeLessThan(0.01);
    expect(myc.comparisons[0].pAdjusted).toBeLessThan(0.01);
    expect(cdkn1a.comparisons[0].pAdjusted).toBeLessThan(0.01);
  });

  it('computes exact Livak 2^-ddCt, Vandesompele multi-ref, and Pfaffl efficiency-corrected ratios', () => {
    // Construct an exact noiseless synthetic dataset with 2 refs (R1, R2) and 1 target (GOI)
    const makeWell = (
      idx: number,
      sample: string,
      condition: string,
      bioRep: string,
      target: string,
      cq: number,
    ): QpcrWell => ({
      well: formatWell(Math.floor(idx / 12), idx % 12),
      row: Math.floor(idx / 12),
      col: idx % 12,
      sample,
      condition,
      bioRep,
      target,
      task: 'Unknown',
      cq,
      quantity: null,
    });

    // Control_1..3: R1=20, R2=22 (mean ref = 21), GOI=25 => dCt = 4
    // Treated_1..3: R1=21, R2=23 (mean ref = 22), GOI=23 => dCt = 1 => ddCt = -3 => Livak FC = 2^3 = 8.0
    const wells: QpcrWell[] = [
      makeWell(0, 'Ctrl_1', 'Control', '1', 'R1', 20.0),
      makeWell(1, 'Ctrl_1', 'Control', '1', 'R2', 22.0),
      makeWell(2, 'Ctrl_1', 'Control', '1', 'GOI', 25.0),
      makeWell(3, 'Ctrl_2', 'Control', '2', 'R1', 20.1),
      makeWell(4, 'Ctrl_2', 'Control', '2', 'R2', 21.9),
      makeWell(5, 'Ctrl_2', 'Control', '2', 'GOI', 25.2),
      makeWell(6, 'Ctrl_3', 'Control', '3', 'R1', 19.9),
      makeWell(7, 'Ctrl_3', 'Control', '3', 'R2', 22.1),
      makeWell(8, 'Ctrl_3', 'Control', '3', 'GOI', 24.8),

      makeWell(9, 'Trt_1', 'Treated', '1', 'R1', 21.0),
      makeWell(10, 'Trt_1', 'Treated', '1', 'R2', 23.0),
      makeWell(11, 'Trt_1', 'Treated', '1', 'GOI', 23.0),
      makeWell(12, 'Trt_2', 'Treated', '2', 'R1', 21.1),
      makeWell(13, 'Trt_2', 'Treated', '2', 'R2', 22.9),
      makeWell(14, 'Trt_2', 'Treated', '2', 'GOI', 23.2),
      makeWell(15, 'Trt_3', 'Treated', '3', 'R1', 20.9),
      makeWell(16, 'Trt_3', 'Treated', '3', 'R2', 23.1),
      makeWell(17, 'Trt_3', 'Treated', '3', 'GOI', 22.8),
    ];

    const ds: QpcrDataset = {
      name: 'Exact Synthetic',
      sourceFormat: 'generic-cq',
      instrument: 'Test',
      wells,
      amplification: null,
      melt: null,
      parseNotes: [],
    };

    const livak = analyzeQpcrDataset(ds, { refGenes: ['R1', 'R2'], calibratorCondition: 'Control', method: 'livak' });
    const goiLivak = livak.targetResults[0];
    const trtReps = goiLivak.byCondition['Treated'].replicates;
    // Exact check for Trt_1: dCt = 23 - 22 = 1, calMeanDCt = 4, ddCt = -3, FC = 8.0
    expect(trtReps[0].dCt).toBeCloseTo(1.0, 6);
    expect(trtReps[0].ddCt).toBeCloseTo(-3.0, 6);
    expect(trtReps[0].livakFoldChange).toBeCloseTo(8.0, 6);

    // Verify hypothesis test was run strictly on dCt values (exact match to welchTTest on dCt, NOT fold-change)
    const ctrlDCts = goiLivak.byCondition['Control'].replicates.map((r) => r.dCt);
    const trtDCts = goiLivak.byCondition['Treated'].replicates.map((r) => r.dCt);
    const expectedWelch = welchTTest(trtDCts, ctrlDCts);
    const wrongFcWelch = welchTTest(
      goiLivak.byCondition['Treated'].replicates.map((r) => r.livakFoldChange),
      goiLivak.byCondition['Control'].replicates.map((r) => r.livakFoldChange),
    );
    expect(goiLivak.comparisons[0].pRaw).toBeCloseTo(expectedWelch.p, 12);
    expect(Math.abs(goiLivak.comparisons[0].pRaw - wrongFcWelch.p)).toBeGreaterThan(1e-4);

    // Exact Pfaffl-Vandesompele check with unequal efficiencies: E_GOI = 1.90 (90%), E_R1 = 2.00, E_R2 = 1.95
    // For Trt_1: calMean(GOI)=25, calMean(R1)=20, calMean(R2)=22
    // RQ_GOI = 1.90^(25 - 23) = 1.90^2 = 3.61
    // RQ_R1  = 2.00^(20 - 21) = 0.50
    // RQ_R2  = 1.95^(22 - 23) = 1/1.95
    // NF     = sqrt(0.50 * (1 / 1.95))
    // NRQ    = 3.61 / NF
    const pfaffl = analyzeQpcrDataset(ds, {
      refGenes: ['R1', 'R2'],
      calibratorCondition: 'Control',
      method: 'pfaffl',
      customEfficiencies: { GOI: 0.9, R1: 1.0, R2: 0.95 },
    });
    const expectedNrq = Math.pow(1.9, 2) / Math.sqrt(Math.pow(2.0, -1) * Math.pow(1.95, -1));
    expect(pfaffl.targetResults[0].byCondition['Treated'].replicates[0].pfafflRatio).toBeCloseTo(expectedNrq, 6);
    expect(pfaffl.targetResults[0].byCondition['Treated'].replicates[0].relativeExpression).toBeCloseTo(expectedNrq, 6);
  });

  it('runs one-way ANOVA + Holm-adjusted pairwise Welch tests when > 2 conditions exist', () => {
    const conds = [
      { name: 'Control', cqs: [25.0, 25.1, 24.9] },
      { name: 'LowDose', cqs: [23.8, 24.0, 23.9] },
      { name: 'HighDose', cqs: [21.9, 22.1, 22.0] },
    ];
    const wells: QpcrWell[] = [];
    let idx = 0;
    for (const c of conds) {
      c.cqs.forEach((cq, rIdx) => {
        const sample = `${c.name}_${rIdx + 1}`;
        wells.push({
          well: formatWell(Math.floor(idx / 12), idx % 12),
          row: Math.floor(idx / 12),
          col: idx % 12,
          sample,
          condition: c.name,
          bioRep: String(rIdx + 1),
          target: 'ACTB',
          task: 'Unknown',
          cq: 19.0,
          quantity: null,
        });
        idx++;
        wells.push({
          well: formatWell(Math.floor(idx / 12), idx % 12),
          row: Math.floor(idx / 12),
          col: idx % 12,
          sample,
          condition: c.name,
          bioRep: String(rIdx + 1),
          target: 'VEGFA',
          task: 'Unknown',
          cq,
          quantity: null,
        });
        idx++;
      });
    }

    const ds: QpcrDataset = {
      name: '3-Group Dose Study',
      sourceFormat: 'generic-cq',
      instrument: 'Test',
      wells,
      amplification: null,
      melt: null,
      parseNotes: [],
    };

    const res = analyzeQpcrDataset(ds, { refGenes: ['ACTB'], calibratorCondition: 'Control', method: 'livak' });
    const tr = res.targetResults[0];
    expect(tr.anova).not.toBeNull();
    const expectedAnova = oneWayAnova([
      [6.0, 6.1, 5.9],
      [4.8, 5.0, 4.9],
      [2.9, 3.1, 3.0],
    ]);
    expect(tr.anova!.f).toBeCloseTo(expectedAnova.f, 6);
    expect(tr.anova!.p).toBeCloseTo(expectedAnova.p, 10);
    expect(tr.comparisons.length).toBe(2);

    const expectedAdj = holmCorrection(tr.comparisons.map((c) => c.pRaw));
    expect(tr.comparisons[0].pAdjusted).toBeCloseTo(expectedAdj[0], 10);
    expect(tr.comparisons[1].pAdjusted).toBeCloseTo(expectedAdj[1], 10);
  });

  it('fits standard curve OLS regression and exact efficiency + 95% CI matching stats.ts', () => {
    const stdWells: QpcrWell[] = [
      { well: 'H07', row: 7, col: 6, sample: 'S1', condition: 'Standard', bioRep: '1', target: 'ACTB', task: 'Standard', cq: 16.0, quantity: 1e5 },
      { well: 'H08', row: 7, col: 7, sample: 'S2', condition: 'Standard', bioRep: '1', target: 'ACTB', task: 'Standard', cq: 19.35, quantity: 1e4 },
      { well: 'H09', row: 7, col: 8, sample: 'S3', condition: 'Standard', bioRep: '1', target: 'ACTB', task: 'Standard', cq: 22.62, quantity: 1e3 },
      { well: 'H10', row: 7, col: 9, sample: 'S4', condition: 'Standard', bioRep: '1', target: 'ACTB', task: 'Standard', cq: 25.98, quantity: 1e2 },
      { well: 'H11', row: 7, col: 10, sample: 'S5', condition: 'Standard', bioRep: '1', target: 'ACTB', task: 'Standard', cq: 29.30, quantity: 1e1 },
    ];
    const sc = fitStandardCurve('ACTB', stdWells)!;
    expect(sc).not.toBeNull();
    const fitDirect = linearRegression([1, 2, 3, 4, 5], [29.30, 25.98, 22.62, 19.35, 16.0]);
    expect(sc.fit.slope).toBeCloseTo(fitDirect.slope, 10);
    expect(sc.fit.r2).toBeCloseTo(fitDirect.r2, 10);
    expect(sc.efficiency).toBeCloseTo(Math.pow(10, -1 / fitDirect.slope) - 1, 10);
    expect(sc.efficiencyCi95[0]).toBeCloseTo(Math.pow(10, -1 / fitDirect.slopeCi95[0]) - 1, 10);
    expect(sc.efficiencyCi95[1]).toBeCloseTo(Math.pow(10, -1 / fitDirect.slopeCi95[1]) - 1, 10);
  });
});

describe('qPCRMap MIQE Methods & Code Export', () => {
  it('generates MIQE-compliant methods text and executable R, Python, CLI, and parameter log', () => {
    const demo = createDemoQpcrDataset();
    const analysis = analyzeQpcrDataset(demo, { method: 'pfaffl' });

    const methods = buildMiqeMethodsText(demo, analysis, 'log2');
    expect(methods).toContain('MIQE');
    expect(methods).toContain('Vandesompele');
    expect(methods).toContain('Pfaffl');
    expect(methods).toContain('strictly on biological-replicate');
    expect(methods).toContain('Holm–Bonferroni');
    expect(methods).toContain('F12');

    const bundle = buildQpcrCodeExport({
      dataset: demo,
      analysis,
      yScale: 'log2',
      ampLogScale: false,
      showPlateHeatmap: true,
    });
    expect(bundle.r).toContain('quant_method      <- "pfaffl"');
    expect(bundle.r).toContain('p.adjust(p_raw, method = "holm")');
    expect(bundle.r).toContain('c("ACTB", "GAPDH")');

    expect(bundle.python).toContain('QUANT_METHOD = "pfaffl"');
    expect(bundle.python).toContain('multipletests');
    expect(bundle.python).toContain('savgol_filter');

    expect(bundle.cli).toContain('Rscript');
    expect(bundle.params).toContain('Standard Curves');
    expect(bundle.params).toContain('VEGFA');
  });

  it('handles pre-derived CFX melt CSV, QuantStudio tidy melt, invalid inputs, and degenerate standard curves', () => {
    const temps = Array.from({ length: 71 }, (_, i) => Number((60 + i * 0.5).toFixed(1)));
    const gauss = (T: number, mu: number, s: number, amp: number) => amp * Math.exp(-0.5 * ((T - mu) / s) ** 2);

    // Pre-computed -dF/dT wide format (Bio-Rad CFX Melt Curve Derivative Results)
    const cfxDeriv = [
      ',Temperature,A01,A02',
      ...temps.map((T) => `,${T},${gauss(T, 85.2, 1.1, 420).toFixed(2)},${(gauss(T, 85.2, 1.1, 350) + gauss(T, 73.0, 1.0, 180)).toFixed(2)}`),
    ].join('\n');
    const parsedDeriv = parseMeltCurves(cfxDeriv, 'CFX_Melt_Curve_Derivative_Results.csv');
    expect(parsedDeriv.melt.rawDerivative).toBeDefined();
    expect(detectMeltPeaks(temps, parsedDeriv.melt.rawDerivative!['A01'])[0].tm).toBeCloseTo(85.2, 0);
    expect(detectMeltPeaks(temps, parsedDeriv.melt.rawDerivative!['A02']).length).toBe(2);

    // QuantStudio tidy melt format
    const qsMelt = [
      '* Instrument Name = QuantStudio 7',
      'Well\tWell Position\tReading\tTemperature\tFluorescence\tDerivative',
      ...temps.map((T, idx) => `1\tB2\t${idx + 1}\t${T}\t${(1000 - idx * 10).toFixed(1)}\t${gauss(T, 82.4, 1.0, 300).toFixed(2)}`),
    ].join('\n');
    const parsedQsMelt = parseMeltCurves(qsMelt, 'qs_melt.txt');
    expect(parsedQsMelt.melt.rawDerivative?.['B02']?.length).toBe(71);
    expect(detectMeltPeaks(temps, parsedQsMelt.melt.rawDerivative!['B02'])[0].tm).toBeCloseTo(82.4, 0);

    // Malformed table throws clear error
    expect(() => parseQpcrCqTable('foo,bar\n1,2', 'bad.csv')).toThrow(/Could not find a qPCR Cq table header/);

    // Degenerate standard curve (< 3 points or non-negative slope) returns null
    expect(fitStandardCurve('X', [])).toBeNull();
    const badSlope: QpcrWell[] = [
      { well: 'A01', row: 0, col: 0, sample: 'S1', condition: 'Standard', bioRep: '1', target: 'X', task: 'Standard', cq: 20, quantity: 10 },
      { well: 'A02', row: 0, col: 1, sample: 'S2', condition: 'Standard', bioRep: '1', target: 'X', task: 'Standard', cq: 25, quantity: 100 },
      { well: 'A03', row: 0, col: 2, sample: 'S3', condition: 'Standard', bioRep: '1', target: 'X', task: 'Standard', cq: 30, quantity: 1000 },
    ];
    expect(fitStandardCurve('X', badSlope)).toBeNull();
  });

  it('exports both named and default QpcrMapStudio and passes 6/6 Nature & Cell QC audits + EPS export', () => {
    expect(QpcrMapStudio).toBe(QpcrMapDefault);

    const presets = [
      { ...DEFAULT_STYLE_OVERRIDES, journalId: 'nature' as const, column: 'double' as const, heightScale: 1.0 },
      { ...DEFAULT_STYLE_OVERRIDES, journalId: 'nature' as const, column: 'double' as const, heightScale: 1.4 },
      { ...DEFAULT_STYLE_OVERRIDES, journalId: 'cell' as const, column: 'single' as const, heightScale: 1.0 },
    ];

    for (const style of presets) {
      const config = buildFigureConfig(style);
      const html = renderToStaticMarkup(
        React.createElement(QpcrMapStudio, {
          config,
          styleState: style,
          onUpdateStyle: () => {},
        }),
      );
      const doc = new DOMParser().parseFromString(html, 'text/html');
      const plateSvg = Array.from(doc.querySelectorAll('svg')).find((s) =>
        s.querySelector('[data-panel-label="true"]'),
      ) as unknown as SVGSVGElement | undefined;
      expect(plateSvg).toBeDefined();

      const qc = runNatureQCAudit(plateSvg!, config);
      expect(qc.items.filter((i) => !i.passed)).toEqual([]);
      expect(qc.passedAll).toBe(true);
      expect(qc.score).toBe('6/6');

      const eps = buildVectorEps(plateSvg!, config);
      expect(eps).toContain('%!PS-Adobe-3.0 EPSF-3.0');
      expect(eps).toContain('/Helvetica-Bold findfont');
    }
  });
});
