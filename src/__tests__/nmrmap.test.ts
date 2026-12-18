import { describe, expect, it } from 'vitest';
import React, { act } from 'react';
import { createRoot } from 'react-dom/client';
import { deflate } from 'pako';
import { buildFigureConfig, DEFAULT_STYLE_OVERRIDES } from '../lib/journalPresets';
import { runNatureQCAudit } from '../lib/figureExporter';
import { setProjectSlice } from '../lib/projectStore';
import { NmrMapStudio } from '../modules/nmrmap/NmrMapStudio';
import {
  compute2DProjections,
  computeMarchingSquaresContours,
  computeSolventReferenceOffset,
  fftRadix2,
  generateDemo13C,
  generateDemo2D,
  generateDemoNmr,
  getSolventReference,
  isJcamp2D,
  normalizeSolventName,
  parse2DNmrCsv,
  parseBruker2D,
  parseBrukerBinary,
  parseBrukerParams,
  parseJcamp2D,
  parseJcampDx,
  parseNmrCsv,
  processNmrSpectrum,
} from '../modules/nmrmap/nmrEngine';
import { analyzeSmiles, computeEsiAdducts, suggestPeakAssignments } from '../modules/nmrmap/chemEngine';
import {
  decodeBase64ToBytes,
  decodeMzMlBinaryArray,
  extractXic,
  generateDemoLcMs,
  matchAdductsToScan,
  parseLcMsCsv,
  parseMzML,
} from '../modules/nmrmap/lcmsEngine';
import { buildLcMsCodeExport, buildNmr1DCodeExport, buildNmr2DCodeExport } from '../modules/nmrmap/codegen';

/** Helper to encode Uint8Array to base64 in tests */
function bytesToBase64(bytes: Uint8Array): string {
  const chars = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';
  let out = '';
  for (let i = 0; i < bytes.length; i += 3) {
    const b0 = bytes[i];
    const b1 = i + 1 < bytes.length ? bytes[i + 1] : 0;
    const b2 = i + 2 < bytes.length ? bytes[i + 2] : 0;
    const triple = (b0 << 16) | (b1 << 8) | b2;
    out += chars[(triple >> 18) & 63];
    out += chars[(triple >> 12) & 63];
    out += i + 1 < bytes.length ? chars[(triple >> 6) & 63] : '=';
    out += i + 2 < bytes.length ? chars[triple & 63] : '=';
  }
  return out;
}

describe('NMRMap Metadata Parsing, Bruker GRPDLY & Solvent Referencing', () => {
  it('normalizes canonical solvent names and returns Fulmer et al. reference shifts', () => {
    expect(normalizeSolventName('<CDCl3>')).toBe('CDCl3');
    expect(normalizeSolventName('DMSO')).toBe('DMSO-d6');
    expect(normalizeSolventName('chloroform-d')).toBe('CDCl3');
    expect(normalizeSolventName('MeOD-d4')).toBe('CD3OD');
    expect(normalizeSolventName('D2O')).toBe('D2O');

    expect(getSolventReference('CDCl3')?.h1Ppm).toBe(7.26);
    expect(getSolventReference('CDCl3')?.c13Ppm).toBe(77.16);
    expect(getSolventReference('DMSO-d6')?.h1Ppm).toBe(2.50);
    expect(getSolventReference('DMSO-d6')?.c13Ppm).toBe(39.52);
    expect(getSolventReference('D2O')?.h1Ppm).toBe(4.79);
    expect(getSolventReference('D2O')?.c13Ppm).toBeNull();
    expect(getSolventReference('CD3OD')?.h1Ppm).toBe(3.31);
    expect(getSolventReference('CD3OD')?.c13Ppm).toBe(49.00);
  });

  it('parses JCAMP-DX real metadata (.OBSERVE FREQUENCY, .SOLVENT NAME, .OBSERVE NUCLEUS, $SOLVENT, HZ->PPM)', () => {
    const jdx = [
      '##TITLE=Authentic 600MHz Sample',
      '##.OBSERVE FREQUENCY= 600.13',
      '##.OBSERVE NUCLEUS= ^1H',
      '##.SOLVENT NAME= DMSO',
      '##XUNITS= HZ',
      '##FIRSTX= 6001.3',
      '##LASTX= 0.0',
      '##YFACTOR= 0.5',
      '##XYDATA=(X++(Y..Y))',
      '6001.3 2 4 10 4 2 0 0 2 8 20 8 2 0 0 2 4',
      '##END=',
    ].join('\n');

    const spec = parseJcampDx(jdx, 'real.jdx');
    expect(spec.freqMHz).toBeCloseTo(600.13, 2);
    expect(spec.solvent).toBe('DMSO-d6');
    expect(spec.nucleus).toBe('1H');
    expect(spec.metadataSource).toBe('jcamp');
    expect(spec.ppm[0]).toBeCloseTo(10.0, 2);
    expect(spec.ppm[spec.ppm.length - 1]).toBeCloseTo(0.0, 2);
    expect(spec.real[9]).toBeCloseTo(10.0, 2); // 20 * 0.5
  });

  it('parses JCAMP-DX $SOLVENT and ASDF SQZ/DIF/DUP compressed lines', () => {
    const jdx = [
      '##TITLE=ASDF Compressed 13C',
      '##.OBSERVE FREQUENCY= 150.9',
      '##.OBSERVE NUCLEUS= ^13C',
      '##$SOLVENT= <CD3OD>',
      '##XUNITS= PPM',
      '##FIRSTX= 200',
      '##LASTX= 0',
      '##XYDATA=(X++(Y..Y))',
      '200 A0J5T0a5A0B0C0D0E0F0G0H0',
      '##END=',
    ].join('\n');
    const spec = parseJcampDx(jdx, 'c13_asdf.jdx');
    expect(spec.nucleus).toBe('13C');
    expect(spec.solvent).toBe('CD3OD');
    expect(spec.freqMHz).toBeCloseTo(150.9, 1);
    expect(spec.ppm.length).toBeGreaterThanOrEqual(12);
    expect(spec.real[0]).toBe(10); // A0 = 10
    expect(spec.real[1]).toBe(25); // +J5 = +15 -> 10 + 15 = 25
  });

  it('parses Bruker acqus and procs files including legacy DECIM/DSPFVS GRPDLY fallback', () => {
    const acqusText = [
      '##TITLE= Parameter file',
      '##$SFO1= 400.132471',
      '##$BF1= 400.13',
      '##$SW= 16.0',
      '##$O1= 2400.78',
      '##$NUC1= <1H>',
      '##$SOLVENT= <CDCl3>',
      '##$GRPDLY= 67.9841766',
      '##$BYTORDA= 0',
      '##$PULPROG= <zg30>',
    ].join('\n');
    const acqus = parseBrukerParams(acqusText);
    expect(acqus.sfo1).toBeCloseTo(400.132, 3);
    expect(acqus.sw).toBe(16.0);
    expect(acqus.o1).toBeCloseTo(2400.78, 2);
    expect(acqus.nuc1).toBe('1H');
    expect(acqus.solvent).toBe('CDCl3');
    expect(acqus.grpdly).toBeCloseTo(67.984, 3);

    const legacyAcqus = parseBrukerParams('##$GRPDLY= -1\n##$DECIM= 16\n##$DSPFVS= 12\n');
    expect(legacyAcqus.grpdly).toBeCloseTo(71.6, 1);

    const procs = parseBrukerParams('##$OFFSET= 12.5\n##$SW_p= 6402.08\n##$SF= 400.13\n##$BYTORDP= 1\n##$NC_proc= -2\n##$SI= 1024\n');
    expect(procs.offset).toBe(12.5);
    expect(procs.bytordp).toBe(1);
    expect(procs.ncProc).toBe(-2);
    expect(procs.si).toBe(1024);
  });

  it('transforms Bruker fid with GRPDLY group-delay correction into pure positive absorption peak at exact ppm', () => {
    const nTotal = 512;
    const grpdly = 12.65;
    const dInt = Math.floor(grpdly);
    // Synthesize a single delayed complex resonance at normalized frequency f0 = +0.125 cycles/sample
    // With O1P = 5.0 ppm and SW = 12.0 ppm -> peak expected at 5.0 + 0.125 * 12.0 = 6.50 ppm!
    const f0 = 0.125;
    const buf = new ArrayBuffer(nTotal * 8);
    const dv = new DataView(buf);
    for (let n = 0; n < nTotal; n++) {
      if (n < dInt) {
        dv.setInt32(n * 8, 0, true);
        dv.setInt32(n * 8 + 4, 0, true);
      } else {
        const t = n - grpdly;
        const env = 100000 * Math.exp(-t / 90);
        const angle = 2 * Math.PI * f0 * t;
        dv.setInt32(n * 8, Math.round(env * Math.cos(angle)), true);
        dv.setInt32(n * 8 + 4, Math.round(env * Math.sin(angle)), true);
      }
    }

    const acqus = parseBrukerParams(
      '##$SFO1= 500.0\n##$BF1= 500.0\n##$SW= 12.0\n##$O1P= 5.0\n##$NUC1= <1H>\n##$SOLVENT= <CDCl3>\n##$GRPDLY= 12.65\n##$BYTORDA= 0\n',
    );
    const spec = parseBrukerBinary(buf, 'fid', acqus);
    expect(spec.metadataSource).toBe('bruker');
    expect(spec.grpdlyApplied).toBeCloseTo(12.65, 2);
    expect(spec.freqMHz).toBe(500);
    expect(spec.solvent).toBe('CDCl3');

    // Find global max in real channel: should be positive (absorption mode, not inverted/dispersive) and near 6.50 ppm
    let maxIdx = 0;
    let maxVal = -Infinity;
    let minVal = Infinity;
    for (let i = 0; i < spec.real.length; i++) {
      if (spec.real[i] > maxVal) {
        maxVal = spec.real[i];
        maxIdx = i;
      }
      if (spec.real[i] < minVal) minVal = spec.real[i];
    }
    expect(spec.ppm[maxIdx]).toBeCloseTo(6.5, 1);
    // Pure absorption peak has positive max much larger than any negative lobe
    expect(maxVal).toBeGreaterThan(Math.abs(minVal) * 4);
  });

  it('parses Bruker 1r binary with procs OFFSET, SW_p, BYTORDP (big-endian), and NC_proc scaling', () => {
    const n = 128;
    const buf = new ArrayBuffer(n * 4);
    const dv = new DataView(buf);
    for (let i = 0; i < n; i++) dv.setInt32(i * 4, i === 64 ? 4000 : 10, false); // big-endian
    const procs = parseBrukerParams('##$OFFSET= 10.0\n##$SW_p= 5000\n##$SF= 500\n##$BYTORDP= 1\n##$NC_proc= -1\n##$NUC1= <1H>\n##$SOLVENT= <D2O>\n');
    const spec = parseBrukerBinary(buf, '1r', undefined, procs);
    expect(spec.ppm[0]).toBeCloseTo(10.0, 3);
    expect(spec.ppm[spec.ppm.length - 1]).toBeCloseTo(0.0, 3);
    expect(spec.real[64]).toBeCloseTo(2000, 1); // 4000 * 2^-1
    expect(spec.solvent).toBe('D2O');
  });

  it('computes 1-click solvent residual reference offset and shifts peaks accurately', () => {
    // 1H Aspirin in DMSO-d6: drift by +0.08 ppm -> DMSO residual (2.50) shifts to 2.58 and auto-snaps back
    const demo = generateDemoNmr('aspirin');
    const shifted = processNmrSpectrum(demo, 0, 0, true, 10, 1, { ppmOffset: 0.08 });
    const refRes = computeSolventReferenceOffset(shifted.ppm, shifted.intensity, 'DMSO-d6', '1H');
    expect(refRes.ok).toBe(true);
    expect(refRes.targetPpm).toBe(2.5);
    expect(refRes.deltaPpm).toBeCloseTo(-0.08, 2);

    // 13C Ibuprofen Ester in CDCl3: drift by +1.20 ppm -> CDCl3 residual (77.16) shifts to 78.36 and auto-snaps back
    const demo13c = generateDemo13C('ibuprofen_ester', '13C');
    const shifted13c = processNmrSpectrum(demo13c, 0, 0, true, 10, 1, { ppmOffset: 1.2 });
    const ref13c = computeSolventReferenceOffset(shifted13c.ppm, shifted13c.intensity, 'CDCl3', '13C');
    expect(ref13c.ok).toBe(true);
    expect(ref13c.targetPpm).toBe(77.16);
    expect(ref13c.deltaPpm).toBeCloseTo(-1.2, 1);

    // D2O in 13C should report clean error (no 13C residual)
    const d2o13c = computeSolventReferenceOffset(shifted.ppm, shifted.intensity, 'D2O', '13C');
    expect(d2o13c.ok).toBe(false);
    expect(d2o13c.message).toContain('D₂O');
  });

  it('parses 1D NMR CSV and executes radix-2 FFT accurately', () => {
    const csv = Array.from({ length: 32 }, (_, i) => `${(i * 0.25).toFixed(2)},${i === 16 ? 100 : 1}`).join('\n');
    const spec = parseNmrCsv(csv, 'test_1h.csv');
    expect(spec.ppm[0]).toBeGreaterThan(spec.ppm[spec.ppm.length - 1]);
    expect(spec.nucleus).toBe('1H');

    const re = new Float32Array([1, 1, 1, 1, 0, 0, 0, 0]);
    const im = new Float32Array(8);
    fftRadix2(re, im);
    expect(re[0]).toBeCloseTo(4, 4);
  });
});

describe('NMRMap 13C Decoupled & DEPT-135 Modes', () => {
  it('generates 220 -> 0 ppm 13C spectrum with decoupled singlet peak picking and ACS 13C SI text', () => {
    const spec13c = generateDemo13C('ibuprofen_ester', '13C');
    expect(spec13c.ppm[0]).toBeCloseTo(220, 1);
    expect(spec13c.ppm[spec13c.ppm.length - 1]).toBeCloseTo(0, 1);
    expect(spec13c.nucleus).toBe('13C');

    const proc = processNmrSpectrum(spec13c, 0, 0, true, 12, 1, {
      assignments: { 'c-0': 'C1' },
    });
    expect(proc.multiplets.length).toBeGreaterThanOrEqual(11);
    // Decoupled: NO J-coupling multiplet grouping
    expect(proc.multiplets.every((m) => m.pattern === 's' && m.jHz.length === 0)).toBe(true);
    expect(proc.acsText).toContain('¹³C{¹H} NMR (126 MHz, CDCl3) δ');
    expect(proc.acsText).toContain('174.8 (C1)');
    expect(proc.acsText).not.toContain('J =');
  });

  it('processes DEPT-135 with CH/CH3 positive (up), CH2 negative (down), and quaternary carbons absent', () => {
    const dept = generateDemo13C('ibuprofen_ester', 'DEPT-135');
    const proc = processNmrSpectrum(dept, 0, 0, true, 15, 1);

    const upPeaks = proc.multiplets.filter((m) => m.deptPhase === 'up');
    const downPeaks = proc.multiplets.filter((m) => m.deptPhase === 'down');
    expect(upPeaks.length).toBeGreaterThanOrEqual(6); // Ar-CH x2, alpha-CH, iBu-CH, 3x CH3
    expect(downPeaks.length).toBe(2); // O-CH2 (60.7) and iBu-CH2 (44.6)

    // Verify exact CH2 positions
    const downShifts = downPeaks.map((m) => m.centerPpm).sort((a, b) => b - a);
    expect(downShifts[0]).toBeCloseTo(60.7, 0);
    expect(downShifts[1]).toBeCloseTo(44.6, 0);

    // Quaternary carbonyl (174.8 ppm) must NOT appear in DEPT-135
    expect(proc.multiplets.some((m) => m.centerPpm > 160)).toBe(false);
    expect(proc.acsText).toContain('DEPT-135 NMR (126 MHz, CDCl3) δ');
    expect(proc.acsText).toContain('(CH₂)');
    expect(proc.acsText).toContain('(CH/CH₃)');
  });
});

describe('NMRMap True 2D NMR Parsing & Marching-Squares Contours', () => {
  it('generates simulated COSY and multiplicity-edited HSQC with signed contours and F1/F2 projections', () => {
    const cosy = generateDemo2D('ibuprofen_ester', 'COSY');
    expect(cosy.simulated).toBe(true);
    expect(cosy.f1Proj.length).toBe(cosy.rows);
    expect(cosy.f2Proj.length).toBe(cosy.cols);

    const hsqc = generateDemo2D('ibuprofen_ester', 'HSQC');
    expect(hsqc.simulated).toBe(true);
    expect(hsqc.f1Nucleus).toBe('13C');
    expect(hsqc.f2Nucleus).toBe('1H');

    const contours = computeMarchingSquaresContours(hsqc.matrix, hsqc.rows, hsqc.cols, {
      nLevels: 5,
      baseFraction: 0.12,
      includeNegative: true,
    });
    const posLevels = contours.filter((l) => l.sign === 1);
    const negLevels = contours.filter((l) => l.sign === -1);
    expect(posLevels.length).toBeGreaterThanOrEqual(3);
    expect(negLevels.length).toBeGreaterThanOrEqual(3);
    expect(posLevels[0].polylines.length).toBeGreaterThan(0);
    expect(negLevels[0].polylines.length).toBeGreaterThan(0);
  });

  it('extracts closed marching-squares contours on an exact analytic 2D peak & saddle', () => {
    const rows = 20;
    const cols = 20;
    const mat = new Float32Array(rows * cols);
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        // Positive peak at (6, 6), negative peak at (14, 14)
        const d1 = (r - 6) ** 2 + (c - 6) ** 2;
        const d2 = (r - 14) ** 2 + (c - 14) ** 2;
        mat[r * cols + c] = Math.exp(-d1 / 6) - Math.exp(-d2 / 6);
      }
    }
    const levels = computeMarchingSquaresContours(mat, rows, cols, {
      nLevels: 3,
      baseFraction: 0.2,
      includeNegative: true,
    });
    expect(levels.some((l) => l.sign === 1)).toBe(true);
    expect(levels.some((l) => l.sign === -1)).toBe(true);
    for (const lvl of levels) {
      for (const poly of lvl.polylines) {
        expect(poly.length).toBeGreaterThanOrEqual(4);
        // All coordinates normalized inside [0, 1]
        for (const [x, y] of poly) {
          expect(x).toBeGreaterThanOrEqual(0);
          expect(x).toBeLessThanOrEqual(1);
          expect(y).toBeGreaterThanOrEqual(0);
          expect(y).toBeLessThanOrEqual(1);
        }
      }
    }
    const { f1Proj, f2Proj } = compute2DProjections(mat, rows, cols);
    expect(f1Proj[6]).toBeGreaterThan(0.8);
    expect(f1Proj[14]).toBeLessThan(-0.8);
    expect(f2Proj[6]).toBeGreaterThan(0.8);
  });

  it('parses 2D CSV matrices, JCAMP-DX NTUPLES, and submatrix-tiled Bruker 2rr + procs/proc2s', () => {
    // 1. 2D CSV
    const csv2d = [
      'f1\\f2,8.0,6.0,4.0,2.0',
      '120.0,0.9,0.1,0.0,0.0',
      '80.0,0.0,0.2,0.0,0.0',
      '40.0,0.0,0.0,-0.8,0.1',
      '10.0,0.0,0.0,0.0,0.7',
    ].join('\n');
    const parsedCsv = parse2DNmrCsv(csv2d, 'hsqc_matrix.csv');
    expect(parsedCsv.experiment).toBe('HSQC');
    expect(parsedCsv.simulated).toBe(false);
    expect(parsedCsv.rows).toBe(4);
    expect(parsedCsv.cols).toBe(4);
    expect(parsedCsv.matrix[2 * 4 + 2]).toBeCloseTo(-0.8, 3);

    // 2. JCAMP-DX NTUPLES
    const ntuples = [
      '##TITLE=Test 2D COSY NTUPLES',
      '##.OBSERVE FREQUENCY= 500',
      '##.SOLVENT NAME= CDCl3',
      '##NTUPLES= NMR SPECTRUM',
      '##FIRST= 8.0, 8.0, 0',
      '##LAST= 0.0, 0.0, 100',
      '##FACTOR= 1, 1, 1',
      '##PAGE= F1=8.0',
      '##DATA TABLE= (F2++(Y..Y)), PROFILE',
      '8.0 100 10 0 0',
      '##PAGE= F1=5.3',
      '##DATA TABLE= (F2++(Y..Y)), PROFILE',
      '8.0 10 90 15 0',
      '##PAGE= F1=2.6',
      '##DATA TABLE= (F2++(Y..Y)), PROFILE',
      '8.0 0 15 80 10',
      '##PAGE= F1=0.0',
      '##DATA TABLE= (F2++(Y..Y)), PROFILE',
      '8.0 0 0 10 95',
      '##END NTUPLES=',
      '##END=',
    ].join('\n');
    expect(isJcamp2D(ntuples)).toBe(true);
    const parsedJdx2d = parseJcamp2D(ntuples, 'cosy.jdx');
    expect(parsedJdx2d.rows).toBe(4);
    expect(parsedJdx2d.cols).toBe(4);
    expect(parsedJdx2d.experiment).toBe('COSY');
    expect(parsedJdx2d.matrix[0]).toBe(100);

    // 3. Bruker 2rr with submatrix tiling (8x8 matrix stored as 4x4 XDIM tiles)
    const rows = 8;
    const cols = 8;
    const xdim = 4;
    const buf = new ArrayBuffer(rows * cols * 4);
    const dv = new DataView(buf);
    // Place a unique marker peak at logical (r=5, c=6) -> tile (br=1, bc=1), local (lr=1, lc=2)
    const tileIdx = (1 * 2 + 1) * (xdim * xdim) + (1 * xdim + 2);
    dv.setInt32(tileIdx * 4, 12345, true);

    const procs = parseBrukerParams('##$SI= 8\n##$XDIM= 4\n##$OFFSET= 10.0\n##$SW_p= 5000\n##$SF= 500\n##$BYTORDP= 0\n');
    const proc2s = parseBrukerParams('##$SI= 8\n##$XDIM= 4\n##$OFFSET= 160.0\n##$SW_p= 20160\n##$SF= 126\n##$BYTORDP= 0\n');
    const parsed2rr = parseBruker2D(buf, '2rr', procs, proc2s);
    expect(parsed2rr.experiment).toBe('HSQC');
    expect(parsed2rr.matrix[5 * cols + 6]).toBe(12345);
    expect(parsed2rr.f2Ppm[0]).toBeCloseTo(10.0, 2);
    expect(parsed2rr.f1Ppm[0]).toBeCloseTo(160.0, 1);
  });
});

describe('NMRMap OpenChemLib Structure & Shift Estimation Engine', () => {
  it('parses SMILES, computes exact formula/mass/adducts, extracts vector SVG, and estimates 1H/13C shifts', () => {
    const ibu = analyzeSmiles('CCOC(=O)C(C)c1ccc(CC(C)C)cc1');
    expect(ibu.formula).toBe('C15H22O2');
    expect(ibu.exactMass).toBeCloseTo(234.16198, 4);
    expect(ibu.molecularWeight).toBeCloseTo(234.34, 1);
    expect(ibu.drawing.lines.length).toBeGreaterThan(15);
    expect(ibu.drawing.atomCoords.length).toBe(17);

    // Check ESI adducts
    const mh = ibu.adducts.find((a) => a.name === '[M+H]+')!;
    const mna = ibu.adducts.find((a) => a.name === '[M+Na]+')!;
    const mMinusH = ibu.adducts.find((a) => a.name === '[M-H]-')!;
    expect(mh.mz).toBeCloseTo(235.1693, 3);
    expect(mna.mz).toBeCloseTo(257.1512, 3);
    expect(mMinusH.mz).toBeCloseTo(233.1547, 3);

    // Check estimated proton shifts (all flagged isEstimate: true, total H = 22)
    expect(ibu.protonGroups.every((g) => g.isEstimate)).toBe(true);
    const totalEstH = ibu.protonGroups.reduce((s, g) => s + g.count, 0);
    expect(totalEstH).toBe(22);
    // Aromatic protons should estimate near ~7.0 ppm, O-CH2 near ~4.1 ppm
    expect(ibu.protonGroups.some((g) => g.environment === 'Ar-H' && g.estimatedPpm > 6.8 && g.estimatedPpm < 7.6)).toBe(true);
    expect(ibu.protonGroups.some((g) => g.estimatedPpm > 3.8 && g.estimatedPpm < 4.5)).toBe(true);

    // Auto-suggest assignments for 1H and DEPT-135
    const demo1h = processNmrSpectrum(generateDemoNmr('ibuprofen_ester'), 0, 0, true, 12, 1);
    const assign1h = suggestPeakAssignments(demo1h.multiplets, ibu.protonGroups, '1H');
    expect(Object.keys(assign1h).length).toBeGreaterThanOrEqual(6);

    const demoDept = processNmrSpectrum(generateDemo13C('ibuprofen_ester', 'DEPT-135'), 0, 0, true, 15, 1);
    const assignDept = suggestPeakAssignments(demoDept.multiplets, ibu.carbonGroups, '13C');
    // Negative DEPT peaks must only be assigned to CH2 carbon groups!
    for (const pk of demoDept.multiplets) {
      if (pk.deptPhase === 'down' && assignDept[pk.id]) {
        const grp = ibu.carbonGroups.find((g) => g.id === assignDept[pk.id]);
        expect(grp?.deptType).toBe('CH2');
      }
    }
  });

  it('computes adducts directly and rejects invalid SMILES cleanly', () => {
    const adducts = computeEsiAdducts(180.04226);
    expect(adducts.find((a) => a.name === '[M+H]+')?.mz).toBeCloseTo(181.0495, 3);
    expect(() => analyzeSmiles('')).toThrow();
    expect(() => analyzeSmiles('not_a_smiles(((')).toThrow();
  });
});

describe('NMRMap LC-MS mzML, CSV, XIC & Adduct Verification Engine', () => {
  it('decodes 32-bit and 64-bit IEEE-754 mzML binary arrays both uncompressed and zlib-compressed', () => {
    const vals = [123.4567, 235.1693, 257.1512];

    // 64-bit zlib
    const b64Buf = new ArrayBuffer(vals.length * 8);
    const dv64 = new DataView(b64Buf);
    vals.forEach((v, i) => dv64.setFloat64(i * 8, v, true));
    const z64 = bytesToBase64(deflate(new Uint8Array(b64Buf)));
    const dec64 = decodeMzMlBinaryArray(z64, 64, true);
    expect(dec64.length).toBe(3);
    expect(dec64[1]).toBeCloseTo(235.1693, 4);

    // 32-bit uncompressed
    const b32Buf = new ArrayBuffer(vals.length * 4);
    const dv32 = new DataView(b32Buf);
    vals.forEach((v, i) => dv32.setFloat32(i * 4, v, true));
    const u32 = bytesToBase64(new Uint8Array(b32Buf));
    const dec32 = decodeMzMlBinaryArray(u32, 32, false);
    expect(dec32[2]).toBeCloseTo(257.1512, 2);

    // Raw base64 round-trip
    expect(Array.from(decodeBase64ToBytes(bytesToBase64(new Uint8Array([1, 2, 3, 255]))))).toEqual([1, 2, 3, 255]);
  });

  it('parses a real HUPO-PSI .mzML document with zlib-compressed 64-bit m/z and 32-bit intensity arrays', () => {
    const encode64Zlib = (arr: number[]) => {
      const buf = new ArrayBuffer(arr.length * 8);
      const dv = new DataView(buf);
      arr.forEach((v, i) => dv.setFloat64(i * 8, v, true));
      return bytesToBase64(deflate(new Uint8Array(buf)));
    };
    const encode32Zlib = (arr: number[]) => {
      const buf = new ArrayBuffer(arr.length * 4);
      const dv = new DataView(buf);
      arr.forEach((v, i) => dv.setFloat32(i * 4, v, true));
      return bytesToBase64(deflate(new Uint8Array(buf)));
    };

    const mzmlXml = `<?xml version="1.0" encoding="utf-8"?>
<indexedmzML xmlns="http://psi.hupo.org/ms/mzml">
  <mzML version="1.1.0">
    <run id="demo_run">
      <spectrumList count="2">
        <spectrum index="0" id="scan=1" defaultArrayLength="2">
          <cvParam accession="MS:1000511" name="ms level" value="1"/>
          <cvParam accession="MS:1000130" name="positive scan"/>
          <scanList count="1">
            <scan>
              <cvParam accession="MS:1000016" name="scan start time" value="120.0" unitAccession="UO:0000010" unitName="second"/>
            </scan>
          </scanList>
          <binaryDataArrayList count="2">
            <binaryDataArray>
              <cvParam accession="MS:1000523" name="64-bit float"/>
              <cvParam accession="MS:1000574" name="zlib compression"/>
              <cvParam accession="MS:1000514" name="m/z array"/>
              <binary>${encode64Zlib([149.023, 200.1])}</binary>
            </binaryDataArray>
            <binaryDataArray>
              <cvParam accession="MS:1000521" name="32-bit float"/>
              <cvParam accession="MS:1000574" name="zlib compression"/>
              <cvParam accession="MS:1000515" name="intensity array"/>
              <binary>${encode32Zlib([1000, 500])}</binary>
            </binaryDataArray>
          </binaryDataArrayList>
        </spectrum>
        <spectrum index="1" id="scan=2" defaultArrayLength="2">
          <cvParam accession="MS:1000511" name="ms level" value="1"/>
          <cvParam accession="MS:1000130" name="positive scan"/>
          <scanList count="1">
            <scan>
              <cvParam accession="MS:1000016" name="scan start time" value="6.15" unitAccession="UO:0000031" unitName="minute"/>
            </scan>
          </scanList>
          <binaryDataArrayList count="2">
            <binaryDataArray>
              <cvParam accession="MS:1000523" name="64-bit float"/>
              <cvParam accession="MS:1000574" name="zlib compression"/>
              <cvParam accession="MS:1000514" name="m/z array"/>
              <binary>${encode64Zlib([235.1696, 257.1515])}</binary>
            </binaryDataArray>
            <binaryDataArray>
              <cvParam accession="MS:1000521" name="32-bit float"/>
              <cvParam accession="MS:1000574" name="zlib compression"/>
              <cvParam accession="MS:1000515" name="intensity array"/>
              <binary>${encode32Zlib([50000, 22000])}</binary>
            </binaryDataArray>
          </binaryDataArrayList>
        </spectrum>
      </spectrumList>
    </run>
  </mzML>
</indexedmzML>`;

    const ds = parseMzML(mzmlXml, 'sample.mzML');
    expect(ds.simulated).toBe(false);
    expect(ds.scans.length).toBe(2);
    expect(ds.scans[0].rtMin).toBeCloseTo(2.0, 2); // 120s -> 2.0 min
    expect(ds.scans[1].rtMin).toBeCloseTo(6.15, 2);
    expect(ds.scans[1].tic).toBeCloseTo(72000, 0);

    const xic = extractXic(ds, 235.1693, 0.02);
    expect(xic.apexScanIdx).toBe(1);
    expect(xic.apexRtMin).toBeCloseTo(6.15, 2);
    expect(xic.maxIntensity).toBeCloseTo(50000, 0);

    const matches = matchAdductsToScan(ds.scans[1], 234.16198, 10);
    const mh = matches.find((m) => m.adduct.name === '[M+H]+')!;
    const mna = matches.find((m) => m.adduct.name === '[M+Na]+')!;
    expect(mh.matched).toBe(true);
    expect(Math.abs(mh.ppmError!)).toBeLessThan(5);
    expect(mna.matched).toBe(true);
    expect(Math.abs(mna.ppmError!)).toBeLessThan(5);
  });

  it('parses LC-MS CSV formats (3-col long, 2-col MS spectrum, 2-col chromatogram) and demo LC-MS', () => {
    const longCsv = 'rt,mz,intensity\n1.0,149.0,2000\n2.5,235.169,45000\n2.5,257.151,15000';
    const dLong = parseLcMsCsv(longCsv, 'long.csv');
    expect(dLong.scans.length).toBe(2);
    expect(dLong.chromatogramOnly).toBe(false);

    const msCsv = 'mz,intensity\n161.13,12000\n235.1695,95000\n257.1510,35000';
    const dMs = parseLcMsCsv(msCsv, 'spectrum.csv');
    expect(dMs.scans.length).toBe(1);
    expect(dMs.scans[0].basePeakMz).toBeCloseTo(235.1695, 3);

    const chromCsv = 'time,intensity\n0.0,100\n2.0,5000\n4.0,200';
    const dChrom = parseLcMsCsv(chromCsv, 'tic.csv');
    expect(dChrom.chromatogramOnly).toBe(true);
    expect(dChrom.scans.length).toBe(3);

    const demo = generateDemoLcMs('ibuprofen_ester');
    expect(demo.simulated).toBe(true);
    const apexScan = demo.scans[demo.defaultSelectedScanIdx];
    const matches = matchAdductsToScan(apexScan, 234.16198, 10);
    expect(matches.find((m) => m.adduct.name === '[M+H]+')?.matched).toBe(true);
    expect(matches.find((m) => m.adduct.name === '[M+Na]+')?.matched).toBe(true);
  });
});

describe('NMRMap Reproducible Code Export (Python nmrglue/pyteomics & R)', () => {
  it('generates reproducible Python, R, and parameter logs for 1D, 2D, and LC-MS views', () => {
    const spec = generateDemoNmr('ibuprofen_ester');
    const proc = processNmrSpectrum(spec, 5, -2, true, 12, 1, { ppmOffset: 0.02, assignments: { 'm-0': 'H1' } });
    const struct = analyzeSmiles(spec.smiles);

    const c1d = buildNmr1DCodeExport({
      spectrum: { ...spec, metadataSource: 'bruker', grpdlyApplied: 67.98 },
      processed: proc,
      experiment: '1H',
      phase0: 5,
      phase1: -2,
      baselineOn: true,
      thresholdPct: 12,
      ppmOffset: 0.02,
      structure: struct,
      assignments: { 'm-0': 'H1' },
    });
    expect(c1d.python).toContain('import nmrglue as ng');
    expect(c1d.python).toContain('remove_digital_filter');
    expect(c1d.r).toContain('library(ggplot2)');
    expect(c1d.params).toContain('C15H22O2');
    expect(c1d.params).toContain('m-0 -> H1');

    const spec2d = generateDemo2D('ibuprofen_ester', 'HSQC');
    const c2d = buildNmr2DCodeExport({
      spec2D: spec2d,
      baseLevelPct: 10,
      nLevels: 5,
      levelFactor: 1.55,
      structure: struct,
    });
    expect(c2d.python).toContain('ax.contour');
    expect(c2d.r).toContain('contour(');
    expect(c2d.params).toContain('SIMULATED DEMO MATRIX');

    const lcms = generateDemoLcMs('ibuprofen_ester');
    const xic = extractXic(lcms, 235.1693, 0.05);
    const matches = matchAdductsToScan(lcms.scans[lcms.defaultSelectedScanIdx], struct.exactMass, 15);
    const cLcms = buildLcMsCodeExport({
      dataset: lcms,
      xic,
      selectedScanIdx: lcms.defaultSelectedScanIdx,
      ppmTolerance: 15,
      structure: struct,
      adductMatches: matches,
    });
    expect(cLcms.python).toContain('from pyteomics import mzml');
    expect(cLcms.r).toContain('library(Spectra)');
    expect(cLcms.params).toContain('[M+H]+');
    expect(cLcms.params).toContain('MATCH');
  });
});

describe('NMRMapStudio SVG Nature QC Audit & heightScale Verification', () => {
  it('passes 6/6 Nature QC audit across 1H, 13C/DEPT-135, 2D, and LC-MS views and honors config.heightScale', () => {
    (globalThis as Record<string, unknown>).IS_REACT_ACT_ENVIRONMENT = true;
    const views = ['1h', '13c', '2d', 'lcms'] as const;
    for (const v of views) {
      setProjectSlice('nmrmap.view', v);
      if (v === '13c') setProjectSlice('nmrmap.c13Mode', 'DEPT-135');
      if (v === '2d') setProjectSlice('nmrmap.exp2DMode', 'HSQC');

      const host = document.createElement('div');
      document.body.appendChild(host);
      const root = createRoot(host);

      const style1 = { ...DEFAULT_STYLE_OVERRIDES, heightScale: 1.0 };
      const cfg1 = buildFigureConfig(style1);
      act(() => {
        root.render(
          React.createElement(NmrMapStudio, {
            config: cfg1,
            styleState: style1,
            onUpdateStyle: () => {},
          }),
        );
      });

      const pubSvg = Array.from(host.querySelectorAll('svg')).find((s) => s.querySelector('rect[data-bg="paper"]'));
      expect(pubSvg).toBeTruthy();
      const audit = runNatureQCAudit(pubSvg!, cfg1);
      expect(audit.passedAll, `View ${v} failed QC: ${JSON.stringify(audit.items)}`).toBe(true);
      const h1 = parseFloat((pubSvg!.getAttribute('viewBox') || '').split(/\s+/)[3]);

      const styleTall = { ...DEFAULT_STYLE_OVERRIDES, heightScale: 1.4 };
      const cfgTall = buildFigureConfig(styleTall);
      act(() => {
        root.render(
          React.createElement(NmrMapStudio, {
            config: cfgTall,
            styleState: styleTall,
            onUpdateStyle: () => {},
          }),
        );
      });
      const hTall = parseFloat((pubSvg!.getAttribute('viewBox') || '').split(/\s+/)[3]);
      expect(hTall).toBeGreaterThan(h1 * 1.25);

      act(() => {
        root.unmount();
      });
      host.remove();
    }
  });
});
