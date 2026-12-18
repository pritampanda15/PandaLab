import { describe, expect, it } from 'vitest';
import { buildFigureConfig, formatPanelLabel } from '../lib/journalPresets';
import { buildVectorEps, encodeRgbTiff } from '../lib/figureExporter';
import { parseFcsBuffer, generateDemoCohort } from '../modules/flowmap/fcsParser';
import { createDemoPlasmidAndSanger, designCloningPrimers, parseGenBank, parseAb1Buffer } from '../modules/clonemap/cloneEngine';
import { generateDemoSpr, generateDemoItc, generateDemoDsf, parseBindingCsv } from '../modules/bindmap/kineticsEngine';
import { generateDemoNmr, parseJcampDx, processNmrSpectrum, fftRadix2 } from '../modules/nmrmap/nmrEngine';
import { createDemoBlotRgba, analyzeBlotMembrane, createDemoFluoroRgba, analyzeFluorescence, decodeBaselineTiff } from '../modules/blotmap/imagingEngine';

describe('PandaLab Journal Specifications & Exporters', () => {
  it('enforces Nature vs Cell/ACS/Science/Elsevier physical mm widths, palettes, and panel label casing', () => {
    const nat = buildFigureConfig('nature', 'double', 'nature-npg');
    expect(nat.widthMm).toBe(183);
    expect(formatPanelLabel(0, nat.journal)).toBe('a');
    expect(nat.journal.panelLabelPt).toBe(8);
    expect(nat.colors.red).toBe('#E64B35');

    const okabe = buildFigureConfig('acs', 'single', 'okabe-ito');
    expect(okabe.widthMm).toBe(82.5);
    expect(formatPanelLabel(1, okabe.journal)).toBe('B');
    expect(okabe.colors.blue).toBe('#0072B2');

    const els = buildFigureConfig('elsevier', 'double', 'tol-bright');
    expect(els.widthMm).toBe(190);
    expect(els.paletteSpec.cvdSafe).toBe(true);
  });

  it('encodes valid baseline RGB TIFF and round-trips through TIFF decoder', () => {
    const rgba = new Uint8ClampedArray([
      255, 0, 0, 255,   0, 255, 0, 255,
      0, 0, 255, 255,   128, 128, 128, 255,
    ]);
    const tiff = encodeRgbTiff(2, 2, rgba, 300);
    const decoded = decodeBaselineTiff(tiff.buffer as ArrayBuffer);
    expect(decoded.width).toBe(2);
    expect(decoded.height).toBe(2);
    expect(decoded.rgba[0]).toBe(255);
    expect(decoded.rgba[5]).toBe(255);
    expect(decoded.rgba[10]).toBe(255);
  });

  it('generates valid EPS Level 2 vector PostScript with BoundingBox and Helvetica', () => {
    const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    svg.setAttribute('viewBox', '0 0 518.74 300');
    const txt = document.createElementNS('http://www.w3.org/2000/svg', 'text');
    txt.setAttribute('x', '12');
    txt.setAttribute('y', '20');
    txt.setAttribute('font-size', '8');
    txt.setAttribute('font-weight', 'bold');
    txt.textContent = 'a';
    svg.appendChild(txt);
    const eps = buildVectorEps(svg, buildFigureConfig('nature', 'double', 'nature-npg'));
    expect(eps).toContain('%!PS-Adobe-3.0 EPSF-3.0');
    expect(eps).toContain('%%BoundingBox: 0 0 519 300');
    expect(eps).toContain('/Helvetica-Bold findfont');
  });
});

describe('FlowMap Binary FCS 3.1 Parser & Cytometry Engine', () => {
  it('parses a real binary FCS 3.1 buffer with Float32 events', () => {
    const textSeg = '/$TOT/4/$PAR/2/$DATATYPE/F/$BYTEORD/1,2,3,4/$P1N/FSC-A/$P1B/32/$P1R/262144/$P2N/PE-A/$P2S/PD-1-PE/$P2B/32/$P2R/262144/';
    const textStart = 58;
    const textEnd = textStart + textSeg.length - 1;
    const dataStart = textEnd + 1;
    const dataBytes = 4 * 2 * 4;
    const dataEnd = dataStart + dataBytes - 1;
    const header =
      'FCS3.1    ' +
      String(textStart).padStart(8, ' ') +
      String(textEnd).padStart(8, ' ') +
      String(dataStart).padStart(8, ' ') +
      String(dataEnd).padStart(8, ' ') +
      '       0       0';

    const buf = new ArrayBuffer(dataEnd + 1);
    const u8 = new Uint8Array(buf);
    for (let i = 0; i < header.length; i++) u8[i] = header.charCodeAt(i);
    for (let i = 0; i < textSeg.length; i++) u8[textStart + i] = textSeg.charCodeAt(i);
    const dv = new DataView(buf);
    const vals = [50000, 120, 80000, 4500, 120000, 18000, 160000, 32000];
    vals.forEach((v, idx) => dv.setFloat32(dataStart + idx * 4, v, true));

    const parsed = parseFcsBuffer(buf, 'test_pbmc.fcs', 150, true);
    expect(parsed.version).toBe('FCS3.1');
    expect(parsed.eventCount).toBe(4);
    expect(parsed.channels.length).toBe(2);
    expect(parsed.channels[1].stainName).toBe('PD-1-PE');
    expect(parsed.channels[0].raw[2]).toBeCloseTo(120000, 0);
  });

  it('generates 24,000-event PBMC cohorts cleanly', () => {
    const cohort = generateDemoCohort('tumor', 202);
    expect(cohort.eventCount).toBe(24000);
    expect(cohort.channels.length).toBe(7);
  });
});

describe('CloneMap GenBank / AB1 / Primer Engine', () => {
  it('parses GenBank files and designs valid Gibson/Golden Gate primers', () => {
    const gbk = [
      'LOCUS       pTest_Vec               120 bp    DNA     circular SYN 17-DEC-2026',
      'FEATURES             Location/Qualifiers',
      '     promoter        1..25',
      '                     /label="CMV Promoter"',
      '     CDS             30..95',
      '                     /label="KRAS_ORF"',
      'ORIGIN',
      '        1 gctagcgaat tcagtcagtc agtcagtcga tgactgaata taaacttgtg gtagttggag',
      '       61 ctggtggcgt aggcaagagt gccttgacga tacagggatc cctcgagtaa gcggccgcat',
      '//',
    ].join('\n');
    const p = parseGenBank(gbk, 'pTest.gbk');
    expect(p.name).toBe('pTest_Vec');
    expect(p.length).toBe(120);
    expect(p.features.length).toBe(2);
    expect(p.uniqueSites.some((s) => s.enzyme === 'EcoRI')).toBe(true);

    const primers = designCloningPrimers(p, p.features[1], 'gibson');
    expect(primers.length).toBe(2);
    expect(primers[0].tmAnneal).toBeGreaterThan(40);
  });

  it('detects KRAS c.34G>T SNP in demo Sanger chromatogram', () => {
    const { sanger } = createDemoPlasmidAndSanger();
    expect(sanger.variants.length).toBe(1);
    expect(sanger.variants[0].refBase).toBe('G');
    expect(sanger.variants[0].readBase).toBe('T');
  });

  it('parses a minimal valid binary ABIF (.ab1) chromatogram', () => {
    const seq = 'ACGTTAGCTA';
    const nBases = seq.length;
    const traceLen = nBases * 4;
    const dataOffset = 128;
    const entriesCount = 8;
    const payloadStart = dataOffset + entriesCount * 28;
    const buf = new ArrayBuffer(payloadStart + 1024);
    const dv = new DataView(buf);
    const u8 = new Uint8Array(buf);
    'ABIF'.split('').forEach((c, i) => (u8[i] = c.charCodeAt(0)));
    dv.setInt32(18, entriesCount, false);
    dv.setInt32(26, dataOffset, false);

    let cursor = payloadStart;
    const writeEntry = (idx: number, tag: string, num: number, elemSize: number, count: number, bytes: Uint8Array) => {
      const base = dataOffset + idx * 28;
      for (let i = 0; i < 4; i++) u8[base + i] = tag.charCodeAt(i);
      dv.setInt32(base + 4, num, false);
      dv.setInt16(base + 8, 2, false);
      dv.setInt16(base + 10, elemSize, false);
      dv.setInt32(base + 12, count, false);
      dv.setInt32(base + 16, bytes.length, false);
      if (bytes.length <= 4) {
        u8.set(bytes, base + 20);
      } else {
        dv.setInt32(base + 20, cursor, false);
        u8.set(bytes, cursor);
        cursor += bytes.length;
      }
    };

    writeEntry(0, 'FWO_', 1, 1, 4, new Uint8Array([71, 65, 84, 67])); // GATC
    writeEntry(1, 'PBAS', 2, 1, nBases, new TextEncoder().encode(seq));
    writeEntry(2, 'PCON', 2, 1, nBases, new Uint8Array(nBases).fill(50));
    const ploc = new Uint8Array(nBases * 2);
    const plocDv = new DataView(ploc.buffer);
    for (let i = 0; i < nBases; i++) plocDv.setUint16(i * 2, i * 4 + 2, false);
    writeEntry(3, 'PLOC', 2, 2, nBases, ploc);
    for (let ch = 0; ch < 4; ch++) {
      const tr = new Uint8Array(traceLen * 2);
      writeEntry(4 + ch, 'DATA', 9 + ch, 2, traceLen, tr);
    }

    const parsed = parseAb1Buffer(buf, 'clone.ab1', 'GGGG' + seq + 'CCCC');
    expect(parsed.bases).toBe(seq);
    expect(parsed.alignedStartBp).toBe(5);
    expect(parsed.variants.length).toBe(0);
  });
});

describe('BindMap Global Nonlinear Kinetics & Thermodynamics', () => {
  it('converges accurately on 1:1 Langmuir SPR kinetics with high R^2', () => {
    const spr = generateDemoSpr('antibody');
    expect(spr.rSquared).toBeGreaterThan(0.99);
    expect(spr.kdNm).toBeGreaterThan(1);
    expect(spr.kdNm).toBeLessThan(10);
    expect(spr.qcFlags.length).toBe(3);
  });

  it('converges accurately on ITC Wiseman isotherm & NanoDSF shift', () => {
    const itc = generateDemoItc();
    expect(itc.rSquared).toBeGreaterThan(0.95);
    expect(itc.deltaH).toBeLessThan(-5);
    expect(itc.deltaG).toBeLessThan(-5);

    const dsf = generateDemoDsf();
    expect(dsf.deltaTm).toBeGreaterThan(5);
  });

  it('parses uploaded SPR CSV cleanly', () => {
    const csv = 'Time_s,5nM,20nM,80nM\n0,0,0,0\n20,12,35,68\n40,21,54,84\n60,28,66,91\n80,25,60,82\n100,22,53,74\n120,19,46,66';
    const res = parseBindingCsv(csv, 'custom_spr.csv', 'spr');
    expect(res.spr).toBeDefined();
    expect(res.spr!.traces.length).toBe(3);
  });
});

describe('NMRMap JCAMP-DX, FFT & J-Coupling Engine', () => {
  it('identifies multiplets, J-coupling constants, and formats ACS SI text', () => {
    const spec = generateDemoNmr('ibuprofen_ester');
    const proc = processNmrSpectrum(spec, 0, 0, true, 12, 1);
    expect(proc.multiplets.length).toBeGreaterThan(5);
    expect(proc.acsText).toContain('¹H NMR (500 MHz, CDCl3) δ');
    expect(proc.acsText).toContain('Hz');
  });

  it('parses JCAMP-DX files and executes Radix-2 FFT cleanly', () => {
    const jdx = '##TITLE=Test\n##.OBSERVE FREQUENCY=400\n##FIRSTX=8.0\n##LASTX=0.0\n##XYDATA=(X++(Y..Y))\n8.0 1 2 1 0 1 5 20 5 1 0 1 1 0 1 2 1\n##END=';
    const spec = parseJcampDx(jdx, 'sample.jdx');
    expect(spec.freqMHz).toBe(400);
    expect(spec.ppm.length).toBe(16);

    const re = new Float32Array([1, 1, 1, 1, 0, 0, 0, 0]);
    const im = new Float32Array(8);
    fftRadix2(re, im);
    expect(re[0]).toBeCloseTo(4, 3);
  });
});

describe('BlotMap & FluoroMap Imaging Engines', () => {
  it('quantifies Western blot lane densitometry and fluorescence colocalization', () => {
    const rawBlot = createDemoBlotRgba();
    const blot = analyzeBlotMembrane('demo.tif', rawBlot.width, rawBlot.height, rawBlot.rgba);
    expect(blot.lanes.length).toBe(6);
    expect(blot.treatMean).toBeLessThan(blot.ctrlMean * 0.5);

    const rawFl = createDemoFluoroRgba();
    const fl = analyzeFluorescence('cells.tif', rawFl.width, rawFl.height, rawFl.rgba);
    expect(fl.pearsonR).toBeGreaterThan(0.5);
    expect(fl.mandersM1).toBeGreaterThan(0.5);
  });
});
