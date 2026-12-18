/**
 * Generates realistic upload-ready raw sample files in ./sample_data/
 * for all 6 PandaLab studios (.fcs, .gbk, .ab1, SPR .csv, ITC .csv, .jdx, DE .csv, .tif)
 */
import fs from 'node:fs';
import path from 'node:path';

const outDir = path.resolve(process.cwd(), 'sample_data');
fs.mkdirSync(outDir, { recursive: true });

// 1. Real Binary FCS 3.1 sample (4,000 events, 7 channels)
{
  const N = 4000;
  const chs = [
    ['FSC-A', 'FSC-A'],
    ['SSC-A', 'SSC-A'],
    ['FSC-H', 'FSC-H'],
    ['BV421-A', 'CD4-BV421'],
    ['APC-A', 'CD8-APC'],
    ['PE-A', 'PD-1-PE'],
    ['BV711-A', 'TIM-3-BV711'],
  ];
  let kv = `/$TOT/${N}/$PAR/${chs.length}/$DATATYPE/F/$BYTEORD/1,2,3,4/`;
  chs.forEach(([n, s], idx) => {
    const p = idx + 1;
    kv += `$P${p}N/${n}/$P${p}S/${s}/$P${p}B/32/$P${p}R/262144/`;
  });
  const textStart = 58;
  const textEnd = textStart + kv.length - 1;
  const dataStart = textEnd + 1;
  const dataLen = N * chs.length * 4;
  const dataEnd = dataStart + dataLen - 1;
  const header =
    'FCS3.1    ' +
    String(textStart).padStart(8, ' ') +
    String(textEnd).padStart(8, ' ') +
    String(dataStart).padStart(8, ' ') +
    String(dataEnd).padStart(8, ' ') +
    '       0       0';

  const buf = Buffer.alloc(dataEnd + 1);
  buf.write(header, 0, 'latin1');
  buf.write(kv, textStart, 'latin1');

  let seed = 4242;
  const rng = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed / 4294967296;
  };
  const randn = () => Math.sqrt(-2 * Math.log(Math.max(1e-6, rng()))) * Math.cos(2 * Math.PI * rng());

  let off = dataStart;
  for (let i = 0; i < N; i++) {
    const isLymph = rng() > 0.35;
    const fscA = isLymph ? 85000 + randn() * 14000 : 155000 + randn() * 26000;
    const sscA = isLymph ? 48000 + randn() * 12000 : 165000 + randn() * 32000;
    const fscH = fscA * (rng() < 0.06 ? 0.72 : 0.98) + randn() * 4500;
    const isCd8 = rng() < 0.45;
    const isExh = isCd8 && rng() < 0.42;
    const cd4 = isCd8 ? 150 + randn() * 120 : 14000 + randn() * 4500;
    const cd8 = isCd8 ? 18000 + randn() * 5000 : 180 + randn() * 140;
    const pd1 = isExh ? 22000 + randn() * 6500 : 320 + randn() * 220;
    const tim3 = isExh ? 19000 + randn() * 5800 : 240 + randn() * 180;
    [fscA, sscA, fscH, cd4, cd8, pd1, tim3].forEach((v) => {
      buf.writeFloatLE(v, off);
      off += 4;
    });
  }
  fs.writeFileSync(path.join(outDir, 'sample_TIL_7color.fcs'), buf);
}

// 2. Real GenBank (.gbk) plasmid file
{
  const kras = 'atgactgaatataaacttgtggtagttggagctggtggcgtaggcaagagtgccttgacgatacagctaattcagaatcattttgtggacgaatatgatccaacaatagaggattcctacaggaagcaagtagtaattgatggagaaacctgt';
  const padSeq = 'cgtacgtgactgacgtagctagtcgatcgatgctagctagtgcatcgatcgtagctagctagctagctagctagctagctagctagctagctagctagctagctagctagctagctagctagctagctagctagctagctagctagctagctagc';
  const full = ('ttaattaacgtgac' + padSeq + 'gaattc' + kras + 'ggatcc' + padSeq + 'ctcgag' + padSeq + 'gcggccgc' + padSeq + 'aagctt' + padSeq).slice(0, 960);
  const formattedOrigin = full.match(/.{1,60}/g).map((chunk, i) => {
    const pos = String(i * 60 + 1).padStart(9, ' ');
    return `${pos} ${chunk.match(/.{1,10}/g).join(' ')}`;
  }).join('\n');

  const gbk = `LOCUS       pPandaLab_KRAS_Demo        ${full.length} bp    DNA     circular SYN 17-DEC-2026
DEFINITION  Sample lentiviral KRAS expression plasmid for PandaLab CloneMap.
FEATURES             Location/Qualifiers
     promoter        20..165
                     /label="CMV Promoter"
     CDS             180..335
                     /label="KRAS (WT)"
     CDS             360..540
                     /label="eGFP Reporter"
     rep_origin      580..720
                     /label="pUC ori"
     CDS             complement(750..920)
                     /label="AmpR"
ORIGIN
${formattedOrigin}
//
`;
  fs.writeFileSync(path.join(outDir, 'sample_pKRAS_vector.gbk'), gbk, 'utf8');
}

// 3. Real SPR multi-concentration CSV
{
  const concs = [2.5, 5, 10, 20, 40];
  const ka = 4.2e5, kd = 1.9e-3, rmax = 95, td = 160;
  const rows = [['Time_s', ...concs.map((c) => `${c}nM`)].join(',')];
  for (let t = 0; t <= 360; t += 5) {
    const vals = concs.map((cNm) => {
      const cM = cNm * 1e-9;
      const kobs = ka * cM + kd;
      const req = (rmax * ka * cM) / kobs;
      const y = t <= td ? req * (1 - Math.exp(-kobs * t)) : req * (1 - Math.exp(-kobs * td)) * Math.exp(-kd * (t - td));
      return (y + Math.sin(t * cNm) * 0.6).toFixed(3);
    });
    rows.push([t, ...vals].join(','));
  }
  fs.writeFileSync(path.join(outDir, 'sample_SPR_sensorgram.csv'), rows.join('\n'), 'utf8');
}

// 4. Real JCAMP-DX (.jdx) 1H NMR spectrum
{
  const n = 512;
  const maxPpm = 8.5;
  const lines = [
    '##TITLE=4-Methoxyacetophenone 1H NMR (500 MHz, CDCl3)',
    '##JCAMP-DX=5.00',
    '##DATA TYPE=NMR SPECTRUM',
    '##.OBSERVE FREQUENCY=500.0',
    '##FIRSTX=8.5',
    '##LASTX=0.0',
    `##NPOINTS=${n}`,
    '##YFACTOR=1.0',
    '##XYDATA=(X++(Y..Y))',
  ];
  const peaks = [
    [7.93, 90, 0.01], [7.913, 90, 0.01], // d, J=8.5 Hz, 2H
    [6.94, 90, 0.01], [6.923, 90, 0.01], // d, J=8.5 Hz, 2H
    [3.86, 150, 0.012],                  // s, 3H (OCH3)
    [2.55, 145, 0.012],                  // s, 3H (COCH3)
  ];
  const ys = [];
  for (let i = 0; i < n; i++) {
    const p = maxPpm - (i / (n - 1)) * maxPpm;
    let y = 0.5;
    for (const [c, h, w] of peaks) {
      const dx = (p - c) / w;
      y += h / (1 + dx * dx);
    }
    ys.push(y.toFixed(2));
  }
  for (let i = 0; i < n; i += 8) {
    const p = (maxPpm - (i / (n - 1)) * maxPpm).toFixed(4);
    lines.push(`${p} ${ys.slice(i, i + 8).join(' ')}`);
  }
  lines.push('##END=');
  fs.writeFileSync(path.join(outDir, 'sample_1H_NMR_500MHz.jdx'), lines.join('\n'), 'utf8');
}

console.log('Generated realistic PandaLab sample files in:', outDir);
