import { describe, expect, it } from 'vitest';
import {
  alignSangerToReference,
  analyzePrimerSecondaryStructure,
  analyzeTranslation,
  assembleSangerContig,
  bandedSmithWaterman,
  calcDoench2014Score,
  calcGcPercent,
  calcNetChargeAtPh,
  calcOligoTm,
  calcProteinMwKda,
  calcProteinPi,
  calcSantaLucia1998Tm,
  createDemoPlasmidAndSanger,
  createDemoSangerContig,
  designCloningPrimers,
  designCrisprGuides,
  ENZYME_DATABASE,
  gelMigrationY,
  mottQualityTrim,
  NEB_1KB_PLUS_LADDER,
  parseFasta,
  parseFastq,
  parseFastqMulti,
  parseGenBank,
  parseSnapGeneBuffer,
  realignSangerTrace,
  reverseComplement,
  scanAllRestrictionSites,
  scanRestrictionSites,
  translateSequence,
  virtualDigest,
} from '../modules/clonemap/cloneEngine';
import { generateCloneMapCode } from '../modules/clonemap/codegen';

/** Helper to assemble a real SnapGene binary `.dna` TLV buffer */
function buildSnapGeneDnaBuffer(opts: {
  sequence: string;
  circular: boolean;
  featuresXml?: string;
  notesXml?: string;
  corruptCookie?: boolean;
}): ArrayBuffer {
  const enc = new TextEncoder();
  const packets: { type: number; payload: Uint8Array }[] = [];

  // Packet 0x09: Cookie (14 bytes: 8-byte ASCII "SnapGene" + 3x uint16)
  const cookie = new Uint8Array(14);
  cookie.set(enc.encode(opts.corruptCookie ? 'NotSnapG' : 'SnapGene'), 0);
  const cdv = new DataView(cookie.buffer);
  cdv.setUint16(8, 1, false);
  cdv.setUint16(10, 14, false);
  cdv.setUint16(12, 14, false);
  packets.push({ type: 0x09, payload: cookie });

  // Packet 0x00: DNA sequence (1-byte topology flag + ASCII sequence)
  const seqBytes = enc.encode(opts.sequence);
  const dnaPayload = new Uint8Array(1 + seqBytes.length);
  dnaPayload[0] = opts.circular ? 0x01 : 0x00;
  dnaPayload.set(seqBytes, 1);
  packets.push({ type: 0x00, payload: dnaPayload });

  // Packet 0x0A: XML features
  if (opts.featuresXml) {
    packets.push({ type: 0x0a, payload: enc.encode(opts.featuresXml) });
  }

  // Packet 0x06: XML notes
  if (opts.notesXml) {
    packets.push({ type: 0x06, payload: enc.encode(opts.notesXml) });
  }

  const totalBytes = packets.reduce((sum, p) => sum + 5 + p.payload.length, 0);
  const buf = new ArrayBuffer(totalBytes);
  const u8 = new Uint8Array(buf);
  const dv = new DataView(buf);
  let offset = 0;
  for (const p of packets) {
    u8[offset] = p.type;
    dv.setUint32(offset + 1, p.payload.length, false);
    u8.set(p.payload, offset + 5);
    offset += 5 + p.payload.length;
  }
  return buf;
}

describe('CloneMap Restriction Enzyme Table & Virtual Digest', () => {
  it('provides >= 40 canonical restriction enzymes with valid sites and cut offsets', () => {
    expect(ENZYME_DATABASE.length).toBeGreaterThanOrEqual(40);
    for (const enz of ENZYME_DATABASE) {
      expect(enz.site).toMatch(/^[ACGT]{6,8}$/);
      expect(typeof enz.topCut).toBe('number');
      expect(typeof enz.bottomCut).toBe('number');
    }
    const bsaI = ENZYME_DATABASE.find((e) => e.name === 'BsaI');
    expect(bsaI?.palindromic).toBe(false);
    expect(bsaI?.topCut).toBe(7);
    expect(bsaI?.bottomCut).toBe(11);
  });

  it('scans palindromic, non-palindromic Type IIS (both strands), and circular wrap-around sites', () => {
    // EcoRI wrapping origin: 'TT' at start + 'GAA' at end -> no, 'TC' at start + 'GAAT' at end
    const wrapSeq = 'TC' + 'A'.repeat(40) + 'GAAT';
    const wrapCutsCirc = scanAllRestrictionSites(wrapSeq, true, ['EcoRI']);
    const wrapCutsLin = scanAllRestrictionSites(wrapSeq, false, ['EcoRI']);
    expect(wrapCutsCirc.length).toBe(1);
    expect(wrapCutsLin.length).toBe(0);

    // Non-palindromic BsaI forward (GGTCTC) and reverse (GAGACC)
    const typeIIsSeq = 'AAAAAAAAAA' + 'GGTCTC' + 'TTTTTTTTTTTT' + 'GAGACC' + 'AAAAAAAAAA';
    const bsaCuts = scanAllRestrictionSites(typeIIsSeq, false, ['BsaI']);
    expect(bsaCuts.length).toBe(2);
    expect(bsaCuts.map((c) => c.strand).sort()).toEqual([-1, 1]);
  });

  it('computes exact circular and linear virtual restriction digest fragments summing to plasmid length', () => {
    const { plasmid } = createDemoPlasmidAndSanger();

    // Single cut circular -> linearizes to 1 fragment of exact full length
    const singleCirc = virtualDigest(plasmid.sequence, ['EcoRI'], true);
    expect(singleCirc.cuts.length).toBe(1);
    expect(singleCirc.fragments.length).toBe(1);
    expect(singleCirc.fragments[0].sizeBp).toBe(plasmid.length);

    // Single cut linear -> 2 fragments summing to plasmid length
    const singleLin = virtualDigest(plasmid.sequence, ['EcoRI'], false);
    expect(singleLin.fragments.length).toBe(2);
    expect(singleLin.fragments.reduce((s, f) => s + f.sizeBp, 0)).toBe(plasmid.length);

    // 3-enzyme circular digest (EcoRI @ 1255, BamHI @ 1865, HindIII @ 3420) -> 3 fragments summing to 7420
    const tripleCirc = virtualDigest(plasmid.sequence, ['EcoRI', 'BamHI', 'HindIII'], true);
    expect(tripleCirc.fragments.length).toBe(3);
    expect(tripleCirc.fragments.reduce((s, f) => s + f.sizeBp, 0)).toBe(plasmid.length);
    // Exact sizes: BamHI(1865) - EcoRI(1255) = 610 bp; HindIII(3420) - BamHI(1865) = 1555 bp; wrap = 5255 bp
    expect(tripleCirc.fragments.map((f) => f.sizeBp)).toEqual([5255, 1555, 610]);

    // 0-cut circular flags uncutCircular
    const uncut = virtualDigest(plasmid.sequence, ['SwaI'], true);
    expect(uncut.fragments.length).toBe(1);
    expect(uncut.fragments[0].uncutCircular).toBe(true);
  });

  it('models NEB 1 kb Plus DNA ladder with monotonic log-linear agarose migration', () => {
    expect(NEB_1KB_PLUS_LADDER.length).toBe(19);
    expect(NEB_1KB_PLUS_LADDER[0].sizeBp).toBe(10000);
    expect(NEB_1KB_PLUS_LADDER[NEB_1KB_PLUS_LADDER.length - 1].sizeBp).toBe(100);
    const bright = NEB_1KB_PLUS_LADDER.filter((b) => b.referenceBright).map((b) => b.sizeBp);
    expect(bright).toEqual([3000, 1000, 500]);

    for (const gelPct of [0.8, 1.0, 1.5, 2.0]) {
      for (let i = 1; i < NEB_1KB_PLUS_LADDER.length; i++) {
        const yBig = gelMigrationY(NEB_1KB_PLUS_LADDER[i - 1].sizeBp, gelPct);
        const ySmall = gelMigrationY(NEB_1KB_PLUS_LADDER[i].sizeBp, gelPct);
        expect(ySmall).toBeGreaterThan(yBig);
      }
    }
  });
});

describe('CloneMap Multi-Read Sanger Contig, Mott Trimming & Banded Smith-Waterman', () => {
  it('trims low-quality 5′ and 3′ ends via Mott Phred algorithm', () => {
    const quals = [5, 6, 8, 9, 40, 45, 48, 50, 46, 44, 42, 48, 7, 5, 4];
    const trimmed = mottQualityTrim(quals, 20);
    expect(trimmed.trimStart).toBe(4);
    expect(trimmed.trimEnd).toBe(12);
    expect(trimmed.trimmedBases).toBe(7);

    // High-Q read retains all bases
    const allGood = mottQualityTrim([45, 50, 48, 46, 52], 20);
    expect(allGood.trimStart).toBe(0);
    expect(allGood.trimEnd).toBe(5);
    expect(allGood.trimmedBases).toBe(0);
  });

  it('performs affine-gap banded Smith-Waterman detecting SNPs, insertions, and deletions', () => {
    const ref = 'ACGTACGTGCTAGCTAGCTGATCGATCGATCGATCGTAGCTAGCTAGC';
    // 1) Exact match
    const exact = bandedSmithWaterman(ref, ref.slice(8, 36));
    expect(exact.refStart).toBe(8);
    expect(exact.mismatches).toBe(0);
    expect(exact.insertions).toBe(0);
    expect(exact.deletions).toBe(0);
    expect(exact.cigar).toBe('28=');

    // 2) Single SNP
    const snpRead = ref.slice(5, 18) + 'A' + ref.slice(19, 38); // mutate index 18 (G -> A)
    const snpAln = bandedSmithWaterman(ref, snpRead);
    expect(snpAln.mismatches).toBe(1);
    expect(snpAln.insertions).toBe(0);
    expect(snpAln.deletions).toBe(0);

    // 3) 2-bp insertion in read
    const insRead = ref.slice(4, 18) + 'TT' + ref.slice(18, 36);
    const insAln = bandedSmithWaterman(ref, insRead);
    expect(insAln.insertions).toBe(2);
    expect(insAln.deletions).toBe(0);
    expect(insAln.cigar).toContain('2I');

    // 4) 3-bp deletion in read
    const delRead = ref.slice(4, 16) + ref.slice(19, 38);
    const delAln = bandedSmithWaterman(ref, delRead);
    expect(delAln.deletions).toBe(3);
    expect(delAln.insertions).toBe(0);
    expect(delAln.cigar).toContain('3D');
  });

  it('auto-detects reverse-complement orientation and assembles a multi-read consensus contig', () => {
    const { plasmid, sangerReads } = createDemoPlasmidAndSanger();
    expect(sangerReads.length).toBe(3);
    expect(sangerReads[0].orientation).toBe('forward');
    expect(sangerReads[1].orientation).toBe('reverse-complement');
    expect(sangerReads[2].orientation).toBe('forward');

    // Reads 2 and 3 had low-Q ends trimmed by Mott Q20
    expect(sangerReads[1].trimStart).toBeGreaterThan(0);
    expect(sangerReads[1].trimEnd).toBeLessThan(sangerReads[1].rawLength);

    const contig = assembleSangerContig(sangerReads, plasmid.sequence);
    expect(contig.fwdReadCount).toBe(2);
    expect(contig.revReadCount).toBe(1);
    expect(contig.maxCoverage).toBe(3);
    expect(contig.variants.length).toBe(1);
    const g12c = contig.variants[0];
    expect(g12c.type).toBe('SNP');
    expect(g12c.plasmidBp).toBe(1313);
    expect(g12c.refAllele).toBe('G');
    expect(g12c.altAllele).toBe('T');
    expect(g12c.supportingReads).toBe(3);
    expect(g12c.fwdSupport).toBe(2);
    expect(g12c.revSupport).toBe(1);

    // Multi-record FASTQ parsing with both Fwd and RevComp + 1-bp deletion
    const refSlice = plasmid.sequence.slice(2000, 2060);
    const delSeq = refSlice.slice(0, 28) + refSlice.slice(29);
    const qDel = 'I'.repeat(delSeq.length);
    const fq = [
      '@read_fwd_del',
      delSeq,
      '+',
      qDel,
      '@read_rev_del',
      reverseComplement(delSeq),
      '+',
      qDel,
    ].join('\n');
    const fqReads = parseFastqMulti(fq, 'multi.fastq', plasmid.sequence, { qThreshold: 20 });
    expect(fqReads.length).toBe(2);
    expect(fqReads[0].orientation).toBe('forward');
    expect(fqReads[1].orientation).toBe('reverse-complement');
    const delContig = assembleSangerContig(fqReads, plasmid.sequence);
    expect(delContig.variants.some((v) => v.type === 'DEL' && v.supportingReads === 2)).toBe(true);

    // Single FASTQ and realignSangerTrace
    const singleFq = parseFastq(`@r1\n${refSlice}\n+\n${'I'.repeat(refSlice.length)}`, 'one.fq', plasmid.sequence);
    expect(singleFq.variants.length).toBe(0);
    const realigned = realignSangerTrace(sangerReads[1], plasmid.sequence, { qThreshold: 0 });
    expect(realigned.trimStart).toBe(0);
    expect(realigned.trimEnd).toBe(realigned.rawLength);

    // Direct createDemoSangerContig check
    const demoContigReads = createDemoSangerContig(plasmid, 20);
    expect(demoContigReads.length).toBe(3);

    // Direct alignSangerToReference insertion test on full 7.4 kb plasmid (exercises k-mer diagonal seeding + banded SW)
    const longSlice = plasmid.sequence.slice(2000, 2120); // 120 bp * 7420 bp > 250,000 cells -> banded SW path
    const insSeq = longSlice.slice(0, 50) + 'AA' + longSlice.slice(50);
    const insTrace = alignSangerToReference('ins.ab1', insSeq, Array(insSeq.length).fill(45), [], { A: [], C: [], G: [], T: [] }, plasmid.sequence);
    expect(insTrace.alignedStartBp).toBe(2001);
    expect(insTrace.variants.filter((v) => v.type === 'INS').length).toBe(2);
    expect(insTrace.cigar).toContain('2I');
  });
});

describe('CloneMap CRISPR Guide Designer & Published Doench 2014 Rule Set 1', () => {
  it('reproduces exact published Doench et al. (2014) Rule Set 1 reference test vectors', () => {
    // Reference test vectors from Doench et al. 2014 (Nat. Biotechnol. 32:1262-1267 / score_sgrna.py)
    expect(calcDoench2014Score('TATAGCTGCGATCTGAGGTAGGGAGGGACC')).toBeCloseTo(0.713089368437, 6);
    expect(calcDoench2014Score('TCCGCACCTGTCACGGTCGGGGCTTGGCGC')).toBeCloseTo(0.0189838463593, 6);
    expect(() => calcDoench2014Score('ACGT')).toThrow();
  });

  it('scans SpCas9 NGG and Cas12a TTTV on both strands with poly-T flags and plasmid-only off-targets', () => {
    const { plasmid } = createDemoPlasmidAndSanger();
    const kras = plasmid.features[1]; // KRAS (WT)

    const spGuides = designCrisprGuides(plasmid, { start: kras.start, end: kras.end }, 'SpCas9');
    expect(spGuides.length).toBeGreaterThan(10);
    expect(spGuides.some((g) => g.strand === 1)).toBe(true);
    expect(spGuides.some((g) => g.strand === -1)).toBe(true);
    for (const g of spGuides) {
      expect(g.spacer.length).toBe(20);
      expect(g.pam).toMatch(/^[ACGT]GG$/);
      expect(g.doench2014Score).not.toBeNull();
      expect(g.doench2014Score!).toBeGreaterThan(0);
      expect(g.doench2014Score!).toBeLessThan(1);
    }

    const cas12Guides = designCrisprGuides(plasmid, { start: kras.start, end: kras.end }, 'Cas12a');
    expect(cas12Guides.length).toBeGreaterThan(3);
    for (const g of cas12Guides) {
      expect(g.spacer.length).toBe(20);
      expect(g.pam).toMatch(/^TTT[ACG]$/);
      expect(g.doench2014Score).toBeNull(); // Doench 2014 applies to SpCas9 only
    }

    // Plant an exact duplicate spacer + TTTT poly-T guide to verify plasmid-local off-target & poly-T detection
    const dupSpacer = 'GCTAGCATGCTTTTACGATC';
    const testSeq =
      'AAAA' + dupSpacer + 'TGG' + 'CCC' + 'A'.repeat(40) + dupSpacer + 'AGG' + 'CCC' + 'A'.repeat(40);
    const pTest = parseFasta(`>dup\n${testSeq}`, 'dup.fa');
    const found = designCrisprGuides(pTest, { start: 1, end: 40 }, 'SpCas9');
    const hit = found.find((g) => g.spacer === dupSpacer);
    expect(hit).toBeDefined();
    expect(hit!.polyTFlag).toBe(true);
    expect(hit!.plasmidOffTargetExact).toBe(1);
    expect(hit!.plasmidOffTargetTotal).toBeGreaterThanOrEqual(1);
  });
});

describe('CloneMap 6-Frame Translation, Molecular Weight & Isoelectric Point', () => {
  it('translates all 6 reading frames accurately using NCBI Standard Genetic Code Table 1', () => {
    const krasN = 'ATGACTGAATATAAACTTGTGGTAGTTGGAGCTGGTGGCGTAGGCAAGAGTGCCTTGACGTAA';
    expect(translateSequence(krasN, 1)).toBe('MTEYKLVVVGAGGVGKSALT*');
    expect(translateSequence(krasN, 2).length).toBe(Math.floor((krasN.length - 1) / 3));
    expect(translateSequence(krasN, 3).length).toBe(Math.floor((krasN.length - 2) / 3));
    expect(translateSequence(krasN, -1)).toBe(translateSequence(reverseComplement(krasN), 1));
    expect(translateSequence(krasN, -2)).toBe(translateSequence(reverseComplement(krasN), 2));
    expect(translateSequence(krasN, -3)).toBe(translateSequence(reverseComplement(krasN), 3));
  });

  it('computes exact ExPASy average MW (kDa) and Bjellqvist 1993 isoelectric point (pI)', () => {
    // Glycine MW = 57.0519 + 18.01528 = 75.067 Da = 0.075 kDa
    expect(calcProteinMwKda('G')).toBeCloseTo(0.075, 3);
    // Alanine MW = 71.0788 + 18.01528 = 89.094 Da = 0.089 kDa
    expect(calcProteinMwKda('A')).toBeCloseTo(0.089, 3);

    // Acidic vs basic pI sanity + zero-net-charge root verification
    const acidicPi = calcProteinPi('DDDDDDDDDD');
    const basicPi = calcProteinPi('KKKKKKKKKK');
    expect(acidicPi).toBeLessThan(3.5);
    expect(basicPi).toBeGreaterThan(10.5);

    const { plasmid } = createDemoPlasmidAndSanger();
    const tr = analyzeTranslation(plasmid, plasmid.features[1], 1);
    expect(tr.proteinSeq.startsWith('MTEYKLVVVGAGGVGKSALT')).toBe(true);
    expect(tr.aaLength).toBe(188);
    expect(tr.stopCount).toBe(1);
    expect(tr.mwKda).toBeGreaterThan(18);
    expect(tr.mwKda).toBeLessThan(26);
    expect(Math.abs(calcNetChargeAtPh(tr.orfProteinSeq, tr.pI))).toBeLessThan(0.05);
  });
});

describe('CloneMap SantaLucia 1998 Nearest-Neighbor Tm, Primers & Secondary Structure', () => {
  it('computes SantaLucia (1998) nearest-neighbor Tm with salt, concentration, and symmetry effects', () => {
    const seq = 'GCTAGCTAGCTGATCGATCG'; // 20 nt, 55% GC
    const res50 = calcSantaLucia1998Tm(seq, { naMm: 50, oligoNm: 250 });
    const res100 = calcSantaLucia1998Tm(seq, { naMm: 100, oligoNm: 250 });
    const resHighConc = calcSantaLucia1998Tm(seq, { naMm: 50, oligoNm: 1000 });
    expect(res50.tmC).toBeGreaterThan(50);
    expect(res50.tmC).toBeLessThan(65);
    expect(res100.tmC).toBeGreaterThan(res50.tmC);
    expect(resHighConc.tmC).toBeGreaterThan(res50.tmC);
    expect(calcOligoTm(seq)).toBe(res50.tmC);

    // High-GC oligo melts higher than AT-rich oligo of same length
    const highGc = calcOligoTm('GCGCGCGCGCGCGCGCGCGC');
    const lowGc = calcOligoTm('ATATATATATATATATATAT');
    expect(highGc).toBeGreaterThan(lowGc + 25);

    // Palindromic self-complementary symmetry detection & exact SantaLucia 1998 dH / Tm check
    // 5'-GCATGCGCATGC-3' is its own reverse complement (dH = 0.2 - 98.2 = -98.0 kcal/mol, Tm ~ 47.4 C at 50 mM Na+, 250 nM)
    const pal = calcSantaLucia1998Tm('GCATGCGCATGC', { naMm: 50, oligoNm: 250 });
    expect(pal.selfComplementary).toBe(true);
    expect(pal.deltaH).toBeCloseTo(-98.0, 1);
    expect(pal.tmC).toBeCloseTo(47.4, 0);
  });

  it('designs Gibson, Golden Gate (BsaI/BsmBI/BbsI), and codon-targeted SDM primers with structure warnings', () => {
    const { plasmid } = createDemoPlasmidAndSanger();
    const kras = plasmid.features[1];

    // Golden Gate with all 3 Type IIS enzymes
    const ggBsa = designCloningPrimers(plasmid, kras, 'goldengate', { goldenGateEnzyme: 'BsaI' });
    const ggBsm = designCloningPrimers(plasmid, kras, 'goldengate', { goldenGateEnzyme: 'BsmBI' });
    const ggBbs = designCloningPrimers(plasmid, kras, 'goldengate', { goldenGateEnzyme: 'BbsI' });
    expect(ggBsa[0].overhang).toContain('GGTCTC');
    expect(ggBsm[0].overhang).toContain('CGTCTC');
    expect(ggBbs[0].overhang).toContain('GAAGAC');
    // BbsI has a 2-nt spacer (GAAGAC + AA + AATG = 14 nt with TT clamp) vs BsaI (13 nt)
    expect(ggBbs[0].overhang.length).toBe(ggBsa[0].overhang.length + 1);

    // SDM targeting KRAS codon 12 (GGT Gly -> TGT Cys)
    const sdm = designCloningPrimers(plasmid, kras, 'mutagenesis', {
      sdmCodonIndex: 12,
      sdmTargetCodon: 'TGT',
    });
    expect(sdm[0].sdmSummary).toBe('G12C (GGT→TGT)');
    expect(sdm[0].fullSeq).toContain('GAGCT' + 'TGT' + 'GGCG');
    expect(sdm[1].fullSeq).toBe(reverseComplement(sdm[0].fullSeq));

    // Secondary structure detection: hairpin + self-dimer vs clean oligo
    const hairpinCheck = analyzePrimerSecondaryStructure('CGCGCGAAAAACGCGCG');
    expect(hairpinCheck.hasHairpin).toBe(true);
    expect(hairpinCheck.hairpinMaxStem).toBeGreaterThanOrEqual(5);

    const dimerCheck = analyzePrimerSecondaryStructure('AAACCCGGGTTTGAATTCGAATTC');
    expect(dimerCheck.hasSelfDimer).toBe(true);
    expect(dimerCheck.selfDimer3PrimeRun).toBeGreaterThanOrEqual(6);

    const cleanCheck = analyzePrimerSecondaryStructure('ATGACTGAATATAAACTTGTG');
    expect(cleanCheck.hasHairpin).toBe(false);
    expect(cleanCheck.warnings.length).toBe(0);

    // Golden Gate internal restriction site warning inside a feature containing BsaI (bp 5940 sits in pUC ori 5460..6080)
    const pucOri = plasmid.features.find((f) => f.name === 'pUC ori')!;
    const ggInternal = designCloningPrimers(plasmid, pucOri, 'goldengate', { goldenGateEnzyme: 'BsaI' });
    expect(ggInternal[0].internalSiteCount).toBeGreaterThanOrEqual(1);
    expect(ggInternal[0].structure.warnings.some((w) => w.includes('Internal BsaI site'))).toBe(true);
  });
});

describe('CloneMap Binary SnapGene (.dna) Parser & Reproducible Code Export', () => {
  it('parses binary SnapGene .dna files (packets 0x09, 0x00, 0x0A XML features, 0x06 notes)', () => {
    const seq = 'GCTAGCGAATTCATGACTGAATATAAACTTGTGGTAGTTGGAGCTGGTGGCGTAGGCAAGTAAGGATCCCTCGAG';
    const featuresXml = `<?xml version="1.0" encoding="UTF-8"?>
      <Features>
        <Feature name="KRAS_mini" type="CDS" directionality="1">
          <Segment range="13-63" type="standard" />
        </Feature>
        <Feature type="promoter" directionality="2">
          <Segment range="1-12" type="standard" />
          <Q name="label"><V text="RevProm" /></Q>
        </Feature>
      </Features>`;
    const notesXml = `<?xml version="1.0" encoding="UTF-8"?><Notes><AccessionNumber>pSnapTest</AccessionNumber><Description>Synthetic KRAS mini construct</Description></Notes>`;

    const circBuf = buildSnapGeneDnaBuffer({ sequence: seq, circular: true, featuresXml, notesXml });
    const parsed = parseSnapGeneBuffer(circBuf, 'pSnap.dna');
    expect(parsed.name).toBe('pSnapTest');
    expect(parsed.format).toBe('snapgene');
    expect(parsed.circular).toBe(true);
    expect(parsed.length).toBe(seq.length);
    expect(parsed.sequence).toBe(seq);
    expect(parsed.features.length).toBe(2);
    expect(parsed.features[0].name).toBe('RevProm');
    expect(parsed.features[0].strand).toBe(-1);
    expect(parsed.features[1].name).toBe('KRAS_mini');
    expect(parsed.features[1].strand).toBe(1);
    expect(parsed.features[1].start).toBe(13);
    expect(parsed.features[1].end).toBe(63);
    expect(parsed.uniqueSites.some((s) => s.enzyme === 'EcoRI')).toBe(true);
    expect(parsed.notes).toContain('Synthetic KRAS mini construct');

    // Linear topology flag (0x00)
    const linBuf = buildSnapGeneDnaBuffer({ sequence: seq, circular: false });
    const linParsed = parseSnapGeneBuffer(linBuf, 'linear.dna');
    expect(linParsed.circular).toBe(false);

    // Rejects invalid cookie
    const badBuf = buildSnapGeneDnaBuffer({ sequence: seq, circular: true, corruptCookie: true });
    expect(() => parseSnapGeneBuffer(badBuf, 'bad.dna')).toThrow(/magic cookie/i);
  });

  it('generates reproducible Biopython, R Biostrings, and SI parameter log exports', () => {
    const { plasmid, sangerReads } = createDemoPlasmidAndSanger();
    const feat = plasmid.features[1];
    const digest = virtualDigest(plasmid.sequence, ['EcoRI', 'BamHI'], plasmid.circular);
    const contig = assembleSangerContig(sangerReads, plasmid.sequence);
    const guides = designCrisprGuides(plasmid, { start: feat.start, end: feat.end }, 'SpCas9');
    const translation = analyzeTranslation(plasmid, feat, 1);
    const primers = designCloningPrimers(plasmid, feat, 'goldengate', { goldenGateEnzyme: 'BsmBI' });

    const bundle = generateCloneMapCode({
      plasmid,
      mapView: 'linear',
      selectedFeature: feat,
      digest,
      agarosePct: 1.0,
      contig,
      qThreshold: 20,
      crisprNuclease: 'SpCas9',
      crisprGuides: guides,
      translationFrame: 1,
      translation,
      primerMode: 'goldengate',
      goldenGateEnzyme: 'BsmBI',
      primers,
    });

    expect(bundle.python).toContain('from Bio import SeqIO');
    expect(bundle.python).toContain('from Bio.Restriction import RestrictionBatch');
    expect(bundle.python).toContain('.translate(table=1)');
    expect(bundle.python).toContain('DNA_NN3');
    expect(bundle.r).toContain('library(Biostrings)');
    expect(bundle.r).toContain('pairwiseAlignment');
    expect(bundle.r).toContain('translate(');
    expect(bundle.params).toContain('SantaLucia (1998)');
    expect(bundle.params).toContain('Plasmid-local mismatch count ONLY');
    expect(bundle.params).toContain('Doench et al. (2014)');
  });

  it('retains backwards-compatible GenBank, FASTA, GC%, and unique site scanning', () => {
    const p = parseGenBank(
      'LOCUS pLin 36 bp DNA linear\nORIGIN\n1 gaattcatgactgaatataaacttgtggatccctag\n//',
      'pLin.gbk',
    );
    expect(p.circular).toBe(false);
    expect(p.length).toBe(36);
    expect(calcGcPercent('GGCC')).toBe(100);
    expect(scanRestrictionSites(p.sequence, false).map((s) => s.enzyme)).toContain('EcoRI');
  });
});
