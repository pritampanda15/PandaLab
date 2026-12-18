/**
 * CloneMap Engine — Open-Source SnapGene / Geneious Core
 *  - Real GenBank (.gbk/.gb), SnapGene binary (.dna: packet 0x09 cookie, 0x00 sequence, 0x0A XML features, 0x06 notes),
 *    FASTA (.fa/.fasta), FASTQ (.fastq), and binary ABI Sanger (.ab1) parsers
 *  - Auto-annotator for raw sequences + 46-enzyme restriction scanner (palindromic & Type IIS, circular wrap-around)
 *  - Virtual restriction digest (circular & linear topology) + NEB 1 kb Plus ladder log-linear agarose gel migration
 *  - Multi-read Sanger contig assembly: Mott Phred quality trimming, auto Fwd/RevComp orientation detection,
 *    banded Gotoh affine-gap Smith-Waterman alignment, coverage & quality-weighted consensus, SNP & indel calling
 *  - CRISPR guide designer: SpCas9 (NGG) & Cas12a (TTTV) both-strand scanner, published Doench 2014 Rule Set 1
 *    logistic regression scoring (72 weights), poly-T flag, and plasmid-local off-target mismatch count
 *  - 6-frame ORF translation (+1..+3 / -1..-3, NCBI standard genetic code), ExPASy average MW (kDa) & Bjellqvist 1993 pI
 *  - Nearest-neighbor SantaLucia (1998) unified Tm (50 mM Na+, 250 nM oligo), Gibson / Golden Gate (BsaI/BsmBI/BbsI) /
 *    Site-Directed Mutagenesis (user-selectable codon) primer design + self-dimer & hairpin screening
 */

import { XMLParser } from 'fast-xml-parser';

export type FeatureRole = 'promoter' | 'orf' | 'resistance' | 'origin' | 'terminator' | 'tag' | 'misc';
export type GoldenGateEnzyme = 'BsaI' | 'BsmBI' | 'BbsI';
export type CrisprNuclease = 'SpCas9' | 'Cas12a';
export type ReadingFrame = 1 | 2 | 3 | -1 | -2 | -3;

export interface PlasmidFeature {
  id: string;
  name: string;
  type: string;
  role: FeatureRole;
  start: number; // 1-based bp
  end: number;   // 1-based bp
  strand: 1 | -1;
}

export interface RestrictionEnzymeDef {
  name: string;
  site: string;
  /** 0-based cleavage offset on the top strand relative to the 5' start of `site` */
  topCut: number;
  /** 0-based cleavage offset on the bottom strand relative to the 5' start of `site` */
  bottomCut: number;
  overhangType: "5'" | "3'" | 'blunt';
  palindromic: boolean;
}

export interface RestrictionCut {
  enzyme: string;
  site: string;
  /** 1-based bp coordinate of recognition site start (or top-strand cut position for digest cuts) */
  position: number;
  /** 0-based cleavage index between base (cutIndex - 1) and base cutIndex */
  cutIndex?: number;
  strand?: 1 | -1;
  countInPlasmid: number;
}

export interface DigestFragment {
  index: number;
  sizeBp: number;
  startBp: number; // 1-based
  endBp: number;   // 1-based
  leftEnzyme: string;
  rightEnzyme: string;
  massFraction: number;
  uncutCircular?: boolean;
}

export interface VirtualDigestResult {
  enzymes: string[];
  circular: boolean;
  totalBp: number;
  cuts: RestrictionCut[];
  fragments: DigestFragment[];
}

export interface LadderBand {
  sizeBp: number;
  label: string;
  referenceBright?: boolean;
}

export interface PlasmidData {
  name: string;
  length: number;
  circular: boolean;
  sequence: string;
  features: PlasmidFeature[];
  uniqueSites: RestrictionCut[];
  gcPercent: number;
  source: 'demo' | 'uploaded';
  format?: 'demo' | 'genbank' | 'fasta' | 'snapgene';
  notes?: string;
}

export interface SangerVariant {
  offset: number;
  plasmidBp: number;
  refBase: string;
  readBase: string;
  quality: number;
  type: 'SNP' | 'INS' | 'DEL';
  label: string;
}

export interface RawSangerRead {
  name: string;
  bases: string;
  qualities: number[];
  peakLocations: number[];
  traces: { A: number[]; C: number[]; G: number[]; T: number[] };
}

export interface SangerTrace {
  name: string;
  bases: string;
  qualities: number[];
  peakLocations: number[];
  traces: { A: number[]; C: number[]; G: number[]; T: number[] };
  alignedStartBp: number; // 1-based position on plasmid
  alignedEndBp: number;   // 1-based inclusive end position on plasmid
  alignedQueryStart: number; // 0-based start index within trimmed `bases`
  referenceSlice: string;
  alignedRef: string;
  alignedRead: string;
  cigar: string;
  orientation: 'forward' | 'reverse-complement';
  rawLength: number;
  trimStart: number;
  trimEnd: number;
  qThreshold: number;
  alignmentScore: number;
  variants: SangerVariant[];
  identityPct: number;
  meanPhred: number;
  /** Original untrimmed read retained so changing Mott Q threshold or plasmid re-aligns cleanly */
  raw?: RawSangerRead;
}

export interface ContigVariantCall {
  plasmidBp: number;
  type: 'SNP' | 'INS' | 'DEL';
  refAllele: string;
  altAllele: string;
  supportingReads: number;
  totalDepth: number;
  meanQuality: number;
  fwdSupport: number;
  revSupport: number;
  label: string;
}

export interface SangerContig {
  reads: SangerTrace[];
  contigStartBp: number;
  contigEndBp: number;
  /** Coverage depth indexed from 0 .. (contigEndBp - contigStartBp) */
  coverage: number[];
  consensusBases: string;
  referenceSpan: string;
  variants: ContigVariantCall[];
  meanCoverage: number;
  maxCoverage: number;
  coveredBp: number;
  fwdReadCount: number;
  revReadCount: number;
  consensusIdentityPct: number;
}

export interface PrimerStructureCheck {
  hasSelfDimer: boolean;
  selfDimerMaxRun: number;
  selfDimer3PrimeRun: number;
  selfDimerDeltaG: number;
  hasHairpin: boolean;
  hairpinMaxStem: number;
  hairpinDeltaG: number;
  warnings: string[];
}

export interface DesignedPrimer {
  name: string;
  direction: 'Fwd' | 'Rev';
  mode: 'gibson' | 'goldengate' | 'mutagenesis';
  overhang: string;
  anneal: string;
  fullSeq: string;
  length: number;
  tmAnneal: number;
  tmFull: number;
  gcPct: number;
  startBp: number;
  endBp: number;
  goldenGateEnzyme?: GoldenGateEnzyme;
  internalSiteCount?: number;
  sdmSummary?: string;
  structure: PrimerStructureCheck;
}

export interface PrimerDesignOptions {
  goldenGateEnzyme?: GoldenGateEnzyme;
  /** 1-based codon index within target feature (for SDM) */
  sdmCodonIndex?: number;
  /** 3-letter target DNA codon (for SDM) */
  sdmTargetCodon?: string;
  naMm?: number;
  oligoNm?: number;
}

export interface CrisprGuide {
  id: string;
  nuclease: CrisprNuclease;
  spacer: string;       // 20 nt, 5'->3'
  pam: string;          // NGG or TTTV
  context30: string;    // 30-mer for SpCas9 Doench 2014 (or flanking context for Cas12a)
  strand: 1 | -1;
  startBp: number;      // 1-based start of spacer on plasmid
  endBp: number;        // 1-based end of spacer on plasmid
  cutBp: number;        // 1-based predicted DSB site
  gcPct: number;
  polyTFlag: boolean;   // contains TTTT (Pol III terminator)
  /** Doench 2014 Rule Set 1 logistic probability [0, 1] for SpCas9; null for Cas12a */
  doench2014Score: number | null;
  /** Plasmid-only off-target PAM sites excluding self (NOT genome-wide) */
  plasmidOffTargetExact: number;
  plasmidOffTargetMm1to3: number;
  plasmidOffTargetTotal: number;
  minOffTargetMismatches: number | null;
}

export interface TranslationResult {
  featureName: string;
  frame: ReadingFrame;
  dnaSeq: string;       // 5'->3' frame-shifted nucleotide sequence
  proteinSeq: string;   // 1-letter amino acids including '*' stops
  orfProteinSeq: string; // Polypeptide up to first stop (for MW/pI if internal stop exists)
  codons: { codonNum: number; bpStart: number; dna: string; aa: string }[];
  aaLength: number;
  stopCount: number;
  mwKda: number;
  pI: number;
  netChargePh74: number;
}

// ── 46 Common NEB Restriction Enzymes (exact recognition sequences & cut offsets) ───────────
function makeEnzyme(name: string, site: string, topCut: number, bottomCut: number): RestrictionEnzymeDef {
  const s = site.toUpperCase();
  const palindromic = s === reverseComplement(s);
  const overhangType: "5'" | "3'" | 'blunt' =
    topCut === bottomCut ? 'blunt' : topCut < bottomCut ? "5'" : "3'";
  return { name, site: s, topCut, bottomCut, overhangType, palindromic };
}

export const ENZYME_DATABASE: RestrictionEnzymeDef[] = [
  makeEnzyme('EcoRI', 'GAATTC', 1, 5),
  makeEnzyme('BamHI', 'GGATCC', 1, 5),
  makeEnzyme('HindIII', 'AAGCTT', 1, 5),
  makeEnzyme('XhoI', 'CTCGAG', 1, 5),
  makeEnzyme('NotI', 'GCGGCCGC', 2, 6),
  makeEnzyme('XbaI', 'TCTAGA', 1, 5),
  makeEnzyme('SpeI', 'ACTAGT', 1, 5),
  makeEnzyme('PstI', 'CTGCAG', 5, 1),
  makeEnzyme('SalI', 'GTCGAC', 1, 5),
  makeEnzyme('KpnI', 'GGTACC', 5, 1),
  makeEnzyme('SacI', 'GAGCTC', 5, 1),
  makeEnzyme('NcoI', 'CCATGG', 1, 5),
  makeEnzyme('NdeI', 'CATATG', 2, 4),
  makeEnzyme('NheI', 'GCTAGC', 1, 5),
  makeEnzyme('AgeI', 'ACCGGT', 1, 5),
  makeEnzyme('BglII', 'AGATCT', 1, 5),
  makeEnzyme('MluI', 'ACGCGT', 1, 5),
  makeEnzyme('PacI', 'TTAATTAA', 5, 3),
  makeEnzyme('SbfI', 'CCTGCAGG', 6, 2),
  makeEnzyme('BsaI', 'GGTCTC', 7, 11),
  makeEnzyme('BsmBI', 'CGTCTC', 7, 11),
  makeEnzyme('BbsI', 'GAAGAC', 8, 12),
  makeEnzyme('SapI', 'GCTCTTC', 8, 11),
  makeEnzyme('ClaI', 'ATCGAT', 2, 4),
  makeEnzyme('EcoRV', 'GATATC', 3, 3),
  makeEnzyme('SmaI', 'CCCGGG', 3, 3),
  makeEnzyme('ApaI', 'GGGCCC', 5, 1),
  makeEnzyme('BsrGI', 'TGTACA', 1, 5),
  makeEnzyme('BsiWI', 'CGTACG', 1, 5),
  makeEnzyme('AscI', 'GGCGCGCC', 2, 6),
  makeEnzyme('AvrII', 'CCTAGG', 1, 5),
  makeEnzyme('BclI', 'TGATCA', 1, 5),
  makeEnzyme('BspEI', 'TCCGGA', 1, 5),
  makeEnzyme('BstBI', 'TTCGAA', 2, 4),
  makeEnzyme('EagI', 'CGGCCG', 1, 5),
  makeEnzyme('FseI', 'GGCCGGCC', 6, 2),
  makeEnzyme('HpaI', 'GTTAAC', 3, 3),
  makeEnzyme('MfeI', 'CAATTG', 1, 5),
  makeEnzyme('NsiI', 'ATGCAT', 5, 1),
  makeEnzyme('PmeI', 'GTTTAAAC', 4, 4),
  makeEnzyme('PvuII', 'CAGCTG', 3, 3),
  makeEnzyme('SacII', 'CCGCGG', 4, 2),
  makeEnzyme('ScaI', 'AGTACT', 3, 3),
  makeEnzyme('SphI', 'GCATGC', 5, 1),
  makeEnzyme('StuI', 'AGGCCT', 3, 3),
  makeEnzyme('SwaI', 'ATTTAAAT', 4, 4),
];

export const ENZYME_BY_NAME: Record<string, RestrictionEnzymeDef> = Object.fromEntries(
  ENZYME_DATABASE.map((e) => [e.name, e]),
);

/** Official NEB 1 kb Plus DNA Ladder (N3200) fragment sizes (bp); 3.0, 1.0, and 0.5 kb are bright reference bands */
export const NEB_1KB_PLUS_LADDER: LadderBand[] = [
  { sizeBp: 10000, label: '10.0 kb' },
  { sizeBp: 8000, label: '8.0 kb' },
  { sizeBp: 6000, label: '6.0 kb' },
  { sizeBp: 5000, label: '5.0 kb' },
  { sizeBp: 4000, label: '4.0 kb' },
  { sizeBp: 3000, label: '3.0 kb', referenceBright: true },
  { sizeBp: 2000, label: '2.0 kb' },
  { sizeBp: 1500, label: '1.5 kb' },
  { sizeBp: 1200, label: '1.2 kb' },
  { sizeBp: 1000, label: '1.0 kb', referenceBright: true },
  { sizeBp: 900, label: '900' },
  { sizeBp: 800, label: '800' },
  { sizeBp: 700, label: '700' },
  { sizeBp: 600, label: '600' },
  { sizeBp: 500, label: '500', referenceBright: true },
  { sizeBp: 400, label: '400' },
  { sizeBp: 300, label: '300' },
  { sizeBp: 200, label: '200' },
  { sizeBp: 100, label: '100' },
];

export function reverseComplement(seq: string): string {
  const map: Record<string, string> = {
    A: 'T', T: 'A', C: 'G', G: 'C', N: 'N',
    a: 't', t: 'a', c: 'g', g: 'c', n: 'n',
  };
  let out = '';
  for (let i = seq.length - 1; i >= 0; i--) out += map[seq[i]] || 'N';
  return out;
}

export function calcGcPercent(seq: string): number {
  if (!seq.length) return 0;
  let gc = 0;
  const s = seq.toUpperCase();
  for (let i = 0; i < s.length; i++) {
    if (s[i] === 'G' || s[i] === 'C') gc++;
  }
  return (gc / s.length) * 100;
}

// ── SantaLucia (1998) PNAS Unified Nearest-Neighbor Thermodynamics (DNA_NN3) ───────────────
// [dH (kcal/mol), dS (cal/(K*mol))] at 1 M NaCl
const SL98_NN: Record<string, [number, number]> = {
  AA: [-7.9, -22.2], TT: [-7.9, -22.2],
  AT: [-7.2, -20.4],
  TA: [-7.2, -21.3],
  CA: [-8.5, -22.7], TG: [-8.5, -22.7],
  GT: [-8.4, -22.4], AC: [-8.4, -22.4],
  CT: [-7.8, -21.0], AG: [-7.8, -21.0],
  GA: [-8.2, -22.2], TC: [-8.2, -22.2],
  CG: [-10.6, -27.2],
  GC: [-9.8, -24.4],
  GG: [-8.0, -19.9], CC: [-8.0, -19.9],
};

const GAS_CONST_R = 1.987; // cal / (K * mol)

export interface SantaLuciaTmResult {
  tmC: number;
  deltaH: number; // kcal/mol
  deltaS: number; // cal/(K*mol), salt-corrected
  deltaG37: number; // kcal/mol at 37 C
  selfComplementary: boolean;
}

/**
 * Nearest-neighbor DNA duplex Tm using SantaLucia (1998) PNAS 95:1460-1465 unified parameters
 * (matching Biopython Bio.SeqUtils.MeltingTemp.Tm_NN with DNA_NN3 and saltcorr=5).
 * Defaults: [Na+] = 50 mM, total strand concentration Ct = 250 nM.
 */
export function calcSantaLucia1998Tm(
  seq: string,
  opts: { naMm?: number; oligoNm?: number } = {},
): SantaLuciaTmResult {
  const s = seq.toUpperCase().replace(/[^ACGT]/g, '');
  if (s.length < 2) {
    return { tmC: 0, deltaH: 0, deltaS: 0, deltaG37: 0, selfComplementary: false };
  }
  const naM = Math.max(1e-4, (opts.naMm ?? 50) / 1000);
  const ctM = Math.max(1e-12, (opts.oligoNm ?? 250) * 1e-9);

  let dH = 0;
  let dS = 0;

  // Terminal initiation (SantaLucia 1998 Table 2, applied to both 5' and 3' ends)
  for (const terminal of [s[0], s[s.length - 1]]) {
    if (terminal === 'G' || terminal === 'C') {
      dH += 0.1;
      dS += -2.8;
    } else {
      dH += 2.3;
      dS += 4.1;
    }
  }

  // Nearest-neighbor dinucleotide stacks
  for (let i = 0; i < s.length - 1; i++) {
    const pair = SL98_NN[s.slice(i, i + 2)];
    if (pair) {
      dH += pair[0];
      dS += pair[1];
    }
  }

  // Self-complementarity symmetry correction
  const selfComplementary = s === reverseComplement(s);
  if (selfComplementary) {
    dS += -1.4;
  }

  // SantaLucia (1998) monovalent salt entropy correction (Biopython saltcorr=5)
  const dSSalt = dS + 0.368 * (s.length - 1) * Math.log(naM);
  const k = selfComplementary ? ctM : ctM / 4;
  const tmK = (dH * 1000) / (dSSalt + GAS_CONST_R * Math.log(k));
  const tmC = Number((tmK - 273.15).toFixed(1));
  const deltaG37 = Number((dH - 310.15 * (dSSalt / 1000)).toFixed(2));

  return {
    tmC: Number.isFinite(tmC) ? tmC : 0,
    deltaH: Number(dH.toFixed(2)),
    deltaS: Number(dSSalt.toFixed(2)),
    deltaG37,
    selfComplementary,
  };
}

/** Nearest-neighbor oligo Tm via SantaLucia (1998) at 50 mM Na+, 250 nM oligo */
export function calcOligoTm(seq: string, naMm = 50, oligoNm = 250): number {
  return calcSantaLucia1998Tm(seq, { naMm, oligoNm }).tmC;
}

/** Compute duplex dG37 (kcal/mol) for a short complementary stem/dimer block via SantaLucia 1998 */
function duplexBlockDeltaG37(subseq: string, naMm = 50): number {
  if (subseq.length < 2) return 0;
  let dH = 0;
  let dS = 0;
  for (const end of [subseq[0], subseq[subseq.length - 1]]) {
    if (end === 'G' || end === 'C') {
      dH += 0.1;
      dS += -2.8;
    } else {
      dH += 2.3;
      dS += 4.1;
    }
  }
  for (let i = 0; i < subseq.length - 1; i++) {
    const pair = SL98_NN[subseq.slice(i, i + 2)];
    if (pair) {
      dH += pair[0];
      dS += pair[1];
    }
  }
  const dSSalt = dS + 0.368 * (subseq.length - 1) * Math.log(naMm / 1000);
  return dH - 310.15 * (dSSalt / 1000);
}

/**
 * Screen primer for self-dimerization and intramolecular hairpins (simplified thermodynamic heuristic).
 * Flags contiguous self-complementarity >= 6 bp (or >= 4 bp at 3' end) and hairpin stems >= 5 bp (loop 3-12 nt).
 */
export function analyzePrimerSecondaryStructure(seq: string): PrimerStructureCheck {
  const s = seq.toUpperCase().replace(/[^ACGT]/g, '');
  const n = s.length;
  const rc = reverseComplement(s); // antiparallel self-strand 5'->3' aligned against s

  let selfDimerMaxRun = 0;
  let selfDimer3PrimeRun = 0;
  let bestDimerSeq = '';

  // Slide antiparallel strand `rc` across `s` (shift = offset of rc[0] relative to s[0])
  for (let shift = -(n - 1); shift <= n - 1; shift++) {
    let run = 0;
    let runStartS = 0;
    for (let i = 0; i < n; i++) {
      const j = i - shift;
      if (j >= 0 && j < n && s[i] === rc[j]) {
        if (run === 0) runStartS = i;
        run++;
        if (run > selfDimerMaxRun) {
          selfDimerMaxRun = run;
          bestDimerSeq = s.slice(runStartS, runStartS + run);
        }
        // Check if this complementary block reaches the 3' end of `s` (i === n - 1)
        if (i === n - 1 && run > selfDimer3PrimeRun) {
          selfDimer3PrimeRun = run;
        }
      } else {
        run = 0;
      }
    }
  }

  const selfDimerDeltaG = bestDimerSeq.length >= 2 ? Number(duplexBlockDeltaG37(bestDimerSeq).toFixed(2)) : 0;

  // Hairpin stem-loop scan (loop size 3..12 nt, contiguous Watson-Crick stem)
  let hairpinMaxStem = 0;
  let bestHairpinDg = 0;
  const comp: Record<string, string> = { A: 'T', T: 'A', C: 'G', G: 'C' };
  for (let i = 0; i < n - 7; i++) {
    for (let loop = 3; loop <= 12; loop++) {
      // Stem pairs s[i + k] with s[j - k], where j = i + stem*2 + loop - 1; scan from inner loop outward
      const leftInner = i;
      const rightInner = i + loop + 1;
      if (rightInner >= n) break;
      let stem = 0;
      while (leftInner - stem >= 0 && rightInner + stem < n && comp[s[leftInner - stem]] === s[rightInner + stem]) {
        stem++;
      }
      if (stem >= 4) {
        const stemSeq = s.slice(leftInner - stem + 1, leftInner + 1);
        // Heuristic hairpin initiation penalty (~+4.5 kcal/mol for 3-6 nt loop, +5.2 kcal/mol for longer)
        const loopPenalty = loop <= 6 ? 4.5 : 5.2;
        const dg = duplexBlockDeltaG37(stemSeq) + loopPenalty;
        if (stem > hairpinMaxStem || (stem === hairpinMaxStem && dg < bestHairpinDg)) {
          hairpinMaxStem = stem;
          bestHairpinDg = dg;
        }
      }
    }
  }

  const hairpinDeltaG = hairpinMaxStem >= 4 ? Number(bestHairpinDg.toFixed(2)) : 0;
  const hasSelfDimer = selfDimerMaxRun >= 6 || selfDimer3PrimeRun >= 4 || selfDimerDeltaG <= -6.0;
  const hasHairpin = hairpinMaxStem >= 5 || (hairpinMaxStem >= 4 && hairpinDeltaG <= -2.5);

  const warnings: string[] = [];
  if (selfDimer3PrimeRun >= 4) {
    warnings.push(`3′-end self-dimer (${selfDimer3PrimeRun} bp, ΔG ≈ ${selfDimerDeltaG.toFixed(1)} kcal/mol)`);
  } else if (hasSelfDimer) {
    warnings.push(`Self-dimer (${selfDimerMaxRun} bp run, ΔG ≈ ${selfDimerDeltaG.toFixed(1)} kcal/mol)`);
  }
  if (hasHairpin) {
    warnings.push(`Hairpin (${hairpinMaxStem} bp stem, ΔG ≈ ${hairpinDeltaG.toFixed(1)} kcal/mol)`);
  }

  return {
    hasSelfDimer,
    selfDimerMaxRun,
    selfDimer3PrimeRun,
    selfDimerDeltaG,
    hasHairpin,
    hairpinMaxStem,
    hairpinDeltaG,
    warnings,
  };
}

// ── Restriction Scanning & Virtual Digest ───────────────────────────────────────────────────

/**
 * Scan all restriction cut sites for specified enzymes (defaults to full 46-enzyme table).
 * Handles circular origin wrap-around and both strands for non-palindromic Type IIS enzymes.
 */
export function scanAllRestrictionSites(
  sequence: string,
  circular = true,
  enzymeNames?: string[],
): RestrictionCut[] {
  const seq = sequence.toUpperCase();
  const L = seq.length;
  if (L === 0) return [];

  const targetEnzymes = enzymeNames
    ? enzymeNames.map((n) => ENZYME_BY_NAME[n]).filter((e): e is RestrictionEnzymeDef => !!e)
    : ENZYME_DATABASE;

  const allCuts: RestrictionCut[] = [];

  for (const enz of targetEnzymes) {
    const siteLen = enz.site.length;
    if (L < siteLen) continue;
    const searchSeq = circular ? seq + seq.slice(0, siteLen - 1) : seq;
    const rawHits: { position: number; cutIndex: number; strand: 1 | -1 }[] = [];

    // Forward strand scan
    let idx = searchSeq.indexOf(enz.site);
    while (idx !== -1 && idx < L) {
      let cutIdx = idx + enz.topCut;
      if (circular) {
        cutIdx = ((cutIdx % L) + L) % L;
        rawHits.push({ position: idx + 1, cutIndex: cutIdx, strand: 1 });
      } else if (cutIdx > 0 && cutIdx < L) {
        rawHits.push({ position: idx + 1, cutIndex: cutIdx, strand: 1 });
      }
      idx = searchSeq.indexOf(enz.site, idx + 1);
    }

    // Reverse strand scan for non-palindromic (Type IIS) enzymes
    if (!enz.palindromic) {
      const rcSite = reverseComplement(enz.site);
      const revTopOffset = siteLen - enz.bottomCut;
      let rIdx = searchSeq.indexOf(rcSite);
      while (rIdx !== -1 && rIdx < L) {
        let cutIdx = rIdx + revTopOffset;
        if (circular) {
          cutIdx = ((cutIdx % L) + L) % L;
          rawHits.push({ position: rIdx + 1, cutIndex: cutIdx, strand: -1 });
        } else if (cutIdx > 0 && cutIdx < L) {
          rawHits.push({ position: rIdx + 1, cutIndex: cutIdx, strand: -1 });
        }
        rIdx = searchSeq.indexOf(rcSite, rIdx + 1);
      }
    }

    const count = rawHits.length;
    for (const h of rawHits) {
      allCuts.push({
        enzyme: enz.name,
        site: enz.site,
        position: h.position,
        cutIndex: h.cutIndex,
        strand: h.strand,
        countInPlasmid: count,
      });
    }
  }

  return allCuts.sort((a, b) => (a.cutIndex ?? a.position) - (b.cutIndex ?? b.position));
}

/** Return unique (single-cutting) restriction sites on the sequence */
export function scanRestrictionSites(sequence: string, circular = true): RestrictionCut[] {
  return scanAllRestrictionSites(sequence, circular)
    .filter((c) => c.countInPlasmid === 1)
    .sort((a, b) => a.position - b.position);
}

/**
 * Perform exact virtual restriction digest for 1+ enzymes on circular or linear DNA.
 * Returns cuts and size-sorted fragments whose lengths sum exactly to sequence.length.
 */
export function virtualDigest(
  sequence: string,
  enzymeNames: string[],
  circular = true,
): VirtualDigestResult {
  const L = sequence.length;
  const cuts = scanAllRestrictionSites(sequence, circular, enzymeNames);
  if (L === 0) {
    return { enzymes: enzymeNames, circular, totalBp: 0, cuts: [], fragments: [] };
  }

  // Merge cuts that share the exact same cleavage coordinate
  const cutMap = new Map<number, string[]>();
  for (const c of cuts) {
    const ci = c.cutIndex ?? (c.position - 1);
    const list = cutMap.get(ci) || [];
    if (!list.includes(c.enzyme)) list.push(c.enzyme);
    cutMap.set(ci, list);
  }
  const sortedPoints = Array.from(cutMap.entries()).sort((a, b) => a[0] - b[0]);

  const rawFragments: Omit<DigestFragment, 'index'>[] = [];

  if (sortedPoints.length === 0) {
    rawFragments.push({
      sizeBp: L,
      startBp: 1,
      endBp: L,
      leftEnzyme: circular ? 'Uncut (circular)' : "5' end",
      rightEnzyme: circular ? 'Uncut (circular)' : "3' end",
      massFraction: 1,
      uncutCircular: circular,
    });
  } else if (circular) {
    const k = sortedPoints.length;
    for (let i = 0; i < k; i++) {
      const [c1, enz1] = sortedPoints[i];
      const [c2, enz2] = sortedPoints[(i + 1) % k];
      const sizeBp = i < k - 1 ? c2 - c1 : L - c1 + c2;
      if (sizeBp > 0) {
        rawFragments.push({
          sizeBp,
          startBp: c1 + 1,
          endBp: c2 === 0 ? L : c2,
          leftEnzyme: enz1.join('/'),
          rightEnzyme: enz2.join('/'),
          massFraction: sizeBp / L,
        });
      }
    }
  } else {
    // Linear topology: 0 -> c0 -> c1 -> ... -> c_{k-1} -> L
    let prev = 0;
    let prevLabel = "5' end";
    for (const [ci, enzs] of sortedPoints) {
      const lbl = enzs.join('/');
      if (ci > prev) {
        rawFragments.push({
          sizeBp: ci - prev,
          startBp: prev + 1,
          endBp: ci,
          leftEnzyme: prevLabel,
          rightEnzyme: lbl,
          massFraction: (ci - prev) / L,
        });
      }
      prev = ci;
      prevLabel = lbl;
    }
    if (L > prev) {
      rawFragments.push({
        sizeBp: L - prev,
        startBp: prev + 1,
        endBp: L,
        leftEnzyme: prevLabel,
        rightEnzyme: "3' end",
        massFraction: (L - prev) / L,
      });
    }
  }

  const fragments: DigestFragment[] = rawFragments
    .sort((a, b) => b.sizeBp - a.sizeBp)
    .map((f, idx) => ({ ...f, index: idx + 1 }));

  return { enzymes: enzymeNames, circular, totalBp: L, cuts, fragments };
}

/**
 * Simulated agarose gel log-linear migration distance y in [0.04, 0.96] (0 = well, 1 = dye front).
 * Higher agarose % slightly shifts high-MW bands closer to the well while expanding low-MW resolution.
 */
export function gelMigrationY(sizeBp: number, agarosePct = 1.0): number {
  const bp = Math.max(50, Math.min(25000, sizeBp));
  // Effective log10 separation window calibrated gently to agarose % (0.8%..2.0%)
  const minLog = Math.log10(80);
  const maxLog = Math.log10(agarosePct <= 0.85 ? 16000 : agarosePct <= 1.2 ? 13000 : agarosePct <= 1.6 ? 11000 : 10000);
  const clampedLog = Math.max(minLog, Math.min(maxLog, Math.log10(bp)));
  const norm = (maxLog - clampedLog) / (maxLog - minLog);
  // Subtle agarose concentration curvature (purely monotonic log-linear in the core 0.2-8 kb range)
  const gamma = agarosePct <= 0.85 ? 0.96 : agarosePct <= 1.2 ? 1.0 : agarosePct <= 1.6 ? 1.08 : 1.16;
  const curved = Math.pow(Math.max(0, Math.min(1, norm)), gamma);
  return 0.05 + curved * 0.9;
}

// ── Feature Classification & Auto-Annotator ─────────────────────────────────────────────────

function classifyFeatureRole(type: string, label: string): FeatureRole {
  const t = type.toLowerCase();
  const l = label.toLowerCase();
  if (t.includes('promoter') || l.includes('cmv') || l.includes('ef1') || l.includes('t7') || l.includes('u6') || l.includes('sv40') || l.includes('prom')) {
    return 'promoter';
  }
  if (t.includes('rep_origin') || l.includes('ori') || l.includes('cole1') || l.includes('puc')) {
    return 'origin';
  }
  if (l.includes('amp') || l.includes('kan') || l.includes('puro') || l.includes('blar') || l.includes('hygro') || l.includes('cmr') || l.includes('neo')) {
    return 'resistance';
  }
  if (t.includes('terminator') || t.includes('polya') || l.includes('polya') || l.includes('wpre') || l.includes('ltr') || l.includes('term')) {
    return 'terminator';
  }
  if (l.includes('gfp') || l.includes('cherry') || l.includes('flag') || l.includes('his') || l.includes('ha') || l.includes('ires') || l.includes('p2a')) {
    return 'tag';
  }
  if (t === 'cds' || t === 'gene') return 'orf';
  return 'misc';
}

function autoAnnotateSequence(sequence: string): PlasmidFeature[] {
  const seq = sequence.toUpperCase();
  const feats: PlasmidFeature[] = [];
  const motifs: [string, FeatureRole, string][] = [
    ['T7 Promoter', 'promoter', 'TAATACGACTCACTATAG'],
    ['Kozak', 'misc', 'GCCACCATG'],
    ['SV40 polyA', 'terminator', 'AATAAA'],
    ['His6 Tag', 'tag', 'CATCACCATCACCATCAC'],
  ];
  motifs.forEach(([name, role, pat], i) => {
    const idx = seq.indexOf(pat);
    if (idx !== -1) {
      feats.push({
        id: `auto-m-${i}`,
        name,
        type: role,
        role,
        start: idx + 1,
        end: idx + pat.length,
        strand: 1,
      });
    }
  });

  const stops = new Set(['TAA', 'TAG', 'TGA']);
  const orfs: { start: number; end: number; len: number }[] = [];
  for (let frame = 0; frame < 3; frame++) {
    let i = frame;
    while (i + 3 <= seq.length) {
      if (seq.slice(i, i + 3) === 'ATG') {
        for (let j = i + 3; j + 3 <= seq.length; j += 3) {
          if (stops.has(seq.slice(j, j + 3))) {
            const len = j + 3 - i;
            if (len >= 240) orfs.push({ start: i + 1, end: j + 3, len });
            i = j;
            break;
          }
        }
      }
      i += 3;
    }
  }
  orfs
    .sort((a, b) => b.len - a.len)
    .slice(0, 5)
    .forEach((o, idx) => {
      feats.push({
        id: `auto-orf-${idx}`,
        name: `ORF_${idx + 1} (${Math.round(o.len / 3)} aa)`,
        type: 'CDS',
        role: idx === 0 ? 'orf' : 'misc',
        start: o.start,
        end: o.end,
        strand: 1,
      });
    });

  return feats.sort((a, b) => a.start - b.start);
}

// ── File Parsers: GenBank, FASTA, SnapGene Binary (.dna), AB1, FASTQ ───────────────────────

/** Parse real GenBank (.gbk / .gb) file */
export function parseGenBank(text: string, filename: string): PlasmidData {
  const locusMatch = text.match(/^LOCUS\s+(\S+)\s+(\d+)\s+bp\s+\S+\s+(circular|linear)?/m);
  const name = locusMatch ? locusMatch[1] : filename.replace(/\.(gbk|gb)$/i, '');
  const circular = locusMatch ? (locusMatch[3] || 'circular').toLowerCase() !== 'linear' : true;

  const originIdx = text.indexOf('ORIGIN');
  let sequence = '';
  if (originIdx !== -1) {
    const endIdx = text.indexOf('//', originIdx);
    const body = text.slice(originIdx + 6, endIdx === -1 ? text.length : endIdx);
    sequence = body.replace(/[^acgtnACGTN]/g, '').toUpperCase();
  }

  const features: PlasmidFeature[] = [];
  const featStart = text.indexOf('FEATURES');
  if (featStart !== -1 && (originIdx === -1 || featStart < originIdx)) {
    const featBlock = text.slice(featStart, originIdx === -1 ? text.length : originIdx);
    const lines = featBlock.split(/\r?\n/);
    let curType = '';
    let curStart = 0;
    let curEnd = 0;
    let curStrand: 1 | -1 = 1;
    let curLabel = '';

    const flush = () => {
      if (!curType || curType === 'source' || curStart <= 0 || curEnd <= 0) return;
      const label = curLabel || curType;
      features.push({
        id: `gb-${features.length}`,
        name: label,
        type: curType,
        role: classifyFeatureRole(curType, label),
        start: Math.min(curStart, curEnd),
        end: Math.max(curStart, curEnd),
        strand: curStrand,
      });
    };

    for (const line of lines.slice(1)) {
      const mFeat = line.match(/^ {5}(\S+)\s+(.+)$/);
      if (mFeat) {
        flush();
        curType = mFeat[1];
        curLabel = '';
        const loc = mFeat[2];
        curStrand = loc.includes('complement') ? -1 : 1;
        const coords = loc.match(/(\d+)\.\.>?(\d+)/);
        if (coords) {
          curStart = parseInt(coords[1], 10);
          curEnd = parseInt(coords[2], 10);
        } else {
          curStart = 0;
          curEnd = 0;
        }
      } else {
        const mQual = line.match(/^\s+\/(label|gene|product|note)="?([^"]+)"?/);
        if (mQual && (!curLabel || mQual[1] === 'label')) {
          curLabel = mQual[2].trim();
        }
      }
    }
    flush();
  }

  const length = sequence.length || (locusMatch ? parseInt(locusMatch[2], 10) : 0);
  const finalFeatures = features.length > 0 ? features : autoAnnotateSequence(sequence);
  const uniqueSites = scanRestrictionSites(sequence, circular);

  return {
    name,
    length,
    circular,
    sequence,
    features: finalFeatures,
    uniqueSites,
    gcPercent: calcGcPercent(sequence),
    source: 'uploaded',
    format: 'genbank',
  };
}

/** Parse FASTA (.fasta/.fa) plasmid/DNA file */
export function parseFasta(text: string, filename: string): PlasmidData {
  const lines = text.trim().split(/\r?\n/);
  let name = filename.replace(/\.(fasta|fa|fna|txt)$/i, '');
  let seq = '';
  for (const line of lines) {
    if (line.startsWith('>')) {
      if (!seq) name = line.slice(1).trim().split(/\s+/)[0] || name;
      else break;
    } else {
      seq += line.replace(/[^acgtnACGTN]/g, '').toUpperCase();
    }
  }
  if (!seq.length) throw new Error('No DNA bases found in FASTA file.');
  return {
    name,
    length: seq.length,
    circular: true,
    sequence: seq,
    features: autoAnnotateSequence(seq),
    uniqueSites: scanRestrictionSites(seq, true),
    gcPercent: calcGcPercent(seq),
    source: 'uploaded',
    format: 'fasta',
  };
}

/**
 * Real SnapGene binary `.dna` TLV parser (Biopython SnapGeneIO compatible).
 * Supports:
 *  - Packet 0x09: SnapGene magic cookie validation ("SnapGene")
 *  - Packet 0x00: DNA sequence (1-byte topology flag: bit 0 = circular, followed by ASCII sequence)
 *  - Packet 0x0A: XML <Features> annotations (name, type, directionality 1/2, <Segment range="start-end">, <Q>)
 *  - Packet 0x06: XML <Notes> metadata (Comments / AccessionNumber / Description)
 * Primer binding (0x05), enzyme sets, and editing history packets are safely skipped.
 */
export function parseSnapGeneBuffer(buffer: ArrayBuffer, filename: string): PlasmidData {
  const u8 = new Uint8Array(buffer);
  const dv = new DataView(buffer);
  const decAscii = new TextDecoder('latin1');
  const decUtf8 = new TextDecoder('utf-8');

  if (buffer.byteLength < 19) {
    throw new Error(`"${filename}" is too small to be a valid SnapGene (.dna) file.`);
  }

  let cursor = 0;
  let hasCookie = false;
  let sequence = '';
  let circular = true;
  let name = filename.replace(/\.dna$/i, '');
  let notes: string | undefined;
  const features: PlasmidFeature[] = [];

  const xmlParser = new XMLParser({
    ignoreAttributes: false,
    attributeNamePrefix: '@_',
    isArray: (tag) => tag === 'Feature' || tag === 'Segment' || tag === 'Q' || tag === 'V',
  });

  while (cursor + 5 <= buffer.byteLength) {
    const packetType = u8[cursor];
    const packetLen = dv.getUint32(cursor + 1, false);
    const payloadStart = cursor + 5;
    const payloadEnd = payloadStart + packetLen;
    if (payloadEnd > buffer.byteLength) {
      throw new Error(`Truncated SnapGene packet 0x${packetType.toString(16)} in "${filename}".`);
    }
    const payload = u8.subarray(payloadStart, payloadEnd);

    if (cursor === 0) {
      if (packetType !== 0x09 || packetLen < 8 || decAscii.decode(payload.subarray(0, 8)) !== 'SnapGene') {
        throw new Error(`"${filename}" does not start with a valid SnapGene magic cookie (packet 0x09).`);
      }
      hasCookie = true;
    } else if (packetType === 0x00) {
      // DNA sequence packet: byte 0 = flags (bit 0 = circular), bytes 1.. = ASCII sequence
      if (packetLen < 2) throw new Error(`Empty DNA sequence packet (0x00) in "${filename}".`);
      const flags = payload[0];
      circular = (flags & 0x01) !== 0;
      sequence = decAscii.decode(payload.subarray(1)).replace(/[^acgtnACGTN]/g, '').toUpperCase();
    } else if (packetType === 0x0a) {
      // XML <Features> packet
      const xmlText = decUtf8.decode(payload);
      try {
        const parsed = xmlParser.parse(xmlText) as {
          Features?: {
            Feature?: Array<{
              '@_name'?: string;
              '@_type'?: string;
              '@_directionality'?: string | number;
              '@_strand'?: string | number;
              Segment?: Array<{ '@_range'?: string; '@_type'?: string }>;
              Q?: Array<{ '@_name'?: string; V?: Array<{ '@_text'?: string; '@_predef'?: string }> }>;
            }>;
          };
        };
        const featList = parsed.Features?.Feature ?? [];
        for (const f of featList) {
          const fType = String(f['@_type'] || 'misc_feature');
          let label = f['@_name'] ? String(f['@_name']) : '';
          if (!label && Array.isArray(f.Q)) {
            const qLbl = f.Q.find((q) => q['@_name'] === 'label' || q['@_name'] === 'gene');
            const v0 = qLbl?.V?.[0];
            if (v0) label = String(v0['@_text'] || v0['@_predef'] || '').replace(/<[^>]+>/g, '').trim();
          }
          if (!label) label = fType;

          // SnapGene directionality: 2 = reverse strand (-1); 1/3/0 = forward (+1)
          const dir = f['@_directionality'] !== undefined ? Number(f['@_directionality']) : undefined;
          const rawStrand = f['@_strand'] !== undefined ? String(f['@_strand']) : undefined;
          const strand: 1 | -1 =
            dir === 2 || rawStrand === '-1' || rawStrand === '-' ? -1 : 1;

          const segments = (f.Segment ?? []).filter((s) => s['@_type'] !== 'gap' && typeof s['@_range'] === 'string');
          if (segments.length === 0) continue;

          let minStart = Infinity;
          let maxEnd = 0;
          for (const seg of segments) {
            const m = String(seg['@_range']).match(/(\d+)\s*(?:-|\.\.)\s*(\d+)/);
            if (!m) continue;
            const s1 = parseInt(m[1], 10);
            const s2 = parseInt(m[2], 10);
            if (s1 < minStart) minStart = s1;
            if (s2 > maxEnd) maxEnd = s2;
          }
          if (!Number.isFinite(minStart) || maxEnd <= 0) continue;

          features.push({
            id: `sg-${features.length}`,
            name: label,
            type: fType,
            role: classifyFeatureRole(fType, label),
            start: minStart,
            end: maxEnd,
            strand,
          });
        }
      } catch {
        // Malformed optional feature XML: keep sequence and fall back to auto-annotation
      }
    } else if (packetType === 0x06) {
      // Optional XML <Notes> packet
      const xmlText = decUtf8.decode(payload);
      try {
        const parsed = xmlParser.parse(xmlText) as {
          Notes?: { Comments?: string; AccessionNumber?: string; Description?: string };
        };
        const acc = parsed.Notes?.AccessionNumber;
        const comments = parsed.Notes?.Comments;
        const desc = parsed.Notes?.Description;
        if (typeof acc === 'string' && acc.trim()) name = acc.trim();
        const noteText = [desc, comments].filter((x): x is string => typeof x === 'string' && x.trim().length > 0).join(' · ');
        if (noteText) notes = noteText.replace(/<[^>]+>/g, '').trim();
      } catch {
        // ignore optional notes parse error
      }
    }

    cursor = payloadEnd;
  }

  if (!hasCookie) {
    throw new Error(`"${filename}" is not a valid SnapGene (.dna) file.`);
  }
  if (!sequence.length) {
    throw new Error(`No DNA sequence packet (0x00) found in SnapGene file "${filename}".`);
  }

  const finalFeatures = features.length > 0 ? features.sort((a, b) => a.start - b.start) : autoAnnotateSequence(sequence);
  return {
    name,
    length: sequence.length,
    circular,
    sequence,
    features: finalFeatures,
    uniqueSites: scanRestrictionSites(sequence, circular),
    gcPercent: calcGcPercent(sequence),
    source: 'uploaded',
    format: 'snapgene',
    notes,
  };
}

// ── Sanger Processing: Mott Quality Trimming, Banded Gotoh Smith-Waterman, Contig Assembly ──

export interface MottTrimResult {
  trimStart: number; // 0-based inclusive
  trimEnd: number;   // 0-based exclusive
  trimmedBases: number;
}

/**
 * Mott's modified Phred quality trimming algorithm (as used in Phred, BWA, Biopython abi-trim, Geneious).
 * Converts Phred scores Q_i to error probabilities p_i = 10^(-Q_i / 10) and finds the maximum-scoring
 * contiguous segment under s_i = p_cutoff - p_i where p_cutoff = 10^(-qThreshold / 10).
 */
export function mottQualityTrim(qualities: number[], qThreshold = 20): MottTrimResult {
  const n = qualities.length;
  if (n === 0 || qThreshold <= 0) {
    return { trimStart: 0, trimEnd: n, trimmedBases: 0 };
  }
  const pCutoff = Math.pow(10, -qThreshold / 10);
  let curScore = 0;
  let curStart = 0;
  let bestScore = 0;
  let bestStart = 0;
  let bestEnd = 0;

  for (let i = 0; i < n; i++) {
    const q = Math.max(0, qualities[i] ?? 0);
    const pErr = Math.pow(10, -q / 10);
    const delta = pCutoff - pErr;
    if (curScore + delta <= 0) {
      curScore = 0;
      curStart = i + 1;
    } else {
      curScore += delta;
      if (curScore > bestScore) {
        bestScore = curScore;
        bestStart = curStart;
        bestEnd = i + 1;
      }
    }
  }

  // Fallback if entire read falls below Q threshold: retain full read rather than empty crash
  if (bestEnd <= bestStart) {
    return { trimStart: 0, trimEnd: n, trimmedBases: 0 };
  }
  return {
    trimStart: bestStart,
    trimEnd: bestEnd,
    trimmedBases: n - (bestEnd - bestStart),
  };
}

export interface SwAlignmentResult {
  score: number;
  refStart: number;   // 0-based inclusive
  refEnd: number;     // 0-based exclusive
  queryStart: number; // 0-based inclusive
  queryEnd: number;   // 0-based exclusive
  alignedRef: string;
  alignedQuery: string;
  cigar: string;
  matches: number;
  mismatches: number;
  insertions: number;
  deletions: number;
}

export interface SwOptions {
  match?: number;
  mismatch?: number;
  gapOpen?: number;
  gapExtend?: number;
  band?: number;
}

/**
 * Single-band Gotoh (1982) affine-gap Smith-Waterman local alignment around diagonal `diag = refPos - queryPos`.
 * Band coordinate mapping: column j maps to local index b = j - (i + diag) + band in [0, 2*band].
 */
function runBandedGotohSW(
  ref: string,
  query: string,
  diag: number,
  band: number,
  match: number,
  mismatch: number,
  gapOpen: number,
  gapExtend: number,
): SwAlignmentResult {
  const m = query.length;
  const n = ref.length;
  const width = 2 * band + 1;
  const NEG_INF = -100000000;

  const H = new Int32Array((m + 1) * width);
  const E = new Int32Array((m + 1) * width);
  const F = new Int32Array((m + 1) * width);
  const btH = new Uint8Array((m + 1) * width); // 0=stop, 1=diag, 2=from E (del), 3=from F (ins)
  const btE = new Uint8Array((m + 1) * width); // 0=open from H, 1=extend E
  const btF = new Uint8Array((m + 1) * width); // 0=open from H, 1=extend F

  E.fill(NEG_INF);
  F.fill(NEG_INF);

  let bestScore = 0;
  let bestI = 0;
  let bestJ = 0;

  for (let i = 1; i <= m; i++) {
    const qCh = query.charCodeAt(i - 1);
    const rowOff = i * width;
    const prevOff = (i - 1) * width;
    const jLow = Math.max(1, i + diag - band);
    const jHigh = Math.min(n, i + diag + band);

    for (let j = jLow; j <= jHigh; j++) {
      const b = j - (i + diag) + band;
      const idx = rowOff + b;

      // E[i][j]: horizontal gap in query (deletion in read) from (i, j-1) -> (i, b-1)
      let eVal = NEG_INF;
      let eFromExt = 0;
      if (b > 0 && j - 1 >= 1) {
        const leftIdx = rowOff + b - 1;
        const openE = H[leftIdx] + gapOpen;
        const extE = E[leftIdx] + gapExtend;
        if (extE >= openE) {
          eVal = extE;
          eFromExt = 1;
        } else {
          eVal = openE;
          eFromExt = 0;
        }
      }
      E[idx] = eVal;
      btE[idx] = eFromExt;

      // F[i][j]: vertical gap in ref (insertion in read) from (i-1, j) -> (i-1, b+1)
      let fVal = NEG_INF;
      let fFromExt = 0;
      if (b + 1 < width && i - 1 >= 1) {
        const upIdx = prevOff + b + 1;
        const openF = H[upIdx] + gapOpen;
        const extF = F[upIdx] + gapExtend;
        if (extF >= openF) {
          fVal = extF;
          fFromExt = 1;
        } else {
          fVal = openF;
          fFromExt = 0;
        }
      }
      F[idx] = fVal;
      btF[idx] = fFromExt;

      // Diagonal match/mismatch from (i-1, j-1) -> (i-1, b)
      const subst = qCh === ref.charCodeAt(j - 1) ? match : mismatch;
      const diagVal = H[prevOff + b] + subst;

      let hVal = 0;
      let hDir = 0;
      if (diagVal > hVal) {
        hVal = diagVal;
        hDir = 1;
      }
      if (eVal > hVal) {
        hVal = eVal;
        hDir = 2;
      }
      if (fVal > hVal) {
        hVal = fVal;
        hDir = 3;
      }
      H[idx] = hVal;
      btH[idx] = hDir;

      if (hVal > bestScore) {
        bestScore = hVal;
        bestI = i;
        bestJ = j;
      }
    }
  }

  if (bestScore <= 0) {
    return {
      score: 0,
      refStart: 0,
      refEnd: 0,
      queryStart: 0,
      queryEnd: 0,
      alignedRef: '',
      alignedQuery: '',
      cigar: '',
      matches: 0,
      mismatches: 0,
      insertions: 0,
      deletions: 0,
    };
  }

  // Affine-gap traceback
  const alnRef: string[] = [];
  const alnQry: string[] = [];
  const ops: string[] = [];
  let i = bestI;
  let j = bestJ;
  let state: 0 | 1 | 2 = 0; // 0=H, 1=E(del), 2=F(ins)
  let matches = 0;
  let mismatches = 0;
  let insertions = 0;
  let deletions = 0;

  while (i > 0 && j > 0) {
    const b = j - (i + diag) + band;
    if (b < 0 || b >= width) break;
    const idx = i * width + b;

    if (state === 0) {
      const dir = btH[idx];
      if (dir === 0 || H[idx] <= 0) break;
      if (dir === 1) {
        const rCh = ref[j - 1];
        const qCh = query[i - 1];
        alnRef.push(rCh);
        alnQry.push(qCh);
        if (rCh === qCh) {
          matches++;
          ops.push('=');
        } else {
          mismatches++;
          ops.push('X');
        }
        i--;
        j--;
      } else if (dir === 2) {
        state = 1;
      } else {
        state = 2;
      }
    } else if (state === 1) {
      // Deletion in read (consumes ref[j-1])
      alnRef.push(ref[j - 1]);
      alnQry.push('-');
      deletions++;
      ops.push('D');
      const ext = btE[idx];
      j--;
      if (ext === 0) state = 0;
    } else {
      // Insertion in read (consumes query[i-1])
      alnRef.push('-');
      alnQry.push(query[i - 1]);
      insertions++;
      ops.push('I');
      const ext = btF[idx];
      i--;
      if (ext === 0) state = 0;
    }
  }

  alnRef.reverse();
  alnQry.reverse();
  ops.reverse();

  // Run-length encode CIGAR string
  let cigar = '';
  let runOp = '';
  let runLen = 0;
  for (const op of ops) {
    if (op === runOp) {
      runLen++;
    } else {
      if (runLen > 0) cigar += `${runLen}${runOp}`;
      runOp = op;
      runLen = 1;
    }
  }
  if (runLen > 0) cigar += `${runLen}${runOp}`;

  return {
    score: bestScore,
    refStart: j,
    refEnd: bestJ,
    queryStart: i,
    queryEnd: bestI,
    alignedRef: alnRef.join(''),
    alignedQuery: alnQry.join(''),
    cigar,
    matches,
    mismatches,
    insertions,
    deletions,
  };
}

/**
 * Banded Smith-Waterman (Gotoh affine gap) local alignment of a Sanger read to a reference sequence.
 * Uses exact full DP for small problems (m * n <= 250,000) and k-mer diagonal seeding + banded DP for larger plasmids.
 */
export function bandedSmithWaterman(refSeq: string, querySeq: string, opts: SwOptions = {}): SwAlignmentResult {
  const ref = refSeq.toUpperCase();
  const query = querySeq.toUpperCase();
  const match = opts.match ?? 2;
  const mismatch = opts.mismatch ?? -3;
  const gapOpen = opts.gapOpen ?? -5;
  const gapExtend = opts.gapExtend ?? -2;

  if (!ref.length || !query.length) {
    return {
      score: 0, refStart: 0, refEnd: 0, queryStart: 0, queryEnd: 0,
      alignedRef: '', alignedQuery: '', cigar: '', matches: 0, mismatches: 0, insertions: 0, deletions: 0,
    };
  }

  // Exact full Smith-Waterman for short sequences / unit tests
  if (ref.length * query.length <= 250000) {
    const diag = Math.floor((ref.length - query.length) / 2);
    const fullBand = Math.max(ref.length, query.length);
    return runBandedGotohSW(ref, query, diag, fullBand, match, mismatch, gapOpen, gapExtend);
  }

  // k-mer diagonal seeding to locate top candidate alignment diagonals
  const k = query.length >= 24 ? 9 : Math.max(5, Math.min(7, Math.floor(query.length / 2)));
  const kmerIndex = new Map<string, number[]>();
  for (let i = 0; i <= query.length - k; i++) {
    const km = query.slice(i, i + k);
    if (km.includes('N')) continue;
    const arr = kmerIndex.get(km);
    if (arr) {
      if (arr.length < 8) arr.push(i);
    } else {
      kmerIndex.set(km, [i]);
    }
  }

  const binSize = 16;
  const diagVotes = new Map<number, { count: number; sumDiag: number }>();
  for (let j = 0; j <= ref.length - k; j++) {
    const km = ref.slice(j, j + k);
    const qPositions = kmerIndex.get(km);
    if (!qPositions) continue;
    for (const qi of qPositions) {
      const d = j - qi;
      const bin = Math.round(d / binSize);
      const entry = diagVotes.get(bin);
      if (entry) {
        entry.count++;
        entry.sumDiag += d;
      } else {
        diagVotes.set(bin, { count: 1, sumDiag: d });
      }
    }
  }

  const band = opts.band ?? Math.max(40, Math.min(80, Math.floor(query.length * 0.2)));
  const topDiags = Array.from(diagVotes.values())
    .sort((a, b) => b.count - a.count)
    .slice(0, 3)
    .map((e) => Math.round(e.sumDiag / e.count));

  if (topDiags.length === 0) {
    // Fallback sweep across reference if no exact k-mers match
    const step = Math.max(band, Math.floor(ref.length / 12));
    for (let d = 0; d < ref.length; d += step) topDiags.push(d);
  }

  let best: SwAlignmentResult | null = null;
  for (const d of topDiags) {
    const res = runBandedGotohSW(ref, query, d, band, match, mismatch, gapOpen, gapExtend);
    if (!best || res.score > best.score) best = res;
  }

  return (
    best ?? {
      score: 0, refStart: 0, refEnd: 0, queryStart: 0, queryEnd: 0,
      alignedRef: '', alignedQuery: '', cigar: '', matches: 0, mismatches: 0, insertions: 0, deletions: 0,
    }
  );
}

function synthesizeTraceFromBases(bases: string, qualities: number[]) {
  const samplesPerBase = 10;
  const total = bases.length * samplesPerBase;
  const traces = {
    A: new Array<number>(total).fill(18),
    C: new Array<number>(total).fill(18),
    G: new Array<number>(total).fill(18),
    T: new Array<number>(total).fill(18),
  };
  const peakLocations: number[] = [];
  for (let i = 0; i < bases.length; i++) {
    const center = i * samplesPerBase + 5;
    peakLocations.push(center);
    const base = bases[i] as 'A' | 'C' | 'G' | 'T';
    const amp = 450 + Math.min(55, qualities[i] ?? 40) * 14;
    for (let dx = -4; dx <= 4; dx++) {
      const idx = center + dx;
      if (idx >= 0 && idx < total) {
        const g = Math.exp(-(dx * dx) / 4.2) * amp;
        if (base in traces) traces[base][idx] += g;
      }
    }
  }
  return { traces, peakLocations };
}

/**
 * Align a Sanger read to reference:
 *  1) Applies Mott Phred quality trimming at `qThreshold`
 *  2) Auto-detects Forward vs Reverse-Complement orientation via banded Gotoh Smith-Waterman
 *  3) Calls SNPs, insertions, and deletions from the exact alignment traceback
 */
export function alignSangerToReference(
  name: string,
  rawBases: string,
  rawQualities: number[],
  rawPeakLocations: number[],
  rawTraces: { A: number[]; C: number[]; G: number[]; T: number[] },
  referenceSeq: string,
  opts: { qThreshold?: number; circular?: boolean } = {},
): SangerTrace {
  const ref = referenceSeq.toUpperCase();
  const refLen = ref.length;
  const qThreshold = opts.qThreshold ?? 20;
  const circular = opts.circular ?? true;
  const cleanRaw = rawBases.toUpperCase();

  // 1) Mott quality trimming (only if quality vector is present)
  const trim =
    rawQualities.length === cleanRaw.length && qThreshold > 0
      ? mottQualityTrim(rawQualities, qThreshold)
      : { trimStart: 0, trimEnd: cleanRaw.length, trimmedBases: 0 };

  const fwdBases = cleanRaw.slice(trim.trimStart, trim.trimEnd);
  const fwdQuals = rawQualities.length === cleanRaw.length
    ? rawQualities.slice(trim.trimStart, trim.trimEnd)
    : Array.from({ length: fwdBases.length }, () => 45);
  const revBases = reverseComplement(fwdBases);

  // Double reference tail for circular wrap-around alignment
  const searchRef = circular && refLen >= 30 ? ref + ref.slice(0, Math.min(refLen, fwdBases.length + 40)) : ref;

  // 2) Auto-detect Forward vs Reverse-Complement via banded Smith-Waterman
  const fwdAln = bandedSmithWaterman(searchRef, fwdBases);
  const revAln = bandedSmithWaterman(searchRef, revBases);
  const isRev = revAln.score > fwdAln.score;
  const aln = isRev ? revAln : fwdAln;
  const orientation: 'forward' | 'reverse-complement' = isRev ? 'reverse-complement' : 'forward';

  const bases = isRev ? revBases : fwdBases;
  const qualities = isRev ? [...fwdQuals].reverse() : fwdQuals;

  // Slice & orient chromatogram traces and peakLocations to match trimmed orientation
  let peakLocations: number[];
  let traces: { A: number[]; C: number[]; G: number[]; T: number[] };
  if (rawPeakLocations.length === cleanRaw.length && rawTraces.A.length > 0) {
    const trimmedPeaks = rawPeakLocations.slice(trim.trimStart, trim.trimEnd);
    const sStart = Math.max(0, (trimmedPeaks[0] ?? 0) - 5);
    const sEnd = Math.min(rawTraces.A.length, (trimmedPeaks[trimmedPeaks.length - 1] ?? rawTraces.A.length - 1) + 6);
    if (isRev) {
      traces = {
        A: rawTraces.T.slice(sStart, sEnd).reverse(),
        T: rawTraces.A.slice(sStart, sEnd).reverse(),
        C: rawTraces.G.slice(sStart, sEnd).reverse(),
        G: rawTraces.C.slice(sStart, sEnd).reverse(),
      };
      const span = Math.max(1, sEnd - sStart - 1);
      peakLocations = trimmedPeaks.map((p) => Math.max(0, span - (p - sStart))).reverse();
    } else {
      traces = {
        A: rawTraces.A.slice(sStart, sEnd),
        C: rawTraces.C.slice(sStart, sEnd),
        G: rawTraces.G.slice(sStart, sEnd),
        T: rawTraces.T.slice(sStart, sEnd),
      };
      peakLocations = trimmedPeaks.map((p) => Math.max(0, p - sStart));
    }
  } else {
    const syn = synthesizeTraceFromBases(bases, qualities);
    traces = syn.traces;
    peakLocations = syn.peakLocations;
  }

  // 3) Extract SNPs, insertions, and deletions from exact SW alignment
  const variants: SangerVariant[] = [];
  const alignedStartBp = refLen > 0 ? (aln.refStart % refLen) + 1 : 1;
  const alignedEndBp = refLen > 0 && aln.refEnd > aln.refStart ? ((aln.refEnd - 1) % refLen) + 1 : alignedStartBp;

  let rCursor = aln.refStart;
  let qCursor = aln.queryStart;
  const refForRead = new Array<string>(bases.length).fill('');

  for (let k = 0; k < aln.alignedRef.length; k++) {
    const rCh = aln.alignedRef[k];
    const qCh = aln.alignedQuery[k];
    const plasmidBp = refLen > 0 ? (rCursor % refLen) + 1 : rCursor + 1;

    if (rCh !== '-' && qCh !== '-') {
      refForRead[qCursor] = rCh;
      if (rCh !== qCh) {
        variants.push({
          offset: qCursor,
          plasmidBp,
          refBase: rCh,
          readBase: qCh,
          quality: qualities[qCursor] ?? 42,
          type: 'SNP',
          label: `${rCh}${plasmidBp}${qCh}`,
        });
      }
      rCursor++;
      qCursor++;
    } else if (rCh === '-' && qCh !== '-') {
      // Insertion in read
      refForRead[qCursor] = '-';
      variants.push({
        offset: qCursor,
        plasmidBp,
        refBase: '-',
        readBase: qCh,
        quality: qualities[qCursor] ?? 40,
        type: 'INS',
        label: `ins${plasmidBp}${qCh}`,
      });
      qCursor++;
    } else if (rCh !== '-' && qCh === '-') {
      // Deletion in read
      variants.push({
        offset: Math.max(0, Math.min(bases.length - 1, qCursor)),
        plasmidBp,
        refBase: rCh,
        readBase: '-',
        quality: qualities[Math.max(0, Math.min(qualities.length - 1, qCursor))] ?? 40,
        type: 'DEL',
        label: `del${plasmidBp}${rCh}`,
      });
      rCursor++;
    }
  }

  // Fill any unaligned terminal bases with local reference projection for smooth display
  for (let i = 0; i < bases.length; i++) {
    if (!refForRead[i]) {
      const approxRefIdx = aln.refStart - aln.queryStart + i;
      refForRead[i] = refLen > 0 && approxRefIdx >= 0 ? ref[approxRefIdx % refLen] : bases[i];
    }
  }

  const alignedCols = aln.alignedRef.length;
  const identityPct = alignedCols > 0 ? (aln.matches / alignedCols) * 100 : 0;
  const meanPhred = qualities.length ? qualities.reduce((s, q) => s + q, 0) / qualities.length : 45;

  return {
    name,
    bases,
    qualities,
    peakLocations,
    traces,
    alignedStartBp,
    alignedEndBp,
    alignedQueryStart: aln.queryStart,
    referenceSlice: refForRead.join(''),
    alignedRef: aln.alignedRef,
    alignedRead: aln.alignedQuery,
    cigar: aln.cigar,
    orientation,
    rawLength: cleanRaw.length,
    trimStart: trim.trimStart,
    trimEnd: trim.trimEnd,
    qThreshold,
    alignmentScore: aln.score,
    variants,
    identityPct,
    meanPhred,
    raw: {
      name,
      bases: cleanRaw,
      qualities: rawQualities,
      peakLocations: rawPeakLocations,
      traces: rawTraces,
    },
  };
}

/** Re-trim and re-align an existing SangerTrace when the user changes Q threshold or reference plasmid */
export function realignSangerTrace(
  trace: SangerTrace,
  referenceSeq: string,
  opts: { qThreshold?: number; circular?: boolean } = {},
): SangerTrace {
  if (trace.raw) {
    return alignSangerToReference(
      trace.raw.name,
      trace.raw.bases,
      trace.raw.qualities,
      trace.raw.peakLocations,
      trace.raw.traces,
      referenceSeq,
      opts,
    );
  }
  return alignSangerToReference(
    trace.name,
    trace.bases,
    trace.qualities,
    trace.peakLocations,
    trace.traces,
    referenceSeq,
    opts,
  );
}

/** Real Binary ABI Sanger .ab1 Parser (ABIF specification) */
export function parseAb1Buffer(
  buffer: ArrayBuffer,
  filename: string,
  referenceSeq: string,
  opts: { qThreshold?: number; circular?: boolean } = {},
): SangerTrace {
  const dv = new DataView(buffer);
  const u8 = new Uint8Array(buffer);
  const ascii = (s: number, len: number) =>
    new TextDecoder('latin1').decode(u8.subarray(s, s + len));

  if (buffer.byteLength < 128 || ascii(0, 4) !== 'ABIF') {
    throw new Error(`"${filename}" is not a valid ABI Sanger (.ab1) binary file.`);
  }

  const numEntries = dv.getInt32(18, false);
  const dataOffset = dv.getInt32(26, false);

  interface AbifEntry {
    name: string;
    num: number;
    elemType: number;
    elemSize: number;
    numElems: number;
    dataSize: number;
    offset: number;
    inlineBytes: Uint8Array;
  }

  const entries: AbifEntry[] = [];
  for (let i = 0; i < numEntries; i++) {
    const base = dataOffset + i * 28;
    if (base + 28 > buffer.byteLength) break;
    entries.push({
      name: ascii(base, 4),
      num: dv.getInt32(base + 4, false),
      elemType: dv.getInt16(base + 8, false),
      elemSize: dv.getInt16(base + 10, false),
      numElems: dv.getInt32(base + 12, false),
      dataSize: dv.getInt32(base + 16, false),
      offset: dv.getInt32(base + 20, false),
      inlineBytes: u8.subarray(base + 20, base + 24),
    });
  }

  const findEntry = (name: string, num: number) => entries.find((e) => e.name === name && e.num === num);

  const readShorts = (e: AbifEntry | undefined): number[] => {
    if (!e) return [];
    const arr: number[] = [];
    for (let i = 0; i < e.numElems; i++) {
      const p = e.offset + i * 2;
      if (p + 2 <= buffer.byteLength) arr.push(dv.getUint16(p, false));
    }
    return arr;
  };

  const readBytes = (e: AbifEntry | undefined): number[] => {
    if (!e) return [];
    if (e.dataSize <= 4) return Array.from(e.inlineBytes.subarray(0, e.numElems));
    return Array.from(u8.subarray(e.offset, Math.min(buffer.byteLength, e.offset + e.numElems)));
  };

  const fwoEntry = findEntry('FWO_', 1);
  const fwoOrder = fwoEntry ? new TextDecoder('latin1').decode(fwoEntry.inlineBytes.subarray(0, 4)) : 'GATC';
  const pbasEntry = findEntry('PBAS', 2) || findEntry('PBAS', 1);
  const pconEntry = findEntry('PCON', 2) || findEntry('PCON', 1);
  const plocEntry = findEntry('PLOC', 2) || findEntry('PLOC', 1);

  const bases = readBytes(pbasEntry).map((b) => String.fromCharCode(b)).join('').toUpperCase();
  const qualities = readBytes(pconEntry);
  const peakLocations = readShorts(plocEntry);

  const rawChannels = [9, 10, 11, 12].map((n) => readShorts(findEntry('DATA', n)));
  const traces: { A: number[]; C: number[]; G: number[]; T: number[] } = { A: [], C: [], G: [], T: [] };
  for (let i = 0; i < 4; i++) {
    const ch = fwoOrder[i] as 'A' | 'C' | 'G' | 'T';
    if (ch in traces) traces[ch] = rawChannels[i];
  }

  return alignSangerToReference(filename, bases, qualities, peakLocations, traces, referenceSeq, opts);
}

/** Parse one or more FASTQ records (.fastq/.fq) into aligned SangerTraces */
export function parseFastqMulti(
  text: string,
  filename: string,
  referenceSeq: string,
  opts: { qThreshold?: number; circular?: boolean } = {},
): SangerTrace[] {
  const lines = text.trim().split(/\r?\n/).filter((l) => l.length > 0);
  if (lines.length < 4) throw new Error('Invalid FASTQ format (expected 4 lines per read).');

  const results: SangerTrace[] = [];
  for (let i = 0; i + 3 < lines.length; i += 4) {
    const header = lines[i].startsWith('@') ? lines[i].slice(1).trim().split(/\s+/)[0] : `${filename}_${results.length + 1}`;
    const bases = lines[i + 1].trim().toUpperCase().slice(0, 2000);
    const qualLine = lines[i + 3].trim().slice(0, bases.length);
    const qualities = Array.from(qualLine).map((ch) => Math.max(0, ch.charCodeAt(0) - 33));
    const { traces, peakLocations } = synthesizeTraceFromBases(bases, qualities);
    const readName = results.length === 0 && i + 4 >= lines.length ? filename : header || `${filename}#${results.length + 1}`;
    results.push(alignSangerToReference(readName, bases, qualities, peakLocations, traces, referenceSeq, opts));
  }
  return results;
}

/** Parse single FASTQ (.fastq/.fq) read into chromatogram-style alignment view */
export function parseFastq(
  text: string,
  filename: string,
  referenceSeq: string,
  opts: { qThreshold?: number; circular?: boolean } = {},
): SangerTrace {
  return parseFastqMulti(text, filename, referenceSeq, opts)[0];
}

/**
 * Assemble multiple aligned Sanger reads into a reference-guided contig:
 *  - Computes per-base coverage depth
 *  - Calls quality-weighted consensus sequence (A/C/G/T/DEL + majority INS)
 *  - Calls contig-level SNPs and indels with forward/reverse strand support
 */
export function assembleSangerContig(reads: SangerTrace[], referenceSeq: string): SangerContig {
  const ref = referenceSeq.toUpperCase();
  const refLen = ref.length;
  if (reads.length === 0 || refLen === 0) {
    return {
      reads: [],
      contigStartBp: 1,
      contigEndBp: 1,
      coverage: [],
      consensusBases: '',
      referenceSpan: '',
      variants: [],
      meanCoverage: 0,
      maxCoverage: 0,
      coveredBp: 0,
      fwdReadCount: 0,
      revReadCount: 0,
      consensusIdentityPct: 100,
    };
  }

  // Pileup map keyed by 1-based reference bp
  interface PileupCell {
    depth: number;
    scores: Record<'A' | 'C' | 'G' | 'T' | '-', number>;
    counts: Record<'A' | 'C' | 'G' | 'T' | '-', number>;
    fwd: Record<'A' | 'C' | 'G' | 'T' | '-', number>;
    rev: Record<'A' | 'C' | 'G' | 'T' | '-', number>;
    qualSums: Record<'A' | 'C' | 'G' | 'T' | '-', number>;
  }
  const makeCell = (): PileupCell => ({
    depth: 0,
    scores: { A: 0, C: 0, G: 0, T: 0, '-': 0 },
    counts: { A: 0, C: 0, G: 0, T: 0, '-': 0 },
    fwd: { A: 0, C: 0, G: 0, T: 0, '-': 0 },
    rev: { A: 0, C: 0, G: 0, T: 0, '-': 0 },
    qualSums: { A: 0, C: 0, G: 0, T: 0, '-': 0 },
  });

  const pileup = new Map<number, PileupCell>();
  const insertions = new Map<
    number,
    Map<string, { count: number; fwd: number; rev: number; qualSum: number }>
  >();

  let minBp = Infinity;
  let maxBp = 0;
  let fwdReadCount = 0;
  let revReadCount = 0;

  for (const read of reads) {
    if (read.orientation === 'forward') fwdReadCount++;
    else revReadCount++;

    let rPos = read.alignedStartBp; // 1-based
    let qIdx = read.alignedQueryStart ?? 0;
    const isFwd = read.orientation === 'forward';
    let insBuf = '';
    let insQuals: number[] = [];
    let insAnchorBp = rPos;

    const flushIns = () => {
      if (!insBuf) return;
      let insMap = insertions.get(insAnchorBp);
      if (!insMap) {
        insMap = new Map();
        insertions.set(insAnchorBp, insMap);
      }
      const entry = insMap.get(insBuf) || { count: 0, fwd: 0, rev: 0, qualSum: 0 };
      entry.count++;
      if (isFwd) entry.fwd++;
      else entry.rev++;
      entry.qualSum += insQuals.reduce((a, b) => a + b, 0) / Math.max(1, insQuals.length);
      insMap.set(insBuf, entry);
      insBuf = '';
      insQuals = [];
    };

    for (let k = 0; k < read.alignedRef.length; k++) {
      const rCh = read.alignedRef[k];
      const qCh = read.alignedRead[k];
      const bp = ((rPos - 1) % refLen) + 1;

      if (rCh === '-' && qCh !== '-') {
        if (!insBuf) insAnchorBp = bp;
        insBuf += qCh;
        insQuals.push(read.qualities[qIdx] ?? 40);
        qIdx++;
        continue;
      }

      flushIns();
      if (bp < minBp) minBp = bp;
      if (bp > maxBp) maxBp = bp;

      let cell = pileup.get(bp);
      if (!cell) {
        cell = makeCell();
        pileup.set(bp, cell);
      }

      const allele = (qCh === 'A' || qCh === 'C' || qCh === 'G' || qCh === 'T' || qCh === '-' ? qCh : 'A') as
        | 'A'
        | 'C'
        | 'G'
        | 'T'
        | '-';
      const q = read.qualities[Math.min(qIdx, Math.max(0, read.qualities.length - 1))] ?? 40;
      cell.depth++;
      cell.scores[allele] += Math.max(1, q);
      cell.counts[allele]++;
      cell.qualSums[allele] += q;
      if (isFwd) cell.fwd[allele]++;
      else cell.rev[allele]++;

      rPos++;
      if (qCh !== '-') qIdx++;
    }
    flushIns();
  }

  if (!Number.isFinite(minBp) || maxBp < minBp) {
    minBp = reads[0].alignedStartBp;
    maxBp = reads[0].alignedEndBp;
  }

  const spanLen = maxBp - minBp + 1;
  const coverage = new Array<number>(spanLen).fill(0);
  const consensusChars: string[] = [];
  const refChars: string[] = [];
  const variants: ContigVariantCall[] = [];

  let coveredBp = 0;
  let depthSum = 0;
  let maxCoverage = 0;
  let matchCount = 0;

  for (let offset = 0; offset < spanLen; offset++) {
    const bp = minBp + offset;
    const refBase = ref[bp - 1] || 'N';
    refChars.push(refBase);
    const cell = pileup.get(bp);

    if (!cell || cell.depth === 0) {
      consensusChars.push('N');
      continue;
    }

    coverage[offset] = cell.depth;
    coveredBp++;
    depthSum += cell.depth;
    if (cell.depth > maxCoverage) maxCoverage = cell.depth;

    // Pick allele with highest quality-weighted score
    const alleles: ('A' | 'C' | 'G' | 'T' | '-')[] = ['A', 'C', 'G', 'T', '-'];
    let bestAllele: 'A' | 'C' | 'G' | 'T' | '-' = alleles[0];
    let bestScore = -1;
    for (const a of alleles) {
      if (cell.scores[a] > bestScore) {
        bestScore = cell.scores[a];
        bestAllele = a;
      }
    }

    consensusChars.push(bestAllele);
    if (bestAllele === refBase) {
      matchCount++;
    } else {
      const type: 'SNP' | 'DEL' = bestAllele === '-' ? 'DEL' : 'SNP';
      const supp = cell.counts[bestAllele];
      variants.push({
        plasmidBp: bp,
        type,
        refAllele: refBase,
        altAllele: bestAllele,
        supportingReads: supp,
        totalDepth: cell.depth,
        meanQuality: supp > 0 ? cell.qualSums[bestAllele] / supp : 0,
        fwdSupport: cell.fwd[bestAllele],
        revSupport: cell.rev[bestAllele],
        label: type === 'DEL' ? `del${bp}${refBase}` : `${refBase}${bp}${bestAllele}`,
      });
    }

    // Check consensus insertions anchored at bp
    const insMap = insertions.get(bp);
    if (insMap) {
      for (const [insSeq, info] of insMap.entries()) {
        if (info.count >= Math.ceil(cell.depth * 0.5)) {
          variants.push({
            plasmidBp: bp,
            type: 'INS',
            refAllele: '-',
            altAllele: insSeq,
            supportingReads: info.count,
            totalDepth: cell.depth,
            meanQuality: info.qualSum / info.count,
            fwdSupport: info.fwd,
            revSupport: info.rev,
            label: `ins${bp}${insSeq}`,
          });
        }
      }
    }
  }

  return {
    reads,
    contigStartBp: minBp,
    contigEndBp: maxBp,
    coverage,
    consensusBases: consensusChars.join(''),
    referenceSpan: refChars.join(''),
    variants: variants.sort((a, b) => a.plasmidBp - b.plasmidBp),
    meanCoverage: coveredBp > 0 ? depthSum / coveredBp : 0,
    maxCoverage,
    coveredBp,
    fwdReadCount,
    revReadCount,
    consensusIdentityPct: coveredBp > 0 ? (matchCount / coveredBp) * 100 : 100,
  };
}

// ── CRISPR Guide Designer & Published Doench 2014 Rule Set 1 Logistic Model ────────────────

/**
 * Exact published feature weights from Doench et al. (2014), Nature Biotechnology 32:1262-1267
 * (Rule Set 1 / score_sgrna.py, 0-based positions within the 30-mer [4bp up][20bp spacer][NGG][3bp down]).
 */
const DOENCH_2014_INTERCEPT = 0.59763615;
const DOENCH_2014_GC_LOW = -0.2026259;
const DOENCH_2014_GC_HIGH = -0.1665878;

const DOENCH_2014_PARAMS: [number, string, number][] = [
  [1, 'G', -0.2753771], [2, 'A', -0.3238875], [2, 'C', 0.17212887], [3, 'C', -0.1006662],
  [4, 'C', -0.2018029], [4, 'G', 0.24595663], [5, 'A', 0.03644004], [5, 'C', 0.09837684],
  [6, 'C', -0.7411813], [6, 'G', -0.3932644], [11, 'A', -0.466099], [14, 'A', 0.08537695],
  [14, 'C', -0.013814], [15, 'A', 0.27262051], [15, 'C', -0.1190226], [15, 'T', -0.2859442],
  [16, 'A', 0.09745459], [16, 'G', -0.1755462], [17, 'C', -0.3457955], [17, 'G', -0.6780964],
  [18, 'A', 0.22508903], [18, 'C', -0.5077941], [19, 'G', -0.4173736], [19, 'T', -0.054307],
  [20, 'G', 0.37989937], [20, 'T', -0.0907126], [21, 'C', 0.05782332], [21, 'T', -0.5305673],
  [22, 'T', -0.8770074], [23, 'C', -0.8762358], [23, 'G', 0.27891626], [23, 'T', -0.4031022],
  [24, 'A', -0.0773007], [24, 'C', 0.28793562], [24, 'T', -0.2216372], [27, 'G', -0.6890167],
  [27, 'T', 0.11787758], [28, 'C', -0.1604453], [29, 'G', 0.38634258], [1, 'GT', -0.6257787],
  [4, 'GC', 0.30004332], [5, 'AA', -0.8348362], [5, 'TA', 0.76062777], [6, 'GG', -0.4908167],
  [11, 'GG', -1.5169074], [11, 'TA', 0.7092612], [11, 'TC', 0.49629861], [11, 'TT', -0.5868739],
  [12, 'GG', -0.3345637], [13, 'GA', 0.76384993], [13, 'GC', -0.5370252], [16, 'TG', -0.7981461],
  [18, 'GG', -0.6668087], [18, 'TC', 0.35318325], [19, 'CC', 0.74807209], [19, 'TG', -0.3672668],
  [20, 'AC', 0.56820913], [20, 'CG', 0.32907207], [20, 'GA', -0.8364568], [20, 'GG', -0.7822076],
  [21, 'TC', -1.029693], [22, 'CG', 0.85619782], [22, 'CT', -0.4632077], [23, 'AA', -0.5794924],
  [23, 'AG', 0.64907554], [24, 'AG', -0.0773007], [24, 'CG', 0.28793562], [24, 'TG', -0.2216372],
  [26, 'GT', 0.11787758], [28, 'GG', -0.69774],
];

/**
 * Compute published Doench et al. (2014) Rule Set 1 logistic regression on-target efficiency score in (0, 1).
 * Expects a 30-nt uppercase DNA target context: [4 nt upstream][20 nt spacer][3 nt NGG PAM][3 nt downstream].
 */
export function calcDoench2014Score(seq30: string): number {
  const s = seq30.toUpperCase();
  if (s.length !== 30) {
    throw new Error(`Doench 2014 Rule Set 1 requires a 30-nt target context (got ${s.length} nt).`);
  }
  let z = DOENCH_2014_INTERCEPT;
  const spacer = s.slice(4, 24);
  let gcCount = 0;
  for (let i = 0; i < spacer.length; i++) {
    if (spacer[i] === 'G' || spacer[i] === 'C') gcCount++;
  }
  z += Math.abs(10 - gcCount) * (gcCount <= 10 ? DOENCH_2014_GC_LOW : DOENCH_2014_GC_HIGH);

  for (const [pos, motif, weight] of DOENCH_2014_PARAMS) {
    if (s.slice(pos, pos + motif.length) === motif) {
      z += weight;
    }
  }
  return 1 / (1 + Math.exp(-z));
}

function hammingDistance(a: string, b: string): number {
  let mm = 0;
  for (let i = 0; i < a.length; i++) {
    if (a[i] !== b[i]) mm++;
  }
  return mm;
}

/** Extract a circular-safe substring of length `len` starting at 0-based `start` */
function sliceCircular(seq: string, start: number, len: number, circular: boolean): string | null {
  const L = seq.length;
  if (L === 0) return null;
  if (!circular && (start < 0 || start + len > L)) return null;
  let out = '';
  for (let i = 0; i < len; i++) {
    out += seq[(((start + i) % L) + L) % L];
  }
  return out;
}

/**
 * Scan a selected plasmid feature/region on both strands for SpCas9 (NGG) or Cas12a (TTTV) guides.
 * Reports 20-nt spacers, GC%, poly-T (TTTT) flags, published Doench 2014 Rule Set 1 score (SpCas9 only),
 * and plasmid-local off-target mismatch counts (explicitly plasmid-only, NOT genome-wide).
 */
export function designCrisprGuides(
  plasmid: PlasmidData,
  region: { start: number; end: number },
  nuclease: CrisprNuclease = 'SpCas9',
): CrisprGuide[] {
  const seq = plasmid.sequence.toUpperCase();
  const L = seq.length;
  if (L < 30) return [];

  const regStart = Math.max(1, Math.min(L, region.start));
  const regEnd = Math.max(regStart, Math.min(L, region.end));

  // First collect ALL PAM-adjacent 20-nt sites across the entire plasmid (both strands) for plasmid-local off-target check
  interface PamSite {
    spacer: string;
    pam: string;
    context30: string;
    strand: 1 | -1;
    startBp: number;
    endBp: number;
    cutBp: number;
  }

  const allSites: PamSite[] = [];
  const isV = (ch: string) => ch === 'A' || ch === 'C' || ch === 'G';

  if (nuclease === 'SpCas9') {
    for (let i = 0; i < L; i++) {
      // Forward strand: [4 up][20 spacer: i..i+19][3 PAM: i+20..i+22 = NGG][3 down]
      const pamFwd = sliceCircular(seq, i + 20, 3, plasmid.circular);
      if (pamFwd && pamFwd[1] === 'G' && pamFwd[2] === 'G') {
        const ctx = sliceCircular(seq, i - 4, 30, plasmid.circular);
        if (ctx) {
          allSites.push({
            spacer: ctx.slice(4, 24),
            pam: pamFwd,
            context30: ctx,
            strand: 1,
            startBp: i + 1,
            endBp: ((i + 19) % L) + 1,
            cutBp: ((i + 17) % L) + 1, // 3 bp upstream of PAM
          });
        }
      }
      // Reverse strand: CCN on top strand at i..i+2 -> 20-nt spacer at i+3..i+22 on top strand, RC for guide!
      const pamRevTop = sliceCircular(seq, i, 3, plasmid.circular);
      if (pamRevTop && pamRevTop[0] === 'C' && pamRevTop[1] === 'C') {
        const ctxTop = sliceCircular(seq, i - 3, 30, plasmid.circular);
        if (ctxTop) {
          const ctx = reverseComplement(ctxTop);
          allSites.push({
            spacer: ctx.slice(4, 24),
            pam: ctx.slice(24, 27),
            context30: ctx,
            strand: -1,
            startBp: ((i + 3) % L) + 1,
            endBp: ((i + 22) % L) + 1,
            cutBp: ((i + 6) % L) + 1, // 3 bp upstream of PAM on minus strand = i+6 (1-based)
          });
        }
      }
    }
  } else {
    // Cas12a (Cpf1): 5'-TTTV-[20 nt spacer]-3'
    for (let i = 0; i < L; i++) {
      // Forward strand: PAM at i..i+3 (TTTV), spacer at i+4..i+23
      const pamFwd = sliceCircular(seq, i, 4, plasmid.circular);
      if (pamFwd && pamFwd[0] === 'T' && pamFwd[1] === 'T' && pamFwd[2] === 'T' && isV(pamFwd[3])) {
        const sp = sliceCircular(seq, i + 4, 20, plasmid.circular);
        const ctx = sliceCircular(seq, i, 24, plasmid.circular);
        if (sp && ctx) {
          allSites.push({
            spacer: sp,
            pam: pamFwd,
            context30: ctx,
            strand: 1,
            startBp: ((i + 4) % L) + 1,
            endBp: ((i + 23) % L) + 1,
            cutBp: ((i + 22) % L) + 1, // ~18 nt downstream of PAM
          });
        }
      }
      // Reverse strand: BAAA on top strand at i+20..i+23 (where B = C/G/T complement of V), spacer at i..i+19
      const pamRevTop = sliceCircular(seq, i + 20, 4, plasmid.circular);
      if (pamRevTop && pamRevTop[1] === 'A' && pamRevTop[2] === 'A' && pamRevTop[3] === 'A' && isV(reverseComplement(pamRevTop[0]))) {
        const ctxTop = sliceCircular(seq, i, 24, plasmid.circular);
        if (ctxTop) {
          const ctx = reverseComplement(ctxTop);
          allSites.push({
            spacer: ctx.slice(4, 24),
            pam: ctx.slice(0, 4),
            context30: ctx,
            strand: -1,
            startBp: i + 1,
            endBp: ((i + 19) % L) + 1,
            cutBp: ((i + 2) % L) + 1,
          });
        }
      }
    }
  }

  // Filter to guides whose spacer lies inside the target region
  const inRegion = allSites.filter(
    (s) => s.startBp >= regStart && s.endBp <= regEnd && s.endBp >= s.startBp,
  );

  const guides: CrisprGuide[] = inRegion.map((s, idx) => {
    const gcPct = calcGcPercent(s.spacer);
    const polyTFlag = s.spacer.includes('TTTT');
    const doench2014Score = nuclease === 'SpCas9' ? calcDoench2014Score(s.context30) : null;

    // Plasmid-local off-target mismatch scan against all PAM sites on this plasmid (excluding self)
    let exact = 0;
    let mm1to3 = 0;
    let minMm: number | null = null;
    for (const other of allSites) {
      if (other.startBp === s.startBp && other.strand === s.strand) continue;
      const mm = hammingDistance(s.spacer, other.spacer);
      if (minMm === null || mm < minMm) minMm = mm;
      if (mm === 0) exact++;
      else if (mm <= 3) mm1to3++;
    }

    return {
      id: `gRNA-${nuclease}-${idx + 1}`,
      nuclease,
      spacer: s.spacer,
      pam: s.pam,
      context30: s.context30,
      strand: s.strand,
      startBp: s.startBp,
      endBp: s.endBp,
      cutBp: s.cutBp,
      gcPct,
      polyTFlag,
      doench2014Score,
      plasmidOffTargetExact: exact,
      plasmidOffTargetMm1to3: mm1to3,
      plasmidOffTargetTotal: exact + mm1to3,
      minOffTargetMismatches: minMm,
    };
  });

  // Rank: for SpCas9 by Doench 2014 score descending (penalizing poly-T slightly only on tie);
  // for Cas12a by plasmid specificity + GC proximity to 50% + no poly-T
  return guides.sort((a, b) => {
    if (nuclease === 'SpCas9' && a.doench2014Score !== null && b.doench2014Score !== null) {
      const aPen = (a.polyTFlag ? -0.15 : 0) - a.plasmidOffTargetExact * 0.25;
      const bPen = (b.polyTFlag ? -0.15 : 0) - b.plasmidOffTargetExact * 0.25;
      return b.doench2014Score + bPen - (a.doench2014Score + aPen);
    }
    const rankCas12a = (g: CrisprGuide) =>
      -g.plasmidOffTargetTotal * 20 - (g.polyTFlag ? 15 : 0) - Math.abs(g.gcPct - 50) * 0.5;
    return rankCas12a(b) - rankCas12a(a);
  });
}

// ── Translation View: Standard Genetic Code (NCBI Table 1), ExPASy MW & Bjellqvist pI ───────

export const CODON_TABLE: Record<string, string> = {
  TTT: 'F', TTC: 'F', TTA: 'L', TTG: 'L',
  CTT: 'L', CTC: 'L', CTA: 'L', CTG: 'L',
  ATT: 'I', ATC: 'I', ATA: 'I', ATG: 'M',
  GTT: 'V', GTC: 'V', GTA: 'V', GTG: 'V',
  TCT: 'S', TCC: 'S', TCA: 'S', TCG: 'S',
  CCT: 'P', CCC: 'P', CCA: 'P', CCG: 'P',
  ACT: 'T', ACC: 'T', ACA: 'T', ACG: 'T',
  GCT: 'A', GCC: 'A', GCA: 'A', GCG: 'A',
  TAT: 'Y', TAC: 'Y', TAA: '*', TAG: '*',
  CAT: 'H', CAC: 'H', CAA: 'Q', CAG: 'Q',
  AAT: 'N', AAC: 'N', AAA: 'K', AAG: 'K',
  GAT: 'D', GAC: 'D', GAA: 'E', GAG: 'E',
  TGT: 'C', TGC: 'C', TGA: '*', TGG: 'W',
  CGT: 'R', CGC: 'R', CGA: 'R', CGG: 'R',
  AGT: 'S', AGC: 'S', AGA: 'R', AGG: 'R',
  GGT: 'G', GGC: 'G', GGA: 'G', GGG: 'G',
};

export const AA_THREE_LETTER: Record<string, string> = {
  A: 'Ala', R: 'Arg', N: 'Asn', D: 'Asp', C: 'Cys',
  E: 'Glu', Q: 'Gln', G: 'Gly', H: 'His', I: 'Ile',
  L: 'Leu', K: 'Lys', M: 'Met', F: 'Phe', P: 'Pro',
  S: 'Ser', T: 'Thr', W: 'Trp', Y: 'Tyr', V: 'Val',
  '*': 'Stop',
};

/** Canonical human/E. coli-friendly preferred codon per amino acid for SDM selector */
export const PREFERRED_CODON_BY_AA: Record<string, string> = {
  A: 'GCT', C: 'TGT', D: 'GAT', E: 'GAA', F: 'TTT',
  G: 'GGT', H: 'CAT', I: 'ATT', K: 'AAA', L: 'CTG',
  M: 'ATG', N: 'AAT', P: 'CCG', Q: 'CAG', R: 'CGT',
  S: 'TCT', T: 'ACC', V: 'GTG', W: 'TGG', Y: 'TAT',
  '*': 'TAA',
};

/** Average isotopic amino-acid residue molecular weights (Da, IUPAC / ExPASy ProtParam) */
const AA_RESIDUE_MASS_DA: Record<string, number> = {
  A: 71.0788, R: 156.1875, N: 114.1038, D: 115.0886, C: 103.1388,
  E: 129.1155, Q: 128.1307, G: 57.0519, H: 137.1411, I: 113.1594,
  L: 113.1594, K: 128.1741, M: 131.1926, F: 147.1766, P: 97.1167,
  S: 87.0782, T: 101.1051, W: 186.2132, Y: 163.1760, V: 99.1326,
};
const WATER_MASS_DA = 18.01528;

/** Bjellqvist et al. (1993) / ExPASy ProtParam / Biopython IsoelectricPoint pKa values */
const BJELLQVIST_PKA_POS: Record<string, number> = { K: 10.0, R: 12.0, H: 5.98 };
const BJELLQVIST_PKA_NEG: Record<string, number> = { D: 4.05, E: 4.45, C: 9.0, Y: 10.0 };
const BJELLQVIST_NTERM: Record<string, number> = {
  A: 7.59, M: 7.0, S: 6.93, P: 8.36, T: 6.82, V: 7.44, E: 7.7,
};
const BJELLQVIST_CTERM: Record<string, number> = { D: 4.55, E: 4.75 };

export function translateSequence(dnaSeq: string, frame: ReadingFrame = 1): string {
  const baseSeq = frame > 0 ? dnaSeq.toUpperCase() : reverseComplement(dnaSeq.toUpperCase());
  const offset = Math.abs(frame) - 1;
  let protein = '';
  for (let i = offset; i + 3 <= baseSeq.length; i += 3) {
    const codon = baseSeq.slice(i, i + 3);
    protein += CODON_TABLE[codon] ?? 'X';
  }
  return protein;
}

/** Calculate average molecular weight (kDa) of a polypeptide (stops & unknown bases stripped) */
export function calcProteinMwKda(aaSeq: string): number {
  const clean = aaSeq.toUpperCase().replace(/[^ACDEFGHIKLMNPQRSTVWY]/g, '');
  if (!clean.length) return 0;
  let totalDa = WATER_MASS_DA;
  for (let i = 0; i < clean.length; i++) {
    totalDa += AA_RESIDUE_MASS_DA[clean[i]] ?? 0;
  }
  return Number((totalDa / 1000).toFixed(3));
}

/** Net electrostatic charge of a polypeptide at a given pH (Henderson-Hasselbalch, Bjellqvist 1993 pKa) */
export function calcNetChargeAtPh(aaSeq: string, ph: number): number {
  const clean = aaSeq.toUpperCase().replace(/[^ACDEFGHIKLMNPQRSTVWY]/g, '');
  if (!clean.length) return 0;

  const nTermPka = BJELLQVIST_NTERM[clean[0]] ?? 7.5;
  const cTermPka = BJELLQVIST_CTERM[clean[clean.length - 1]] ?? 3.55;

  let pos = 1 / (1 + Math.pow(10, ph - nTermPka));
  let neg = 1 / (1 + Math.pow(10, cTermPka - ph));

  for (let i = 0; i < clean.length; i++) {
    const aa = clean[i];
    const pkaPos = BJELLQVIST_PKA_POS[aa];
    if (pkaPos !== undefined) pos += 1 / (1 + Math.pow(10, ph - pkaPos));
    const pkaNeg = BJELLQVIST_PKA_NEG[aa];
    if (pkaNeg !== undefined) neg += 1 / (1 + Math.pow(10, pkaNeg - ph));
  }
  return pos - neg;
}

/** Isoelectric point (pI) by exact bisection of Z(pH) = 0 on [0, 14] (Bjellqvist 1993 / ExPASy) */
export function calcProteinPi(aaSeq: string): number {
  const clean = aaSeq.toUpperCase().replace(/[^ACDEFGHIKLMNPQRSTVWY]/g, '');
  if (!clean.length) return 7.0;
  let lo = 0;
  let hi = 14;
  for (let iter = 0; iter < 50; iter++) {
    const mid = (lo + hi) / 2;
    if (calcNetChargeAtPh(clean, mid) > 0) lo = mid;
    else hi = mid;
    if (hi - lo < 1e-4) break;
  }
  return Number(((lo + hi) / 2).toFixed(2));
}

export function analyzeTranslation(
  plasmid: PlasmidData,
  feature: PlasmidFeature,
  frame: ReadingFrame = 1,
): TranslationResult {
  const seq = plasmid.sequence.toUpperCase();
  const sIdx = Math.max(0, Math.min(seq.length, feature.start - 1));
  const eIdx = Math.max(sIdx, Math.min(seq.length, feature.end));
  const slice = seq.slice(sIdx, eIdx);
  const oriented = frame > 0 ? slice : reverseComplement(slice);
  const offset = Math.abs(frame) - 1;
  const shiftedDna = oriented.slice(offset);

  const codons: TranslationResult['codons'] = [];
  let protein = '';
  let stopCount = 0;
  for (let i = 0; i + 3 <= shiftedDna.length; i += 3) {
    const dna = shiftedDna.slice(i, i + 3);
    const aa = CODON_TABLE[dna] ?? 'X';
    if (aa === '*') stopCount++;
    protein += aa;
    const bpStart = frame > 0 ? feature.start + offset + i : feature.end - offset - i;
    codons.push({ codonNum: codons.length + 1, bpStart, dna, aa });
  }

  // Compute MW/pI on intact ORF up to first stop codon (or all non-stop residues if stop at codon 1)
  const firstStop = protein.indexOf('*');
  const orfProteinSeq =
    firstStop > 0 ? protein.slice(0, firstStop) : protein.replace(/\*/g, '');

  return {
    featureName: feature.name,
    frame,
    dnaSeq: shiftedDna.slice(0, codons.length * 3),
    proteinSeq: protein,
    orfProteinSeq,
    codons,
    aaLength: orfProteinSeq.length,
    stopCount,
    mwKda: calcProteinMwKda(orfProteinSeq),
    pI: calcProteinPi(orfProteinSeq),
    netChargePh74: Number(calcNetChargeAtPh(orfProteinSeq, 7.4).toFixed(2)),
  };
}

// ── Cloning Primer Designer (Gibson, Golden Gate BsaI/BsmBI/BbsI, SDM Target Codon) ────────

const GOLDEN_GATE_ADAPTERS: Record<GoldenGateEnzyme, { fwd: string; rev: string; site: string }> = {
  // 5'-TT [recognition] [spacer] [4bp MoClo overhang]-3'
  BsaI:  { fwd: 'TTGGTCTCAAATG',  rev: 'TTGGTCTCAAAGC',  site: 'GGTCTC' }, // GGTCTC(1/5)
  BsmBI: { fwd: 'TTCGTCTCAAATG',  rev: 'TTCGTCTCAAAGC',  site: 'CGTCTC' }, // CGTCTC(1/5)
  BbsI:  { fwd: 'TTGAAGACAAAATG', rev: 'TTGAAGACAAAAGC', site: 'GAAGAC' }, // GAAGAC(2/6) -> 2nt spacer
};

/**
 * Design Gibson Assembly, Golden Gate (BsaI / BsmBI / BbsI), or Site-Directed Mutagenesis primers
 * with SantaLucia (1998) nearest-neighbor Tm and self-dimer / hairpin screening.
 */
export function designCloningPrimers(
  plasmid: PlasmidData,
  targetFeature: PlasmidFeature,
  mode: 'gibson' | 'goldengate' | 'mutagenesis',
  options: PrimerDesignOptions = {},
): DesignedPrimer[] {
  const seq = plasmid.sequence.toUpperCase();
  const naMm = options.naMm ?? 50;
  const oligoNm = options.oligoNm ?? 250;
  const sIdx = Math.max(0, Math.min(seq.length - 40, targetFeature.start - 1));
  const eIdx = Math.max(sIdx + 40, Math.min(seq.length, targetFeature.end));

  if (mode === 'mutagenesis') {
    const featLen = eIdx - sIdx;
    const totalCodons = Math.max(1, Math.floor(featLen / 3));
    const defaultCodon = totalCodons >= 12 ? 12 : 1;
    const codonIdx1 = Math.max(1, Math.min(totalCodons, options.sdmCodonIndex ?? defaultCodon));

    // Locate 0-based start of the target codon on top strand
    const codonStart =
      targetFeature.strand === 1
        ? sIdx + (codonIdx1 - 1) * 3
        : Math.max(sIdx, eIdx - codonIdx1 * 3);

    const wtCodonTop = seq.slice(codonStart, codonStart + 3).padEnd(3, 'G');
    const wtCodonSense = targetFeature.strand === 1 ? wtCodonTop : reverseComplement(wtCodonTop);
    const wtAa = CODON_TABLE[wtCodonSense] ?? 'X';

    // Default mutation: GGT->TGT (G12C for KRAS) or Ala/Gly substitution
    const defaultMutSense =
      wtCodonSense === 'GGT' ? 'TGT' : wtAa === 'A' ? 'GGT' : 'GCT';
    const mutCodonSense = (options.sdmTargetCodon || defaultMutSense).toUpperCase().replace(/[^ACGT]/g, '').slice(0, 3).padEnd(3, 'T');
    const mutAa = CODON_TABLE[mutCodonSense] ?? 'X';
    const mutCodonTop = targetFeature.strand === 1 ? mutCodonSense : reverseComplement(mutCodonSense);

    // Symmetrically choose flanking arms (15-21 nt) to target annealing Tm >= 60 C
    let flank = 15;
    let leftFlank = seq.slice(Math.max(0, codonStart - flank), codonStart);
    let rightFlank = seq.slice(codonStart + 3, Math.min(seq.length, codonStart + 3 + flank));
    let fwdSeq = `${leftFlank}${mutCodonTop}${rightFlank}`;
    while (flank < 21 && calcOligoTm(fwdSeq, naMm, oligoNm) < 62) {
      flank++;
      leftFlank = seq.slice(Math.max(0, codonStart - flank), codonStart);
      rightFlank = seq.slice(codonStart + 3, Math.min(seq.length, codonStart + 3 + flank));
      fwdSeq = `${leftFlank}${mutCodonTop}${rightFlank}`;
    }

    const revSeq = reverseComplement(fwdSeq);
    const sdmSummary = `${wtAa}${codonIdx1}${mutAa} (${wtCodonSense}→${mutCodonSense})`;

    return [
      {
        name: `${targetFeature.name}_${wtAa}${codonIdx1}${mutAa}_F`,
        direction: 'Fwd',
        mode,
        overhang: leftFlank,
        anneal: `${mutCodonTop}${rightFlank}`,
        fullSeq: fwdSeq,
        length: fwdSeq.length,
        tmAnneal: calcOligoTm(rightFlank, naMm, oligoNm),
        tmFull: calcOligoTm(fwdSeq, naMm, oligoNm),
        gcPct: calcGcPercent(fwdSeq),
        startBp: Math.max(1, codonStart - flank + 1),
        endBp: Math.min(seq.length, codonStart + 3 + flank),
        sdmSummary,
        structure: analyzePrimerSecondaryStructure(fwdSeq),
      },
      {
        name: `${targetFeature.name}_${wtAa}${codonIdx1}${mutAa}_R`,
        direction: 'Rev',
        mode,
        overhang: '',
        anneal: revSeq,
        fullSeq: revSeq,
        length: revSeq.length,
        tmAnneal: calcOligoTm(revSeq, naMm, oligoNm),
        tmFull: calcOligoTm(revSeq, naMm, oligoNm),
        gcPct: calcGcPercent(revSeq),
        startBp: Math.max(1, codonStart - flank + 1),
        endBp: Math.min(seq.length, codonStart + 3 + flank),
        sdmSummary,
        structure: analyzePrimerSecondaryStructure(revSeq),
      },
    ];
  }

  // Tune annealing region length (18..26 nt) toward SantaLucia Tm ~58-62 C (default min 21 nt)
  const pickAnnealFwd = () => {
    let len = 21;
    let cand = seq.slice(sIdx, Math.min(eIdx, sIdx + len));
    while (len < 26 && sIdx + len < eIdx && calcOligoTm(cand, naMm, oligoNm) < 57) {
      len++;
      cand = seq.slice(sIdx, sIdx + len);
    }
    return cand;
  };
  const pickAnnealRev = () => {
    let len = 21;
    let cand = reverseComplement(seq.slice(Math.max(sIdx, eIdx - len), eIdx));
    while (len < 26 && eIdx - len > sIdx && calcOligoTm(cand, naMm, oligoNm) < 57) {
      len++;
      cand = reverseComplement(seq.slice(eIdx - len, eIdx));
    }
    return cand;
  };

  const annealFwd = pickAnnealFwd();
  const annealRev = pickAnnealRev();
  const ggEnzyme: GoldenGateEnzyme = options.goldenGateEnzyme ?? 'BsaI';

  // Check for internal Type IIS sites inside the target insert
  let internalSiteCount = 0;
  if (mode === 'goldengate') {
    const insertSeq = seq.slice(sIdx, eIdx);
    const ggSite = GOLDEN_GATE_ADAPTERS[ggEnzyme].site;
    const ggRc = reverseComplement(ggSite);
    let p = insertSeq.indexOf(ggSite);
    while (p !== -1) {
      internalSiteCount++;
      p = insertSeq.indexOf(ggSite, p + 1);
    }
    p = insertSeq.indexOf(ggRc);
    while (p !== -1) {
      internalSiteCount++;
      p = insertSeq.indexOf(ggRc, p + 1);
    }
  }

  const ovFwd =
    mode === 'gibson'
      ? seq.slice(Math.max(0, sIdx - 18), sIdx) || 'CTCGAGGCCACCATGGAG'
      : GOLDEN_GATE_ADAPTERS[ggEnzyme].fwd;
  const ovRev =
    mode === 'gibson'
      ? reverseComplement(seq.slice(eIdx, Math.min(seq.length, eIdx + 18)) || 'TAAGAATTCGATATCAAG')
      : GOLDEN_GATE_ADAPTERS[ggEnzyme].rev;

  const fwdFull = ovFwd + annealFwd;
  const revFull = ovRev + annealRev;

  const fwdStruct = analyzePrimerSecondaryStructure(fwdFull);
  const revStruct = analyzePrimerSecondaryStructure(revFull);
  if (mode === 'goldengate' && internalSiteCount > 0) {
    const msg = `Internal ${ggEnzyme} site (${internalSiteCount}×) inside insert — domesticate or switch enzyme`;
    fwdStruct.warnings.push(msg);
    revStruct.warnings.push(msg);
  }

  const tag = mode === 'gibson' ? 'Gib' : ggEnzyme;
  return [
    {
      name: `${targetFeature.name}_${tag}_F`,
      direction: 'Fwd',
      mode,
      overhang: ovFwd,
      anneal: annealFwd,
      fullSeq: fwdFull,
      length: fwdFull.length,
      tmAnneal: calcOligoTm(annealFwd, naMm, oligoNm),
      tmFull: calcOligoTm(fwdFull, naMm, oligoNm),
      gcPct: calcGcPercent(fwdFull),
      startBp: sIdx + 1,
      endBp: sIdx + annealFwd.length,
      goldenGateEnzyme: mode === 'goldengate' ? ggEnzyme : undefined,
      internalSiteCount: mode === 'goldengate' ? internalSiteCount : undefined,
      structure: fwdStruct,
    },
    {
      name: `${targetFeature.name}_${tag}_R`,
      direction: 'Rev',
      mode,
      overhang: ovRev,
      anneal: annealRev,
      fullSeq: revFull,
      length: revFull.length,
      tmAnneal: calcOligoTm(annealRev, naMm, oligoNm),
      tmFull: calcOligoTm(revFull, naMm, oligoNm),
      gcPct: calcGcPercent(revFull),
      startBp: eIdx - annealRev.length + 1,
      endBp: eIdx,
      goldenGateEnzyme: mode === 'goldengate' ? ggEnzyme : undefined,
      internalSiteCount: mode === 'goldengate' ? internalSiteCount : undefined,
      structure: revStruct,
    },
  ];
}

// ── Preloaded Realistic Demo Construct + Multi-Read Sanger Contig ──────────────────────────

/**
 * Create realistic 3-read overlapping Sanger contig across KRAS exon 2 confirming c.34G>T (p.G12C)
 * from both forward and reverse-complement strands, including low-Q ends trimmed by Mott's algorithm.
 */
export function createDemoSangerContig(plasmid: PlasmidData, qThreshold = 20): SangerTrace[] {
  const seq = plasmid.sequence.toUpperCase();
  const krasStart = 1280; // 1-based; codon 12 'GGT' starts at bp 1313 (0-based 1312)
  const mutBp = krasStart + 33; // 1-based bp 1313 (G -> T)

  // Read 1: Forward read directly across codon 12 (identical core to legacy demo for test stability)
  const read1Start = krasStart + 14; // 1-based bp 1294
  const wt1 = seq.slice(read1Start - 1, read1Start - 1 + 42);
  const mutIdx1 = mutBp - read1Start; // 19
  const read1Seq = wt1.slice(0, mutIdx1) + 'T' + wt1.slice(mutIdx1 + 1);
  const read1Qual = Array.from({ length: read1Seq.length }, (_, i) => (i === mutIdx1 ? 54 : 46 + ((i * 7) % 12)));
  const syn1 = synthesizeTraceFromBases(read1Seq, read1Qual);
  const trace1 = alignSangerToReference('KRAS_Clone14_Fwd.ab1', read1Seq, read1Qual, syn1.peakLocations, syn1.traces, seq, {
    qThreshold,
    circular: plasmid.circular,
  });

  // Read 2: Reverse-complement read spanning bp 1272..1358 with low-Q primer-dimer ends (trimmed by Mott!)
  const read2Start = krasStart - 8; // 1-based bp 1272
  const read2CoreLen = 86;
  const wt2 = seq.slice(read2Start - 1, read2Start - 1 + read2CoreLen);
  const mutIdx2 = mutBp - read2Start; // 41
  const mut2Fwd = wt2.slice(0, mutIdx2) + 'T' + wt2.slice(mutIdx2 + 1);
  // Reverse-complement raw read + low-quality 5' and 3' tails
  const raw2Seq = 'NNACGTT' + reverseComplement(mut2Fwd) + 'GTTNN';
  const raw2Qual = [
    ...Array.from({ length: 7 }, () => 8),
    ...Array.from({ length: mut2Fwd.length }, (_, i) => 42 + ((i * 5) % 14)),
    ...Array.from({ length: 5 }, () => 9),
  ];
  const syn2 = synthesizeTraceFromBases(raw2Seq, raw2Qual);
  const trace2 = alignSangerToReference('KRAS_Clone14_Rev.ab1', raw2Seq, raw2Qual, syn2.peakLocations, syn2.traces, seq, {
    qThreshold,
    circular: plasmid.circular,
  });

  // Read 3: Downstream forward read spanning bp 1306..1406 confirming G12C + flanking sequence
  const read3Start = krasStart + 26; // 1-based bp 1306
  const wt3 = seq.slice(read3Start - 1, read3Start - 1 + 100);
  const mutIdx3 = mutBp - read3Start; // 7
  const raw3Seq = 'ACGT' + wt3.slice(0, mutIdx3) + 'T' + wt3.slice(mutIdx3 + 1) + 'NNNTG';
  const raw3Qual = [
    ...Array.from({ length: 4 }, () => 10),
    ...Array.from({ length: wt3.length }, (_, i) => 44 + ((i * 3) % 13)),
    ...Array.from({ length: 5 }, () => 7),
  ];
  const syn3 = synthesizeTraceFromBases(raw3Seq, raw3Qual);
  const trace3 = alignSangerToReference('KRAS_Exon2_Fwd2.ab1', raw3Seq, raw3Qual, syn3.peakLocations, syn3.traces, seq, {
    qThreshold,
    circular: plasmid.circular,
  });

  return [trace1, trace2, trace3];
}

/**
 * Create realistic preloaded mammalian lentiviral KRAS-G12C-eGFP expression construct (7,420 bp)
 * + Sanger sequencing trace confirming c.34G>T (p.G12C) mutation!
 */
export function createDemoPlasmidAndSanger(): { plasmid: PlasmidData; sanger: SangerTrace; sangerReads: SangerTrace[] } {
  const len = 7420;
  let s = 424242;
  const basesArr = ['A', 'C', 'G', 'T'];
  const chars: string[] = [];
  for (let i = 0; i < len; i++) {
    s = (s * 1664525 + 1013904223) >>> 0;
    chars.push(basesArr[(s >>> 28) & 3]);
  }
  // Scrub accidental sites of core cloning enzymes so planted MCS sites remain clean unique cutters
  let seq = chars.join('');
  for (const enz of ENZYME_DATABASE) {
    const pat = enz.site;
    const midReplace = pat.slice(0, 2) + (pat.slice(2, 4) === 'TA' ? 'AC' : 'TA') + pat.slice(4);
    seq = seq.split(pat).join(midReplace);
    if (!enz.palindromic) {
      const rcPat = reverseComplement(pat);
      const rcRep = rcPat.slice(0, 2) + (rcPat.slice(2, 4) === 'TA' ? 'AC' : 'TA') + rcPat.slice(4);
      seq = seq.split(rcPat).join(rcRep);
    }
  }

  const plant = (pos1Based: number, sub: string) => {
    seq = seq.slice(0, pos1Based - 1) + sub + seq.slice(pos1Based - 1 + sub.length);
  };

  // Real human KRAS-4B N-terminal CDS (codons 1..51, codon 12 = GGT Gly12; mutated to TGT Cys12 in Sanger!)
  const krasStart = 1280;
  const krasNterm =
    'ATGACTGAATATAAACTTGTGGTAGTTGGAGCTGGTGGCGTAGGCAAGAGTGCCTTGACGATACAGCTAATTCAGAATCATTTTGTGGACGAATATGATCCAACAATAGAGGATTCCTACAGGAAGCAAGTAGTAATTGATGGAGAAACCTGT';
  plant(krasStart, krasNterm);

  // Ensure the remainder of the KRAS (WT) ORF (1280..1846 = 567 bp = 188 aa + stop) has no internal premature stop codons
  const krasEnd = 1846;
  const orfBodyStart = krasStart - 1 + krasNterm.length;
  const orfChars = seq.split('');
  for (let i = orfBodyStart; i + 3 <= krasEnd - 3; i += 3) {
    const cod = orfChars[i] + orfChars[i + 1] + orfChars[i + 2];
    if (cod === 'TAA' || cod === 'TAG' || cod === 'TGA') {
      orfChars[i] = 'C'; // CAA (Gln) / CAG (Gln) / CGA (Arg) — sense codon
    }
  }
  // Clean terminal stop codon TAA at bp 1844..1846
  orfChars[krasEnd - 3] = 'T';
  orfChars[krasEnd - 2] = 'A';
  orfChars[krasEnd - 1] = 'A';
  seq = orfChars.join('');

  // Plant canonical unique cloning sites around MCS and vector backbone
  const plantedSites: [number, string][] = [
    [220, 'TTAATTAA'],  // PacI
    [1220, 'GCTAGC'],   // NheI
    [1255, 'GAATTC'],   // EcoRI
    [1865, 'GGATCC'],   // BamHI
    [2650, 'CTCGAG'],   // XhoI
    [2695, 'GCGGCCGC'], // NotI
    [3420, 'AAGCTT'],   // HindIII
    [4580, 'ACCGGT'],   // AgeI
    [5940, 'GGTCTC'],   // BsaI
    [6840, 'GTCGAC'],   // SalI
  ];
  plantedSites.forEach(([pos, pat]) => plant(pos, pat));

  const features: PlasmidFeature[] = [
    { id: 'f1', name: 'CMV Promoter', type: 'promoter', role: 'promoter', start: 540, end: 1180, strand: 1 },
    { id: 'f2', name: 'KRAS (WT)', type: 'CDS', role: 'orf', start: 1280, end: 1846, strand: 1 },
    { id: 'f3', name: 'P2A-eGFP', type: 'CDS', role: 'tag', start: 1885, end: 2635, strand: 1 },
    { id: 'f4', name: 'WPRE', type: 'misc_feature', role: 'terminator', start: 2740, end: 3340, strand: 1 },
    { id: 'f5', name: 'EF1α Promoter', type: 'promoter', role: 'promoter', start: 3520, end: 3940, strand: 1 },
    { id: 'f6', name: 'PuroR', type: 'CDS', role: 'resistance', start: 3970, end: 4565, strand: 1 },
    { id: 'f7', name: '3′ SIN LTR', type: 'LTR', role: 'terminator', start: 4720, end: 5160, strand: 1 },
    { id: 'f8', name: 'pUC ori', type: 'rep_origin', role: 'origin', start: 5460, end: 6080, strand: -1 },
    { id: 'f9', name: 'AmpR (bla)', type: 'CDS', role: 'resistance', start: 6260, end: 7120, strand: -1 },
  ];

  const plasmid: PlasmidData = {
    name: 'pLV-CMV-KRAS-eGFP',
    length: seq.length,
    circular: true,
    sequence: seq,
    features,
    uniqueSites: scanRestrictionSites(seq, true),
    gcPercent: calcGcPercent(seq),
    source: 'demo',
    format: 'demo',
  };

  const sangerReads = createDemoSangerContig(plasmid, 20);
  return { plasmid, sanger: sangerReads[0], sangerReads };
}
