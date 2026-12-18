/**
 * CloneMap Reproducible Code Export Generator
 * Produces runnable Biopython (Bio.SeqIO, Bio.Restriction, Bio.Seq.translate, MeltingTemp, ProtParam, PairwiseAligner),
 * R (Biostrings), and a plain-text Supplementary Information parameter log matching the exact active CloneMap settings.
 */

import type { CodeExportBundle } from '../../components/shared/CodeExportSheet';
import type {
  CrisprGuide,
  CrisprNuclease,
  DesignedPrimer,
  GoldenGateEnzyme,
  PlasmidData,
  PlasmidFeature,
  ReadingFrame,
  SangerContig,
  TranslationResult,
  VirtualDigestResult,
} from './cloneEngine';
import { ENZYME_BY_NAME } from './cloneEngine';

export interface CloneMapCodegenInput {
  plasmid: PlasmidData;
  mapView: 'circular' | 'linear';
  selectedFeature: PlasmidFeature;
  digest: VirtualDigestResult;
  agarosePct: number;
  contig: SangerContig;
  qThreshold: number;
  crisprNuclease: CrisprNuclease;
  crisprGuides: CrisprGuide[];
  translationFrame: ReadingFrame;
  translation: TranslationResult;
  primerMode: 'gibson' | 'goldengate' | 'mutagenesis';
  goldenGateEnzyme: GoldenGateEnzyme;
  primers: DesignedPrimer[];
}

function pyStr(s: string): string {
  return JSON.stringify(s);
}

export function generateCloneMapCode(input: CloneMapCodegenInput): CodeExportBundle {
  const {
    plasmid,
    mapView,
    selectedFeature,
    digest,
    agarosePct,
    contig,
    qThreshold,
    crisprNuclease,
    crisprGuides,
    translationFrame,
    translation,
    primerMode,
    goldenGateEnzyme,
    primers,
  } = input;

  const formatExt =
    plasmid.format === 'snapgene' ? 'dna' : plasmid.format === 'fasta' ? 'fasta' : 'gbk';
  const biopythonFmt =
    plasmid.format === 'snapgene' ? 'snapgene' : plasmid.format === 'fasta' ? 'fasta' : 'genbank';
  const seqFile = `${plasmid.name}.${formatExt}`;
  const enzymeListPy = digest.enzymes.length ? digest.enzymes.join(', ') : 'EcoRI, BamHI';
  const enzymeNamesPy = digest.enzymes.length
    ? digest.enzymes.map((e) => pyStr(e)).join(', ')
    : '"EcoRI", "BamHI"';
  const readFilesPy = contig.reads.map((r) => pyStr(r.name)).join(', ');
  const readFilesR = contig.reads.map((r) => pyStr(r.name)).join(', ');
  const rEnzPatterns = (digest.enzymes.length ? digest.enzymes : ['EcoRI', 'BamHI'])
    .map((name) => {
      const def = ENZYME_BY_NAME[name];
      return def ? `  ${name} = "${def.site}"` : null;
    })
    .filter((x): x is string => x !== null)
    .join(',\n');

  const topGuides = crisprGuides.slice(0, 5);
  const featStart = selectedFeature.start;
  const featEnd = selectedFeature.end;
  const frameOffset = Math.abs(translationFrame) - 1;
  const isRevFrame = translationFrame < 0;

  const python = `#!/usr/bin/env python3
"""
Reproducible PandaLab CloneMap analysis (Biopython >= 1.83)
Construct : ${plasmid.name} (${plasmid.length} bp, ${plasmid.circular ? 'circular' : 'linear'}, ${plasmid.gcPercent.toFixed(1)}% GC)
Feature   : ${selectedFeature.name} (${featStart}..${featEnd} bp, strand ${selectedFeature.strand > 0 ? '+' : '-'})
"""

import math
from Bio import SeqIO
from Bio.Seq import Seq
from Bio.Align import PairwiseAligner
from Bio.Restriction import RestrictionBatch, ${enzymeListPy}
from Bio.SeqUtils import gc_fraction
from Bio.SeqUtils import MeltingTemp as mt
from Bio.SeqUtils.ProtParam import ProteinAnalysis

# 1. Load plasmid construct (${biopythonFmt})
record = SeqIO.read(${pyStr(seqFile)}, ${pyStr(biopythonFmt)})
seq = record.seq.upper()
is_circular = ${plasmid.circular ? 'True' : 'False'}
print(f"Construct: {record.id} | {len(seq):,} bp | GC {gc_fraction(seq) * 100:.1f}%")

# 2. Virtual restriction digest (${digest.enzymes.join(' + ') || 'EcoRI + BamHI'})
batch = RestrictionBatch([${enzymeNamesPy}])
cut_sites = batch.search(seq, linear=not is_circular)
all_cuts = sorted({pos - 1 for positions in cut_sites.values() for pos in positions})
if not all_cuts:
    fragments = [len(seq)]
elif is_circular:
    fragments = [
        (all_cuts[i + 1] - all_cuts[i]) if i + 1 < len(all_cuts) else (len(seq) - all_cuts[i] + all_cuts[0])
        for i in range(len(all_cuts))
    ]
else:
    pts = [0] + all_cuts + [len(seq)]
    fragments = [pts[i + 1] - pts[i] for i in range(len(pts) - 1) if pts[i + 1] > pts[i]]
fragments.sort(reverse=True)
print("Digest fragments (bp):", fragments)

# 3. 6-frame ORF translation (${selectedFeature.name}, frame ${translationFrame > 0 ? `+${translationFrame}` : translationFrame})
feat_seq = seq[${featStart - 1}:${featEnd}]
oriented = feat_seq.reverse_complement() if ${isRevFrame ? 'True' : 'False'} else feat_seq
shifted = oriented[${frameOffset}:]
trimmed_len = (len(shifted) // 3) * 3
protein = shifted[:trimmed_len].translate(table=1)
orf_str = str(protein).split("*")[0]
prot = ProteinAnalysis(orf_str)
print(
    f"Translation ({len(orf_str)} aa): MW = {prot.molecular_weight() / 1000:.2f} kDa | "
    f"pI = {prot.isoelectric_point():.2f}"
)

# 4. Sanger multi-read Mott quality trimming (Q >= ${qThreshold}) + local Smith-Waterman alignment
aligner = PairwiseAligner()
aligner.mode = "local"
aligner.match_score = 2.0
aligner.mismatch_score = -3.0
aligner.open_gap_score = -5.0
aligner.extend_gap_score = -2.0

read_files = [${readFilesPy}]
for fname in read_files:
    fmt = "abi-trim" if fname.lower().endswith(".ab1") else "fastq"
    read_rec = SeqIO.read(fname, fmt)
    fwd_score = aligner.score(seq, read_rec.seq)
    rev_score = aligner.score(seq, read_rec.seq.reverse_complement())
    oriented_read = read_rec.seq.reverse_complement() if rev_score > fwd_score else read_rec.seq
    aln = aligner.align(seq, oriented_read)[0]
    print(f"{fname}: {'RevComp' if rev_score > fwd_score else 'Fwd'} | score={aln.score:.1f}")

# 5. Primer nearest-neighbor Tm (SantaLucia 1998, DNA_NN3, 50 mM Na+, 250 nM total oligo)
primers = [
${primers
  .map((p) => `    (${pyStr(p.name)}, ${pyStr(p.anneal)}, ${pyStr(p.fullSeq)}),`)
  .join('\n')}
]
for name, anneal_seq, full_seq in primers:
    tm_anneal = mt.Tm_NN(anneal_seq, nn_table=mt.DNA_NN3, dnac1=125, dnac2=125, Na=50, saltcorr=5)
    tm_full = mt.Tm_NN(full_seq, nn_table=mt.DNA_NN3, dnac1=125, dnac2=125, Na=50, saltcorr=5)
    print(f"{name}: anneal Tm={tm_anneal:.1f} C | full Tm={tm_full:.1f} C | {len(full_seq)} nt")

# 6. CRISPR PAM scan (${crisprNuclease}: ${crisprNuclease === 'SpCas9' ? 'NGG' : 'TTTV'}) in ${selectedFeature.name}
# Note: PandaLab off-target mismatch counts are plasmid-local only (not genome-wide).
top_guides = [
${topGuides
  .map(
    (g) =>
      `    (${pyStr(g.spacer)}, ${pyStr(g.pam)}, ${g.strand}, ${g.doench2014Score !== null ? g.doench2014Score.toFixed(4) : 'None'}),`,
  )
  .join('\n')}
]
print(f"Top {len(top_guides)} ${crisprNuclease} guides recorded from PandaLab CloneMap.")
`;

  const r = `# Reproducible PandaLab CloneMap analysis (R / Bioconductor Biostrings)
# Construct : ${plasmid.name} (${plasmid.length} bp, ${plasmid.circular ? 'circular' : 'linear'}, ${plasmid.gcPercent.toFixed(1)}% GC)
# Feature   : ${selectedFeature.name} (${featStart}..${featEnd} bp)

library(Biostrings)

# 1. Load construct sequence (FASTA export of ${plasmid.name})
dna_set <- readDNAStringSet(${pyStr(`${plasmid.name}.fasta`)})
seq_dna <- dna_set[[1]]
is_circular <- ${plasmid.circular ? 'TRUE' : 'FALSE'}
gc_pct <- as.numeric(letterFrequency(seq_dna, "GC", as.prob = TRUE)) * 100
cat(sprintf("Construct: %s | %d bp | GC %.1f%%\\n", names(dna_set)[1], length(seq_dna), gc_pct))

# 2. Virtual restriction site scan (${digest.enzymes.join(' + ') || 'EcoRI + BamHI'})
enzymes <- c(
${rEnzPatterns}
)
search_seq <- if (is_circular) xscat(seq_dna, subseq(seq_dna, 1, 12)) else seq_dna
cut_positions <- integer(0)
for (enz in names(enzymes)) {
  m <- matchPattern(enzymes[[enz]], search_seq)
  starts <- start(m)[start(m) <= length(seq_dna)]
  cat(sprintf("  %s (%s): %d site(s) at bp %s\\n", enz, enzymes[[enz]], length(starts), paste(starts, collapse = ", ")))
  cut_positions <- c(cut_positions, starts)
}
cut_positions <- sort(unique(cut_positions))
if (length(cut_positions) == 0) {
  frags <- length(seq_dna)
} else if (is_circular) {
  frags <- c(diff(cut_positions), length(seq_dna) - tail(cut_positions, 1) + cut_positions[1])
} else {
  pts <- c(1, cut_positions, length(seq_dna) + 1)
  frags <- diff(pts)
}
cat("Digest fragments (bp):", paste(sort(frags, decreasing = TRUE), collapse = ", "), "\\n")

# 3. 6-frame ORF translation (${selectedFeature.name}, frame ${translationFrame > 0 ? `+${translationFrame}` : translationFrame})
feat_dna <- subseq(seq_dna, start = ${featStart}, end = ${featEnd})
oriented_dna <- if (${isRevFrame ? 'TRUE' : 'FALSE'}) reverseComplement(feat_dna) else feat_dna
shifted_dna <- subseq(oriented_dna, start = ${frameOffset + 1})
n_codons <- floor(length(shifted_dna) / 3)
aa_seq <- translate(subseq(shifted_dna, 1, n_codons * 3), genetic.code = GENETIC_CODE)
cat("Translated protein (first 60 aa):", as.character(subseq(aa_seq, 1, min(60, length(aa_seq)))), "\\n")

# 4. Sanger local Smith-Waterman alignment (match +2, mismatch -3, gapOpen -5, gapExtend -2)
sub_mat <- nucleotideSubstitutionMatrix(match = 2, mismatch = -3, baseOnly = TRUE)
read_files <- c(${readFilesR})
for (rf in read_files) {
  if (file.exists(rf)) {
    rd <- readDNAStringSet(rf, format = "fastq")[[1]]
    aln_f <- pairwiseAlignment(rd, seq_dna, type = "local", substitutionMatrix = sub_mat, gapOpening = 5, gapExtension = 2)
    aln_r <- pairwiseAlignment(reverseComplement(rd), seq_dna, type = "local", substitutionMatrix = sub_mat, gapOpening = 5, gapExtension = 2)
    best <- if (score(aln_r) > score(aln_f)) aln_r else aln_f
    cat(sprintf("%s: local SW score = %.1f\\n", rf, score(best)))
  }
}

# 5. CRISPR PAM scan (${crisprNuclease}) on ${selectedFeature.name}
# Note: off-target counts in PandaLab CloneMap are plasmid-local only (not genome-wide).
pam_pattern <- ${crisprNuclease === 'SpCas9' ? '"NGG"' : '"TTTV"'}
fwd_pams <- matchPattern(pam_pattern, feat_dna, fixed = FALSE)
rev_pams <- matchPattern(pam_pattern, reverseComplement(feat_dna), fixed = FALSE)
cat(sprintf("${crisprNuclease} PAM sites in ${selectedFeature.name}: %d (+) / %d (-)\\n", length(fwd_pams), length(rev_pams)))
`;

  const paramsLines: string[] = [
    `PandaLab CloneMap — Supplementary Information Parameter Log`,
    `==========================================================`,
    `Construct        : ${plasmid.name}`,
    `Length           : ${plasmid.length} bp`,
    `Topology         : ${plasmid.circular ? 'Circular' : 'Linear'} (Map view: ${mapView})`,
    `GC content       : ${plasmid.gcPercent.toFixed(2)}%`,
    `Source format    : ${plasmid.format ?? plasmid.source}`,
    `Features         : ${plasmid.features.length} annotated (${plasmid.uniqueSites.length} unique 1-cutters from 46-enzyme NEB table)`,
    `Selected feature : ${selectedFeature.name} (${selectedFeature.start}..${selectedFeature.end} bp, strand ${selectedFeature.strand > 0 ? '+' : '-'})`,
    ``,
    `[Virtual Restriction Digest]`,
    `Selected enzymes : ${digest.enzymes.length ? digest.enzymes.join(', ') : '(none)'}`,
    `Agarose model    : ${agarosePct.toFixed(1)}% agarose (simulated log-linear migration vs NEB 1 kb Plus ladder N3200)`,
    `Cut count        : ${digest.cuts.length}`,
    `Fragments (${digest.fragments.length})    : ${digest.fragments.map((f) => `${f.sizeBp} bp [${f.leftEnzyme}–${f.rightEnzyme}]`).join('; ')}`,
    ``,
    `[Multi-Read Sanger Contig]`,
    `Trimming         : Mott modified Phred algorithm, Q threshold = ${qThreshold} (p_cutoff = ${Math.pow(10, -qThreshold / 10).toExponential(2)})`,
    `Alignment        : Banded Gotoh affine-gap Smith-Waterman (match +2, mismatch -3, gapOpen -5, gapExtend -2), auto Fwd/RevComp`,
    `Reads loaded     : ${contig.reads.length} (${contig.fwdReadCount} Fwd, ${contig.revReadCount} RevComp)`,
    ...contig.reads.map(
      (rd) =>
        `  - ${rd.name}: ${rd.orientation}, bp ${rd.alignedStartBp}..${rd.alignedEndBp}, CIGAR ${rd.cigar || 'n/a'}, trimmed ${rd.rawLength - (rd.trimEnd - rd.trimStart)}/${rd.rawLength} nt, mean Q${rd.meanPhred.toFixed(1)}, identity ${rd.identityPct.toFixed(1)}%`,
    ),
    `Contig span      : bp ${contig.contigStartBp}..${contig.contigEndBp} (${contig.coveredBp} bp covered, mean depth ${contig.meanCoverage.toFixed(2)}x, max ${contig.maxCoverage}x)`,
    `Consensus calls  : ${contig.variants.length ? contig.variants.map((v) => `${v.label} (${v.type}, ${v.supportingReads}/${v.totalDepth} reads, +${v.fwdSupport}/-${v.revSupport}, Q${v.meanQuality.toFixed(0)})`).join('; ') : '0 variants (100% reference match)'}`,
    ``,
    `[CRISPR Guide Designer]`,
    `Nuclease / PAM   : ${crisprNuclease} (${crisprNuclease === 'SpCas9' ? '5′-20nt-NGG-3′' : '5′-TTTV-20nt-3′'})`,
    `On-target score  : ${crisprNuclease === 'SpCas9' ? 'Doench et al. (2014) Nat. Biotechnol. Rule Set 1 logistic model (72 published weights)' : 'N/A for Cas12a (ranked by GC 40-60%, poly-T absence, plasmid-local specificity)'}`,
    `Off-target scope : Plasmid-local mismatch count ONLY (<= 3 mismatches on both strands of construct; NOT genome-wide)`,
    `Candidate guides : ${crisprGuides.length} total in ${selectedFeature.name}`,
    ...topGuides.map(
      (g, i) =>
        `  #${i + 1} ${g.spacer} [${g.pam}] (${g.strand > 0 ? '+' : '-'}, cut bp ${g.cutBp}) | GC ${g.gcPct.toFixed(0)}% | ${g.doench2014Score !== null ? `Doench14 ${(g.doench2014Score * 100).toFixed(1)}` : 'Doench14 N/A'} | Plasmid OT(<=3mm): ${g.plasmidOffTargetTotal}${g.polyTFlag ? ' | POLY-T WARNING' : ''}`,
    ),
    ``,
    `[ORF Translation]`,
    `Frame            : ${translationFrame > 0 ? `+${translationFrame}` : translationFrame} (NCBI Standard Genetic Code, Table 1)`,
    `Polypeptide      : ${translation.aaLength} aa (${translation.stopCount} stop codon(s))`,
    `Molecular weight : ${translation.mwKda.toFixed(2)} kDa (IUPAC / ExPASy average isotopic residue masses)`,
    `Isoelectric pI   : ${translation.pI.toFixed(2)} (Bjellqvist et al. 1993 pKa set; net charge at pH 7.4 = ${translation.netChargePh74 >= 0 ? '+' : ''}${translation.netChargePh74.toFixed(2)})`,
    ``,
    `[Cloning Primer Designer]`,
    `Mode             : ${primerMode}${primerMode === 'goldengate' ? ` (${goldenGateEnzyme})` : ''}`,
    `Tm model         : SantaLucia (1998) PNAS unified nearest-neighbor (50 mM Na+, 250 nM total strand, saltcorr = 0.368*(N-1)*ln[Na+])`,
    `Secondary screen : Simplified heuristic contiguous self-dimer & stem-loop hairpin ΔG37 screening`,
    ...primers.map(
      (p) =>
        `  - ${p.name}: 5′-${p.fullSeq}-3′ (${p.length} nt, anneal Tm ${p.tmAnneal.toFixed(1)} °C, full Tm ${p.tmFull.toFixed(1)} °C, GC ${p.gcPct.toFixed(1)}%${p.sdmSummary ? `, SDM ${p.sdmSummary}` : ''}${p.structure.warnings.length ? `, WARN: ${p.structure.warnings.join('; ')}` : ', no dimer/hairpin alerts'})`,
    ),
  ];

  return {
    python,
    r,
    params: paramsLines.join('\n'),
  };
}
