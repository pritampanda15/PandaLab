/**
 * NMRMap Chemical Structure & Empirical Shift Estimation Engine
 * Powered by OpenChemLib (100% client-side, zero network calls):
 *  - SMILES parsing, 2D coordinate layout, clean publication vector extraction
 *  - Exact monoisotopic mass, molecular formula, average MW, and ESI adduct m/z calculation
 *  - Symmetry-equivalent atom grouping via OpenChemLib diastereotopic atom IDs
 *  - Empirical additive 1H and 13C chemical-shift estimation (Shoolery / Pretsch increments —
 *    explicitly flagged as estimated reference values, not DFT or HOSE-database predictions)
 *  - Interactive multiplet/peak-to-atom assignment helpers
 */

import { Molecule } from 'openchemlib';

/** Exact IUPAC/NIST monoisotopic ion/adduct mass shifts (Da, electron-mass corrected) */
export const MASS_PROTON = 1.00727647;
export const MASS_SODIUM_ION = 22.989218;
export const MASS_POTASSIUM_ION = 38.963158;
export const MASS_FORMATE_ION = 44.998201; // HCOO-
export const MASS_CHLORIDE_ION = 34.969402;

export interface ExpectedAdduct {
  name: string;
  polarity: '+' | '-';
  mz: number;
  formulaDelta: string;
}

export interface StructureLine {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  strokeWidth: number;
}

export interface StructurePolygon {
  points: string;
}

export interface StructureText {
  x: number;
  y: number;
  text: string;
  element: string;
}

export interface StructureAtomCoord {
  atomIdx: number;
  x: number;
  y: number;
  symbol: string;
  atomicNo: number;
  implicitH: number;
  aromatic: boolean;
}

export interface StructureVectorDrawing {
  width: number;
  height: number;
  lines: StructureLine[];
  polygons: StructurePolygon[];
  texts: StructureText[];
  atomCoords: StructureAtomCoord[];
}

export interface EstimatedShiftGroup {
  /** Short assignment badge id, e.g. "H1", "H2" or "C1", "C2" */
  id: string;
  nucleus: '1H' | '13C';
  atomIndices: number[];
  /** Number of equivalent nuclei represented by this group */
  count: number;
  /** Empirical estimated chemical shift in ppm (NOT experimental / NOT DFT) */
  estimatedPpm: number;
  /** Chemical environment description */
  environment: string;
  /** For 13C / DEPT-135: carbon substitution class */
  deptType?: 'CH3' | 'CH2' | 'CH' | 'C';
  /** Representative atom index for placing badge on 2D structure */
  anchorAtomIdx: number;
  /** Always true — marks this as an empirical estimate */
  isEstimate: true;
}

export interface AnalyzedStructure {
  smiles: string;
  formula: string;
  exactMass: number;
  molecularWeight: number;
  heavyAtomCount: number;
  carbonCount: number;
  hydrogenCount: number;
  svgRaw: string;
  drawing: StructureVectorDrawing;
  adducts: ExpectedAdduct[];
  protonGroups: EstimatedShiftGroup[];
  carbonGroups: EstimatedShiftGroup[];
}

/** Calculate exact monoisotopic ESI adducts from a neutral exact monoisotopic mass */
export function computeEsiAdducts(exactMass: number): ExpectedAdduct[] {
  return [
    { name: '[M+H]+', polarity: '+', mz: Number((exactMass + MASS_PROTON).toFixed(4)), formulaDelta: '+H' },
    { name: '[M+Na]+', polarity: '+', mz: Number((exactMass + MASS_SODIUM_ION).toFixed(4)), formulaDelta: '+Na' },
    { name: '[M+K]+', polarity: '+', mz: Number((exactMass + MASS_POTASSIUM_ION).toFixed(4)), formulaDelta: '+K' },
    { name: '[2M+H]+', polarity: '+', mz: Number((2 * exactMass + MASS_PROTON).toFixed(4)), formulaDelta: '2M+H' },
    { name: '[M-H]-', polarity: '-', mz: Number((exactMass - MASS_PROTON).toFixed(4)), formulaDelta: '-H' },
    { name: '[M+HCOO]-', polarity: '-', mz: Number((exactMass + MASS_FORMATE_ION).toFixed(4)), formulaDelta: '+HCOO' },
    { name: '[M+Cl]-', polarity: '-', mz: Number((exactMass + MASS_CHLORIDE_ION).toFixed(4)), formulaDelta: '+Cl' },
  ];
}

function parseAttr(tag: string, name: string): string | null {
  const re = new RegExp(`\\b${name}="([^"]*)"`);
  const m = tag.match(re);
  return m ? m[1] : null;
}

/** Extract clean flat vector primitives and atom coordinates from OpenChemLib's SVG output */
function parseOclSvg(svgRaw: string, mol: Molecule): StructureVectorDrawing {
  const vbMatch = svgRaw.match(/viewBox="([^"]+)"/);
  let width = 220;
  let height = 130;
  if (vbMatch) {
    const parts = vbMatch[1].trim().split(/[\s,]+/).map(Number);
    if (parts.length === 4 && parts[2] > 0 && parts[3] > 0) {
      width = parts[2];
      height = parts[3];
    }
  } else {
    const wM = svgRaw.match(/\bwidth="([\d.]+)/);
    const hM = svgRaw.match(/\bheight="([\d.]+)/);
    if (wM) width = parseFloat(wM[1]) || width;
    if (hM) height = parseFloat(hM[1]) || height;
  }

  const lines: StructureLine[] = [];
  const lineTags = svgRaw.match(/<line\b[^>]*\/?>/g) || [];
  for (const tag of lineTags) {
    if (/class="[^"]*event[^"]*"/.test(tag) || /opacity="0"/.test(tag)) continue;
    const x1 = parseFloat(parseAttr(tag, 'x1') || 'NaN');
    const y1 = parseFloat(parseAttr(tag, 'y1') || 'NaN');
    const x2 = parseFloat(parseAttr(tag, 'x2') || 'NaN');
    const y2 = parseFloat(parseAttr(tag, 'y2') || 'NaN');
    const sw = parseFloat(parseAttr(tag, 'stroke-width') || '1.2');
    if (Number.isFinite(x1) && Number.isFinite(y1) && Number.isFinite(x2) && Number.isFinite(y2)) {
      lines.push({ x1, y1, x2, y2, strokeWidth: sw });
    }
  }

  const polygons: StructurePolygon[] = [];
  const polyTags = svgRaw.match(/<polygon\b[^>]*\/?>/g) || [];
  for (const tag of polyTags) {
    if (/class="[^"]*event[^"]*"/.test(tag) || /opacity="0"/.test(tag)) continue;
    const pts = parseAttr(tag, 'points');
    if (pts) polygons.push({ points: pts });
  }

  const texts: StructureText[] = [];
  const textRe = /<text\b([^>]*)>([^<]*)<\/text>/g;
  let tm: RegExpExecArray | null;
  while ((tm = textRe.exec(svgRaw)) !== null) {
    const attrs = tm[1];
    const body = tm[2].trim();
    if (!body) continue;
    const x = parseFloat(parseAttr(attrs, 'x') || 'NaN');
    const y = parseFloat(parseAttr(attrs, 'y') || 'NaN');
    if (Number.isFinite(x) && Number.isFinite(y)) {
      const elemMatch = body.match(/^[A-Z][a-z]?/);
      texts.push({ x, y, text: body, element: elemMatch ? elemMatch[0] : body });
    }
  }

  const coordMap = new Map<number, { x: number; y: number }>();
  const circleTags = svgRaw.match(/<circle\b[^>]*\/?>/g) || [];
  for (const tag of circleTags) {
    const id = parseAttr(tag, 'id') || '';
    const am = id.match(/:Atom:(\d+)$/);
    if (!am) continue;
    const idx = parseInt(am[1], 10);
    const cx = parseFloat(parseAttr(tag, 'cx') || 'NaN');
    const cy = parseFloat(parseAttr(tag, 'cy') || 'NaN');
    if (Number.isFinite(cx) && Number.isFinite(cy)) {
      coordMap.set(idx, { x: cx, y: cy });
    }
  }

  const nAtoms = mol.getAllAtoms();
  const atomCoords: StructureAtomCoord[] = [];
  for (let i = 0; i < nAtoms; i++) {
    const pos = coordMap.get(i);
    if (!pos) continue;
    atomCoords.push({
      atomIdx: i,
      x: pos.x,
      y: pos.y,
      symbol: mol.getAtomLabel(i),
      atomicNo: mol.getAtomicNo(i),
      implicitH: mol.getImplicitHydrogens(i),
      aromatic: mol.isAromaticAtom(i),
    });
  }

  return { width, height, lines, polygons, texts, atomCoords };
}

/** Helper: check if atom `idx` is a carbonyl carbon (C=O) */
function isCarbonylCarbon(mol: Molecule, idx: number): boolean {
  if (mol.getAtomicNo(idx) !== 6) return false;
  const nConn = mol.getConnAtoms(idx);
  for (let k = 0; k < nConn; k++) {
    const nb = mol.getConnAtom(idx, k);
    if (mol.getAtomicNo(nb) === 8 && mol.getConnBondOrder(idx, k) === 2) return true;
  }
  return false;
}

/** Helper: check if atom `idx` is an ester/acid oxygen attached to C=O */
function isAcylOxygen(mol: Molecule, idx: number): boolean {
  if (mol.getAtomicNo(idx) !== 8) return false;
  const nConn = mol.getConnAtoms(idx);
  for (let k = 0; k < nConn; k++) {
    const nb = mol.getConnAtom(idx, k);
    if (mol.getConnBondOrder(idx, k) === 1 && isCarbonylCarbon(mol, nb)) return true;
  }
  return false;
}

/**
 * Empirical additive 1H chemical-shift estimate for hydrogens attached to heavy atom `atomIdx`.
 * Uses simplified Shoolery (sp3), aromatic substituent (ortho/meta/para), and functional-group rules.
 * Always presented with an explicit "Estimated" label.
 */
function estimateProtonShift(mol: Molecule, atomIdx: number): { ppm: number; env: string } {
  const z = mol.getAtomicNo(atomIdx);
  const hCount = mol.getImplicitHydrogens(atomIdx);
  const nConn = mol.getConnAtoms(atomIdx);

  // Heteroatom-bound exchangeable protons (O-H, N-H, S-H)
  if (z === 8) {
    for (let k = 0; k < nConn; k++) {
      const nb = mol.getConnAtom(atomIdx, k);
      if (isCarbonylCarbon(mol, nb)) return { ppm: 11.4, env: 'COOH' };
      if (mol.isAromaticAtom(nb)) return { ppm: 6.2, env: 'Ar-OH' };
    }
    return { ppm: 3.2, env: 'R-OH' };
  }
  if (z === 7) {
    for (let k = 0; k < nConn; k++) {
      const nb = mol.getConnAtom(atomIdx, k);
      if (isCarbonylCarbon(mol, nb)) return { ppm: 7.6, env: 'CONH' };
      if (mol.isAromaticAtom(nb)) return { ppm: 4.1, env: 'Ar-NH' };
    }
    return { ppm: 2.0, env: 'R-NH' };
  }
  if (z === 16) return { ppm: 1.8, env: 'S-H' };

  // Carbon-bound protons
  if (z !== 6) return { ppm: 2.0, env: `${mol.getAtomLabel(atomIdx)}-H` };

  // Aldehyde H-C=O
  if (isCarbonylCarbon(mol, atomIdx)) {
    return { ppm: 9.75, env: 'CHO' };
  }

  // Aromatic C-H with simple ortho/meta/para substituent increments (Pretsch)
  if (mol.isAromaticAtom(atomIdx)) {
    let shift = 7.26;
    // BFS up to 3 aromatic ring bonds to find exocyclic substituents
    const dist = new Map<number, number>([[atomIdx, 0]]);
    const queue = [atomIdx];
    while (queue.length > 0) {
      const cur = queue.shift()!;
      const d = dist.get(cur)!;
      if (d >= 3) continue;
      const nc = mol.getConnAtoms(cur);
      for (let k = 0; k < nc; k++) {
        const nb = mol.getConnAtom(cur, k);
        if (mol.isAromaticAtom(nb) && !dist.has(nb)) {
          dist.set(nb, d + 1);
          queue.push(nb);
        }
      }
    }
    for (const [ringAtom, d] of dist.entries()) {
      if (d === 0 || d > 3) continue;
      const nc = mol.getConnAtoms(ringAtom);
      for (let k = 0; k < nc; k++) {
        const sub = mol.getConnAtom(ringAtom, k);
        if (mol.isAromaticAtom(sub)) continue;
        const sz = mol.getAtomicNo(sub);
        let inc = [0, 0, 0]; // [ortho, meta, para]
        if (isCarbonylCarbon(mol, sub)) inc = [0.72, 0.14, 0.24];
        else if (sz === 8 && isAcylOxygen(mol, sub)) inc = [-0.24, 0.04, -0.14];
        else if (sz === 8) inc = [-0.45, -0.09, -0.40];
        else if (sz === 7) inc = [-0.70, -0.13, -0.60];
        else if (sz === 6) inc = [-0.14, -0.09, -0.16];
        else if (sz === 9) inc = [-0.26, 0.0, -0.20];
        else if (sz === 17) inc = [0.03, -0.02, -0.09];
        else if (sz === 35) inc = [0.18, -0.08, -0.04];
        shift += inc[d - 1];
      }
    }
    return { ppm: Number(shift.toFixed(2)), env: 'Ar-H' };
  }

  // Check sp2 alkene / sp alkyne carbon
  let hasDouble = false;
  let hasTriple = false;
  for (let k = 0; k < nConn; k++) {
    const bo = mol.getConnBondOrder(atomIdx, k);
    if (bo === 2) hasDouble = true;
    if (bo === 3) hasTriple = true;
  }
  if (hasTriple) return { ppm: 2.55, env: '≡CH' };
  if (hasDouble) return { ppm: 5.45, env: '=CH' };

  // Aliphatic sp3 C-H (CH3, CH2, CH) — Shoolery + beta additive increments
  let shift = hCount === 3 ? 0.88 : hCount === 2 ? 1.25 : 1.55;
  const tags: string[] = [];

  for (let k = 0; k < nConn; k++) {
    const nb = mol.getConnAtom(atomIdx, k);
    const nz = mol.getAtomicNo(nb);
    if (nz === 8) {
      if (isAcylOxygen(mol, nb)) {
        shift += 2.88;
        tags.push('O-C(=O)');
      } else {
        shift += 2.30;
        tags.push('O');
      }
    } else if (nz === 7) {
      shift += 1.55;
      tags.push('N');
    } else if (nz === 16) {
      shift += 1.20;
      tags.push('S');
    } else if (nz === 9) {
      shift += 3.10;
      tags.push('F');
    } else if (nz === 17) {
      shift += 2.50;
      tags.push('Cl');
    } else if (nz === 35) {
      shift += 2.30;
      tags.push('Br');
    } else if (nz === 6) {
      if (isCarbonylCarbon(mol, nb)) {
        shift += 1.18;
        tags.push('C=O');
      } else if (mol.isAromaticAtom(nb)) {
        shift += 1.24;
        tags.push('Ar');
      } else {
        // Check beta-substituents on neighbor sp3 carbon
        const nbConn = mol.getConnAtoms(nb);
        for (let m = 0; m < nbConn; m++) {
          const beta = mol.getConnAtom(nb, m);
          if (beta === atomIdx) continue;
          const bz = mol.getAtomicNo(beta);
          if (bz === 8) shift += 0.34;
          else if (bz === 7) shift += 0.22;
          else if (bz === 17 || bz === 35 || bz === 9) shift += 0.35;
          else if (bz === 6 && isCarbonylCarbon(mol, beta)) shift += 0.28;
          else if (bz === 6 && mol.isAromaticAtom(beta)) shift += 0.28;
        }
      }
    }
  }

  const chLabel = hCount === 3 ? 'CH₃' : hCount === 2 ? 'CH₂' : 'CH';
  const env = tags.length > 0 ? `${tags[0]}-${chLabel}` : chLabel;
  return { ppm: Number(Math.max(0.2, Math.min(12.5, shift)).toFixed(2)), env };
}

/** Empirical additive 13C chemical-shift estimate for carbon atom `atomIdx` */
function estimateCarbonShift(mol: Molecule, atomIdx: number): { ppm: number; env: string; deptType: 'CH3' | 'CH2' | 'CH' | 'C' } {
  const hCount = mol.getImplicitHydrogens(atomIdx);
  const deptType: 'CH3' | 'CH2' | 'CH' | 'C' = hCount === 3 ? 'CH3' : hCount === 2 ? 'CH2' : hCount === 1 ? 'CH' : 'C';
  const nConn = mol.getConnAtoms(atomIdx);

  if (isCarbonylCarbon(mol, atomIdx)) {
    let hasO = false;
    let hasN = false;
    for (let k = 0; k < nConn; k++) {
      const nb = mol.getConnAtom(atomIdx, k);
      const bo = mol.getConnBondOrder(atomIdx, k);
      if (bo === 1 && mol.getAtomicNo(nb) === 8) hasO = true;
      if (bo === 1 && mol.getAtomicNo(nb) === 7) hasN = true;
    }
    if (hCount === 1) return { ppm: 198.0, env: 'CHO', deptType };
    if (hasO) return { ppm: 171.5, env: 'C=O (ester/acid)', deptType };
    if (hasN) return { ppm: 169.0, env: 'C=O (amide)', deptType };
    return { ppm: 205.0, env: 'C=O (ketone)', deptType };
  }

  if (mol.isAromaticAtom(atomIdx)) {
    let shift = 128.5;
    for (let k = 0; k < nConn; k++) {
      const nb = mol.getConnAtom(atomIdx, k);
      if (mol.isAromaticAtom(nb)) continue;
      const nz = mol.getAtomicNo(nb);
      if (nz === 8) shift += isAcylOxygen(mol, nb) ? 22.0 : 28.0;
      else if (nz === 7) shift += 18.0;
      else if (nz === 6 && isCarbonylCarbon(mol, nb)) shift += 2.0;
      else if (nz === 6) shift += 10.5;
      else if (nz === 9) shift += 34.0;
      else if (nz === 17) shift += 6.0;
    }
    return { ppm: Number(shift.toFixed(1)), env: hCount > 0 ? 'Ar-CH' : 'Ar-C', deptType };
  }

  // Alkene / alkyne
  for (let k = 0; k < nConn; k++) {
    const bo = mol.getConnBondOrder(atomIdx, k);
    if (bo === 2) return { ppm: 124.0, env: '=C', deptType };
    if (bo === 3) return { ppm: 76.0, env: '≡C', deptType };
  }

  // sp3 aliphatic carbon
  let shift = hCount === 3 ? 16.0 : hCount === 2 ? 28.0 : hCount === 1 ? 35.0 : 42.0;
  for (let k = 0; k < nConn; k++) {
    const nb = mol.getConnAtom(atomIdx, k);
    const nz = mol.getAtomicNo(nb);
    if (nz === 8) shift += isAcylOxygen(mol, nb) ? 34.0 : 38.0;
    else if (nz === 7) shift += 25.0;
    else if (nz === 17) shift += 28.0;
    else if (nz === 9) shift += 62.0;
    else if (nz === 6 && isCarbonylCarbon(mol, nb)) shift += 12.0;
    else if (nz === 6 && mol.isAromaticAtom(nb)) shift += 12.0;
    else if (nz === 6) shift += 4.5;
  }
  return { ppm: Number(Math.max(5, Math.min(215, shift)).toFixed(1)), env: deptType, deptType };
}

/**
 * Parse a SMILES string using OpenChemLib, extract publication-ready 2D vector geometry,
 * compute exact monoisotopic mass & ESI adducts, and estimate symmetry-grouped 1H/13C shifts.
 */
export function analyzeSmiles(smiles: string): AnalyzedStructure {
  const cleaned = smiles.trim();
  if (!cleaned) {
    throw new Error('SMILES string is empty.');
  }
  let mol: Molecule;
  try {
    mol = Molecule.fromSmiles(cleaned);
  } catch (err) {
    throw new Error(`Invalid SMILES "${cleaned}": ${err instanceof Error ? err.message : 'parse error'}`);
  }
  if (mol.getAllAtoms() === 0) {
    throw new Error(`Invalid SMILES "${cleaned}": no atoms parsed.`);
  }

  mol.inventCoordinates();
  mol.ensureHelperArrays(Molecule.cHelperSymmetrySimple);

  const mf = mol.getMolecularFormula();
  const exactMass = mf.absoluteWeight;
  const molecularWeight = mf.relativeWeight;
  const formula = mf.formula;

  const svgRaw = mol.toSVG(220, 128, 'wetmol', {
    suppressChiralText: true,
    suppressCIPParity: true,
    suppressESR: true,
    noStereoProblem: true,
    autoCrop: true,
    autoCropMargin: 8,
    strokeWidth: 1.25,
  });

  const drawing = parseOclSvg(svgRaw, mol);
  const diaIds = Array.from(mol.getDiastereotopicAtomIDs());
  const nAtoms = mol.getAllAtoms();

  let carbonCount = 0;
  let hydrogenCount = 0;

  // Group symmetry-equivalent H-bearing atoms and Carbon atoms
  const hMap = new Map<string, { atomIndices: number[]; totalH: number; ppm: number; env: string }>();
  const cMap = new Map<string, { atomIndices: number[]; ppm: number; env: string; deptType: 'CH3' | 'CH2' | 'CH' | 'C' }>();

  for (let i = 0; i < nAtoms; i++) {
    const z = mol.getAtomicNo(i);
    const ih = mol.getImplicitHydrogens(i);
    if (z === 6) carbonCount++;
    if (z === 1) hydrogenCount++;
    else hydrogenCount += ih;

    const symKey = diaIds[i] || `atom-${i}`;

    if (ih > 0) {
      const est = estimateProtonShift(mol, i);
      const existing = hMap.get(symKey);
      if (existing) {
        existing.atomIndices.push(i);
        existing.totalH += ih;
      } else {
        hMap.set(symKey, { atomIndices: [i], totalH: ih, ppm: est.ppm, env: est.env });
      }
    }

    if (z === 6) {
      const estC = estimateCarbonShift(mol, i);
      const existing = cMap.get(symKey);
      if (existing) {
        existing.atomIndices.push(i);
      } else {
        cMap.set(symKey, { atomIndices: [i], ppm: estC.ppm, env: estC.env, deptType: estC.deptType });
      }
    }
  }

  // Sort groups downfield -> upfield (descending estimated ppm) and assign concise IDs H1, H2... / C1, C2...
  const protonGroups: EstimatedShiftGroup[] = Array.from(hMap.values())
    .sort((a, b) => b.ppm - a.ppm)
    .map((g, idx) => ({
      id: `H${idx + 1}`,
      nucleus: '1H',
      atomIndices: g.atomIndices,
      count: g.totalH,
      estimatedPpm: g.ppm,
      environment: g.env,
      anchorAtomIdx: g.atomIndices[0],
      isEstimate: true,
    }));

  const carbonGroups: EstimatedShiftGroup[] = Array.from(cMap.values())
    .sort((a, b) => b.ppm - a.ppm)
    .map((g, idx) => ({
      id: `C${idx + 1}`,
      nucleus: '13C',
      atomIndices: g.atomIndices,
      count: g.atomIndices.length,
      estimatedPpm: g.ppm,
      environment: g.env,
      deptType: g.deptType,
      anchorAtomIdx: g.atomIndices[0],
      isEstimate: true,
    }));

  return {
    smiles: cleaned,
    formula,
    exactMass: Number(exactMass.toFixed(5)),
    molecularWeight: Number(molecularWeight.toFixed(2)),
    heavyAtomCount: nAtoms,
    carbonCount,
    hydrogenCount,
    svgRaw,
    drawing,
    adducts: computeEsiAdducts(exactMass),
    protonGroups,
    carbonGroups,
  };
}

/**
 * Suggest initial multiplet/peak-to-atom assignments by greedy minimum-distance matching
 * against empirical estimated shifts. Output is editable and explicitly flagged as suggested.
 */
export function suggestPeakAssignments(
  peaks: { id: string; centerPpm: number; protons?: number; deptPhase?: 'up' | 'down' | null }[],
  groups: EstimatedShiftGroup[],
  nucleus: '1H' | '13C',
): Record<string, string> {
  const maxTol = nucleus === '1H' ? 1.4 : 18.0;
  const candidates: { peakId: string; groupId: string; cost: number }[] = [];

  for (const pk of peaks) {
    for (const grp of groups) {
      if (pk.deptPhase === 'down' && grp.deptType && grp.deptType !== 'CH2') continue;
      if (pk.deptPhase === 'up' && grp.deptType && grp.deptType === 'CH2') continue;
      if (pk.deptPhase && grp.deptType === 'C') continue; // Quaternary absent in DEPT-135
      const diff = Math.abs(pk.centerPpm - grp.estimatedPpm);
      if (diff > maxTol) continue;
      const countPenalty =
        nucleus === '1H' && pk.protons !== undefined ? Math.abs(pk.protons - grp.count) * 0.15 : 0;
      candidates.push({ peakId: pk.id, groupId: grp.id, cost: diff + countPenalty });
    }
  }

  candidates.sort((a, b) => a.cost - b.cost);
  const usedPeaks = new Set<string>();
  const usedGroups = new Set<string>();
  const out: Record<string, string> = {};

  for (const c of candidates) {
    if (usedPeaks.has(c.peakId) || usedGroups.has(c.groupId)) continue;
    out[c.peakId] = c.groupId;
    usedPeaks.add(c.peakId);
    usedGroups.add(c.groupId);
  }
  return out;
}
