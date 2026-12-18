import { describe, expect, it } from 'vitest';
import * as pakoNamespace from 'pako';
import { formatP, holmCorrection, oneWayAnova, welchTTest } from '../lib/stats';

const pako =
  typeof (pakoNamespace as unknown as { deflate?: unknown }).deflate === 'function'
    ? pakoNamespace
    : ((pakoNamespace as unknown as { default: typeof pakoNamespace }).default ?? pakoNamespace);
import {
  analyzeBlotMembrane,
  analyzeFluorescence,
  analyzeFluoroStack,
  applyChannelDisplayLut,
  computeBlotStatistics,
  computeColocalization,
  computeCostesThresholds,
  connectedComponents2D,
  createDemoBlotRgba,
  createDemoFluoroRgba,
  createDemoFluoroStack,
  createDemoMultiplexBlot,
  decodeBaselineTiff,
  decodeTiffBuffer,
  DEFAULT_CHANNEL_DISPLAY,
  DEFAULT_SEGMENTATION_OPTIONS,
  detectBlotBands,
  detectBlotLanes,
  detectSaturation,
  detectVendorContainerFormat,
  euclideanDistanceTransform2D,
  gaussianBlur2D,
  loadScientificImageFile,
  organizeStackChannels,
  otsuThreshold,
  parseImageJDescription,
  parseOmeXml,
  projectZStack,
  rollingBallBackground,
  segmentCells,
  UnsupportedVendorFormatError,
  watershedSplit,
} from '../modules/blotmap/imagingEngine';
import { buildBlotCodeExport, buildFluoroCodeExport } from '../modules/blotmap/codegen';

// ── Synthetic TIFF / OME-TIFF Binary Builders for Testing ────────────────────
function encodePackBits(raw: Uint8Array): Uint8Array {
  const out: number[] = [];
  let i = 0;
  while (i < raw.length) {
    // Check for run of >= 3 identical bytes
    let run = 1;
    while (i + run < raw.length && raw[i + run] === raw[i] && run < 128) run++;
    if (run >= 3) {
      out.push((257 - run) & 0xff, raw[i]);
      i += run;
    } else {
      const start = i;
      let lit = 0;
      while (i < raw.length && lit < 128) {
        if (i + 2 < raw.length && raw[i] === raw[i + 1] && raw[i] === raw[i + 2]) break;
        i++;
        lit++;
      }
      out.push(lit - 1);
      for (let k = start; k < start + lit; k++) out.push(raw[k]);
    }
  }
  return new Uint8Array(out);
}

/** Minimal valid TIFF LZW encoder (MSB-first bit stream, 9-bit codes with Clear=256 and EOI=257) */
function encodeTiffLzw(raw: Uint8Array): Uint8Array {
  const bytes: number[] = [];
  let bitBuf = 0;
  let bitCnt = 0;
  const emit = (code: number, width: number) => {
    bitBuf = (bitBuf << width) | code;
    bitCnt += width;
    while (bitCnt >= 8) {
      bitCnt -= 8;
      bytes.push((bitBuf >>> bitCnt) & 0xff);
    }
  };

  let table = new Map<string, number>();
  let nextCode = 258;
  let codeWidth = 9;
  const reset = () => {
    table = new Map<string, number>();
    nextCode = 258;
    codeWidth = 9;
  };

  emit(256, codeWidth);
  reset();
  if (raw.length > 0) {
    let w = String.fromCharCode(raw[0]);
    for (let i = 1; i < raw.length; i++) {
      const k = String.fromCharCode(raw[i]);
      const wk = w + k;
      if (table.has(wk)) {
        w = wk;
      } else {
        const wCode = w.length === 1 ? w.charCodeAt(0) : table.get(w)!;
        emit(wCode, codeWidth);
        if (nextCode < 4094) {
          table.set(wk, nextCode++);
          if (nextCode === 512) codeWidth = 10;
          else if (nextCode === 1024) codeWidth = 11;
          else if (nextCode === 2048) codeWidth = 12;
        } else {
          emit(256, codeWidth);
          reset();
        }
        w = k;
      }
    }
    const lastCode = w.length === 1 ? w.charCodeAt(0) : table.get(w)!;
    emit(lastCode, codeWidth);
  }
  emit(257, codeWidth);
  if (bitCnt > 0) bytes.push((bitBuf << (8 - bitCnt)) & 0xff);
  return new Uint8Array(bytes);
}

interface SyntheticTiffPageSpec {
  width: number;
  height: number;
  bps: 8 | 16;
  spp: 1 | 3;
  compression: 1 | 5 | 8 | 32773;
  photometric?: number;
  rawBytes: Uint8Array;
  description?: string;
}

/** Build a genuine binary little-endian multi-page TIFF / OME-TIFF buffer. */
function buildSyntheticTiff(pages: SyntheticTiffPageSpec[]): ArrayBuffer {
  const chunks: Uint8Array[] = [];
  let cursor = 8; // 8-byte TIFF header

  const compressedPages = pages.map((p) => {
    if (p.compression === 8) return pako.deflate(p.rawBytes);
    if (p.compression === 32773) return encodePackBits(p.rawBytes);
    if (p.compression === 5) return encodeTiffLzw(p.rawBytes);
    return p.rawBytes;
  });

  // Pre-compute layout: [header 8B] then for each page: [IFD] [extra values] [strip bytes]
  interface PageLayout {
    ifdOffset: number;
    nextIfdFieldOffset: number;
    entries: { tag: number; type: number; count: number; valOrExtra: number | Uint8Array }[];
    stripOffset: number;
    stripBytes: Uint8Array;
  }

  const layouts: PageLayout[] = [];
  for (let i = 0; i < pages.length; i++) {
    const p = pages[i];
    const stripBytes = compressedPages[i];
    const photometric = p.photometric ?? (p.spp === 3 ? 2 : 1);

    const entries: { tag: number; type: number; count: number; valOrExtra: number | Uint8Array }[] = [
      { tag: 256, type: 4, count: 1, valOrExtra: p.width },
      { tag: 257, type: 4, count: 1, valOrExtra: p.height },
      {
        tag: 258,
        type: 3,
        count: p.spp,
        valOrExtra:
          p.spp === 1
            ? p.bps
            : (() => {
                const b = new Uint8Array(p.spp * 2);
                const d = new DataView(b.buffer);
                for (let k = 0; k < p.spp; k++) d.setUint16(k * 2, p.bps, true);
                return b;
              })(),
      },
      { tag: 259, type: 3, count: 1, valOrExtra: p.compression },
      { tag: 262, type: 3, count: 1, valOrExtra: photometric },
    ];

    if (p.description) {
      const enc = new TextEncoder().encode(p.description + '\0');
      entries.push({ tag: 270, type: 2, count: enc.length, valOrExtra: enc });
    }

    // Placeholder strip offset (updated below)
    entries.push({ tag: 273, type: 4, count: 1, valOrExtra: 0 });
    entries.push({ tag: 277, type: 3, count: 1, valOrExtra: p.spp });
    entries.push({ tag: 278, type: 4, count: 1, valOrExtra: p.height });
    entries.push({ tag: 279, type: 4, count: 1, valOrExtra: stripBytes.length });
    entries.sort((a, b) => a.tag - b.tag);

    if (cursor % 2 !== 0) cursor++;
    const ifdOffset = cursor;
    const ifdSize = 2 + entries.length * 12 + 4;
    const nextIfdFieldOffset = ifdOffset + 2 + entries.length * 12;
    cursor += ifdSize;

    // Reserve space for extra tag payloads > 4 bytes
    for (const e of entries) {
      if (typeof e.valOrExtra !== 'number' && e.valOrExtra.length > 4) {
        if (cursor % 2 !== 0) cursor++;
        cursor += e.valOrExtra.length;
      }
    }
    if (cursor % 2 !== 0) cursor++;
    const stripOffset = cursor;
    cursor += stripBytes.length;

    const stripEntry = entries.find((e) => e.tag === 273)!;
    stripEntry.valOrExtra = stripOffset;

    layouts.push({ ifdOffset, nextIfdFieldOffset, entries, stripOffset, stripBytes });
  }

  const buf = new ArrayBuffer(cursor + 8);
  const u8 = new Uint8Array(buf);
  const dv = new DataView(buf);
  u8[0] = 0x49;
  u8[1] = 0x49; // Little-endian 'II'
  dv.setUint16(2, 42, true);
  dv.setUint32(4, layouts[0].ifdOffset, true);

  for (let i = 0; i < layouts.length; i++) {
    const lay = layouts[i];
    let pos = lay.ifdOffset;
    dv.setUint16(pos, lay.entries.length, true);
    pos += 2;

    let extraPos = lay.ifdOffset + 2 + lay.entries.length * 12 + 4;
    for (const e of lay.entries) {
      dv.setUint16(pos, e.tag, true);
      dv.setUint16(pos + 2, e.type, true);
      dv.setUint32(pos + 4, e.count, true);
      if (typeof e.valOrExtra === 'number') {
        if (e.type === 3 && e.count === 1) {
          dv.setUint16(pos + 8, e.valOrExtra, true);
          dv.setUint16(pos + 10, 0, true);
        } else {
          dv.setUint32(pos + 8, e.valOrExtra, true);
        }
      } else if (e.valOrExtra.length <= 4) {
        u8.set(e.valOrExtra, pos + 8);
      } else {
        if (extraPos % 2 !== 0) extraPos++;
        dv.setUint32(pos + 8, extraPos, true);
        u8.set(e.valOrExtra, extraPos);
        extraPos += e.valOrExtra.length;
      }
      pos += 12;
    }

    const nextOff = i + 1 < layouts.length ? layouts[i + 1].ifdOffset : 0;
    dv.setUint32(lay.nextIfdFieldOffset, nextOff, true);
    u8.set(lay.stripBytes, lay.stripOffset);
  }

  void chunks;
  return buf;
}

// ═════════════════════════════════════════════════════════════════════════════
// 1. TIFF / OME-TIFF DECODER & VENDOR FORMAT TESTS
// ═════════════════════════════════════════════════════════════════════════════
describe('TIFF / OME-TIFF Decoder (utif2 + OME-XML + fallback)', () => {
  it('decodes Deflate, PackBits, and LZW compressed 8-bit and 16-bit grayscale & RGB TIFFs', () => {
    const w = 16;
    const h = 12;
    // 8-bit grayscale test pattern
    const raw8 = new Uint8Array(w * h);
    for (let i = 0; i < raw8.length; i++) raw8[i] = (i * 7) % 256;

    for (const compression of [1, 5, 8, 32773] as const) {
      const buf = buildSyntheticTiff([{ width: w, height: h, bps: 8, spp: 1, compression, rawBytes: raw8 }]);
      const dec = decodeTiffBuffer(buf);
      expect(dec.decoderUsed).toBe('utif2');
      expect(dec.width).toBe(w);
      expect(dec.height).toBe(h);
      expect(dec.bitDepth).toBe(8);
      expect(dec.pages[0].channels[0][0]).toBe(raw8[0]);
      expect(dec.pages[0].channels[0][37]).toBe(raw8[37]);
      expect(dec.pages[0].channels[0][w * h - 1]).toBe(raw8[w * h - 1]);
    }

    // 16-bit Deflate-compressed grayscale preserving exact 65535 peak
    const raw16 = new Uint8Array(w * h * 2);
    const dv16 = new DataView(raw16.buffer);
    for (let i = 0; i < w * h; i++) {
      dv16.setUint16(i * 2, i === 5 ? 65535 : i * 250, true);
    }
    const buf16 = buildSyntheticTiff([{ width: w, height: h, bps: 16, spp: 1, compression: 8, rawBytes: raw16 }]);
    const dec16 = decodeTiffBuffer(buf16);
    expect(dec16.bitDepth).toBe(16);
    expect(dec16.maxPossibleValue).toBe(65535);
    expect(dec16.pages[0].channels[0][5]).toBe(65535);
    expect(dec16.pages[0].channels[0][10]).toBe(2500);

    // 8-bit RGB PackBits compressed TIFF
    const rawRgb = new Uint8Array(w * h * 3);
    for (let i = 0; i < w * h; i++) {
      rawRgb[i * 3] = 200;
      rawRgb[i * 3 + 1] = 100;
      rawRgb[i * 3 + 2] = 50;
    }
    const bufRgb = buildSyntheticTiff([{ width: w, height: h, bps: 8, spp: 3, compression: 32773, rawBytes: rawRgb }]);
    const decRgb = decodeTiffBuffer(bufRgb);
    expect(decRgb.pages[0].channels.length).toBe(3);
    expect(decRgb.pages[0].channels[0][0]).toBe(200);
    expect(decRgb.pages[0].channels[1][0]).toBe(100);
    expect(decRgb.pages[0].channels[2][0]).toBe(50);
  });

  it('parses OME-XML metadata and organizes multi-page OME-TIFF Z-stacks & channels accurately', () => {
    const omeXml = `<?xml version="1.0" encoding="UTF-8"?>
<OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06">
  <Image ID="Image:0" Name="HeLa_Stack">
    <Pixels ID="Pixels:0" DimensionOrder="XYZCT" Type="uint16" SizeX="8" SizeY="8" SizeZ="3" SizeC="2" SizeT="1"
            PhysicalSizeX="162.5" PhysicalSizeXUnit="nm" PhysicalSizeY="162.5" PhysicalSizeYUnit="nm" PhysicalSizeZ="0.5" PhysicalSizeZUnit="µm">
      <Channel ID="Channel:0" Name="LAMP1-AF488" EmissionWavelength="520"/>
      <Channel ID="Channel:1" Name="mTOR-AF647" EmissionWavelength="665"/>
    </Pixels>
  </Image>
</OME>`;

    const parsedMeta = parseOmeXml(omeXml);
    expect(parsedMeta).not.toBeNull();
    expect(parsedMeta!.sizeC).toBe(2);
    expect(parsedMeta!.sizeZ).toBe(3);
    expect(parsedMeta!.physicalSizeXUm).toBeCloseTo(0.1625, 5); // 162.5 nm -> 0.1625 µm
    expect(parsedMeta!.channelNames).toEqual(['LAMP1-AF488', 'mTOR-AF647']);
    expect(parsedMeta!.emissionWavelengths).toEqual([520, 665]);

    // Build 6-page 16-bit OME-TIFF in XYZCT order: [c0z0, c0z1, c0z2, c1z0, c1z1, c1z2]
    const pageValues = [1000, 2000, 3000, 4000, 5000, 6000];
    const pages: SyntheticTiffPageSpec[] = pageValues.map((val, idx) => {
      const b = new Uint8Array(8 * 8 * 2);
      const dv = new DataView(b.buffer);
      for (let i = 0; i < 64; i++) dv.setUint16(i * 2, val, true);
      return {
        width: 8,
        height: 8,
        bps: 16,
        spp: 1,
        compression: 8,
        rawBytes: b,
        description: idx === 0 ? omeXml : undefined,
      };
    });

    const decoded = decodeTiffBuffer(buildSyntheticTiff(pages));
    expect(decoded.pages.length).toBe(6);
    expect(decoded.ome.source).toBe('ome-xml');
    expect(decoded.ome.physicalSizeXUm).toBeCloseTo(0.1625, 5);

    const stack = organizeStackChannels(decoded);
    expect(stack.sizeC).toBe(2);
    expect(stack.sizeZ).toBe(3);
    expect(stack.channelNames).toEqual(['LAMP1-AF488', 'mTOR-AF647']);
    expect(stack.channels[0][0][0]).toBe(1000);
    expect(stack.channels[0][2][0]).toBe(3000);
    expect(stack.channels[1][0][0]).toBe(4000);
    expect(stack.channels[1][2][0]).toBe(6000);
  });

  it('parses ImageJ TIFF header metadata and preserves baseline TIFF fallback', () => {
    const ij = parseImageJDescription('ImageJ=1.54f\nimages=12\nchannels=3\nslices=4\nframes=1\nspacing=0.4\nunit=micron\n');
    expect(ij?.sizeC).toBe(3);
    expect(ij?.sizeZ).toBe(4);
    expect(ij?.physicalSizeZUm).toBeCloseTo(0.4, 5);

    const raw = new Uint8Array([10, 20, 30, 40]);
    const buf = buildSyntheticTiff([{ width: 2, height: 2, bps: 8, spp: 1, compression: 1, rawBytes: raw }]);
    const base = decodeBaselineTiff(buf);
    expect(base.width).toBe(2);
    expect(base.height).toBe(2);
    expect(base.rgba[0]).toBe(10);
    expect(base.rgba[12]).toBe(40);
  });

  it('detects .czi and .nd2 proprietary files and gives honest Bio-Formats / Fiji OME-TIFF advice', async () => {
    expect(detectVendorContainerFormat('experiment.czi')).toBe('czi');
    expect(detectVendorContainerFormat('stack.ND2')).toBe('nd2');

    const cziMagic = new TextEncoder().encode('ZISRAWFILE000000').buffer;
    expect(detectVendorContainerFormat('unknown.bin', cziMagic)).toBe('czi');

    const nd2Magic = new Uint8Array([0xda, 0xce, 0xbe, 0x0a, 0, 0, 0, 0, 0, 0]).buffer;
    expect(detectVendorContainerFormat('unknown.bin', nd2Magic)).toBe('nd2');

    const fakeCzi = new File([new Uint8Array(16)], 'confocal.czi');
    await expect(loadScientificImageFile(fakeCzi)).rejects.toThrow(UnsupportedVendorFormatError);
    await expect(loadScientificImageFile(fakeCzi)).rejects.toThrow(/Bio-Formats|OME-TIFF|Fiji/i);
  });
});

// ═════════════════════════════════════════════════════════════════════════════
// 2. WESTERN BLOT ENGINE TESTS
// ═════════════════════════════════════════════════════════════════════════════
describe('BlotMap Western Blot Engine Upgrades', () => {
  it('subtracts linear gradient background while preserving narrow bands via Sternberg (1983) rolling-ball', () => {
    const w = 120;
    const h = 80;
    const sig = new Float32Array(w * h);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        // Smooth slanted membrane background (20..60) + sharp narrow band peak (amp 140) at (60, 40)
        const bg = 20 + (x / w) * 25 + (y / h) * 15;
        const dx = (x - 60) / 8;
        const dy = (y - 40) / 4;
        const band = 140 * Math.exp(-(dx * dx + dy * dy));
        sig[y * w + x] = bg + band;
      }
    }

    const { subtracted } = rollingBallBackground(sig, w, h, 24, 255);
    // Corner background should be flattened close to 0
    expect(subtracted[5 * w + 5]).toBeLessThan(3);
    expect(subtracted[(h - 5) * w + (w - 5)]).toBeLessThan(3);
    // Band center peak should retain >80% of its true 140 signal above background
    expect(subtracted[40 * w + 60]).toBeGreaterThan(115);
    expect(subtracted[40 * w + 60]).toBeLessThan(150);
  });

  it('auto-detects lanes & bands from intensity profiles and honors user lane-count override', () => {
    const raw = createDemoBlotRgba();
    const gray = new Float32Array(raw.width * raw.height);
    for (let i = 0; i < gray.length; i++) gray[i] = 255 - raw.rgba[i * 4];
    const clean = rollingBallBackground(gray, raw.width, raw.height, 30, 255).subtracted;

    // Auto-detection finds 6 experimental lanes & identifies the left MW ladder at x ~ 34
    const auto = detectBlotLanes(clean, raw.width, raw.height, { excludeLeftLadder: true });
    expect(auto.lanes.length).toBe(6);
    expect(auto.ladderX).not.toBeNull();
    expect(auto.ladderX!).toBeGreaterThan(20);
    expect(auto.ladderX!).toBeLessThan(50);

    // User lane-count override forces exact requested count
    const override = detectBlotLanes(clean, raw.width, raw.height, { laneCountOverride: 8 });
    expect(override.lanes.length).toBe(8);

    // Automatic band detection locates p-AKT (~74 px) and β-Actin (~152 px) per lane
    const bands = detectBlotBands(clean, clean, raw.width, raw.height, auto.lanes);
    expect(bands.targetBands.length).toBe(6);
    expect(bands.houseBands.length).toBe(6);
    expect(bands.targetBands[0].yCenter).toBeGreaterThan(64);
    expect(bands.targetBands[0].yCenter).toBeLessThan(86);
    expect(bands.houseBands[0].yCenter).toBeGreaterThan(140);
    expect(bands.houseBands[0].yCenter).toBeLessThan(165);
  });

  it('detects 8-bit (255) and 16-bit (65535) pixel saturation accurately', () => {
    const rawDemo = createDemoBlotRgba();
    const cleanAnalysis = analyzeBlotMembrane('clean.tif', rawDemo.width, rawDemo.height, rawDemo.rgba);
    expect(cleanAnalysis.saturation.hasSaturation).toBe(false);
    expect(cleanAnalysis.saturation.saturatedAtMaxTotal).toBe(0);
    expect(cleanAnalysis.saturation.saturatedInBands).toBe(0);

    // Inject 16-bit saturation at 65535 inside lane 1 target band
    const w = 100;
    const h = 60;
    const raw16 = new Float32Array(w * h).fill(1000);
    for (let y = 18; y <= 22; y++) {
      for (let x = 20; x < 30; x++) raw16[y * w + x] = 65535;
    }
    const lanes = [{ lane: 1, x0: 15, x1: 35, centerX: 25, label: 'L1', group: 'Ctrl' }];
    const tBands = [{ laneIndex: 0, y0: 15, y1: 25, yCenter: 20 }];
    const hBands = [{ laneIndex: 0, y0: 40, y1: 50, yCenter: 45 }];

    const sat = detectSaturation([raw16], w, h, 16, 'bright-on-dark', lanes, tBands, hBands);
    expect(sat.hasSaturation).toBe(true);
    expect(sat.maxValue).toBe(65535);
    expect(sat.saturatedAtMaxTotal).toBe(50);
    expect(sat.saturatedInBands).toBe(50);
    expect(sat.saturatedLanes).toEqual([1]);

    // 8-bit saturation at 255 & local-edge background subtraction mode
    const raw8Sat = new Uint8ClampedArray(rawDemo.rgba);
    for (let y = 70; y <= 78; y++) {
      for (let x = 84; x <= 92; x++) {
        const i = (y * rawDemo.width + x) * 4;
        raw8Sat[i] = 255;
        raw8Sat[i + 1] = 255;
        raw8Sat[i + 2] = 255;
      }
    }
    const localEdgeRes = analyzeBlotMembrane('sat8.tif', rawDemo.width, rawDemo.height, raw8Sat, {
      backgroundMethod: 'local-edge',
    });
    expect(localEdgeRes.backgroundMethod).toBe('local-edge');
    expect(localEdgeRes.saturation.hasSaturation).toBe(true);
    expect(localEdgeRes.saturation.maxValue).toBe(255);
    expect(localEdgeRes.saturation.saturatedAtMaxTotal).toBeGreaterThanOrEqual(81);
    expect(localEdgeRes.saturation.saturatedLanes).toContain(1);
  });

  it('computes exact Welch t-test (2 groups) and one-way ANOVA + Holm pairwise Welch (>2 groups) via src/lib/stats.ts', () => {
    // 2 groups: compare against direct welchTTest
    const twoGroupLanes = [
      { group: 'Vehicle', foldChange: 0.96 },
      { group: 'Vehicle', foldChange: 1.05 },
      { group: 'Vehicle', foldChange: 0.99 },
      { group: 'Drug', foldChange: 0.31 },
      { group: 'Drug', foldChange: 0.25 },
      { group: 'Drug', foldChange: 0.28 },
    ];
    const s2 = computeBlotStatistics(twoGroupLanes, 'Vehicle');
    const refWelch = welchTTest([0.96, 1.05, 0.99], [0.31, 0.25, 0.28]);
    expect(s2.kind).toBe('welch-2group');
    expect(s2.pValue).toBeCloseTo(refWelch.p, 12);
    expect(s2.pText).toBe(formatP(refWelch.p));

    // 3 groups with unequal replicates: compare against direct oneWayAnova + holmCorrection
    const gA = [1.02, 0.95, 1.03, 1.0];
    const gB = [0.58, 0.52, 0.61];
    const gC = [0.18, 0.22, 0.15];
    const threeGroupLanes = [
      ...gA.map((v) => ({ group: 'Ctrl', foldChange: v })),
      ...gB.map((v) => ({ group: 'Low', foldChange: v })),
      ...gC.map((v) => ({ group: 'High', foldChange: v })),
    ];
    const s3 = computeBlotStatistics(threeGroupLanes, 'Ctrl');
    const refAnova = oneWayAnova([gA, gB, gC]);
    const refHolm = holmCorrection([welchTTest(gA, gB).p, welchTTest(gA, gC).p, welchTTest(gB, gC).p]);

    expect(s3.kind).toBe('anova-holm');
    expect(s3.anova!.f).toBeCloseTo(refAnova.f, 10);
    expect(s3.pValue).toBeCloseTo(refAnova.p, 12);
    expect(s3.pairwise.length).toBe(3);
    expect(s3.pairwise[0].pAdj).toBeCloseTo(refHolm[0], 12);
    expect(s3.pairwise[1].pAdj).toBeCloseTo(refHolm[1], 12);
    expect(s3.pairwise[2].pAdj).toBeCloseTo(refHolm[2], 12);
  });

  it('quantifies 2-channel 700/800 nm fluorescent multiplex blots with total-protein normalization and 3-group ANOVA', () => {
    const mux = createDemoMultiplexBlot();
    const res = analyzeBlotMembrane(mux.name, mux.width, mux.height, mux.rgba, {
      assayMode: 'multiplex',
      multiplexNormMode: 'total-protein',
      backgroundMethod: 'rolling-ball',
      rollingBallRadius: 32,
      bitDepth: 16,
      maxVal: 65535,
      raw700: mux.raw700,
      raw800: mux.raw800,
      laneMetadata: mux.defaultLaneMetadata,
    });

    expect(res.assayMode).toBe('multiplex');
    expect(res.lanes.length).toBe(9);
    expect(res.stats.kind).toBe('anova-holm');
    expect(res.stats.groups.length).toBe(3);
    expect(res.stats.groups[0].mean).toBeCloseTo(1.0, 2);
    expect(res.stats.groups[1].mean).toBeLessThan(0.75);
    expect(res.stats.groups[1].mean).toBeGreaterThan(0.35);
    expect(res.stats.groups[2].mean).toBeLessThan(0.32);
    expect(res.stats.pValue).toBeLessThan(0.001);
    expect(res.saturation.hasSaturation).toBe(false);
  });
});

// ═════════════════════════════════════════════════════════════════════════════
// 3. FLUOROMAP MICROSCOPY ENGINE TESTS
// ═════════════════════════════════════════════════════════════════════════════
describe('FluoroMap Microscopy Engine Upgrades', () => {
  it('performs exact Z-stack MIP, Mean, and single-slice projections', () => {
    const stack = createDemoFluoroStack();
    const [mip1] = projectZStack(stack, 'mip');
    const [mean1] = projectZStack(stack, 'mean');
    const [slice0] = projectZStack(stack, 'slice', 0);

    expect(mip1.length).toBe(stack.width * stack.height);
    let maxDiff = 0;
    for (let i = 0; i < mip1.length; i++) {
      expect(mip1[i]).toBeGreaterThanOrEqual(mean1[i] - 1e-4);
      expect(mip1[i]).toBeGreaterThanOrEqual(slice0[i] - 1e-4);
      if (mip1[i] - mean1[i] > maxDiff) maxDiff = mip1[i] - mean1[i];
    }
    expect(maxDiff).toBeGreaterThan(20); // Optical sectioning shows real Z-variation
  });

  it('applies per-channel min/max & gamma display LUT without altering linear quantification', () => {
    const raw = new Float32Array([0, 50, 128, 200, 255]);
    const stretched = applyChannelDisplayLut(raw, 255, { min: 0.2, max: 0.8, gamma: 1.0, visible: true });
    expect(stretched[0]).toBe(0);
    expect(stretched[1]).toBe(0); // 50/255 < 0.2
    expect(stretched[3]).toBeGreaterThan(240); // 200/255 ~ 0.784
    expect(stretched[4]).toBe(255);

    const brighter = applyChannelDisplayLut(new Float32Array([127.5]), 255, { min: 0, max: 1, gamma: 0.5, visible: true });
    const darker = applyChannelDisplayLut(new Float32Array([127.5]), 255, { min: 0, max: 1, gamma: 2.0, visible: true });
    expect(brighter[0]).toBeGreaterThan(170);
    expect(darker[0]).toBeLessThan(70);

    // Changing display LUT must NOT alter quantified Pearson r or Manders M1/M2
    const stack = createDemoFluoroStack();
    const resA = analyzeFluoroStack(stack, { channelDisplay: DEFAULT_CHANNEL_DISPLAY });
    const resB = analyzeFluoroStack(stack, {
      channelDisplay: [
        { min: 0.1, max: 0.6, gamma: 0.4, visible: true },
        { min: 0.05, max: 0.8, gamma: 1.8, visible: true },
        { min: 0.0, max: 1.0, gamma: 1.0, visible: false },
      ],
    });
    expect(resA.pearsonR).toBeCloseTo(resB.pearsonR, 10);
    expect(resA.mandersM1).toBeCloseTo(resB.mandersM1, 10);
    expect(resA.mandersM2).toBeCloseTo(resB.mandersM2, 10);
  });

  it('segments touching nuclei with Gaussian + Otsu + EDT Watershed + min-area filter', () => {
    const w = 120;
    const h = 100;
    const n = w * h;
    const ch1 = new Float32Array(n).fill(15);
    const ch2 = new Float32Array(n).fill(12);
    const ch3 = new Float32Array(n).fill(5);

    // Draw two touching circles (centers at (36, 50) & (60, 50), radius 14 -> overlap by 4 px!)
    // plus one isolated circle at (96, 50) radius 12, plus a 2x2 noise speck at (10, 10)
    const discs = [
      { cx: 36, cy: 50, r: 14, c1: 120, c2: 80 },
      { cx: 60, cy: 50, r: 14, c1: 180, c2: 140 },
      { cx: 96, cy: 50, r: 12, c1: 60, c2: 200 },
    ];
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const idx = y * w + x;
        for (const d of discs) {
          const dist2 = (x - d.cx) ** 2 + (y - d.cy) ** 2;
          if (dist2 <= d.r * d.r) {
            ch3[idx] = 220;
            ch1[idx] = d.c1;
            ch2[idx] = d.c2;
          }
        }
      }
    }
    // Tiny noise speck (4 px) that must be filtered out by minAreaUm2
    ch3[10 * w + 10] = 220;
    ch3[10 * w + 11] = 220;
    ch3[11 * w + 10] = 220;
    ch3[11 * w + 11] = 220;

    // Verify helper primitives directly
    const blurred = gaussianBlur2D(ch3, w, h, 1.2);
    const thr = otsuThreshold(blurred);
    expect(thr).toBeGreaterThan(40);
    expect(thr).toBeLessThan(180);

    const fg = new Uint8Array(n);
    for (let i = 0; i < n; i++) if (blurred[i] >= thr) fg[i] = 1;
    const edt = euclideanDistanceTransform2D(fg, w, h);
    expect(edt[50 * w + 36]).toBeGreaterThan(10); // center of radius-14 disc

    // Without watershed: touching pair merges -> 2 large objects + 1 noise speck
    const cc = connectedComponents2D(fg, w, h);
    const ws = watershedSplit(fg, w, h, 10);
    expect(ws.count).toBeGreaterThan(cc.count - 1);

    // Full segmentation pipeline with watershed & minArea = 5 um^2 (at 0.5 um/px -> 20 px min)
    const seg = segmentCells(ch1, ch2, ch3, w, h, 0.5, {
      enabled: true,
      channel: 2,
      blurSigma: 1.2,
      thresholdScale: 1.0,
      useWatershed: true,
      minAreaUm2: 5,
      showOutlines: true,
    });
    expect(seg.cellCount).toBe(3); // Splits touching pair cleanly and drops 4px noise speck!
    expect(seg.cells[0].areaUm2).toBeGreaterThan(80); // ~pi*14^2 * 0.25 ~ 154 um^2
    expect(seg.outlineMask.reduce((a, b) => a + b, 0)).toBeGreaterThan(100);

    // Demo confocal Z-stack also segments all 4 nuclei cleanly
    const demoFl = analyzeFluoroStack(createDemoFluoroStack(), {
      segmentation: DEFAULT_SEGMENTATION_OPTIONS,
    });
    expect(demoFl.segmentation.cellCount).toBe(4);
  });

  it('computes Costes (2004) & Otsu Manders M1/M2 and restricts colocalization to segmented cells only', () => {
    const w = 64;
    const h = 64;
    const n = w * h;
    const ch1 = new Float32Array(n);
    const ch2 = new Float32Array(n);
    const cellLabels = new Int32Array(n);

    // Inside cell (x in 16..48, y in 16..48): strongly positively correlated signal (r ~ 1.0)
    // Outside cell: strongly anti-correlated background noise!
    let s = 12345;
    const rng = () => {
      s = (s * 1664525 + 1013904223) >>> 0;
      return s / 4294967296;
    };
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const idx = y * w + x;
        const inCell = x >= 16 && x < 48 && y >= 16 && y < 48;
        if (inCell) {
          cellLabels[idx] = 1;
          const punctum = (x - 32) ** 2 + (y - 32) ** 2 < 64 ? 180 : 25 + rng() * 60;
          ch1[idx] = punctum;
          ch2[idx] = punctum * 0.9 + 5;
        } else {
          // Strong anti-correlation outside cells
          const v = rng() * 140;
          ch1[idx] = v;
          ch2[idx] = 140 - v;
        }
      }
    }

    const whole = computeColocalization(ch1, ch2, 255, { method: 'costes', withinCellsOnly: false, cellLabels });
    const insideOnly = computeColocalization(ch1, ch2, 255, { method: 'costes', withinCellsOnly: true, cellLabels });
    const insideOtsu = computeColocalization(ch1, ch2, 255, { method: 'otsu', withinCellsOnly: true, cellLabels });

    expect(insideOnly.withinCellsOnly).toBe(true);
    expect(insideOnly.pixelCount).toBe(32 * 32);
    expect(insideOnly.pearsonR).toBeGreaterThan(0.95);
    expect(whole.pearsonR).toBeLessThan(0.3); // Background anti-correlation drags whole-image r down
    expect(insideOnly.mandersM1).toBeGreaterThan(0.8);
    expect(insideOnly.mandersM2).toBeGreaterThan(0.8);
    expect(insideOtsu.mandersM1).toBeGreaterThan(0.8);

    // Direct Costes helper convergence on demo fluorescence image
    const rawFl = createDemoFluoroRgba();
    const fl = analyzeFluorescence('demo.tif', rawFl.width, rawFl.height, rawFl.rgba);
    expect(fl.pearsonR).toBeGreaterThan(0.5);
    const c1 = new Float32Array(rawFl.width * rawFl.height);
    const c2 = new Float32Array(rawFl.width * rawFl.height);
    for (let i = 0; i < c1.length; i++) {
      c1[i] = rawFl.rgba[i * 4];
      c2[i] = rawFl.rgba[i * 4 + 1];
    }
    const costes = computeCostesThresholds(c1, c2);
    expect(costes.converged).toBe(true);
    expect(costes.t1).toBeGreaterThan(0);
    expect(costes.t2).toBeGreaterThan(0);
  });
});

// ═════════════════════════════════════════════════════════════════════════════
// 4. CODE EXPORT TESTS (Python scikit-image/tifffile/scipy, R, Fiji Macro, Log)
// ═════════════════════════════════════════════════════════════════════════════
describe('BlotMap & FluoroMap Reproducible Code Export', () => {
  it('generates Python (scikit-image/tifffile/scipy), R, Fiji macro (cli), and parameter log for Western blots', () => {
    const mux = createDemoMultiplexBlot();
    const blot = analyzeBlotMembrane(mux.name, mux.width, mux.height, mux.rgba, {
      assayMode: 'multiplex',
      backgroundMethod: 'rolling-ball',
      rollingBallRadius: 28,
      bitDepth: 16,
      maxVal: 65535,
      raw700: mux.raw700,
      raw800: mux.raw800,
      laneMetadata: mux.defaultLaneMetadata,
    });

    const bundle = buildBlotCodeExport({ blot, targetName: 'p-AKT (800)', houseName: 'Total Prot. (700)' });
    expect(bundle.python).toContain('import tifffile');
    expect(bundle.python).toContain('from skimage.restoration import rolling_ball');
    expect(bundle.python).toContain('stats.f_oneway');
    expect(bundle.python).toContain('ROLLING_BALL_RADIUS = 28');
    expect(bundle.r).toContain('aov(fold_change ~ group');
    expect(bundle.r).toContain('p.adjust(raw_p, method = "holm")');
    expect(bundle.cli).toContain('Subtract Background...');
    expect(bundle.cli).toContain('rolling=28');
    expect(bundle.params).toContain('Sternberg (1983)');
    expect(bundle.params).toContain('One-way ANOVA');
  });

  it('generates Python (scikit-image/tifffile/scipy), R (EBImage), Fiji macro (cli), and parameter log for FluoroMap', () => {
    const stack = createDemoFluoroStack();
    const fluoro = analyzeFluoroStack(stack, {
      zMode: 'mip',
      umPerPx: 0.22,
      segmentation: DEFAULT_SEGMENTATION_OPTIONS,
      colocMethod: 'costes',
      withinCellsOnly: true,
    });

    const bundle = buildFluoroCodeExport({
      fluoro,
      channelDisplay: DEFAULT_CHANNEL_DISPLAY,
      segmentation: DEFAULT_SEGMENTATION_OPTIONS,
      scaleUm: 20,
    });
    expect(bundle.python).toContain('import tifffile');
    expect(bundle.python).toContain('threshold_otsu');
    expect(bundle.python).toContain('watershed');
    expect(bundle.python).toContain('regionprops_table');
    expect(bundle.python).toContain('pearsonr');
    expect(bundle.python).toContain('WITHIN_CELLS_ONLY = True');
    expect(bundle.r).toContain('library(EBImage)');
    expect(bundle.r).toContain('watershed(distmap(fg)');
    expect(bundle.cli).toContain('Z Project...');
    expect(bundle.cli).toContain('Otsu dark');
    expect(bundle.cli).toContain('Coloc 2');
    expect(bundle.params).toContain('Costes (2004)');
    expect(bundle.params).toContain('Inside segmented cells only');
  });
});
