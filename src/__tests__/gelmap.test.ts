import React from 'react';
import { act } from 'react';
import { createRoot } from 'react-dom/client';
import { describe, expect, it, vi } from 'vitest';
import { deflate } from 'pako';
import { buildFigureConfig, DEFAULT_STYLE_OVERRIDES } from '../lib/journalPresets';
import { encodeRgbTiff, runNatureQCAudit, serializePublicationSvg } from '../lib/figureExporter';
import {
  analyzeGel,
  computeColumnProfile,
  createDemoDnaAgaroseGel,
  createDemoProteinSdsPageGel,
  decodeBaselineTiffFallback,
  decodeGelImageFile,
  decodeTiffBuffer,
  defaultGelOptions,
  detectLanePeaks,
  detectLanes,
  downsampleGelImageIfNeeded,
  estimateBandSize,
  evalPchipSpline,
  extractLaneProfile,
  extractSignalPlane,
  fitLadderCalibration,
  fitPchipSpline,
  formatBandSize,
  gaussianSmooth1D,
  GelImage,
  inferGelPolarity,
  LADDER_PRESETS,
  matchLadderBands,
  renderGelToDataUrl,
  rollingBallBaseline1D,
} from '../modules/gelmap/gelEngine';
import { generateGelCodeExport } from '../modules/gelmap/codegen';
import { GelMapStudio } from '../modules/gelmap/GelMapStudio';

/** Helper: construct a minimal valid 16-bit grayscale TIFF (LE or BE, uncompressed or Deflate compressed) */
function make16BitGrayTiff(
  width: number,
  height: number,
  pixels: Uint16Array,
  opts: { littleEndian?: boolean; compression?: 1 | 8; photometric?: 0 | 1 } = {},
): ArrayBuffer {
  const le = opts.littleEndian ?? true;
  const comp = opts.compression ?? 1;
  const photo = opts.photometric ?? 1;

  const rawBytes = new Uint8Array(width * height * 2);
  const rawDv = new DataView(rawBytes.buffer);
  for (let i = 0; i < pixels.length; i++) {
    rawDv.setUint16(i * 2, pixels[i], le);
  }
  const stripData = comp === 8 ? deflate(rawBytes) : rawBytes;

  const entries: { tag: number; type: number; count: number; value: number }[] = [
    { tag: 256, type: 4, count: 1, value: width },
    { tag: 257, type: 4, count: 1, value: height },
    { tag: 258, type: 3, count: 1, value: 16 },
    { tag: 259, type: 3, count: 1, value: comp },
    { tag: 262, type: 3, count: 1, value: photo },
    { tag: 273, type: 4, count: 1, value: 0 }, // filled after layout
    { tag: 277, type: 3, count: 1, value: 1 },
    { tag: 278, type: 4, count: 1, value: height },
    { tag: 279, type: 4, count: 1, value: stripData.length },
  ];

  const headerSize = 8;
  const ifdSize = 2 + entries.length * 12 + 4;
  const pixelOffset = headerSize + ifdSize;
  entries[5].value = pixelOffset;

  const buf = new ArrayBuffer(pixelOffset + stripData.length);
  const u8 = new Uint8Array(buf);
  const dv = new DataView(buf);

  // Byte order header
  if (le) {
    u8[0] = 0x49;
    u8[1] = 0x49;
  } else {
    u8[0] = 0x4d;
    u8[1] = 0x4d;
  }
  dv.setUint16(2, 42, le);
  dv.setUint32(4, headerSize, le);
  dv.setUint16(headerSize, entries.length, le);

  entries.forEach((e, idx) => {
    const off = headerSize + 2 + idx * 12;
    dv.setUint16(off, e.tag, le);
    dv.setUint16(off + 2, e.type, le);
    dv.setUint32(off + 4, e.count, le);
    if (e.type === 3) {
      dv.setUint16(off + 8, e.value, le);
    } else {
      dv.setUint32(off + 8, e.value, le);
    }
  });
  dv.setUint32(headerSize + 2 + entries.length * 12, 0, le);
  u8.set(stripData, pixelOffset);
  return buf;
}

/** Helper: construct a minimal valid 16-bit RGB TIFF (LE, uncompressed) */
function make16BitRgbTiff(width: number, height: number, rgb16: Uint16Array): ArrayBuffer {
  const pixelBytes = new Uint8Array(width * height * 6);
  const pdv = new DataView(pixelBytes.buffer);
  for (let i = 0; i < rgb16.length; i++) pdv.setUint16(i * 2, rgb16[i], true);

  const entries: { tag: number; type: number; count: number; value: number }[] = [
    { tag: 256, type: 4, count: 1, value: width },
    { tag: 257, type: 4, count: 1, value: height },
    { tag: 258, type: 3, count: 3, value: 0 }, // points to [16, 16, 16]
    { tag: 259, type: 3, count: 1, value: 1 },
    { tag: 262, type: 3, count: 1, value: 2 }, // RGB
    { tag: 273, type: 4, count: 1, value: 0 },
    { tag: 277, type: 3, count: 1, value: 3 },
    { tag: 278, type: 4, count: 1, value: height },
    { tag: 279, type: 4, count: 1, value: pixelBytes.length },
  ];

  const headerSize = 8;
  const ifdSize = 2 + entries.length * 12 + 4;
  const bpsOffset = headerSize + ifdSize;
  const pixelOffset = bpsOffset + 6;
  entries[2].value = bpsOffset;
  entries[5].value = pixelOffset;

  const buf = new ArrayBuffer(pixelOffset + pixelBytes.length);
  const u8 = new Uint8Array(buf);
  const dv = new DataView(buf);
  u8[0] = 0x49;
  u8[1] = 0x49;
  dv.setUint16(2, 42, true);
  dv.setUint32(4, headerSize, true);
  dv.setUint16(headerSize, entries.length, true);
  entries.forEach((e, idx) => {
    const off = headerSize + 2 + idx * 12;
    dv.setUint16(off, e.tag, true);
    dv.setUint16(off + 2, e.type, true);
    dv.setUint32(off + 4, e.count, true);
    if (e.type === 3 && e.count === 1) dv.setUint16(off + 8, e.value, true);
    else dv.setUint32(off + 8, e.value, true);
  });
  dv.setUint32(headerSize + 2 + entries.length * 12, 0, true);
  dv.setUint16(bpsOffset, 16, true);
  dv.setUint16(bpsOffset + 2, 16, true);
  dv.setUint16(bpsOffset + 4, 16, true);
  u8.set(pixelBytes, pixelOffset);
  return buf;
}

describe('GelMap Built-in Ladders & Formatting', () => {
  it('stores exact published band sizes for all 5 standard DNA and protein ladders', () => {
    expect(LADDER_PRESETS['neb-1kb'].bands.map((b) => b.size)).toEqual([
      10000, 8000, 6000, 5000, 4000, 3000, 2000, 1500, 1000, 500,
    ]);
    expect(LADDER_PRESETS['neb-1kb-plus'].bands.map((b) => b.size)).toEqual([
      10000, 8000, 6000, 5000, 4000, 3000, 2000, 1500, 1200, 1000, 900, 800, 700, 600, 500, 400, 300, 200, 100,
    ]);
    expect(LADDER_PRESETS['neb-100bp'].bands.map((b) => b.size)).toEqual([
      1517, 1200, 1000, 900, 800, 700, 600, 500, 400, 300, 200, 100,
    ]);
    expect(LADDER_PRESETS['thermo-generuler-1kb'].bands.map((b) => b.size)).toEqual([
      10000, 8000, 6000, 5000, 4000, 3500, 3000, 2500, 2000, 1500, 1000, 750, 500, 250,
    ]);
    expect(LADDER_PRESETS['biorad-dual-color'].bands.map((b) => b.size)).toEqual([
      250, 150, 100, 75, 50, 37, 25, 20, 15, 10,
    ]);
    expect(LADDER_PRESETS['neb-1kb-plus'].massCalibrated).toBe(true);
    expect(LADDER_PRESETS['biorad-dual-color'].massCalibrated).toBe(false);
  });

  it('formats bp/kb and kDa sizes cleanly', () => {
    expect(formatBandSize(5280, 'bp')).toBe('5.28 kb');
    expect(formatBandSize(450, 'bp')).toBe('450 bp');
    expect(formatBandSize(48.3, 'kDa')).toBe('48.3 kDa');
    expect(formatBandSize(150, 'kDa')).toBe('150 kDa');
  });
});

describe('GelMap TIFF Decoding (utif2 8-bit/16-bit/compressed + fallback)', () => {
  it('decodes uncompressed RGB 8-bit TIFF via utif2', () => {
    const rgba = new Uint8ClampedArray([
      255, 0, 0, 255, 0, 255, 0, 255,
      0, 0, 255, 255, 20, 20, 20, 255,
    ]);
    const tiffBytes = encodeRgbTiff(2, 2, rgba, 300);
    const decoded = decodeTiffBuffer(tiffBytes.buffer as ArrayBuffer, 'rgb_test.tif');
    expect(decoded.width).toBe(2);
    expect(decoded.height).toBe(2);
    expect(decoded.bitDepth).toBe(8);
    expect(decoded.maxValue).toBe(255);
    expect(decoded.isSimulatedDemo).toBe(false);
    expect(decoded.luminance[0]).toBeCloseTo(0.2126 * 255, 0);
    expect(decoded.luminance[3]).toBeCloseTo(20, 0);
    expect(decoded.rawSaturatedHighCount).toBe(3); // R=255, G=255, B=255
  });

  it('decodes 16-bit grayscale TIFF (LE, BE, and Deflate compressed) preserving full 16-bit dynamic range and saturation', () => {
    const pixels = new Uint16Array([
      1200, 15000, 42000, 65535,
      2500, 32768, 50000, 65535,
    ]);

    // 1. Little-Endian uncompressed 16-bit
    const bufLe = make16BitGrayTiff(4, 2, pixels, { littleEndian: true, compression: 1 });
    const imgLe = decodeTiffBuffer(bufLe, 'chemidoc_le16.tif');
    expect(imgLe.width).toBe(4);
    expect(imgLe.height).toBe(2);
    expect(imgLe.bitDepth).toBe(16);
    expect(imgLe.maxValue).toBe(65535);
    expect(imgLe.luminance[0]).toBe(1200);
    expect(imgLe.luminance[2]).toBe(42000);
    expect(imgLe.luminance[3]).toBe(65535);
    expect(imgLe.rawSaturatedHighCount).toBe(2);

    // 2. Big-Endian uncompressed 16-bit
    const bufBe = make16BitGrayTiff(4, 2, pixels, { littleEndian: false, compression: 1 });
    const imgBe = decodeTiffBuffer(bufBe, 'chemidoc_be16.tif');
    expect(imgBe.bitDepth).toBe(16);
    expect(imgBe.luminance[1]).toBe(15000);
    expect(imgBe.luminance[5]).toBe(32768);
    expect(imgBe.rawSaturatedHighCount).toBe(2);

    // 3. Deflate-compressed 16-bit TIFF (requires utif2 + pako decompression!)
    const bufDeflate = make16BitGrayTiff(4, 2, pixels, { littleEndian: true, compression: 8 });
    const imgDeflate = decodeTiffBuffer(bufDeflate, 'chemidoc_deflate16.tif');
    expect(imgDeflate.bitDepth).toBe(16);
    expect(imgDeflate.luminance[0]).toBe(1200);
    expect(imgDeflate.luminance[5]).toBe(32768);
    expect(imgDeflate.rawSaturatedHighCount).toBe(2);

    // 4. Pure-TS baseline fallback decoder on WhiteIsZero 16-bit BE TIFF
    const bufW0 = make16BitGrayTiff(4, 2, pixels, { littleEndian: false, compression: 1, photometric: 0 });
    const imgFallback = decodeBaselineTiffFallback(bufW0, 'fallback_w0.tif');
    expect(imgFallback.bitDepth).toBe(16);
    expect(imgFallback.luminance[0]).toBe(65535 - 1200);
    expect(imgFallback.luminance[3]).toBe(0);

    // 5. 16-bit RGB TIFF preserving 16-bit luminance & channel saturation
    const rgb16 = new Uint16Array([
      65535, 0, 0,
      0, 32768, 0,
    ]);
    const bufRgb16 = make16BitRgbTiff(2, 1, rgb16);
    const imgRgb16 = decodeTiffBuffer(bufRgb16, 'chemidoc_rgb16.tif');
    expect(imgRgb16.bitDepth).toBe(16);
    expect(imgRgb16.luminance[0]).toBeCloseTo(0.2126 * 65535, 0);
    expect(imgRgb16.luminance[1]).toBeCloseTo(0.7152 * 32768, 0);
    expect(imgRgb16.rawSaturatedHighCount).toBe(1);
  });

  it('downsamples oversized gel images while preserving raw saturation counts', () => {
    const w = 1400;
    const h = 400;
    const lum = new Float32Array(w * h).fill(100);
    const rgba = new Uint8ClampedArray(w * h * 4).fill(100);
    const img: GelImage = {
      id: 'big',
      name: 'big.tif',
      width: w,
      height: h,
      bitDepth: 8,
      maxValue: 255,
      luminance: lum,
      rgba,
      defaultPolarity: 'light-on-dark',
      defaultLadderId: 'neb-1kb',
      isSimulatedDemo: false,
      sourceNote: 'big',
      rawSaturatedHighCount: 42,
      rawSaturatedLowCount: 0,
      rawTotalPixels: w * h,
    };
    const resized = downsampleGelImageIfNeeded(img, 700);
    expect(resized.width).toBe(700);
    expect(resized.height).toBe(200);
    expect(resized.rawSaturatedHighCount).toBe(42);
  });
});

describe('GelMap Signal Processing, Baseline & Peak Detection', () => {
  it('inverts polarity cleanly and infers dark-on-light vs light-on-dark', () => {
    const dna = createDemoDnaAgaroseGel();
    const prot = createDemoProteinSdsPageGel();
    expect(inferGelPolarity(dna.luminance, dna.maxValue)).toBe('light-on-dark');
    expect(inferGelPolarity(prot.luminance, prot.maxValue)).toBe('dark-on-light');

    const sigLight = extractSignalPlane(prot, 'light-on-dark');
    const sigDark = extractSignalPlane(prot, 'dark-on-light');
    expect(sigLight[0] + sigDark[0]).toBeCloseTo(prot.maxValue, 1);
  });

  it('removes linear illumination ramps while preserving sharp Gaussian peaks via 1D rolling-ball opening', () => {
    const n = 200;
    const profile = new Float32Array(n);
    for (let y = 0; y < n; y++) {
      const ramp = 500 + 3.5 * y;
      const peak1 = 4000 * Math.exp(-0.5 * ((y - 60) / 2.2) ** 2);
      const peak2 = 2500 * Math.exp(-0.5 * ((y - 135) / 2.5) ** 2);
      profile[y] = ramp + peak1 + peak2;
    }
    const base = rollingBallBaseline1D(profile, 18);
    const corr = new Float32Array(n);
    for (let y = 0; y < n; y++) corr[y] = Math.max(0, profile[y] - base[y]);

    // Away from peaks, linear ramp should be removed with near-zero residual
    expect(Math.abs(corr[25])).toBeLessThan(25);
    expect(Math.abs(corr[100])).toBeLessThan(25);
    expect(Math.abs(corr[170])).toBeLessThan(25);

    // Peak heights should be preserved accurately
    expect(corr[60]).toBeGreaterThan(3900);
    expect(corr[135]).toBeGreaterThan(2400);

    // Smooth check
    const sm = gaussianSmooth1D(corr, 1.0);
    expect(sm[60]).toBeGreaterThan(3400);
  });

  it('localizes synthetic peaks with sub-pixel precision and supports sensitivity & manual add/remove edits', () => {
    const n = 220;
    const corr = new Float32Array(n);
    for (let y = 0; y < n; y++) {
      corr[y] =
        1000 * Math.exp(-0.5 * ((y - 55.35) / 2.1) ** 2) +
        95 * Math.exp(-0.5 * ((y - 110.2) / 2.1) ** 2) + // faint 9.5% peak
        850 * Math.exp(-0.5 * ((y - 165.7) / 2.1) ** 2);
    }

    // High sensitivity finds all 3 peaks with sub-pixel precision
    const pHigh = detectLanePeaks(corr, 10, 205, 0.85, 6);
    expect(pHigh.length).toBe(3);
    expect(pHigh[0].yPeak).toBeCloseTo(55.35, 1);
    expect(pHigh[1].yPeak).toBeCloseTo(110.2, 1);
    expect(pHigh[2].yPeak).toBeCloseTo(165.7, 1);

    // Low sensitivity rejects the faint 9.5% peak
    const pLow = detectLanePeaks(corr, 10, 205, 0.2, 6);
    expect(pLow.length).toBe(2);

    // Manual removal removes peak at 165, manual addition adds peak at 140
    const pCurated = detectLanePeaks(corr, 10, 205, 0.85, 6, [140], [166]);
    expect(pCurated.some((p) => Math.abs(p.yIdx - 166) <= 4)).toBe(false);
    expect(pCurated.some((p) => p.isManual && Math.abs(p.yIdx - 140) <= 3)).toBe(true);
  });
});

describe('GelMap Semi-Log PCHIP Spline, Ladder Matching & Calibration', () => {
  it('interpolates knots exactly and remains strictly monotonic without overshoot', () => {
    const xs = [40, 80, 120, 200, 320];
    const ys = [4.0, 3.7, 3.48, 3.0, 2.0]; // log10(10k, 5k, 3k, 1k, 100)
    const sp = fitPchipSpline(xs, ys)!;
    expect(sp).not.toBeNull();

    // Exact interpolation at every knot
    xs.forEach((x, i) => {
      expect(evalPchipSpline(sp, x)).toBeCloseTo(ys[i], 8);
    });

    // Strictly decreasing everywhere across interior and extrapolation
    let prev = evalPchipSpline(sp, 20);
    for (let x = 25; x <= 360; x += 5) {
      const cur = evalPchipSpline(sp, x);
      expect(cur).toBeLessThan(prev);
      prev = cur;
    }
  });

  it('matches ladder bands accurately for exact counts, missing bands, and extra noise peaks', () => {
    const ladder = LADDER_PRESETS['neb-1kb']; // 10 bands: 10000..500 bp
    const trueY = ladder.bands.map((b) => 50 + ((4.0 - Math.log10(b.size)) / (4.0 - Math.log10(500))) * 300);

    // Exact count (10 peaks)
    const exactMatch = matchLadderBands(
      trueY.map((y) => ({ yPeak: y, volume: 1000, isSaturated: false })),
      ladder,
    );
    expect(exactMatch.length).toBe(10);
    expect(exactMatch[0]).toEqual({ peakIdx: 0, specIdx: 0 });
    expect(exactMatch[9]).toEqual({ peakIdx: 9, specIdx: 9 });

    // Missing internal band (drop index 4 = 4000 bp -> 9 peaks)
    const missing = trueY.filter((_, i) => i !== 4).map((y) => ({ yPeak: y, volume: 1000, isSaturated: false }));
    const missingMatch = matchLadderBands(missing, ladder);
    expect(missingMatch.length).toBe(9);
    expect(missingMatch.map((m) => m.specIdx)).toEqual([0, 1, 2, 3, 5, 6, 7, 8, 9]);

    // Extra spurious faint top artifact before 10 kb -> 11 peaks
    const withArtifact = [
      { yPeak: 18, volume: 120, isSaturated: false },
      ...trueY.map((y) => ({ yPeak: y, volume: 1000, isSaturated: false })),
    ];
    const extraMatch = matchLadderBands(withArtifact, ladder);
    expect(extraMatch.length).toBe(10);
    expect(extraMatch[0]).toEqual({ peakIdx: 1, specIdx: 0 });
    expect(extraMatch[9]).toEqual({ peakIdx: 10, specIdx: 9 });
  });

  it('flags extrapolated sample bands above and below calibrated ladder bounds', () => {
    const ladder = LADDER_PRESETS['biorad-dual-color'];
    const yTop = 50;
    const yBot = 350;
    const fakeLadderBands = ladder.bands.map((b, i) => {
      const y = yTop + ((Math.log10(250) - Math.log10(b.size)) / (Math.log10(250) - Math.log10(10))) * (yBot - yTop);
      return {
        id: `L0_B${i}`,
        laneIndex: 0,
        bandIndex: i,
        yPeak: y,
        yPeakIdx: Math.round(y),
        yStart: Math.round(y - 3),
        yEnd: Math.round(y + 3),
        rf: (y - 30) / 360,
        peakIntensity: 1000,
        prominence: 900,
        fwhmPx: 4,
        volume: b.massNg * 50,
        laneVolumePct: 10,
        estimatedMassNg: b.massNg,
        sizeSpline: b.size,
        sizeLogLinear: b.size,
        sizeActive: b.size,
        extrapolated: false,
        extrapolationDirection: null,
        matchedLadderSize: b.size,
        matchedLadderLabel: b.label,
        matchedLadderRef: Boolean(b.isReference),
        isSaturated: false,
        saturatedPixels: 0,
        isManual: false,
      };
    });

    const cal = fitLadderCalibration(
      {
        index: 0,
        name: 'Ladder',
        xStart: 10,
        xEnd: 40,
        isLadder: true,
        rawProfile: new Float32Array(400),
        baseline: new Float32Array(400),
        correctedProfile: new Float32Array(400),
        bands: fakeLadderBands,
        totalBandVolume: 100000,
        saturatedPixels: 0,
      },
      ladder,
      ladder.defaultLoadUg,
      30,
      390,
    );

    expect(cal.isValid).toBe(true);
    expect(cal.linearRf!.r2).toBeCloseTo(1.0, 5);
    expect(cal.ngPerVolume).toBeCloseTo(1 / 50, 5);

    const mid = estimateBandSize(200, cal);
    expect(mid.extrapolated).toBe(false);
    expect(mid.sizeSpline).toBeCloseTo(50, 0);

    const above = estimateBandSize(35, cal);
    expect(above.extrapolated).toBe(true);
    expect(above.extrapolationDirection).toBe('above');
    expect(above.sizeSpline).toBeGreaterThan(250);

    const below = estimateBandSize(375, cal);
    expect(below.extrapolated).toBe(true);
    expect(below.extrapolationDirection).toBe('below');
    expect(below.sizeSpline).toBeLessThan(10);
  });
});

describe('GelMap End-to-End Pipeline on Simulated Demo Gels & Saturation QC', () => {
  it('analyzes the preloaded DNA Agarose demo (NEB 1 kb Plus + 5 digest/PCR lanes) with accurate sizing, mass & extrapolation', () => {
    const gel = createDemoDnaAgaroseGel();
    expect(gel.isSimulatedDemo).toBe(true);
    expect(gel.bitDepth).toBe(16);

    const opts = defaultGelOptions(gel);
    const res = analyzeGel(gel, opts);

    // Auto lane detection finds all 6 lanes cleanly
    expect(res.lanes.length).toBe(6);
    expect(res.columnProfile.length).toBe(gel.width);

    // Manual lane count override also works cleanly
    const sig = extractSignalPlane(gel, opts.polarity);
    const colProf = computeColumnProfile(sig, gel.width, gel.height, res.yRoiStart, res.yRoiEnd);
    expect(colProf.length).toBe(gel.width);
    const manualLanes = detectLanes(sig, gel.width, gel.height, res.yRoiStart, res.yRoiEnd, 4);
    expect(manualLanes.lanes.length).toBe(4);
    const laneProf = extractLaneProfile(sig, gel.width, gel.height, res.lanes[0].xStart, res.lanes[0].xEnd);
    expect(laneProf.length).toBe(gel.height);

    // NEB 1 kb Plus ladder calibration (all 19 bands matched, high OLS R^2)
    expect(res.calibration.isValid).toBe(true);
    expect(res.calibration.matched.length).toBe(19);
    expect(res.calibration.linearRf!.r2).toBeGreaterThan(0.985);
    expect(res.saturation.hasSaturation).toBe(false);

    // Lane 2: Linearized pET28a (5369 bp)
    expect(res.lanes[1].bands.length).toBe(1);
    expect(res.lanes[1].bands[0].sizeSpline).toBeGreaterThan(5150);
    expect(res.lanes[1].bands[0].sizeSpline).toBeLessThan(5600);
    expect(res.lanes[1].bands[0].laneVolumePct).toBeCloseTo(100, 1);
    expect(res.lanes[1].bands[0].estimatedMassNg).toBeGreaterThan(100);
    expect(res.lanes[1].bands[0].estimatedMassNg).toBeLessThan(200);

    // Lane 3: EcoRI/XhoI double digest (5280 bp + 1420 bp)
    expect(res.lanes[2].bands.length).toBe(2);
    expect(res.lanes[2].bands[0].sizeSpline).toBeGreaterThan(5050);
    expect(res.lanes[2].bands[0].sizeSpline).toBeLessThan(5500);
    expect(res.lanes[2].bands[1].sizeSpline).toBeGreaterThan(1350);
    expect(res.lanes[2].bands[1].sizeSpline).toBeLessThan(1490);
    const pctSum = res.lanes[2].bands.reduce((a, b) => a + b.laneVolumePct, 0);
    expect(pctSum).toBeCloseTo(100, 1);

    // Lane 4: PCR Target (1450 bp) + 78 bp primer dimer flagged as extrapolated below 100 bp!
    expect(res.lanes[3].bands.length).toBe(2);
    expect(res.lanes[3].bands[0].sizeSpline).toBeGreaterThan(1380);
    expect(res.lanes[3].bands[0].sizeSpline).toBeLessThan(1520);
    expect(res.lanes[3].bands[0].extrapolated).toBe(false);
    expect(res.lanes[3].bands[1].extrapolated).toBe(true);
    expect(res.lanes[3].bands[1].extrapolationDirection).toBe('below');
    expect(res.lanes[3].bands[1].sizeSpline).toBeLessThan(100);
    expect(res.extrapolatedBandCount).toBeGreaterThanOrEqual(1);
  });

  it('analyzes the preloaded Protein SDS-PAGE demo (Bio-Rad Dual Color + 5 purification lanes) accurately', () => {
    const gel = createDemoProteinSdsPageGel();
    expect(gel.isSimulatedDemo).toBe(true);
    expect(gel.defaultPolarity).toBe('dark-on-light');

    const res = analyzeGel(gel, defaultGelOptions(gel));
    expect(res.lanes.length).toBe(6);
    expect(res.calibration.isValid).toBe(true);
    expect(res.calibration.matched.length).toBe(10);
    expect(res.calibration.linearRf!.r2).toBeGreaterThan(0.985);
    expect(res.saturation.hasSaturation).toBe(false);

    // Lane 5: IMAC Elution (minor 96 kDa dimer + dominant 48 kDa target > 80% purity)
    const imacBands = res.lanes[4].bands;
    expect(imacBands.length).toBe(2);
    expect(imacBands[0].sizeSpline).toBeGreaterThan(90);
    expect(imacBands[0].sizeSpline).toBeLessThan(104);
    expect(imacBands[1].sizeSpline).toBeGreaterThan(45.5);
    expect(imacBands[1].sizeSpline).toBeLessThan(50.5);
    expect(imacBands[1].laneVolumePct).toBeGreaterThan(80);

    // Lane 6: SEC Pure (single 48 kDa target band at ~100% relative purity)
    const secBands = res.lanes[5].bands;
    expect(secBands.length).toBe(1);
    expect(secBands[0].sizeSpline).toBeGreaterThan(45.5);
    expect(secBands[0].sizeSpline).toBeLessThan(50.5);
    expect(secBands[0].laneVolumePct).toBeCloseTo(100, 1);
  });

  it('detects pixel saturation inside bands and warns in SaturationReport', () => {
    const gel = createDemoDnaAgaroseGel();
    const resClean = analyzeGel(gel, defaultGelOptions(gel));
    expect(resClean.saturation.hasSaturation).toBe(false);

    // Inject clipped pixels (65535) directly at the peak of Lane 2's band
    const band = resClean.lanes[1].bands[0];
    const xMid = Math.round((resClean.lanes[1].xStart + resClean.lanes[1].xEnd) / 2);
    const satLum = new Float32Array(gel.luminance);
    for (let dy = -1; dy <= 1; dy++) {
      for (let dx = -3; dx <= 3; dx++) {
        satLum[(band.yPeakIdx + dy) * gel.width + (xMid + dx)] = 65535;
      }
    }
    const satGel: GelImage = { ...gel, luminance: satLum, rawSaturatedHighCount: 21 };
    const resSat = analyzeGel(satGel, defaultGelOptions(satGel));
    expect(resSat.saturation.hasSaturation).toBe(true);
    expect(resSat.saturation.laneSaturatedPixels).toBeGreaterThanOrEqual(21);
    expect(resSat.saturation.saturatedBandCount).toBeGreaterThanOrEqual(1);
    expect(resSat.lanes[1].bands[0].isSaturated).toBe(true);
  });
});

describe('GelMap Reproducible Code Export (Python, R, ImageJ macro, Parameter Log)', () => {
  it('generates complete Python (scikit-image/find_peaks), R, ImageJ macro (cli), and SI parameter log', () => {
    const gel = createDemoDnaAgaroseGel();
    const res = analyzeGel(gel, defaultGelOptions(gel));
    const bundle = generateGelCodeExport(res);

    expect(bundle.python).toContain('from skimage import io');
    expect(bundle.python).toContain('from scipy.signal import find_peaks');
    expect(bundle.python).toContain('PchipInterpolator');
    expect(bundle.python).toContain('linregress');
    expect(bundle.python).toContain('10000, 8000, 6000');

    expect(bundle.r).toContain('monoH.FC');
    expect(bundle.r).toContain('lm(log_size ~ y');
    expect(bundle.r).toContain('rolling_ball_1d');

    expect(bundle.cli).toContain('Subtract Background...');
    expect(bundle.cli).toContain('Select First Lane');
    expect(bundle.cli).toContain('Plot Lanes');
    expect(bundle.cli).toContain('fiji --headless');

    expect(bundle.params).toContain('NEB 1 kb Plus DNA Ladder');
    expect(bundle.params).toContain('Simulated demo:      YES');
    expect(bundle.params).toContain('Saturation check:');
  });
});

describe('GelMap Options, File API & Publication SVG QC Audit', () => {
  it('supports decodeGelImageFile on TIFF File objects, custom lane bounds, log-linear mode, and linear ladder load scaling', async () => {
    const getCtxSpy = vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(null);
    try {
      const pixels = new Uint16Array([1000, 20000, 40000, 60000]);
      const buf = make16BitGrayTiff(2, 2, pixels, { littleEndian: true, compression: 8 });
      const file = new File([buf], 'gel_upload.tif', { type: 'image/tiff' });
      const decoded = await decodeGelImageFile(file);
      expect(decoded.bitDepth).toBe(16);
      expect(decoded.luminance[3]).toBe(60000);
      expect(typeof renderGelToDataUrl(decoded)).toBe('string');

      const gel = createDemoDnaAgaroseGel();
      const baseOpts = defaultGelOptions(gel);
      const res1x = analyzeGel(gel, { ...baseOpts, calibrationModel: 'log-linear', ladderLoadUg: 1.0 });
      const res2x = analyzeGel(gel, {
        ...baseOpts,
        calibrationModel: 'log-linear',
        ladderLoadUg: 2.0,
        customLanes: res1x.lanes.map((l) => ({ index: l.index, xStart: l.xStart, xEnd: l.xEnd })),
      });

      // Active size equals log-linear size in log-linear mode
      expect(res1x.lanes[1].bands[0].sizeActive).toBeCloseTo(res1x.lanes[1].bands[0].sizeLogLinear, 5);
      // Doubling ladder load doubles calibrated sample mass estimates linearly
      expect(res2x.lanes[1].bands[0].estimatedMassNg).toBeCloseTo(res1x.lanes[1].bands[0].estimatedMassNg * 2, 2);
    } finally {
      getCtxSpy.mockRestore();
    }
  });

  it('renders GelMapStudio SVG passing 6/6 Nature/Cell/Science QC checks, honoring heightScale, and stripping data-ui handles', async () => {
    (globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
    const getCtxSpy = vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(null);
    try {
      const presets = [
        buildFigureConfig({ ...DEFAULT_STYLE_OVERRIDES, journalId: 'nature', column: 'double', heightScale: 1.0 }),
        buildFigureConfig({ ...DEFAULT_STYLE_OVERRIDES, journalId: 'nature', column: 'double', heightScale: 1.35 }),
        buildFigureConfig({ ...DEFAULT_STYLE_OVERRIDES, journalId: 'cell', column: 'double', heightScale: 1.0 }),
        buildFigureConfig({ ...DEFAULT_STYLE_OVERRIDES, journalId: 'science', column: 'single', heightScale: 1.0 }),
      ];

      const heights: number[] = [];
      for (const cfg of presets) {
        const container = document.createElement('div');
        document.body.appendChild(container);
        const root = createRoot(container);
        await act(async () => {
          root.render(
            React.createElement(GelMapStudio, {
              config: cfg,
              styleState: {
                ...DEFAULT_STYLE_OVERRIDES,
                journalId: cfg.journal.id,
                column: cfg.column,
                heightScale: cfg.heightScale,
              },
              onUpdateStyle: () => {},
            }),
          );
        });

        const figSvg = Array.from(container.querySelectorAll('svg')).find(
          (s) => s.querySelectorAll('[data-panel-label="true"]').length === 4,
        ) as SVGSVGElement | undefined;
        expect(figSvg).toBeDefined();

        // Verify interactive lane handles exist in live DOM with data-ui="true"
        expect(figSvg!.querySelectorAll('[data-ui="true"]').length).toBeGreaterThan(0);

        // Verify serialized publication SVG strips every data-ui="true" element
        const serialized = serializePublicationSvg(figSvg!, cfg);
        expect(serialized.svgText).not.toContain('data-ui="true"');
        heights.push(serialized.heightPt);

        // Verify 6/6 journal QC compliance (font >= 5 pt, panel labels a-d/A-D, physical dimensions, flat vectors)
        const qc = runNatureQCAudit(figSvg!, cfg);
        expect(qc.passedAll, `QC failed for ${cfg.journal.id}/${cfg.column}: ${JSON.stringify(qc.items)}`).toBe(true);
        expect(qc.score).toBe('6/6');

        await act(async () => {
          root.unmount();
        });
        container.remove();
      }

      // Confirm config.heightScale increases SVG height proportionally
      expect(heights[1]).toBeGreaterThan(heights[0] * 1.15);
    } finally {
      getCtxSpy.mockRestore();
    }
  });
});
