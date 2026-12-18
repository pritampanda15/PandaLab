/**
 * Full Scientific TIFF & OME-TIFF Decoder
 *  - Primary decoder via `utif2` supporting uncompressed, LZW (5), Deflate/Zlib (8 / 32946),
 *    PackBits (32773), and multi-page 8-bit / 16-bit grayscale & RGB TIFF stacks.
 *  - Preserves native 8-bit (0..255) and 16-bit (0..65535) raw pixel intensities for exact
 *    densitometry, saturation detection, and linear fluorescence quantification.
 *  - Parses OME-XML (`ImageDescription`, tag 270) via `fast-xml-parser` for channel names,
 *    `SizeZ`, `SizeC`, `SizeT`, `DimensionOrder`, and `PhysicalSizeX` (µm/px calibration),
 *    with ImageJ TIFF description and TIFF XResolution tag fallbacks.
 *  - Includes a pure-TypeScript baseline TIFF fallback decoder (`decodeBaselineTiff`).
 *  - Explicitly identifies proprietary `.czi` (Zeiss) and `.nd2` (Nikon) files and returns
 *    an honest, actionable Bio-Formats / Fiji OME-TIFF conversion notice.
 */
import * as UTIFNamespace from 'utif2';
import { XMLParser } from 'fast-xml-parser';
import * as pakoNamespace from 'pako';

// Handle both ESM namespace and CJS default interop across Vite & Vitest
const UTIF: typeof UTIFNamespace =
  typeof (UTIFNamespace as unknown as { decode?: unknown }).decode === 'function'
    ? UTIFNamespace
    : ((UTIFNamespace as unknown as { default: typeof UTIFNamespace }).default ?? UTIFNamespace);

const pako: typeof pakoNamespace = pakoNamespace;

// Ensure global pako is available if utif2's browser branch references self.pako
if (typeof globalThis !== 'undefined' && !(globalThis as Record<string, unknown>).pako) {
  (globalThis as Record<string, unknown>).pako = pako;
}

export class UnsupportedVendorFormatError extends Error {
  readonly format: 'czi' | 'nd2';
  readonly recommendation: string;

  constructor(format: 'czi' | 'nd2', filename: string) {
    const vendor = format === 'czi' ? 'Zeiss CZI (.czi)' : 'Nikon ND2 (.nd2)';
    const recommendation =
      'Convert to OME-TIFF (.ome.tif) in Fiji/ImageJ via Plugins → Bio-Formats → Bio-Formats Exporter (or File → Save As → OME-TIFF) to preserve 16-bit channels, Z-stacks, and µm/px calibration.';
    super(
      `${vendor} files ("${filename}") use a proprietary vendor binary container that cannot be decoded reliably in-browser without native Bio-Formats. ${recommendation}`,
    );
    this.name = 'UnsupportedVendorFormatError';
    this.format = format;
    this.recommendation = recommendation;
  }
}

/** Detect proprietary Zeiss .czi or Nikon .nd2 files by extension or binary signature. */
export function detectVendorContainerFormat(filename: string, buffer?: ArrayBuffer): 'czi' | 'nd2' | null {
  const lower = filename.toLowerCase();
  if (lower.endsWith('.czi')) return 'czi';
  if (lower.endsWith('.nd2')) return 'nd2';

  if (buffer && buffer.byteLength >= 10) {
    const bytes = new Uint8Array(buffer, 0, Math.min(16, buffer.byteLength));
    // Zeiss CZI magic: ASCII "ZISRAWFILE"
    const magic10 = String.fromCharCode(...bytes.slice(0, 10));
    if (magic10 === 'ZISRAWFILE') return 'czi';
    // Nikon ND2 chunk header magic: 0xDA 0xCE 0xBE 0x0A
    if (bytes[0] === 0xda && bytes[1] === 0xce && bytes[2] === 0xbe && bytes[3] === 0x0a) return 'nd2';
  }
  return null;
}

export interface OmeMetadata {
  source: 'ome-xml' | 'imagej' | 'tiff-tags' | 'none';
  sizeX?: number;
  sizeY?: number;
  sizeZ: number;
  sizeC: number;
  sizeT: number;
  dimensionOrder: string;
  physicalSizeXUm?: number;
  physicalSizeYUm?: number;
  physicalSizeZUm?: number;
  channelNames: string[];
  emissionWavelengths: (number | undefined)[];
  rawDescription?: string;
}

export interface DecodedTiffPage {
  pageIndex: number;
  width: number;
  height: number;
  bitDepth: 8 | 16;
  maxPossibleValue: number;
  samplesPerPixel: number;
  photometric: number;
  compression: number;
  /** Raw intensity planes: [gray] for grayscale, [R, G, B] for RGB/RGBA in native 0..255 or 0..65535 scale */
  channels: Float32Array[];
  /** Display-ready 8-bit RGBA */
  rgba: Uint8ClampedArray;
  imageDescription?: string;
}

export interface DecodedTiffResult {
  width: number;
  height: number;
  bitDepth: 8 | 16;
  maxPossibleValue: number;
  pages: DecodedTiffPage[];
  ome: OmeMetadata;
  decoderUsed: 'utif2' | 'baseline-fallback';
  /** Convenience 8-bit RGBA of page 0 */
  rgba: Uint8ClampedArray;
}

export interface OrganizedImageStack {
  width: number;
  height: number;
  sizeZ: number;
  sizeC: number;
  bitDepth: 8 | 16;
  maxVal: number;
  channelNames: string[];
  emissionWavelengths: (number | undefined)[];
  physicalSizeXUm?: number;
  physicalSizeYUm?: number;
  physicalSizeZUm?: number;
  /** channels[c][z] is a Float32Array(width * height) of native intensities */
  channels: Float32Array[][];
  metadataSource: OmeMetadata['source'];
  decoderUsed: 'utif2' | 'baseline-fallback' | 'canvas';
}

function unitScaleToMicrons(unit: unknown): number {
  const u = String(unit ?? 'µm')
    .trim()
    .toLowerCase();
  if (u === 'nm' || u === 'nanometer' || u === 'nanometre') return 1e-3;
  if (u === 'mm' || u === 'millimeter' || u === 'millimetre') return 1e3;
  if (u === 'cm' || u === 'centimeter' || u === 'centimetre') return 1e4;
  if (u === 'm' || u === 'meter' || u === 'metre') return 1e6;
  if (u === 'pm') return 1e-6;
  // µm, μm, Âµm (UTF-8 read as Latin-1), um, micron, microns, or default OME-XML unit
  return 1;
}

function toPosNumber(v: unknown): number | undefined {
  const n = Number(v);
  return Number.isFinite(n) && n > 0 ? n : undefined;
}

function toPosInt(v: unknown, fallback: number): number {
  const n = Math.round(Number(v));
  return Number.isFinite(n) && n >= 1 ? n : fallback;
}

/**
 * Parse OME-XML embedded in TIFF tag 270 (ImageDescription).
 * Extracts SizeX/Y/Z/C/T, DimensionOrder, PhysicalSizeX/Y/Z (converted to µm),
 * channel names, and emission wavelengths.
 */
export function parseOmeXml(description: string): OmeMetadata | null {
  if (!description || !/<(?:[a-zA-Z0-9_-]+:)?OME[\s>]/i.test(description)) return null;

  try {
    const parser = new XMLParser({
      ignoreAttributes: false,
      attributeNamePrefix: '@_',
      removeNSPrefix: true,
      parseAttributeValue: false,
      trimValues: true,
      isArray: (tagName) => ['Image', 'Channel', 'Plane', 'TiffData'].includes(tagName),
    });

    const doc = parser.parse(description) as Record<string, unknown>;
    const omeRoot = (doc.OME ?? doc.ome ?? doc) as Record<string, unknown>;
    const images = omeRoot.Image as Record<string, unknown>[] | Record<string, unknown> | undefined;
    const firstImage = Array.isArray(images) ? images[0] : images;
    const pixels = (firstImage?.Pixels ?? omeRoot.Pixels) as Record<string, unknown> | undefined;
    if (!pixels || typeof pixels !== 'object') return null;

    const sizeX = toPosNumber(pixels['@_SizeX']);
    const sizeY = toPosNumber(pixels['@_SizeY']);
    const sizeZ = toPosInt(pixels['@_SizeZ'], 1);
    const sizeC = toPosInt(pixels['@_SizeC'], 1);
    const sizeT = toPosInt(pixels['@_SizeT'], 1);
    const dimensionOrder = String(pixels['@_DimensionOrder'] ?? 'XYZCT').toUpperCase();

    const rawPhysX = toPosNumber(pixels['@_PhysicalSizeX']);
    const rawPhysY = toPosNumber(pixels['@_PhysicalSizeY']);
    const rawPhysZ = toPosNumber(pixels['@_PhysicalSizeZ']);
    const physX = rawPhysX !== undefined ? rawPhysX * unitScaleToMicrons(pixels['@_PhysicalSizeXUnit']) : undefined;
    const physY = rawPhysY !== undefined ? rawPhysY * unitScaleToMicrons(pixels['@_PhysicalSizeYUnit']) : undefined;
    const physZ = rawPhysZ !== undefined ? rawPhysZ * unitScaleToMicrons(pixels['@_PhysicalSizeZUnit']) : undefined;

    const rawChannels = pixels.Channel as Record<string, unknown>[] | Record<string, unknown> | undefined;
    const chList = Array.isArray(rawChannels) ? rawChannels : rawChannels ? [rawChannels] : [];
    const channelNames: string[] = [];
    const emissionWavelengths: (number | undefined)[] = [];

    for (let i = 0; i < Math.max(sizeC, chList.length); i++) {
      const ch = chList[i];
      const nameAttr = ch?.['@_Name'] ?? ch?.['@_Fluor'] ?? ch?.['@_ID'];
      const cleaned = nameAttr ? String(nameAttr).trim() : '';
      channelNames.push(cleaned || `Ch${i + 1}`);
      const em = toPosNumber(ch?.['@_EmissionWavelength']);
      emissionWavelengths.push(em);
    }

    return {
      source: 'ome-xml',
      sizeX,
      sizeY,
      sizeZ,
      sizeC,
      sizeT,
      dimensionOrder,
      physicalSizeXUm: physX,
      physicalSizeYUm: physY,
      physicalSizeZUm: physZ,
      channelNames,
      emissionWavelengths,
      rawDescription: description,
    };
  } catch {
    return null;
  }
}

/** Parse ImageJ / Fiji TIFF ImageDescription header (e.g. `ImageJ=1.54\nchannels=3\nslices=5\nunit=micron`). */
export function parseImageJDescription(description: string): Partial<OmeMetadata> | null {
  if (!description || !/ImageJ\s*=/i.test(description)) return null;
  const kv: Record<string, string> = {};
  for (const line of description.split(/\r?\n/)) {
    const eq = line.indexOf('=');
    if (eq > 0) {
      kv[line.slice(0, eq).trim().toLowerCase()] = line.slice(eq + 1).trim();
    }
  }
  const sizeC = toPosInt(kv.channels, 1);
  const sizeZ = toPosInt(kv.slices, 1);
  const sizeT = toPosInt(kv.frames, 1);
  const spacing = toPosNumber(kv.spacing);
  const unitScale = unitScaleToMicrons(kv.unit ?? 'µm');
  return {
    source: 'imagej',
    sizeC,
    sizeZ,
    sizeT,
    dimensionOrder: 'XYCZT', // ImageJ hyperstacks interleave C fastest, then Z, then T
    physicalSizeZUm: spacing !== undefined ? spacing * unitScale : undefined,
    rawDescription: description,
  };
}

function readRationalTag(tagVal: unknown): number | undefined {
  if (!Array.isArray(tagVal) || tagVal.length === 0) return undefined;
  const first = tagVal[0];
  if (Array.isArray(first) && first.length >= 2 && Number(first[1]) > 0) {
    return Number(first[0]) / Number(first[1]);
  }
  if (typeof first === 'number' && Number.isFinite(first) && first > 0) return first;
  return undefined;
}

/** Extract physical pixel size (µm/px) from TIFF XResolution (282) + ResolutionUnit (296) if calibrated. */
function extractPhysicalSizeFromTiffTags(ifd: UTIFNamespace.IFD, description?: string): number | undefined {
  const xRes = readRationalTag(ifd['t282']);
  if (!xRes || xRes <= 0) return undefined;

  const resUnitArr = ifd['t296'] as number[] | undefined;
  const resUnit = resUnitArr?.[0] ?? 1;
  // ImageJ stores unit=micron / unit=\u00B5m in ImageDescription with XResolution in pixels per unit
  if (description && /unit\s*=\s*(?:micron|um|µm|μm|\\u00b5m)/i.test(description)) {
    return 1 / xRes;
  }
  if (description && /unit\s*=\s*nm/i.test(description)) {
    return 1e-3 / xRes;
  }
  if (resUnit === 3) {
    // Pixels per centimeter -> µm/px = 10,000 / xRes (only meaningful for microscope calibration)
    const um = 10000 / xRes;
    return um > 0.005 && um < 50 ? um : undefined;
  }
  return undefined;
}

/**
 * Decode uncompressed 8-bit/16-bit grayscale or 24-bit/32-bit RGB Baseline TIFF natively in browser.
 * Preserved as a public export for backwards compatibility and used as fallback when `utif2` fails.
 */
export function decodeBaselineTiff(buffer: ArrayBuffer): { width: number; height: number; rgba: Uint8ClampedArray } {
  const dv = new DataView(buffer);
  if (buffer.byteLength < 8) throw new Error('TIFF buffer too small.');
  const endianTag = dv.getUint16(0, false);
  if (endianTag !== 0x4949 && endianTag !== 0x4d4d) {
    throw new Error('Not a valid baseline TIFF file.');
  }
  const le = endianTag === 0x4949;
  const magic = dv.getUint16(2, le);
  if (magic !== 42) throw new Error('Not a valid baseline TIFF file.');

  const ifdOffset = dv.getUint32(4, le);
  if (ifdOffset + 2 > buffer.byteLength) throw new Error('Invalid TIFF IFD offset.');
  const count = dv.getUint16(ifdOffset, le);

  let width = 0;
  let height = 0;
  let bitsPerSample = 8;
  let samplesPerPixel = 1;
  let compression = 1;
  let stripOffsets: number[] = [];
  let stripByteCounts: number[] = [];
  let photometric = 1;

  for (let i = 0; i < count; i++) {
    const base = ifdOffset + 2 + i * 12;
    if (base + 12 > buffer.byteLength) break;
    const tag = dv.getUint16(base, le);
    const type = dv.getUint16(base + 2, le);
    const cnt = dv.getUint32(base + 4, le);
    const valOff = base + 8;

    const readVal = () => (type === 3 ? dv.getUint16(valOff, le) : dv.getUint32(valOff, le));
    const readArray = () => {
      if (cnt === 1) return [readVal()];
      const ptr = dv.getUint32(valOff, le);
      return Array.from({ length: cnt }, (_, k) =>
        type === 3 ? dv.getUint16(ptr + k * 2, le) : dv.getUint32(ptr + k * 4, le),
      );
    };

    if (tag === 256) width = readVal();
    else if (tag === 257) height = readVal();
    else if (tag === 258) {
      bitsPerSample = cnt === 1 ? readVal() : dv.getUint16(dv.getUint32(valOff, le), le);
    } else if (tag === 259) compression = readVal();
    else if (tag === 262) photometric = readVal();
    else if (tag === 273) stripOffsets = readArray();
    else if (tag === 277) samplesPerPixel = readVal();
    else if (tag === 279) stripByteCounts = readArray();
  }

  if (compression !== 1) {
    throw new Error(`Compressed TIFF (method ${compression}) not supported by baseline fallback decoder.`);
  }
  if (!width || !height || !stripOffsets.length) {
    throw new Error('Incomplete TIFF header metadata.');
  }

  const bytesPerSample = bitsPerSample === 16 ? 2 : 1;
  const expectedBytes = width * height * samplesPerPixel * bytesPerSample;
  const rawBytes = new Uint8Array(expectedBytes);
  const srcU8 = new Uint8Array(buffer);

  if (stripOffsets.length === 1) {
    const start = stripOffsets[0];
    const len = Math.min(expectedBytes, buffer.byteLength - start);
    if (len > 0) rawBytes.set(srcU8.subarray(start, start + len), 0);
  } else {
    let cursor = 0;
    for (let s = 0; s < stripOffsets.length && cursor < expectedBytes; s++) {
      const start = stripOffsets[s];
      const countBytes = stripByteCounts[s] ?? Math.min(expectedBytes - cursor, buffer.byteLength - start);
      const len = Math.min(countBytes, expectedBytes - cursor, buffer.byteLength - start);
      if (len > 0) {
        rawBytes.set(srcU8.subarray(start, start + len), cursor);
        cursor += len;
      }
    }
  }

  const rawDv = new DataView(rawBytes.buffer);
  const rgba = new Uint8ClampedArray(width * height * 4);

  let max16 = 65535;
  if (bitsPerSample === 16) {
    let hi = 1;
    const total = width * height * samplesPerPixel;
    for (let i = 0; i < total; i += Math.max(1, Math.floor(total / 4096))) {
      const p = i * 2;
      if (p + 2 <= rawBytes.byteLength) {
        const v = rawDv.getUint16(p, le);
        if (v > hi) hi = v;
      }
    }
    max16 = hi;
  }

  for (let i = 0; i < width * height; i++) {
    const p = i * samplesPerPixel * bytesPerSample;
    if (p + samplesPerPixel * bytesPerSample > rawBytes.byteLength) break;

    const readChannel = (c: number) => {
      const off = p + c * bytesPerSample;
      if (bitsPerSample === 16) return Math.min(255, Math.round((rawDv.getUint16(off, le) / max16) * 255));
      return rawDv.getUint8(off);
    };

    if (samplesPerPixel >= 3) {
      rgba[i * 4] = readChannel(0);
      rgba[i * 4 + 1] = readChannel(1);
      rgba[i * 4 + 2] = readChannel(2);
      rgba[i * 4 + 3] = 255;
    } else {
      let g = readChannel(0);
      if (photometric === 0) g = 255 - g;
      rgba[i * 4] = g;
      rgba[i * 4 + 1] = g;
      rgba[i * 4 + 2] = g;
      rgba[i * 4 + 3] = 255;
    }
  }
  return { width, height, rgba };
}

/**
 * Fallback strip inflater for Deflate-compressed TIFFs (compression 8 or 32946)
 * in case UTIF's internal inflateRaw encounters a non-standard zlib header/footer or pako issue.
 */
function decompressDeflateIfdWithPako(buffer: ArrayBuffer, ifd: UTIFNamespace.IFD): Uint8Array | null {
  const w = (ifd['t256'] as number[] | undefined)?.[0];
  const h = (ifd['t257'] as number[] | undefined)?.[0];
  const soff = ifd['t273'] as number[] | undefined;
  const bcnt = ifd['t279'] as number[] | undefined;
  if (!w || !h || !soff || !bcnt) return null;

  const bps = (ifd['t258'] as number[] | undefined)?.[0] ?? 8;
  const spp = (ifd['t277'] as number[] | undefined)?.[0] ?? 1;
  const bpl = Math.ceil((w * bps * spp) / 8);
  const out = new Uint8Array(h * bpl);
  const src = new Uint8Array(buffer);
  const dv = new DataView(buffer);
  const isLE = dv.getUint16(0, false) === 0x4949;

  let cursor = 0;
  for (let i = 0; i < soff.length && cursor < out.length; i++) {
    const chunk = src.subarray(soff[i], soff[i] + bcnt[i]);
    let inflated: Uint8Array;
    try {
      inflated = pako.inflate(chunk);
    } catch {
      inflated = pako.inflateRaw(chunk);
    }
    const copyLen = Math.min(inflated.length, out.length - cursor);
    out.set(inflated.subarray(0, copyLen), cursor);
    cursor += copyLen;
  }

  // Convert 16-bit BE to LE to match UTIF.decodeImage convention
  if (bps === 16 && !isLE) {
    for (let y = 0; y < h; y++) {
      const rowOff = y * bpl;
      for (let x = 1; x < bpl; x += 2) {
        const tmp = out[rowOff + x];
        out[rowOff + x] = out[rowOff + x - 1];
        out[rowOff + x - 1] = tmp;
      }
    }
  }

  // Undo TIFF horizontal differencing predictor (tag 317 === 2)
  const predictor = (ifd['t317'] as number[] | undefined)?.[0] ?? 1;
  if (predictor === 2) {
    const bpp = (bps * spp) >>> 3;
    for (let y = 0; y < h; y++) {
      const rowOff = y * bpl;
      if (bps === 16) {
        for (let j = bpp; j < bpl; j += 2) {
          const cur = (out[rowOff + j + 1] << 8) | out[rowOff + j];
          const prev = (out[rowOff + j - bpp + 1] << 8) | out[rowOff + j - bpp];
          const nv = (cur + prev) & 0xffff;
          out[rowOff + j] = nv & 255;
          out[rowOff + j + 1] = (nv >>> 8) & 255;
        }
      } else {
        for (let j = bpp; j < bpl; j++) {
          out[rowOff + j] = (out[rowOff + j] + out[rowOff + j - bpp]) & 255;
        }
      }
    }
  }

  return out;
}

/** Extract native raw 8/16-bit channels and display RGBA from a decoded UTIF IFD. */
function extractPageFromIfd(ifd: UTIFNamespace.IFD, pageIndex: number): DecodedTiffPage {
  const width = ifd.width;
  const height = ifd.height;
  const n = width * height;
  const bpsTag = ifd['t258'] as number[] | undefined;
  const rawBps = bpsTag?.[0] ?? 8;
  const bitDepth: 8 | 16 = rawBps >= 16 ? 16 : 8;
  const maxPossibleValue = bitDepth === 16 ? 65535 : 255;
  const spp = (ifd['t277'] as number[] | undefined)?.[0] ?? (bpsTag ? bpsTag.length : 1);
  const photometric = (ifd['t262'] as number[] | undefined)?.[0] ?? (spp >= 3 ? 2 : 1);
  const compression = (ifd['t259'] as number[] | undefined)?.[0] ?? 1;
  const descTag = ifd['t270'] as unknown;
  let imageDescription: string | undefined;
  if (Array.isArray(descTag) && typeof descTag[0] === 'string') {
    imageDescription = descTag[0];
  } else if (ArrayBuffer.isView(descTag)) {
    const view = new Uint8Array(descTag.buffer, descTag.byteOffset, descTag.byteLength);
    imageDescription = new TextDecoder('utf-8').decode(view);
  }
  const data = ifd.data;

  // Handle standard 8-bit and 16-bit grayscale (photometric 0 or 1) and RGB/RGBA (photometric 2) directly
  // so 16-bit dynamic range and exact saturation counts are preserved without 8-bit truncation.
  if (data && (rawBps === 8 || rawBps === 16) && (photometric === 0 || photometric === 1 || photometric === 2)) {
    const bpl = Math.ceil((width * rawBps * spp) / 8);

    if (photometric === 2 && spp >= 3) {
      const chR = new Float32Array(n);
      const chG = new Float32Array(n);
      const chB = new Float32Array(n);
      const rgba = new Uint8ClampedArray(n * 4);
      let maxObserved = 1;

      if (rawBps === 16) {
        for (let y = 0; y < height; y++) {
          const rowOff = y * bpl;
          for (let x = 0; x < width; x++) {
            const o = rowOff + x * spp * 2;
            const r = data[o] | (data[o + 1] << 8);
            const g = data[o + 2] | (data[o + 3] << 8);
            const b = data[o + 4] | (data[o + 5] << 8);
            const idx = y * width + x;
            chR[idx] = r;
            chG[idx] = g;
            chB[idx] = b;
            if (r > maxObserved) maxObserved = r;
            if (g > maxObserved) maxObserved = g;
            if (b > maxObserved) maxObserved = b;
          }
        }
        // Preserve full-range scaling if near 16-bit max, otherwise auto-scale 12/14-bit camera data cleanly
        const denom = maxObserved > 4096 ? (maxObserved > 16384 ? 65535 : maxObserved) : maxObserved;
        for (let i = 0; i < n; i++) {
          rgba[i * 4] = Math.min(255, Math.round((chR[i] / denom) * 255));
          rgba[i * 4 + 1] = Math.min(255, Math.round((chG[i] / denom) * 255));
          rgba[i * 4 + 2] = Math.min(255, Math.round((chB[i] / denom) * 255));
          rgba[i * 4 + 3] = 255;
        }
      } else {
        for (let y = 0; y < height; y++) {
          const rowOff = y * bpl;
          for (let x = 0; x < width; x++) {
            const o = rowOff + x * spp;
            const idx = y * width + x;
            const r = data[o];
            const g = data[o + 1];
            const b = data[o + 2];
            chR[idx] = r;
            chG[idx] = g;
            chB[idx] = b;
            rgba[idx * 4] = r;
            rgba[idx * 4 + 1] = g;
            rgba[idx * 4 + 2] = b;
            rgba[idx * 4 + 3] = 255;
          }
        }
      }

      return {
        pageIndex,
        width,
        height,
        bitDepth,
        maxPossibleValue,
        samplesPerPixel: spp,
        photometric,
        compression,
        channels: [chR, chG, chB],
        rgba,
        imageDescription,
      };
    }

    // Single-channel grayscale (BlackIsZero or WhiteIsZero)
    const ch = new Float32Array(n);
    const rgba = new Uint8ClampedArray(n * 4);
    let maxObserved = 1;

    if (rawBps === 16) {
      for (let y = 0; y < height; y++) {
        const rowOff = y * bpl;
        for (let x = 0; x < width; x++) {
          const o = rowOff + x * spp * 2;
          let v = data[o] | (data[o + 1] << 8);
          if (photometric === 0) v = 65535 - v; // WhiteIsZero -> standard luminance
          const idx = y * width + x;
          ch[idx] = v;
          if (v > maxObserved) maxObserved = v;
        }
      }
      const denom = maxObserved > 16384 ? 65535 : Math.max(1, maxObserved);
      for (let i = 0; i < n; i++) {
        const g8 = Math.min(255, Math.round((ch[i] / denom) * 255));
        rgba[i * 4] = g8;
        rgba[i * 4 + 1] = g8;
        rgba[i * 4 + 2] = g8;
        rgba[i * 4 + 3] = 255;
      }
    } else {
      for (let y = 0; y < height; y++) {
        const rowOff = y * bpl;
        for (let x = 0; x < width; x++) {
          let v = data[rowOff + x * spp];
          if (photometric === 0) v = 255 - v;
          const idx = y * width + x;
          ch[idx] = v;
          rgba[idx * 4] = v;
          rgba[idx * 4 + 1] = v;
          rgba[idx * 4 + 2] = v;
          rgba[idx * 4 + 3] = 255;
        }
      }
    }

    return {
      pageIndex,
      width,
      height,
      bitDepth,
      maxPossibleValue,
      samplesPerPixel: spp,
      photometric,
      compression,
      channels: [ch],
      rgba,
      imageDescription,
    };
  }

  // Fallback for palette / CMYK / float32 / exotic photometric via UTIF.toRGBA8
  const u8 = UTIF.toRGBA8(ifd);
  const rgba = new Uint8ClampedArray(u8.buffer, u8.byteOffset, u8.byteLength);
  const chR = new Float32Array(n);
  const chG = new Float32Array(n);
  const chB = new Float32Array(n);
  let isGray = true;
  for (let i = 0; i < n; i++) {
    const r = rgba[i * 4];
    const g = rgba[i * 4 + 1];
    const b = rgba[i * 4 + 2];
    chR[i] = r;
    chG[i] = g;
    chB[i] = b;
    if (r !== g || g !== b) isGray = false;
  }

  return {
    pageIndex,
    width,
    height,
    bitDepth: 8,
    maxPossibleValue: 255,
    samplesPerPixel: isGray ? 1 : 3,
    photometric,
    compression,
    channels: isGray ? [chR] : [chR, chG, chB],
    rgba: new Uint8ClampedArray(rgba),
    imageDescription,
  };
}

/**
 * Full TIFF / OME-TIFF decoder via `utif2` with baseline TIFF fallback.
 * Decodes LZW, Deflate, PackBits, uncompressed, 8-bit/16-bit grayscale & RGB, and multi-page stacks.
 */
export function decodeTiffBuffer(buffer: ArrayBuffer): DecodedTiffResult {
  try {
    const ifds = UTIF.decode(buffer);
    if (!ifds || ifds.length === 0) {
      throw new Error('No TIFF IFDs decoded by utif2.');
    }

    const pages: DecodedTiffPage[] = [];
    let firstDescription: string | undefined;
    let firstIfd: UTIFNamespace.IFD | null = null;

    for (let idx = 0; idx < ifds.length; idx++) {
      const ifd = ifds[idx];
      if (!ifd['t256'] || !ifd['t257']) continue;

      const cmpr = (ifd['t259'] as number[] | undefined)?.[0] ?? 1;
      try {
        UTIF.decodeImage(buffer, ifd);
      } catch (err) {
        // Fallback for Deflate (compression 8 / 32946) using imported pako directly
        if (cmpr === 8 || cmpr === 32946) {
          const decompressed = decompressDeflateIfdWithPako(buffer, ifd);
          if (!decompressed) throw err;
          ifd.width = (ifd['t256'] as number[])[0];
          ifd.height = (ifd['t257'] as number[])[0];
          ifd.data = decompressed;
        } else {
          throw err;
        }
      }

      if (!ifd.width || !ifd.height || !ifd.data) continue;
      if (!firstIfd) firstIfd = ifd;

      const page = extractPageFromIfd(ifd, pages.length);
      if (!firstDescription && page.imageDescription) {
        firstDescription = page.imageDescription;
      }
      pages.push(page);
    }

    if (pages.length === 0) {
      throw new Error('No valid image pages found in TIFF.');
    }

    const page0 = pages[0];
    // Parse OME-XML first, then ImageJ metadata, then TIFF resolution tags
    let ome: OmeMetadata | null = firstDescription ? parseOmeXml(firstDescription) : null;

    if (!ome && firstDescription) {
      const ij = parseImageJDescription(firstDescription);
      if (ij) {
        const physX = firstIfd ? extractPhysicalSizeFromTiffTags(firstIfd, firstDescription) : undefined;
        const sizeC = ij.sizeC ?? (page0.samplesPerPixel >= 3 ? 3 : 1);
        const sizeZ = ij.sizeZ ?? Math.max(1, Math.floor(pages.length / sizeC));
        ome = {
          source: 'imagej',
          sizeX: page0.width,
          sizeY: page0.height,
          sizeZ,
          sizeC,
          sizeT: ij.sizeT ?? 1,
          dimensionOrder: ij.dimensionOrder ?? 'XYCZT',
          physicalSizeXUm: physX,
          physicalSizeYUm: physX,
          physicalSizeZUm: ij.physicalSizeZUm,
          channelNames: Array.from({ length: sizeC }, (_, c) => `Ch${c + 1}`),
          emissionWavelengths: Array.from({ length: sizeC }, () => undefined),
          rawDescription: firstDescription,
        };
      }
    }

    if (!ome) {
      const physX = firstIfd ? extractPhysicalSizeFromTiffTags(firstIfd, firstDescription) : undefined;
      const isRgb = page0.channels.length >= 3;
      const sizeC = isRgb ? 3 : 1;
      const sizeZ = pages.length;
      ome = {
        source: physX !== undefined ? 'tiff-tags' : 'none',
        sizeX: page0.width,
        sizeY: page0.height,
        sizeZ,
        sizeC,
        sizeT: 1,
        dimensionOrder: 'XYZCT',
        physicalSizeXUm: physX,
        physicalSizeYUm: physX,
        channelNames: isRgb ? ['Channel 1', 'Channel 2', 'Channel 3'] : ['Channel 1'],
        emissionWavelengths: isRgb ? [undefined, undefined, undefined] : [undefined],
        rawDescription: firstDescription,
      };
    }

    return {
      width: page0.width,
      height: page0.height,
      bitDepth: page0.bitDepth,
      maxPossibleValue: page0.maxPossibleValue,
      pages,
      ome,
      decoderUsed: 'utif2',
      rgba: page0.rgba,
    };
  } catch (utifErr) {
    // Attempt baseline fallback decoder for simple uncompressed TIFFs
    try {
      const base = decodeBaselineTiff(buffer);
      const n = base.width * base.height;
      const chR = new Float32Array(n);
      const chG = new Float32Array(n);
      const chB = new Float32Array(n);
      let isGray = true;
      for (let i = 0; i < n; i++) {
        chR[i] = base.rgba[i * 4];
        chG[i] = base.rgba[i * 4 + 1];
        chB[i] = base.rgba[i * 4 + 2];
        if (chR[i] !== chG[i] || chG[i] !== chB[i]) isGray = false;
      }
      const page: DecodedTiffPage = {
        pageIndex: 0,
        width: base.width,
        height: base.height,
        bitDepth: 8,
        maxPossibleValue: 255,
        samplesPerPixel: isGray ? 1 : 3,
        photometric: isGray ? 1 : 2,
        compression: 1,
        channels: isGray ? [chR] : [chR, chG, chB],
        rgba: base.rgba,
      };
      return {
        width: base.width,
        height: base.height,
        bitDepth: 8,
        maxPossibleValue: 255,
        pages: [page],
        ome: {
          source: 'none',
          sizeX: base.width,
          sizeY: base.height,
          sizeZ: 1,
          sizeC: isGray ? 1 : 3,
          sizeT: 1,
          dimensionOrder: 'XYZCT',
          channelNames: isGray ? ['Channel 1'] : ['Channel 1', 'Channel 2', 'Channel 3'],
          emissionWavelengths: isGray ? [undefined] : [undefined, undefined, undefined],
        },
        decoderUsed: 'baseline-fallback',
        rgba: base.rgba,
      };
    } catch {
      const detail = utifErr instanceof Error ? utifErr.message : String(utifErr);
      throw new Error(`Unable to decode TIFF file (${detail}).`);
    }
  }
}

/**
 * Organize decoded TIFF pages into a structured `[c][z]` stack using OME-XML / ImageJ metadata
 * or an explicit layout override when multi-page metadata is absent.
 */
export function organizeStackChannels(
  decoded: DecodedTiffResult,
  layoutOverride: 'auto' | 'z-stack' | 'channels' = 'auto',
): OrganizedImageStack {
  const { width, height, bitDepth, maxPossibleValue, pages, ome, decoderUsed } = decoded;
  const page0 = pages[0];

  // Case 1: Pages are RGB (3 channels per page); each page is a Z slice
  if (page0.channels.length >= 3) {
    const sizeZ = pages.length;
    const sizeC = 3;
    const channels: Float32Array[][] = [[], [], []];
    for (let z = 0; z < sizeZ; z++) {
      const p = pages[z];
      for (let c = 0; c < 3; c++) {
        channels[c].push(p.channels[c] ?? p.channels[0]);
      }
    }
    const names = [
      ome.channelNames[0] || 'Channel 1',
      ome.channelNames[1] || 'Channel 2',
      ome.channelNames[2] || 'Channel 3',
    ];
    return {
      width,
      height,
      sizeZ,
      sizeC,
      bitDepth,
      maxVal: maxPossibleValue,
      channelNames: names,
      emissionWavelengths: ome.emissionWavelengths.slice(0, 3),
      physicalSizeXUm: ome.physicalSizeXUm,
      physicalSizeYUm: ome.physicalSizeYUm,
      physicalSizeZUm: ome.physicalSizeZUm,
      channels,
      metadataSource: ome.source,
      decoderUsed,
    };
  }

  // Case 2: Single-channel grayscale pages arranged across C, Z, T
  let sizeC = ome.sizeC;
  let sizeZ = ome.sizeZ;
  const sizeT = Math.max(1, ome.sizeT);

  if (layoutOverride === 'z-stack') {
    sizeC = 1;
    sizeZ = pages.length;
  } else if (layoutOverride === 'channels') {
    sizeC = Math.min(pages.length, 4);
    sizeZ = Math.max(1, Math.floor(pages.length / sizeC));
  } else if (ome.source === 'none' || ome.source === 'tiff-tags') {
    // Heuristic for unannotated multi-page grayscale TIFFs:
    // 2 or 3 pages -> interpret as channels if user didn't pick z-stack; >3 pages -> Z-stack
    if (pages.length === 2 || pages.length === 3) {
      sizeC = pages.length;
      sizeZ = 1;
    } else {
      sizeC = 1;
      sizeZ = pages.length;
    }
  } else {
    // Respect OME-XML / ImageJ SizeC & SizeZ, clamped to available pages
    if (sizeC * sizeZ > pages.length) {
      sizeZ = Math.max(1, Math.floor(pages.length / Math.max(1, sizeC)));
      if (sizeC * sizeZ > pages.length) {
        sizeC = Math.max(1, pages.length);
        sizeZ = 1;
      }
    }
  }

  const order = ome.dimensionOrder || 'XYZCT';
  const indexFor = (c: number, z: number, t = 0): number => {
    switch (order) {
      case 'XYCZT':
        return t * (sizeZ * sizeC) + z * sizeC + c;
      case 'XYCTZ':
        return z * (sizeT * sizeC) + t * sizeC + c;
      case 'XYZTC':
        return c * (sizeT * sizeZ) + t * sizeZ + z;
      case 'XYTCZ':
        return z * (sizeC * sizeT) + c * sizeT + t;
      case 'XYTZC':
        return c * (sizeZ * sizeT) + z * sizeT + t;
      case 'XYZCT':
      default:
        return t * (sizeC * sizeZ) + c * sizeZ + z;
    }
  };

  const channels: Float32Array[][] = Array.from({ length: sizeC }, () => []);
  for (let c = 0; c < sizeC; c++) {
    for (let z = 0; z < sizeZ; z++) {
      const pIdx = indexFor(c, z, 0);
      const page = pages[pIdx] ?? pages[Math.min(pages.length - 1, z * sizeC + c)] ?? page0;
      channels[c].push(page.channels[0]);
    }
  }

  const channelNames = Array.from({ length: sizeC }, (_, c) => ome.channelNames[c] || `Ch${c + 1}`);
  const emissionWavelengths = Array.from({ length: sizeC }, (_, c) => ome.emissionWavelengths[c]);

  return {
    width,
    height,
    sizeZ,
    sizeC,
    bitDepth,
    maxVal: maxPossibleValue,
    channelNames,
    emissionWavelengths,
    physicalSizeXUm: ome.physicalSizeXUm,
    physicalSizeYUm: ome.physicalSizeYUm,
    physicalSizeZUm: ome.physicalSizeZUm,
    channels,
    metadataSource: ome.source,
    decoderUsed,
  };
}

export interface LoadedImagePayload {
  name: string;
  width: number;
  height: number;
  rgba: Uint8ClampedArray;
  bitDepth: 8 | 16;
  maxVal: number;
  tiff?: DecodedTiffResult;
  stack: OrganizedImageStack;
}

/**
 * Load any supported scientific image file (.tif/.tiff/.ome.tif/.png/.jpg) into a unified stack payload.
 * Throws `UnsupportedVendorFormatError` with honest Bio-Formats/Fiji guidance for `.czi`/`.nd2` uploads.
 */
export async function loadScientificImageFile(
  file: File,
  layoutOverride: 'auto' | 'z-stack' | 'channels' = 'auto',
): Promise<LoadedImagePayload> {
  const vendorByExt = detectVendorContainerFormat(file.name);
  if (vendorByExt) {
    throw new UnsupportedVendorFormatError(vendorByExt, file.name);
  }

  const isTiffName = /\.(ome\.)?(tif|tiff)$/i.test(file.name);
  const buf = await file.arrayBuffer();

  const vendorByMagic = detectVendorContainerFormat(file.name, buf);
  if (vendorByMagic) {
    throw new UnsupportedVendorFormatError(vendorByMagic, file.name);
  }

  // Also detect TIFF magic bytes ('II*' or 'MM*') even if extension is unusual
  let isTiffMagic = false;
  if (buf.byteLength >= 4) {
    const dv = new DataView(buf);
    const b01 = dv.getUint16(0, false);
    const magicLE = dv.getUint16(2, true);
    const magicBE = dv.getUint16(2, false);
    isTiffMagic = (b01 === 0x4949 && magicLE === 42) || (b01 === 0x4d4d && magicBE === 42);
  }

  if (isTiffName || isTiffMagic) {
    const tiff = decodeTiffBuffer(buf);
    const stack = organizeStackChannels(tiff, layoutOverride);
    return {
      name: file.name,
      width: tiff.width,
      height: tiff.height,
      rgba: tiff.rgba,
      bitDepth: tiff.bitDepth,
      maxVal: tiff.maxPossibleValue,
      tiff,
      stack,
    };
  }

  // Standard web raster image (.png, .jpg, .webp) via browser Image + Canvas
  const blob = new Blob([buf], { type: file.type || 'image/png' });
  const url = URL.createObjectURL(blob);
  try {
    const img = await new Promise<HTMLImageElement>((res, rej) => {
      const el = new Image();
      el.onload = () => res(el);
      el.onerror = () => rej(new Error(`Unable to decode "${file.name}" as an image.`));
      el.src = url;
    });
    const maxDim = 640;
    const scale = Math.min(1, maxDim / Math.max(img.width, img.height));
    const width = Math.max(32, Math.round(img.width * scale));
    const height = Math.max(32, Math.round(img.height * scale));
    const c = document.createElement('canvas');
    c.width = width;
    c.height = height;
    const ctx = c.getContext('2d');
    if (!ctx) throw new Error('Canvas 2D context unavailable.');
    ctx.drawImage(img, 0, 0, width, height);
    const rgba = ctx.getImageData(0, 0, width, height).data;
    const n = width * height;
    const chR = new Float32Array(n);
    const chG = new Float32Array(n);
    const chB = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      chR[i] = rgba[i * 4];
      chG[i] = rgba[i * 4 + 1];
      chB[i] = rgba[i * 4 + 2];
    }
    const stack: OrganizedImageStack = {
      width,
      height,
      sizeZ: 1,
      sizeC: 3,
      bitDepth: 8,
      maxVal: 255,
      channelNames: ['Channel 1', 'Channel 2', 'Channel 3'],
      emissionWavelengths: [undefined, undefined, undefined],
      channels: [[chR], [chG], [chB]],
      metadataSource: 'none',
      decoderUsed: 'canvas',
    };
    return {
      name: file.name,
      width,
      height,
      rgba,
      bitDepth: 8,
      maxVal: 255,
      stack,
    };
  } finally {
    URL.revokeObjectURL(url);
  }
}

/** Backwards-compatible wrapper loading any supported image file into 8-bit RGBA. */
export async function loadImageToRgba(file: File): Promise<{ width: number; height: number; rgba: Uint8ClampedArray }> {
  const loaded = await loadScientificImageFile(file);
  return { width: loaded.width, height: loaded.height, rgba: loaded.rgba };
}
