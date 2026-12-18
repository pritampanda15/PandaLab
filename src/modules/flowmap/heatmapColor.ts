/**
 * Scientific Color Scales for FlowMap Heatmaps & Metacluster Palettes
 * Strictly follows Nature_Figure_SKILL.md §2 & §12:
 *  - Sequential palettes (no rainbow) for expression intensities
 *  - Diverging palette centered at 0 for Z-scores
 *  - Cluster categorical palette derived strictly from config.colors
 */

import type { PaletteColors, PaletteId } from '../../lib/journalPresets';

function hexToRgb(hex: string): [number, number, number] {
  const clean = hex.replace('#', '').trim();
  const full = clean.length === 3 ? clean.split('').map((c) => c + c).join('') : clean.slice(0, 6);
  const num = parseInt(full, 16);
  if (Number.isNaN(num)) return [66, 66, 66];
  return [(num >> 16) & 255, (num >> 8) & 255, num & 255];
}

function rgbToHex(r: number, g: number, b: number): string {
  const clamp = (v: number) => Math.max(0, Math.min(255, Math.round(v)));
  return (
    '#' +
    [clamp(r), clamp(g), clamp(b)]
      .map((v) => v.toString(16).padStart(2, '0'))
      .join('')
      .toUpperCase()
  );
}

function lerpColor(a: [number, number, number], b: [number, number, number], t: number): string {
  const f = Math.max(0, Math.min(1, t));
  return rgbToHex(a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f);
}

/**
 * Perceptually clean sequential color ramp in [0, 1] for marker intensity heatmaps.
 * Adapts automatically to grayscale-pub mode.
 */
export function sequentialHeatmapColor(t: number, colors: PaletteColors, paletteId: PaletteId): string {
  const f = Math.max(0, Math.min(1, t));
  const stops: [number, number, number][] =
    paletteId === 'grayscale-pub'
      ? [
          [247, 247, 247],
          [204, 204, 204],
          [150, 150, 150],
          [92, 92, 92],
          [34, 34, 34],
        ]
      : [
          [247, 251, 253],
          [198, 224, 238],
          hexToRgb(colors.blue),
          hexToRgb(colors.teal),
          hexToRgb(colors.navy),
        ];

  const scaled = f * (stops.length - 1);
  const idx = Math.floor(scaled);
  const next = Math.min(stops.length - 1, idx + 1);
  return lerpColor(stops[idx], stops[next], scaled - idx);
}

/**
 * Diverging color ramp centered at 0 in [-1, 1] for Z-score heatmaps.
 * Blue (negative) <-> White (0) <-> Red (positive) using the active palette hues.
 */
export function divergingHeatmapColor(zNorm: number, colors: PaletteColors, paletteId: PaletteId): string {
  const v = Math.max(-1, Math.min(1, zNorm));
  if (paletteId === 'grayscale-pub') {
    const mid: [number, number, number] = [245, 245, 245];
    const lo: [number, number, number] = [130, 130, 130];
    const hi: [number, number, number] = [28, 28, 28];
    return v < 0 ? lerpColor(mid, lo, -v) : lerpColor(mid, hi, v);
  }
  const white: [number, number, number] = [252, 252, 252];
  const low = hexToRgb(colors.navy);
  const high = hexToRgb(colors.red);
  return v < 0 ? lerpColor(white, low, -v) : lerpColor(white, high, v);
}

/** High-contrast legible text color (#FFFFFF or charcoal) over a given hex cell fill */
export function contrastTextOnHex(hex: string, darkColor = '#2A2A2A'): string {
  const [r, g, b] = hexToRgb(hex);
  const lum = (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255;
  return lum < 0.52 ? '#FFFFFF' : darkColor;
}

/**
 * Derive up to 12 distinct cluster colors strictly from the active palette's categorical slots
 * (never hard-coding off-palette colors).
 */
export function buildClusterPalette(colors: PaletteColors, count: number): string[] {
  const base = [...colors.categorical];
  if (count <= base.length) return base.slice(0, count);
  const out = [...base];
  const white: [number, number, number] = [255, 255, 255];
  const dark = hexToRgb(colors.darkCharcoal);

  // Lightened and darkened deterministic variants for clusters 6..12
  for (let i = 0; out.length < count; i++) {
    const src = hexToRgb(base[i % base.length]);
    const variant = i < base.length ? lerpColor(src, dark, 0.34) : lerpColor(src, white, 0.36);
    out.push(variant);
  }
  return out;
}
