/**
 * BlotMap & FluoroMap Engine — Unified Barrel Exports
 *  - `tiffDecoder.ts`: Full utif2 TIFF/OME-TIFF decoder (LZW/Deflate/PackBits, 8/16-bit, multi-page,
 *    OME-XML PhysicalSizeX / SizeZ / SizeC / channel names, baseline fallback, .czi/.nd2 notice)
 *  - `blotEngine.ts`: Automated lane/band detection, Sternberg (1983) rolling-ball & local-edge
 *    background subtraction, saturation detector, multi-group exact statistics (`src/lib/stats.ts`),
 *    and two-channel 700/800 nm fluorescent multiplex blot normalization
 *  - `fluoroEngine.ts`: Multi-page Z-stack MIP/Mean/Slice projection, per-channel min/max/gamma LUT,
 *    Gaussian + Otsu + watershed/connected-components cell segmentation, and Pearson r + Costes/Otsu
 *    Manders M1/M2 colocalization (whole image or inside segmented cells)
 */
export * from './tiffDecoder';
export * from './blotEngine';
export * from './fluoroEngine';
