/* tslint:disable */
/* eslint-disable */

/**
 * Biexponential inverse hyperbolic sine transformation: `asinh(x / cofactor)`.
 *
 * Standard cytometry fluorescence linearization near zero with logarithmic compression at
 * high intensities (Parks et al., Cytometry A 2006). Defaults to `cofactor = 150.0` if
 * non-positive or non-finite.
 */
export function asinh_transform(vals: Float32Array | number[], cofactor: number): Float32Array;

/**
 * Bin 2D normalized coordinates `xs, ys ∈ [0, 1]` onto a `grid_size × grid_size` density grid.
 *
 * Follows image/canvas row orientation (`y = 1.0` maps to row `0`, `y = 0.0` maps to row `grid_size - 1`)
 * to match FlowMap biaxial density plots. Points outside `[0, 1]` or non-finite values are skipped.
 *
 * When `smooth` is `true`, applies a separable 3×3 binomial Gaussian filter
 * `([1, 2, 1] ⊗ [1, 2, 1]) / 16` with clamped-edge boundary conditions.
 */
export function bin_density_2d(xs: Float32Array | number[], ys: Float32Array | number[], grid_size: number, smooth: boolean): Float32Array;

/**
 * In-place Cooley-Tukey radix-2 forward complex FFT exported to WebAssembly.
 */
export function fft_radix2(re: Float32Array, im: Float32Array): void;

/**
 * Morphological rolling-ball background subtraction (Sternberg separable spherical opening).
 *
 * Estimates the smooth background envelope `B(x, y)` via exact 4-pass separable grayscale
 * morphological opening (`erode_x → erode_y → dilate_x → dilate_y`) with a semicircular
 * structuring element of pixel `radius`, intensity-scaled to `(max - min) / 255` so the
 * operator is affine-invariant across `[0, 1]`, 8-bit `[0, 255]`, and 16-bit `[0, 65535]`
 * images.
 *
 * Assumes bright foreground signal on a darker background; for dark bands on a bright PVDF
 * chemiluminescence membrane, invert (`max - lum`) prior to calling.
 *
 * Returns the non-negative background-subtracted signal `max(0, gray - B)`.
 */
export function rolling_ball_bg(gray: Float32Array | number[], width: number, height: number, radius: number): Float32Array;

export type InitInput = RequestInfo | URL | Response | BufferSource | WebAssembly.Module;

export interface InitOutput {
    readonly memory: WebAssembly.Memory;
    readonly asinh_transform: (a: number, b: number, c: number) => [number, number];
    readonly bin_density_2d: (a: number, b: number, c: number, d: number, e: number, f: number) => [number, number];
    readonly fft_radix2: (a: number, b: number, c: any, d: number, e: number, f: any) => [number, number];
    readonly rolling_ball_bg: (a: number, b: number, c: number, d: number, e: number) => [number, number];
    readonly __wbindgen_externrefs: WebAssembly.Table;
    readonly __wbindgen_malloc: (a: number, b: number) => number;
    readonly __wbindgen_free: (a: number, b: number, c: number) => void;
    readonly __externref_table_dealloc: (a: number) => void;
    readonly __wbindgen_start: () => void;
}

export type SyncInitInput = BufferSource | WebAssembly.Module;

/**
 * Instantiates the given `module`, which can either be bytes or
 * a precompiled `WebAssembly.Module`.
 *
 * @param {{ module: SyncInitInput }} module - Passing `SyncInitInput` directly is deprecated.
 *
 * @returns {InitOutput}
 */
export function initSync(module: { module: SyncInitInput } | SyncInitInput): InitOutput;

/**
 * If `module_or_path` is {RequestInfo} or {URL}, makes a request and
 * for everything else, calls `WebAssembly.instantiate` directly.
 *
 * @param {{ module_or_path: InitInput | Promise<InitInput> }} module_or_path - Passing `InitInput` directly is deprecated.
 *
 * @returns {Promise<InitOutput>}
 */
export default function __wbg_init (module_or_path?: { module_or_path: InitInput | Promise<InitInput> } | InitInput | Promise<InitInput>): Promise<InitOutput>;
