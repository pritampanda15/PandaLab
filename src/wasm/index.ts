/**
 * PandaLab WebAssembly Bridge — Lazy WASM loader with transparent TypeScript fallback.
 *
 * Call `await initWasm()` once (e.g. inside a Web Worker or studio mount) to enable
 * Rust/WASM acceleration compiled from `rust/wetmap-core/`. All exported numerical
 * functions remain synchronously callable before initialization or when WASM is
 * unavailable, automatically delegating to the matching pure-TS implementations in
 * `./fallback.ts`.
 */

import {
  asinhTransformFallback,
  binDensity2dFallback,
  fftRadix2Fallback,
  rollingBallBgFallback,
} from './fallback';

export {
  asinhTransformFallback,
  binDensity2dFallback,
  fftRadix2Fallback,
  rollingBallBgFallback,
} from './fallback';

export type WasmBackend = 'wasm' | 'ts-fallback';

interface WetMapWasmExports {
  default: (
    moduleOrPath?: { module_or_path: RequestInfo | URL | Response | BufferSource | WebAssembly.Module },
  ) => Promise<unknown>;
  bin_density_2d: (xs: Float32Array, ys: Float32Array, gridSize: number, smooth: boolean) => Float32Array;
  fft_radix2: (re: Float32Array, im: Float32Array) => void;
  rolling_ball_bg: (gray: Float32Array, width: number, height: number, radius: number) => Float32Array;
  asinh_transform: (vals: Float32Array, cofactor: number) => Float32Array;
}

export interface InitWasmOptions {
  /** Preloaded `.wasm` binary bytes (useful in custom workers, tests, or air-gapped bundles). */
  wasmBytes?: BufferSource;
  /** Force pure-TypeScript fallback even if WASM is available. */
  forceFallback?: boolean;
}

let wasmMod: WetMapWasmExports | null = null;
let initPromise: Promise<boolean> | null = null;
let lastInitError: string | null = null;

function isNodeRuntime(): boolean {
  const g = globalThis as { process?: { versions?: { node?: string } } };
  return typeof g.process?.versions?.node === 'string';
}

async function loadWasmBytesInNode(): Promise<Uint8Array | null> {
  if (!isNodeRuntime()) return null;
  try {
    const fsSpec = 'node:fs/promises';
    const pathSpec = 'node:path';
    const urlSpec = 'node:url';
    const fsMod = (await import(/* @vite-ignore */ fsSpec)) as {
      readFile: (path: string) => Promise<Uint8Array>;
    };
    const pathMod = (await import(/* @vite-ignore */ pathSpec)) as {
      dirname: (p: string) => string;
      resolve: (...parts: string[]) => string;
    };
    const urlMod = (await import(/* @vite-ignore */ urlSpec)) as {
      fileURLToPath: (url: string | URL) => string;
    };
    const thisDir = pathMod.dirname(urlMod.fileURLToPath(import.meta.url));
    const wasmPath = pathMod.resolve(thisDir, 'pkg', 'wetmap_core_bg.wasm');
    const bytes = await fsMod.readFile(wasmPath);
    // Copy into a fresh Uint8Array in the current JS realm (jsdom/Node compatibility)
    const copy = new Uint8Array(bytes.byteLength);
    copy.set(bytes);
    return copy;
  } catch {
    return null;
  }
}

/**
 * Lazily initialize the Rust/WASM numerical core.
 * Safe to call multiple times; concurrent callers share one initialization promise.
 * Returns `true` if WASM is active, or `false` if running on the pure-TS fallback.
 */
export async function initWasm(options: InitWasmOptions = {}): Promise<boolean> {
  if (options.forceFallback) {
    wasmMod = null;
    initPromise = Promise.resolve(false);
    lastInitError = 'Forced pure-TS fallback';
    return false;
  }

  if (wasmMod) return true;
  if (initPromise) return initPromise;

  initPromise = (async () => {
    try {
      if (typeof WebAssembly === 'undefined') {
        lastInitError = 'WebAssembly is not supported in this runtime';
        return false;
      }

      const mod = (await import('./pkg/wetmap_core.js')) as unknown as WetMapWasmExports;

      if (options.wasmBytes) {
        await mod.default({ module_or_path: options.wasmBytes });
      } else if (isNodeRuntime()) {
        const bytes = await loadWasmBytesInNode();
        if (!bytes) {
          lastInitError = 'Unable to read wetmap_core_bg.wasm from filesystem';
          return false;
        }
        await mod.default({ module_or_path: bytes });
      } else {
        await mod.default();
      }

      wasmMod = mod;
      lastInitError = null;
      return true;
    } catch (err) {
      wasmMod = null;
      lastInitError = err instanceof Error ? err.message : String(err);
      return false;
    }
  })();

  return initPromise;
}

/** Returns `true` when the compiled Rust/WASM module is loaded and active. */
export function isWasmReady(): boolean {
  return wasmMod !== null;
}

/** Current active compute backend (`'wasm'` or `'ts-fallback'`). */
export function getWasmBackend(): WasmBackend {
  return wasmMod ? 'wasm' : 'ts-fallback';
}

/** Diagnostic message if WASM initialization failed or was bypassed. */
export function getWasmInitError(): string | null {
  return lastInitError;
}

/** Reset cached module state (primarily for unit tests verifying fallback vs WASM parity). */
export function resetWasmState(): void {
  wasmMod = null;
  initPromise = null;
  lastInitError = null;
}

/**
 * 2D histogram density binning with optional 3×3 binomial Gaussian smoothing (FlowMap).
 * Runs in Rust/WASM when initialized, otherwise transparently uses pure-TS fallback.
 */
export function binDensity2d(
  xs: Float32Array,
  ys: Float32Array,
  gridSize: number,
  smooth = true,
): Float32Array {
  if (wasmMod) {
    return wasmMod.bin_density_2d(xs, ys, gridSize, smooth);
  }
  return binDensity2dFallback(xs, ys, gridSize, smooth);
}

/**
 * In-place Cooley-Tukey radix-2 forward complex FFT (NMRMap).
 * Runs in Rust/WASM when initialized, otherwise transparently uses pure-TS fallback.
 */
export function fftRadix2(re: Float32Array, im: Float32Array): void {
  if (wasmMod) {
    wasmMod.fft_radix2(re, im);
    return;
  }
  fftRadix2Fallback(re, im);
}

/**
 * Morphological rolling-ball background subtraction (BlotMap / GelMap).
 * Runs in Rust/WASM when initialized, otherwise transparently uses pure-TS fallback.
 */
export function rollingBallBg(
  gray: Float32Array,
  width: number,
  height: number,
  radius: number,
): Float32Array {
  if (wasmMod) {
    return wasmMod.rolling_ball_bg(gray, width, height, radius);
  }
  return rollingBallBgFallback(gray, width, height, radius);
}

/**
 * Biexponential `asinh(x / cofactor)` flow cytometry transform (FlowMap).
 * Runs in Rust/WASM when initialized, otherwise transparently uses pure-TS fallback.
 */
export function asinhTransform(vals: Float32Array, cofactor = 150): Float32Array {
  if (wasmMod) {
    return wasmMod.asinh_transform(vals, cofactor);
  }
  return asinhTransformFallback(vals, cofactor);
}

export interface KernelBenchmarkEntry {
  kernel: 'bin_density_2d' | 'fft_radix2' | 'rolling_ball_bg' | 'asinh_transform';
  workload: string;
  tsMs: number;
  wasmMs: number | null;
  speedup: number | null;
  maxAbsDiff: number | null;
}

export interface WasmBenchmarkReport {
  backend: WasmBackend;
  iterations: number;
  entries: KernelBenchmarkEntry[];
}

export interface BenchmarkOptions {
  /** Number of timed repetitions per kernel (default: 3). */
  iterations?: number;
  /** Number of synthetic cytometry events (default: 50_000). */
  flowEvents?: number;
  /** Complex FFT size (power of 2, default: 4096). */
  fftSize?: number;
  /** Rolling-ball image side length (default: 128). */
  imageSize?: number;
  /** Rolling-ball pixel radius (default: 14). */
  ballRadius?: number;
}

function nowMs(): number {
  return typeof performance !== 'undefined' && typeof performance.now === 'function'
    ? performance.now()
    : Date.now();
}

function maxDiff(a: Float32Array, b: Float32Array): number {
  const n = Math.min(a.length, b.length);
  let mx = 0;
  for (let i = 0; i < n; i++) {
    const d = Math.abs(a[i] - b[i]);
    if (d > mx) mx = d;
  }
  return mx;
}

/**
 * Benchmark all four PandaLab numerical kernels in both pure-TS fallback and Rust/WASM,
 * verifying numerical parity (`maxAbsDiff`) alongside wall-clock speedup.
 */
export async function benchmarkWasm(options: BenchmarkOptions = {}): Promise<WasmBenchmarkReport> {
  const iterations = Math.max(1, Math.floor(options.iterations ?? 3));
  const flowEvents = Math.max(256, Math.floor(options.flowEvents ?? 50_000));
  const fftSize = Math.max(64, 1 << Math.round(Math.log2(options.fftSize ?? 4096)));
  const imageSize = Math.max(32, Math.floor(options.imageSize ?? 128));
  const ballRadius = Math.max(2, options.ballRadius ?? 14);

  const wasmOk = await initWasm();

  // Deterministic LCG inputs so benchmarks are reproducible across runs
  let seed = 20261217;
  const rand = () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 4294967296;
  };

  const xs = new Float32Array(flowEvents);
  const ys = new Float32Array(flowEvents);
  const rawFluor = new Float32Array(flowEvents);
  for (let i = 0; i < flowEvents; i++) {
    xs[i] = rand();
    ys[i] = rand();
    rawFluor[i] = (rand() - 0.1) * 80_000;
  }

  const baseRe = new Float32Array(fftSize);
  const baseIm = new Float32Array(fftSize);
  for (let i = 0; i < fftSize; i++) {
    const t = i / fftSize;
    baseRe[i] = Math.exp(-3 * t) * (Math.cos(2 * Math.PI * 19 * t) + 0.6 * Math.cos(2 * Math.PI * 73 * t));
    baseIm[i] = Math.exp(-3 * t) * (Math.sin(2 * Math.PI * 19 * t) + 0.6 * Math.sin(2 * Math.PI * 73 * t));
  }

  const gray = new Float32Array(imageSize * imageSize);
  for (let y = 0; y < imageSize; y++) {
    for (let x = 0; x < imageSize; x++) {
      const bg = 25 + 0.15 * x + 0.12 * y;
      const dx = (x - imageSize * 0.5) / 5;
      const dy = (y - imageSize * 0.4) / 3;
      gray[y * imageSize + x] = bg + 170 * Math.exp(-(dx * dx + dy * dy));
    }
  }

  const entries: KernelBenchmarkEntry[] = [];

  // 1. bin_density_2d
  {
    const t0 = nowMs();
    let tsOut: Float32Array = new Float32Array(0);
    for (let k = 0; k < iterations; k++) {
      tsOut = binDensity2dFallback(xs, ys, 128, true);
    }
    const tsMs = (nowMs() - t0) / iterations;

    let wasmMs: number | null = null;
    let diff: number | null = null;
    if (wasmOk && wasmMod) {
      let wasmOut: Float32Array = new Float32Array(0);
      const w0 = nowMs();
      for (let k = 0; k < iterations; k++) {
        wasmOut = wasmMod.bin_density_2d(xs, ys, 128, true);
      }
      wasmMs = (nowMs() - w0) / iterations;
      diff = maxDiff(tsOut, wasmOut);
    }
    entries.push({
      kernel: 'bin_density_2d',
      workload: `${flowEvents.toLocaleString()} events → 128×128 smoothed grid`,
      tsMs: Number(tsMs.toFixed(3)),
      wasmMs: wasmMs !== null ? Number(wasmMs.toFixed(3)) : null,
      speedup: wasmMs && wasmMs > 0 ? Number((tsMs / wasmMs).toFixed(2)) : null,
      maxAbsDiff: diff !== null ? Number(diff.toExponential(2)) : null,
    });
  }

  // 2. fft_radix2
  {
    const tsRe = new Float32Array(baseRe);
    const tsIm = new Float32Array(baseIm);
    const t0 = nowMs();
    for (let k = 0; k < iterations; k++) {
      tsRe.set(baseRe);
      tsIm.set(baseIm);
      fftRadix2Fallback(tsRe, tsIm);
    }
    const tsMs = (nowMs() - t0) / iterations;

    let wasmMs: number | null = null;
    let diff: number | null = null;
    if (wasmOk && wasmMod) {
      const wRe = new Float32Array(baseRe);
      const wIm = new Float32Array(baseIm);
      const w0 = nowMs();
      for (let k = 0; k < iterations; k++) {
        wRe.set(baseRe);
        wIm.set(baseIm);
        wasmMod.fft_radix2(wRe, wIm);
      }
      wasmMs = (nowMs() - w0) / iterations;
      diff = Math.max(maxDiff(tsRe, wRe), maxDiff(tsIm, wIm));
    }
    entries.push({
      kernel: 'fft_radix2',
      workload: `${fftSize}-pt complex FID`,
      tsMs: Number(tsMs.toFixed(3)),
      wasmMs: wasmMs !== null ? Number(wasmMs.toFixed(3)) : null,
      speedup: wasmMs && wasmMs > 0 ? Number((tsMs / wasmMs).toFixed(2)) : null,
      maxAbsDiff: diff !== null ? Number(diff.toExponential(2)) : null,
    });
  }

  // 3. rolling_ball_bg
  {
    const t0 = nowMs();
    let tsOut: Float32Array = new Float32Array(0);
    for (let k = 0; k < iterations; k++) {
      tsOut = rollingBallBgFallback(gray, imageSize, imageSize, ballRadius);
    }
    const tsMs = (nowMs() - t0) / iterations;

    let wasmMs: number | null = null;
    let diff: number | null = null;
    if (wasmOk && wasmMod) {
      let wasmOut: Float32Array = new Float32Array(0);
      const w0 = nowMs();
      for (let k = 0; k < iterations; k++) {
        wasmOut = wasmMod.rolling_ball_bg(gray, imageSize, imageSize, ballRadius);
      }
      wasmMs = (nowMs() - w0) / iterations;
      diff = maxDiff(tsOut, wasmOut);
    }
    entries.push({
      kernel: 'rolling_ball_bg',
      workload: `${imageSize}×${imageSize} grayscale, r=${ballRadius} px`,
      tsMs: Number(tsMs.toFixed(3)),
      wasmMs: wasmMs !== null ? Number(wasmMs.toFixed(3)) : null,
      speedup: wasmMs && wasmMs > 0 ? Number((tsMs / wasmMs).toFixed(2)) : null,
      maxAbsDiff: diff !== null ? Number(diff.toExponential(2)) : null,
    });
  }

  // 4. asinh_transform
  {
    const t0 = nowMs();
    let tsOut: Float32Array = new Float32Array(0);
    for (let k = 0; k < iterations; k++) {
      tsOut = asinhTransformFallback(rawFluor, 150);
    }
    const tsMs = (nowMs() - t0) / iterations;

    let wasmMs: number | null = null;
    let diff: number | null = null;
    if (wasmOk && wasmMod) {
      let wasmOut: Float32Array = new Float32Array(0);
      const w0 = nowMs();
      for (let k = 0; k < iterations; k++) {
        wasmOut = wasmMod.asinh_transform(rawFluor, 150);
      }
      wasmMs = (nowMs() - w0) / iterations;
      diff = maxDiff(tsOut, wasmOut);
    }
    entries.push({
      kernel: 'asinh_transform',
      workload: `${flowEvents.toLocaleString()} events, cofactor=150`,
      tsMs: Number(tsMs.toFixed(3)),
      wasmMs: wasmMs !== null ? Number(wasmMs.toFixed(3)) : null,
      speedup: wasmMs && wasmMs > 0 ? Number((tsMs / wasmMs).toFixed(2)) : null,
      maxAbsDiff: diff !== null ? Number(diff.toExponential(2)) : null,
    });
  }

  return {
    backend: getWasmBackend(),
    iterations,
    entries,
  };
}
