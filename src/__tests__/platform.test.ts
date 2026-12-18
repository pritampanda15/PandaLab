import { beforeEach, describe, expect, it } from 'vitest';
import {
  asinhTransform,
  asinhTransformFallback,
  benchmarkWasm,
  binDensity2d,
  binDensity2dFallback,
  fftRadix2,
  fftRadix2Fallback,
  getWasmBackend,
  getWasmInitError,
  initWasm,
  isWasmReady,
  resetWasmState,
  rollingBallBg,
  rollingBallBgFallback,
} from '../wasm';
import { fftRadix2 as nmrEngineFftRadix2 } from '../modules/nmrmap/nmrEngine';

// Minimal typed wrappers around Node built-ins (avoiding @types/node requirement in tsconfig)
interface NodeFsSync {
  existsSync: (p: string) => boolean;
  readFileSync: (p: string, enc?: string) => string | Uint8Array;
  mkdtempSync: (prefix: string) => string;
  rmSync: (p: string, opts?: { recursive?: boolean; force?: boolean }) => void;
}
interface NodePath {
  resolve: (...parts: string[]) => string;
  join: (...parts: string[]) => string;
}
interface NodeOs {
  tmpdir: () => string;
}
interface NodeUrl {
  fileURLToPath: (u: URL) => string;
}

async function loadNodeTools(): Promise<{ fs: NodeFsSync; path: NodePath; os: NodeOs; repoRoot: string }> {
  const fsSpec = 'node:fs';
  const pathSpec = 'node:path';
  const osSpec = 'node:os';
  const urlSpec = 'node:url';
  const fs = (await import(/* @vite-ignore */ fsSpec)) as unknown as NodeFsSync;
  const path = (await import(/* @vite-ignore */ pathSpec)) as unknown as NodePath;
  const os = (await import(/* @vite-ignore */ osSpec)) as unknown as NodeOs;
  const url = (await import(/* @vite-ignore */ urlSpec)) as unknown as NodeUrl;
  const thisFile = url.fileURLToPath(new URL(import.meta.url));
  const repoRoot = path.resolve(thisFile, '..', '..', '..');
  return { fs, path, os, repoRoot };
}

function maxAbsDiff(a: Float32Array, b: Float32Array): number {
  expect(a.length).toBe(b.length);
  let mx = 0;
  for (let i = 0; i < a.length; i++) {
    const d = Math.abs(a[i] - b[i]);
    if (d > mx) mx = d;
  }
  return mx;
}

describe('PandaLab Rust/WASM Core & Pure-TS Fallback Accuracy', () => {
  beforeEach(() => {
    resetWasmState();
  });

  it('transparently falls back to pure TS before initWasm() and when forceFallback=true', async () => {
    expect(isWasmReady()).toBe(false);
    expect(getWasmBackend()).toBe('ts-fallback');

    const preInit = asinhTransform(new Float32Array([0, 150, -150]), 150);
    expect(preInit[0]).toBe(0);
    expect(preInit[1]).toBeCloseTo(Math.asinh(1), 6);
    expect(preInit[2]).toBeCloseTo(-Math.asinh(1), 6);

    const okForced = await initWasm({ forceFallback: true });
    expect(okForced).toBe(false);
    expect(getWasmBackend()).toBe('ts-fallback');
  });

  it('loads compiled Rust/WASM binary cleanly via initWasm()', async () => {
    const ok = await initWasm();
    expect(getWasmInitError()).toBeNull();
    expect(ok).toBe(true);
    expect(isWasmReady()).toBe(true);
    expect(getWasmBackend()).toBe('wasm');
  });

  it('computes exact bin_density_2d counts and 3x3 Gaussian smoothing with WASM/TS parity', async () => {
    const xs = new Float32Array([0.0, 0.5, 0.5, 1.0, -0.1, 1.2, Number.NaN]);
    const ys = new Float32Array([0.0, 0.5, 0.5, 1.0, 0.5, 0.5, 0.5]);

    await initWasm();
    const wasmRaw = binDensity2d(xs, ys, 5, false);
    const tsRaw = binDensity2dFallback(xs, ys, 5, false);
    expect(maxAbsDiff(wasmRaw, tsRaw)).toBeLessThan(1e-6);
    expect(wasmRaw.reduce((a, b) => a + b, 0)).toBeCloseTo(4, 5);
    expect(wasmRaw[2 * 5 + 2]).toBe(2); // (0.5, 0.5)
    expect(wasmRaw[4 * 5 + 0]).toBe(1); // (0.0, 0.0) -> bottom-left row 4
    expect(wasmRaw[0 * 5 + 4]).toBe(1); // (1.0, 1.0) -> top-right row 0

    const wasmSm = binDensity2d(xs, ys, 5, true);
    const tsSm = binDensity2dFallback(xs, ys, 5, true);
    expect(maxAbsDiff(wasmSm, tsSm)).toBeLessThan(1e-6);
    expect(wasmSm[2 * 5 + 2]).toBeCloseTo(0.5, 6);
    expect(wasmSm[1 * 5 + 2]).toBeCloseTo(0.25, 6);
    expect(wasmSm[1 * 5 + 1]).toBeCloseTo(0.125, 6);

    // Dense 10,000-event parity test
    const n = 10_000;
    const dxs = new Float32Array(n);
    const dys = new Float32Array(n);
    let s = 123456;
    for (let i = 0; i < n; i++) {
      s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
      dxs[i] = s / 4294967296;
      s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
      dys[i] = s / 4294967296;
    }
    const wDense = binDensity2d(dxs, dys, 64, true);
    const tDense = binDensity2dFallback(dxs, dys, 64, true);
    expect(maxAbsDiff(wDense, tDense)).toBeLessThan(1e-5);
  });

  it('computes accurate Cooley-Tukey fft_radix2 satisfying Parseval theorem and matching nmrEngine', async () => {
    const n = 256;
    const initRe = new Float32Array(n);
    const initIm = new Float32Array(n);
    for (let m = 0; m < n; m++) {
      initRe[m] =
        Math.cos((2 * Math.PI * 7 * m) / n) +
        0.5 * Math.cos((2 * Math.PI * 23 * m) / n);
      initIm[m] = 0.25 * Math.sin((2 * Math.PI * 11 * m) / n);
    }
    const timeEnergy = initRe.reduce((acc, v, i) => acc + v * v + initIm[i] * initIm[i], 0);

    await initWasm();
    const wRe = new Float32Array(initRe);
    const wIm = new Float32Array(initIm);
    fftRadix2(wRe, wIm);

    const tsRe = new Float32Array(initRe);
    const tsIm = new Float32Array(initIm);
    fftRadix2Fallback(tsRe, tsIm);

    const engRe = new Float32Array(initRe);
    const engIm = new Float32Array(initIm);
    nmrEngineFftRadix2(engRe, engIm);

    // WASM vs TS fallback parity
    expect(maxAbsDiff(wRe, tsRe)).toBeLessThan(1e-4);
    expect(maxAbsDiff(wIm, tsIm)).toBeLessThan(1e-4);

    // WASM vs existing NMRMap engine parity
    expect(maxAbsDiff(wRe, engRe)).toBeLessThan(1e-3);
    expect(maxAbsDiff(wIm, engIm)).toBeLessThan(1e-3);

    // Cosine frequency k=7 has amplitude N/2 = 128 at bins 7 and N-7
    expect(wRe[7]).toBeCloseTo(n / 2, 2);
    expect(wRe[n - 7]).toBeCloseTo(n / 2, 2);
    expect(wRe[23]).toBeCloseTo(n / 4, 2);

    // Parseval's theorem: sum |X_k|^2 == N * sum |x_m|^2
    const freqEnergy = wRe.reduce((acc, v, i) => acc + v * v + wIm[i] * wIm[i], 0);
    expect(Math.abs(freqEnergy - n * timeEnergy) / freqEnergy).toBeLessThan(1e-5);

    // Rejects non-power-of-2 inputs cleanly in both WASM and TS
    expect(() => fftRadix2(new Float32Array(6), new Float32Array(6))).toThrow();
    expect(() => fftRadix2Fallback(new Float32Array(6), new Float32Array(6))).toThrow();
  });

  it('subtracts sloping illumination gradients with rolling_ball_bg while preserving bands', async () => {
    const w = 64;
    const h = 48;

    await initWasm();

    // 1. Uniform background -> 0 everywhere
    const flat = new Float32Array(w * h).fill(128);
    const flatWasm = rollingBallBg(flat, w, h, 14);
    const flatTs = rollingBallBgFallback(flat, w, h, 14);
    expect(maxAbsDiff(flatWasm, flatTs)).toBe(0);
    expect(flatWasm.every((v) => v === 0)).toBe(true);

    // 2. Smooth 2D background ramp + localized Gaussian Western blot band
    const img = new Float32Array(w * h);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const bg = 28 + 0.3 * x + 0.22 * y;
        const dx = (x - 32) / 3.8;
        const dy = (y - 24) / 2.4;
        const band = 175 * Math.exp(-(dx * dx + dy * dy));
        img[y * w + x] = bg + band;
      }
    }

    const wasmOut = rollingBallBg(img, w, h, 18);
    const tsOut = rollingBallBgFallback(img, w, h, 18);

    // Exact WASM vs TS numerical parity
    expect(maxAbsDiff(wasmOut, tsOut)).toBeLessThan(1e-4);

    // Non-negativity everywhere
    expect(wasmOut.every((v) => v >= 0)).toBe(true);

    // Corners (background only) reduced near zero
    expect(wasmOut[4 * w + 4]).toBeLessThan(1.0);
    expect(wasmOut[(h - 5) * w + (w - 5)]).toBeLessThan(1.0);

    // Band peak amplitude (~175) preserved cleanly above background
    expect(wasmOut[24 * w + 32]).toBeGreaterThan(160);
    expect(wasmOut[24 * w + 32]).toBeLessThanOrEqual(176);

    // Affine intensity-scale invariance ([0, 255] vs [0, 1])
    const imgNorm = new Float32Array(w * h);
    for (let i = 0; i < w * h; i++) imgNorm[i] = img[i] / 255;
    const normOut = rollingBallBg(imgNorm, w, h, 18);
    const rescaled = new Float32Array(w * h);
    for (let i = 0; i < w * h; i++) rescaled[i] = normOut[i] * 255;
    expect(maxAbsDiff(wasmOut, rescaled)).toBeLessThan(1e-3);
  });

  it('computes accurate biexponential asinh_transform with WASM/TS parity', async () => {
    const vals = new Float32Array([-50_000, -1500, -150, -10, 0, 10, 150, 1500, 50_000, 262_144]);
    await initWasm();

    const wOut = asinhTransform(vals, 150);
    const tOut = asinhTransformFallback(vals, 150);

    expect(maxAbsDiff(wOut, tOut)).toBeLessThan(1e-6);
    expect(wOut[4]).toBe(0);
    expect(wOut[0]).toBeCloseTo(-wOut[8], 5); // odd symmetry
    expect(wOut[6]).toBeCloseTo(Math.asinh(1), 6);
    expect(wOut[9]).toBeCloseTo(Math.asinh(262_144 / 150), 5);
  });

  it('runs benchmarkWasm() across all 4 kernels and verifies near-zero divergence', async () => {
    const report = await benchmarkWasm({
      iterations: 2,
      flowEvents: 5000,
      fftSize: 512,
      imageSize: 48,
      ballRadius: 8,
    });
    expect(report.backend).toBe('wasm');
    expect(report.entries.length).toBe(4);
    for (const entry of report.entries) {
      expect(entry.tsMs).toBeGreaterThanOrEqual(0);
      expect(entry.wasmMs).not.toBeNull();
      expect(entry.maxAbsDiff).not.toBeNull();
      expect(entry.maxAbsDiff!).toBeLessThan(1e-3);
    }
  });
});

describe('PandaLab Headless Batch CLI (cli/pandalab.ts)', () => {
  it('auto-detects supported lab modalities accurately', async () => {
    const cli = await import('../../cli/pandalab');
    expect(cli.detectFileModality('sample.fcs')).toBe('fcs');
    expect(cli.detectFileModality('vector.gbk')).toBe('gbk');
    expect(cli.detectFileModality('insert.fasta')).toBe('fasta');
    expect(cli.detectFileModality('proton.jdx')).toBe('jdx');
    expect(cli.detectFileModality('sensorgram.csv', 'Time_s,2.5nM,5nM,10nM\n0,0,0,0')).toBe('spr');
    expect(cli.detectFileModality('binding.csv', 'Molar_Ratio,Heat_kcal_mol\n0.1,-12.1')).toBe('itc');
    expect(cli.detectFileModality('melt.csv', 'Temp_C,Apo_F350_330,Lig_F350_330\n30,0.54,0.54')).toBe('dsf');
    expect(cli.detectFileModality('cells.csv', 'FSC-A,SSC-A,PE-A\n50000,20000,1200')).toBe('flow-csv');
  });

  it('parses CLI arguments cleanly for analyze, batch, and --help', async () => {
    const cli = await import('../../cli/pandalab');
    expect(cli.parseCliArgs(['--help']).command).toBe('help');
    const a = cli.parseCliArgs(['analyze', 'foo.csv', '--out', 'results', '--format', 'json,csv']);
    expect(a.command).toBe('analyze');
    expect(a.target).toBe('foo.csv');
    expect(a.outDir).toBe('results');
    expect(a.formats.has('json')).toBe(true);
    expect(a.formats.has('csv')).toBe(true);

    const b = cli.parseCliArgs(['batch', 'sample_data', '--out', 'out_batch']);
    expect(b.command).toBe('batch');
    expect(b.target).toBe('sample_data');
    expect(b.outDir).toBe('out_batch');
  });

  it('analyzes all sample_data files in batch mode and writes JSON, CSV, and Methods .txt', async () => {
    const cli = await import('../../cli/pandalab');
    const { fs, path, os, repoRoot } = await loadNodeTools();

    const sampleDir = path.join(repoRoot, 'sample_data');
    const tmpOut = fs.mkdtempSync(path.join(os.tmpdir(), 'pandalab-cli-test-'));

    try {
      const batch = await cli.runBatchDirectory(sampleDir, tmpOut, new Set(['json', 'csv', 'methods']));
      expect(batch.totalFiles).toBeGreaterThanOrEqual(4);
      expect(batch.succeeded).toBe(batch.totalFiles);
      expect(batch.failed).toBe(0);

      const modalities = new Set(batch.results.map((r) => r.modality));
      expect(modalities.has('fcs')).toBe(true);
      expect(modalities.has('gbk')).toBe(true);
      expect(modalities.has('jdx')).toBe(true);
      expect(modalities.has('spr')).toBe(true);

      // Verify emitted files exist and contain valid structured data
      expect(fs.existsSync(path.join(tmpOut, 'batch_summary.json'))).toBe(true);
      expect(fs.existsSync(path.join(tmpOut, 'batch_summary.csv'))).toBe(true);
      expect(fs.existsSync(path.join(tmpOut, 'batch_methods.txt'))).toBe(true);
      expect(fs.existsSync(path.join(tmpOut, 'sample_SPR_sensorgram.metrics.json'))).toBe(true);
      expect(fs.existsSync(path.join(tmpOut, 'sample_SPR_sensorgram.table.csv'))).toBe(true);
      expect(fs.existsSync(path.join(tmpOut, 'sample_SPR_sensorgram.methods.txt'))).toBe(true);

      const sprMetrics = JSON.parse(
        fs.readFileSync(path.join(tmpOut, 'sample_SPR_sensorgram.metrics.json'), 'utf-8') as string,
      );
      expect(sprMetrics.studio).toBe('BindMap');
      expect(sprMetrics.metrics.rSquared).toBeGreaterThan(0.99);
      expect(sprMetrics.methodsText).toContain('Langmuir');

      const fcsMetrics = JSON.parse(
        fs.readFileSync(path.join(tmpOut, 'sample_TIL_7color.metrics.json'), 'utf-8') as string,
      );
      expect(fcsMetrics.studio).toBe('FlowMap');
      expect(fcsMetrics.metrics.eventCount).toBe(4000);
      expect(fcsMetrics.metrics.channelCount).toBe(7);

      const gbkMetrics = JSON.parse(
        fs.readFileSync(path.join(tmpOut, 'sample_pKRAS_vector.metrics.json'), 'utf-8') as string,
      );
      expect(gbkMetrics.studio).toBe('CloneMap');
      expect(gbkMetrics.metrics.lengthBp).toBe(960);

      const nmrMetrics = JSON.parse(
        fs.readFileSync(path.join(tmpOut, 'sample_1H_NMR_500MHz.metrics.json'), 'utf-8') as string,
      );
      expect(nmrMetrics.studio).toBe('NMRMap');
      expect(nmrMetrics.metrics.multipletCount).toBeGreaterThanOrEqual(4);
      expect(nmrMetrics.metrics.acsText).toContain('¹H NMR');
    } finally {
      fs.rmSync(tmpOut, { recursive: true, force: true });
    }
  });

  it('analyzes synthetic ITC .csv and .fasta inputs cleanly without DOM', async () => {
    const cli = await import('../../cli/pandalab');
    const enc = new TextEncoder();

    // Synthetic ITC isotherm
    const itcRows = ['Molar_Ratio,Heat_kcal_mol'];
    for (let i = 1; i <= 16; i++) {
      const x = i * 0.15;
      const heat = x < 0.9 ? -11.5 : x < 1.2 ? -5.0 : -0.3;
      itcRows.push(`${x.toFixed(3)},${heat.toFixed(3)}`);
    }
    const itcRes = cli.analyzeFileBuffer(enc.encode(itcRows.join('\n')), 'sample_itc.csv');
    expect(itcRes.modality).toBe('itc');
    expect(itcRes.studio).toBe('BindMap');
    expect(itcRes.methodsText).toContain('Wiseman');

    // Synthetic FASTA sequence with EcoRI site
    const fastaText = `>TestConstruct\n${'ATGACTGAATATAAACTTGTGGTAGTTGGAGCTGGTGGCGTAGGCAAGAGTGCCTTGACGATACAGCTAATTCAGAATCATTTTGTGGACGAATATGATCCAACAATAGAGGATTCCTACAGGAAGCAAGTAGTAATTGATGGAGAAACCTGTGAATTC'.repeat(2)}\n`;
    const fastaRes = cli.analyzeFileBuffer(enc.encode(fastaText), 'test_insert.fasta');
    expect(fastaRes.modality).toBe('fasta');
    expect(fastaRes.studio).toBe('CloneMap');
    expect((fastaRes.metrics.lengthBp as number)).toBeGreaterThan(200);
  });
});

describe('PandaLab Platform Deployment & Desktop Configs', () => {
  it('validates wrangler.jsonc, public/_headers, CI workflow, and Tauri 2 config', async () => {
    const { fs, path, repoRoot } = await loadNodeTools();

    // 1. wrangler.jsonc
    const wranglerRaw = fs.readFileSync(path.join(repoRoot, 'wrangler.jsonc'), 'utf-8') as string;
    const wranglerJson = JSON.parse(
      wranglerRaw
        .split('\n')
        .filter((l) => !l.trim().startsWith('//'))
        .join('\n'),
    );
    expect(wranglerJson.name).toBe('pandalab');
    expect(wranglerJson.assets.directory).toBe('./dist');
    expect(wranglerJson.assets.not_found_handling).toBe('single-page-application');

    // 2. public/_headers
    const headersRaw = fs.readFileSync(path.join(repoRoot, 'public', '_headers'), 'utf-8') as string;
    expect(headersRaw).toContain('X-Content-Type-Options: nosniff');
    expect(headersRaw).toContain('/assets/*');
    expect(headersRaw).toContain('immutable');
    expect(headersRaw).toContain('wasm-unsafe-eval');

    // 3. GitHub Actions CI + Pages workflow
    const ciRaw = fs.readFileSync(
      path.join(repoRoot, '.github', 'workflows', 'ci-pages.yml'),
      'utf-8',
    ) as string;
    expect(ciRaw).toContain('tsc --noEmit');
    expect(ciRaw).toContain('vitest run');
    expect(ciRaw).toContain('vite build');
    expect(ciRaw).toContain('actions/upload-pages-artifact');
    expect(ciRaw).toContain('actions/deploy-pages');

    // 4. Tauri 2 config + generated icons
    const tauriConf = JSON.parse(
      fs.readFileSync(path.join(repoRoot, 'src-tauri', 'tauri.conf.json'), 'utf-8') as string,
    );
    expect(tauriConf.build.devUrl).toBe('http://127.0.0.1:5178');
    expect(tauriConf.build.frontendDist).toBe('../dist');
    for (const iconRel of tauriConf.bundle.icon as string[]) {
      expect(fs.existsSync(path.join(repoRoot, 'src-tauri', iconRel))).toBe(true);
    }

    // 5. Platform documentation
    const docsRaw = fs.readFileSync(path.join(repoRoot, 'docs', 'PLATFORM.md'), 'utf-8') as string;
    expect(docsRaw).toContain('wasm-pack');
    expect(docsRaw).toContain('cli/pandalab.ts');
    expect(docsRaw).toContain('tauri');
    expect(docsRaw).toContain('base');
    expect(docsRaw).toContain('wrangler');
  });
});
