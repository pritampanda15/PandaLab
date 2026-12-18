# PandaLab Platform Guide

This document covers PandaLab's cross-platform engineering stack: the Rust/WebAssembly numerical core, the headless batch CLI, the Tauri 2 native desktop app, and static deployment via GitHub Pages and Cloudflare Workers.

---

## 1. Rust/WASM Numerical Core (`rust/wetmap-core/` & `src/wasm/`)

PandaLab compiles performance-critical cytometry, NMR, and blot/gel algorithms from Rust (`rust/wetmap-core/`) to WebAssembly via `wasm-bindgen`, with an automatic, transparent pure-TypeScript fallback (`src/wasm/fallback.ts`).

### Implemented Kernels

| Function | Studio | Method | Notes |
| :--- | :--- | :--- | :--- |
| `bin_density_2d(xs, ys, grid_size, smooth)` | FlowMap | 2D histogram binning (`[0, 1]^2` → image-oriented `G×G` grid) + optional separable 3×3 binomial Gaussian filter `([1,2,1] ⊗ [1,2,1]) / 16` with clamped-edge boundaries | Skips out-of-range and non-finite coordinates; exact count conservation when `smooth = false`. |
| `fft_radix2(re, im)` | NMRMap | In-place iterative Cooley–Tukey decimation-in-time radix-2 forward complex FFT (`X[k] = Σ x[m] e^{-i2πkm/N}`) | Precomputes `f64` twiddle factors per stage to avoid cumulative rounding drift on large FIDs; requires power-of-2 length. |
| `rolling_ball_bg(gray, width, height, radius)` | BlotMap / GelMap | Separable 4-pass morphological rolling-ball opening (`erode_x → erode_y → dilate_x → dilate_y`, Sternberg 1983) with semicircular structuring element | Intensity-scaled by `(max − min) / 255` so results are affine-invariant across `[0, 1]`, 8-bit, and 16-bit images. Assumes bright peaks on a darker background (invert `max − lum` first for dark bands on light PVDF membranes). Returns `max(0, gray − background)`. |
| `asinh_transform(vals, cofactor)` | FlowMap | Biexponential inverse hyperbolic sine `asinh(x / cofactor)` (Parks et al., *Cytometry A* 2006) | Linear near zero, logarithmic at high fluorescence; defaults to `cofactor = 150` if non-positive/non-finite. |

### Prerequisites

- Rust toolchain (`rustup`, `rustc`, `cargo`) with the `wasm32-unknown-unknown` target:
  ```bash
  rustup target add wasm32-unknown-unknown
  ```
- `wasm-pack` (e.g. `brew install wasm-pack` on macOS → `/opt/homebrew/bin/wasm-pack`).

### Testing & Building

```bash
# 1. Run pure-Rust unit tests
cd rust/wetmap-core
cargo test

# 2. Compile optimized WebAssembly bundle into src/wasm/pkg/
wasm-pack build --target web --out-dir ../../src/wasm/pkg
```

### TypeScript Usage & Benchmarking

```ts
import {
  initWasm,
  isWasmReady,
  binDensity2d,
  fftRadix2,
  rollingBallBg,
  asinhTransform,
  benchmarkWasm,
} from './wasm';

// Optional lazy initialization — safe to call before or without awaiting
await initWasm();

// Transparently routes to Rust/WASM when ready, or pure-TS fallback otherwise
const transformed = asinhTransform(rawChannel, 150);
const density = binDensity2d(xs, ys, 128, true);

// Compare WASM vs pure-TS timings and numerical parity
const report = await benchmarkWasm({ iterations: 5 });
console.table(report.entries);
```

---

## 2. Headless Batch CLI (`cli/pandalab.ts`)

`cli/pandalab.ts` runs PandaLab's pure DOM-free scientific parsers from `src/modules/` directly in Node via `tsx` (no browser or canvas required), emitting machine-readable JSON metrics, publication-ready CSV tables, and Methods `.txt` paragraphs.

### Commands

```bash
# Show usage & options
npx tsx cli/pandalab.ts --help

# Analyze a single file (writes JSON, CSV, and Methods .txt into ./out)
npx tsx cli/pandalab.ts analyze sample_data/sample_SPR_sensorgram.csv --out out --format json,csv

# Analyze a single file to stdout (JSON by default, or --format csv / --format methods)
npx tsx cli/pandalab.ts analyze sample_data/sample_pKRAS_vector.gbk

# Batch-analyze an entire folder of mixed wet-lab files
npx tsx cli/pandalab.ts batch sample_data --out out/batch
```

### Auto-Detected Input Formats

| Extensions | Detected Studio | Parser / Engine | Outputs |
| :--- | :--- | :--- | :--- |
| `.fcs` | FlowMap | `parseFcsBuffer` (FCS 2.0/3.0/3.1 + spillover compensation + `asinh`) | Per-channel median/mean/SD/P05/P95 CSV, cluster counts JSON, Methods `.txt` |
| `.gbk`, `.gb`, `.fasta`, `.fa`, `.fna` | CloneMap | `parseGenBank` / `parseFasta` + 28-enzyme restriction scanner + `designCloningPrimers` | Features table CSV, unique cut sites & Gibson primers JSON, Methods `.txt` |
| `.jdx`, `.dx` | NMRMap | `parseJcampDx` + `processNmrSpectrum` (phase, baseline, multiplets, J-Hz) | Multiplets table CSV, ACS / *J. Med. Chem.* SI text in JSON & Methods `.txt` |
| `.csv`, `.tsv` | BindMap / FlowMap | Auto-detects SPR/BLI (`1:1 Langmuir`), ITC (`Wiseman`), NanoDSF (`Tm`), or Cytometry CSV by header inspection (override with `--modality`) | Kinetic/thermodynamic parameters or curve CSV, QC flags JSON, Methods `.txt` |

In `batch` mode with `--out <dir>`, the CLI additionally writes `batch_summary.json`, `batch_summary.csv`, and a combined `batch_methods.txt`.

---

## 3. Native Desktop App (`src-tauri/`)

PandaLab ships a Tauri 2 desktop shell (`src-tauri/`) configured against Vite's local dev server (`http://127.0.0.1:5178`) and production build (`../dist`).

### Layout

- `src-tauri/Cargo.toml` — Tauri 2 crate (`pandalab` binary + `pandalab_lib` library)
- `src-tauri/tauri.conf.json` — Window geometry (`1440×920`), strict CSP (`'wasm-unsafe-eval'`), bundle icons, `devUrl`, `frontendDist`
- `src-tauri/capabilities/default.json` — Tauri 2 ACL permissions (`core:default`)
- `src-tauri/src/lib.rs` & `src/main.rs` — App entrypoint and `pandalab_app_info` IPC command
- `src-tauri/icons/` — Source vector `app-icon.svg` and generated PNG/ICNS/ICO/Appx icons

### Commands

```bash
# Regenerate all platform icons from the vector mark
npx tauri icon src-tauri/icons/app-icon.svg --output src-tauri/icons

# Verify Rust compilation cleanly without running a full installer bundle
cd src-tauri && cargo check

# Run native desktop app in development mode (attaches to http://127.0.0.1:5178)
npx tauri dev

# Build production installer (.dmg / .app on macOS, .msi/.exe on Windows, .AppImage/.deb on Linux)
npx tauri build
```

> **Note (macOS / Linux prerequisites):** macOS requires Xcode Command Line Tools (`xcode-select --install`). Linux requires WebKitGTK and GTK3 development packages (`libwebkit2gtk-4.1-dev`, `libgtk-3-dev`, `librsvg2-dev`).

---

## 4. GitHub Pages CI & Deployment (`.github/workflows/ci-pages.yml`)

The workflow runs on every pull request and push to `main`:

1. **`rust-core` job**: Runs `cargo test` inside `rust/wetmap-core/`.
2. **`build-and-test` job**: Runs `npx tsc --noEmit`, `npx vitest run`, and `npx vite build`, then uploads `dist/` via `actions/upload-pages-artifact@v3` on pushes to `main`.
3. **`deploy` job**: Publishes the artifact via `actions/deploy-pages@v4` to the `github-pages` environment.

### Repository Setup & Vite `base` Path Note

1. In GitHub → **Settings → Pages → Build and deployment**, set **Source** to **GitHub Actions**.
2. **Subpath (`base`) handling**: Project Pages are served at `https://<user>.github.io/<repo>/` rather than `/`. The workflow queries `actions/configure-pages@v5` for `steps.pages.outputs.base_path` and passes `--base="${BASE_URL}"` directly to `npx vite build`, so asset URLs (including `.wasm` files) resolve cleanly on both project subpaths and root custom domains.
3. For manual local builds targeting a GitHub Pages subpath, either pass `--base=/PandaLab/` to `vite build` or configure `base: process.env.VITE_BASE_PATH || './'` in `vite.config.ts` (note: using relative `'./'` works for static hosting and Tauri, while an explicit `'/PandaLab/'` is safest if client-side nested URL routes are added).

---

## 5. Cloudflare Workers Static Assets (`wrangler.jsonc` & `public/_headers`)

PandaLab deploys as a 100% static single-page application on Cloudflare Workers Static Assets with zero backend code required.

- **`wrangler.jsonc`**: Serves `./dist` with `"not_found_handling": "single-page-application"` (returns `index.html` with `200 OK` for client-side routes) and Workers observability enabled.
- **`public/_headers`**: Copied by Vite into `dist/_headers` during `npm run build`:
  - Applies security headers (`X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy`, `Permissions-Policy`, `Cross-Origin-Opener-Policy`, and a CSP permitting `'wasm-unsafe-eval'`, Google Fonts, and `data:`/`blob:` figure exports).
  - Sets `Cache-Control: public, max-age=31536000, immutable` on fingerprinted `/assets/*` bundles while keeping `/index.html` revalidated (`max-age=0, must-revalidate`).
  - Sets `Content-Type: application/wasm` on standalone `/*.wasm` files.

### Local Preview & Deploy

```bash
# Build production dist/ bundle (copies public/_headers -> dist/_headers)
npm run build

# Preview locally with Cloudflare Workers Static Assets semantics
npx wrangler dev

# Validate bundle & config without deploying
npx wrangler deploy --dry-run

# Deploy to Cloudflare Workers (requires `npx wrangler login` or CLOUDFLARE_API_TOKEN)
npx wrangler deploy
```
