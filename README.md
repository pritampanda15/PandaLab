<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="logo/pandalab-logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="logo/pandalab-logo.svg">
    <img alt="PandaLab Logo" src="logo/pandalab-logo.svg" width="260">
  </picture>
</p>

<h3 align="center">Open-Source Experimental Biology &amp; Chemistry Studio</h3>

<p align="center">
  Drop raw wet-lab instrument files in → analyze 100% locally in your browser → export journal-exact publication vector figures, statistical tables, Methods paragraphs, and reproducible R / Python scripts.
</p>

<p align="center">
  <a href="https://pritampanda15.github.io/PandaLab/"><img alt="Launch PandaLab Web App" src="https://img.shields.io/badge/Launch%20Web%20App-PandaLab-00A087?style=for-the-badge"></a>
  <a href="https://github.com/pritampanda15/PandaLab/actions/workflows/ci-pages.yml"><img alt="CI & GitHub Pages" src="https://github.com/pritampanda15/PandaLab/actions/workflows/ci-pages.yml/badge.svg"></a>
  <img alt="100% Local Processing" src="https://img.shields.io/badge/Privacy-100%25%20Local%20In--Browser-4DBBD5?style=flat-square">
  <img alt="License: MIT" src="https://img.shields.io/badge/License-MIT-3C5488?style=flat-square">
</p>

---

**PandaLab** is an open-source, zero-paywall wet-lab analysis and publication-grade vector figure suite running **100% locally** in your browser (with Rust/WebAssembly acceleration, a headless batch CLI, and a Tauri 2 native desktop app) — built to free experimentalists from expensive, dongle-locked commercial biology and chemistry software.

> **Live Web App (GitHub Pages):** **[https://pritampanda15.github.io/PandaLab/](https://pritampanda15.github.io/PandaLab/)**  
> Every file stays strictly on your machine — safe for clinical cytometry, proprietary screening plates, and unpublished constructs.

---

## Nine Experimental Studios + Figure Composer

| Studio | Commercial Software Replaced | Raw Input Formats | Key Capabilities |
| :--- | :--- | :--- | :--- |
| **FlowMap** | BD FlowJo | `.fcs` (2.0/3.0/3.1), `.wsp`, `.csv` | Real `umap-js` + FlowSOM (8×8 SOM + Ward metaclustering) in Web Worker, drawable polygon/rect/ellipse/quadrant gate tree + templates, batch multi-sample gating, live `$SPILLOVER` compensation editor, overlays & MFI heatmaps |
| **CloneMap** | SnapGene & Geneious Prime | `.gbk`, `.dna`, `.fasta`, `.ab1`, `.fastq` | Circular & linear maps, virtual restriction digest gel (40 enzymes + NEB 1 kb Plus ladder), multi-read Sanger contig (banded Smith–Waterman + consensus), CRISPR guide design (Doench 2014 + plasmid off-targets), 6-frame translation, SantaLucia 1998 $T_m$ Gibson/Golden Gate/SDM primers |
| **BindMap** | Biacore Insight, Octet, MicroCal Origin | `.csv`, `.tsv`, `.txt` | Exact 95% CIs on all fitted parameters, SPR/BLI global ODE models (1:1, mass-transport RK4, bivalent, heterogeneous + AIC/BIC), single & two-site ITC with user cell/syringe inputs, Boltzmann + derivative NanoDSF, 4PL/5PL Dose–Response ($\text{IC}_{50}/\text{EC}_{50}$) |
| **NMRMap** | MestReNova (Mnova) | `.jdx`, Bruker `1r`/`2rr`/`fid`/`acqus`/`procs`, `.mzML`, `.csv` | Real acquisition metadata + solvent residual referencing, ¹H / ¹³C / DEPT-135, marching-squares 2D COSY/HSQC contours, OpenChemLib SMILES 2D structure + atom-to-peak assignment, LC-MS `.mzML` TIC/XIC/spectrum + adduct ppm matching, ACS SI text |
| **BlotMap** *(+ FluoroMap)* | LI-COR Image Studio & Imaris | `.tif`/`.tiff` (OME-TIFF, LZW/Deflate/16-bit), `.png`, `.jpg` | Auto lane/band detection with draggable ROIs, Sternberg rolling-ball background, saturation alerts, exact Welch/ANOVA+Holm stats, 700/800 nm multiplex blots, Z-stack MIP/Mean projection, watershed cell segmentation & cell-masked Costes/Otsu colocalization |
| **qPCRMap** | Bio-Rad CFX Maestro & QuantStudio | Bio-Rad CFX, QuantStudio, generic `.csv`/`.txt` | Livak $\Delta\Delta C_t$, Vandesompele multi-ref geometric mean, Pfaffl efficiency correction, standard-curve regression & 95% CI, $\Delta C_q$ hypothesis tests, Savitzky–Golay melt $-dF/dT$ primer-dimer flags, 96-well heatmap, MIQE Methods |
| **PlateMap** | SoftMax Pro, Gen5 & Prism | 96/384-well grid & long `.csv`/`.txt` | Interactive plate layout painter + serial-dilution fill, dual-wavelength & blank subtraction, 4PL/5PL standard curves with 95% CI, unknown interpolation (LLOQ/ULOQ, CV%), 384-well $Z'$-factor screening QC & compound $\text{IC}_{50}$s |
| **GelMap** | Bio-Rad Image Lab & GelAnalyzer | `.tif` (8/16-bit compressed), `.png`, `.jpg` | Auto lane/band detection + draggable boundaries, rolling-ball baseline, 5 built-in DNA & protein ladders, PCHIP semi-log spline + OLS regression, band sizing & mass estimation with extrapolation & saturation flags |
| **BiophysMap** | CDNN, Zetasizer & ASTRA | Jasco/Chirascan CD, DLS $g_2(\tau)$, SEC-MALS `.csv`/`.txt` | CD MRE conversion + Lawson–Hanson NNLS secondary-structure deconvolution + thermal melt $T_m$, DLS ISO 22412 cumulants & CONTIN-style regularized NNLS size distributions, SEC-MALS Zimm $M_w, M_n, Đ$ across peaks |
| **Figure Composer** | Multi-panel layout tools | Panels from any studio | Combine vector panels from multiple studios onto one exact-mm journal page with automatic `a, b, c` / `A, B, C` relabelling |

---

## Publication Styling, Annotations & Reproducibility

- **6 Journal Presets** — Nature Portfolio, Cell Press, Science, ACS, Elsevier, and PNAS exact column widths (1-col, 1.5-col, 2-col), typography (5–8 pt Helvetica/Arial, Courier sequences), panel-label casing, and live **Nature QC 6/6** audit.
- **7 Scientific Palettes + Custom Series Hex Pickers** — NPG, Okabe–Ito, Viridis, Paul Tol Bright, Cell/Lancet, ACS, and Grayscale Print, plus **Live Deuteranopia / Protanopia / Tritanopia / B&W Print Proofing**.
- **Direct Vector Editing & Export** — Click any figure label to edit or drag to reposition; add vector **Text, Arrows, Significance Brackets, and Boxes**; export directly to **Editable SVG, Vector PDF, Vector EPS Level 2, 300/600/1200 DPI PNG, and 300 DPI TIFF**.
- **Full Reproducibility** — Save/load `.pandalab.json` workspaces, copy ready-to-paste **Methods paragraphs**, and export **R, Python, CLI, and ImageJ scripts + SI parameter logs** from every studio.

---

## Development, Rust/WASM, CLI & Desktop

```bash
npm install
npm run dev           # Live dev server at http://127.0.0.1:5178
npm test              # Full Vitest suite (175+ tests)
npm run build         # Code-split production bundle
npm run wasm:test     # Rust numerical core unit tests
npm run wasm:build    # Rebuild 30 KB Rust/WASM kernels via wasm-pack
npm run cli -- --help # Headless batch analysis CLI (cli/pandalab.ts)
npm run tauri:dev     # Native Tauri 2 desktop window
```

### Deploy to GitHub Pages

PandaLab includes a ready-to-run GitHub Actions workflow (`.github/workflows/ci-pages.yml`) that runs Rust tests, TypeScript checks, Vitest, builds with the repository subpath base automatically via `actions/configure-pages@v5`, and publishes to GitHub Pages on every push to `main`.

See [docs/PLATFORM.md](docs/PLATFORM.md) for Rust/WASM benchmarks, batch CLI options, Tauri packaging, GitHub Pages CI, and Cloudflare Workers deployment.
