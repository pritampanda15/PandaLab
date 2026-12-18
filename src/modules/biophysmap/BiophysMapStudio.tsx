import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { AlertTriangle, CheckCircle2, Info, Plus, RotateCcw, Trash2, Upload } from 'lucide-react';
import type { StudioProps } from '../types';
import { PublicationFrame } from '../../components/shared/PublicationFrame';
import { StudioWorkbench } from '../../components/shared/StudioWorkbench';
import { useFigureLabels } from '../../components/shared/InlineFigureEditor';
import { MagneticDropZone } from '../../components/shared/MagneticDropZone';
import {
  InspectorSection,
  MetricRow,
  SegmentedControl,
  SliderControl,
} from '../../components/shared/InspectorPrimitives';
import { usePersistentState } from '../../lib/projectStore';
import {
  analyzeCdData,
  CD_BASIS_PROVENANCE,
  CdConcUnit,
  CdParams,
  CdPresetId,
  CdRawMelt,
  CdRawSpectrum,
  generateDemoCd,
  looksLikeCdMelt,
  parseCdMelt,
  parseCdSpectrum,
} from './cdEngine';
import {
  analyzeDlsData,
  DLS_RAYLEIGH_GANS_NOTE,
  DlsDistributionMode,
  DlsPhysicalParams,
  DlsPresetId,
  DlsRawInput,
  generateDemoDls,
  parseDlsCsv,
  waterViscosityMpaS,
} from './dlsEngine';
import {
  analyzeSecMals,
  autoDetectSecPeaks,
  generateDemoSecMals,
  parseSecMalsCsv,
  SECMALS_ZIMM_NOTE,
  SecConcSource,
  SecMalsParams,
  SecMalsPresetId,
  SecMalsRawChromatogram,
  SecPeakBound,
} from './secmalsEngine';
import { buildCdCodeExport, buildDlsCodeExport, buildSecMalsCodeExport } from './codegen';
import {
  CdFigureSvg,
  DlsFigureSvg,
  getCdEditableFields,
  getDlsEditableFields,
  getSecMalsEditableFields,
  SecMalsFigureSvg,
} from './BiophysFigures';

export type BiophysModality = 'cd' | 'dls' | 'secmals';

const numInputCls =
  'w-full h-7 px-2 rounded-[6px] text-[11.5px] font-mono tabular-nums bg-[var(--bg-surface)] border border-[var(--border-medium)] text-[var(--text-primary)] outline-none focus:border-[var(--accent)]';

const NumberField: React.FC<{
  label: string;
  value: number;
  step?: number | string;
  min?: number;
  max?: number;
  onChange: (v: number) => void;
}> = ({ label, value, step = 'any', min, max, onChange }) => (
  <label className="block space-y-0.5">
    <span className="block text-[11px] text-[var(--text-secondary)] truncate">{label}</span>
    <input
      type="number"
      className={numInputCls}
      value={Number.isFinite(value) ? value : ''}
      step={step}
      min={min}
      max={max}
      onChange={(e) => {
        const parsed = parseFloat(e.target.value);
        if (Number.isFinite(parsed)) onChange(parsed);
      }}
    />
  </label>
);

export const BiophysMapStudio: React.FC<StudioProps> = ({
  config,
  styleState,
  onUpdateStyle,
  externalFile,
}) => {
  const svgRef = useRef<SVGSVGElement | null>(null);
  const bufferInputRef = useRef<HTMLInputElement | null>(null);
  const meltInputRef = useRef<HTMLInputElement | null>(null);
  const labels = useFigureLabels('biophysmap');

  // Persisted top-level settings
  const [modality, setModality] = usePersistentState<BiophysModality>('biophysmap.modality', 'cd');
  const [uploadError, setUploadError] = useState<string | null>(null);

  // ── CD State ──────────────────────────────────────────────────────────────
  const [cdPreset, setCdPreset] = usePersistentState<CdPresetId>('biophysmap.cdPreset', 'myoglobin');
  const cdDemo = useMemo(() => generateDemoCd(cdPreset), [cdPreset]);
  const [cdParams, setCdParams] = usePersistentState<CdParams>('biophysmap.cdParams', {
    concValue: 0.2,
    concUnit: 'mg_mL',
    pathLengthMm: 1.0,
    mrwDa: 110.8,
    nResidues: 153,
    htCutoffV: 600,
    excludeAboveHt: true,
    subtractBuffer: true,
  });
  const [customCdSpec, setCustomCdSpec] = useState<CdRawSpectrum | null>(null);
  const [customCdBuf, setCustomCdBuf] = useState<CdRawSpectrum | null>(null);
  const [customCdMelt, setCustomCdMelt] = useState<CdRawMelt | null>(null);

  const activeCdSpec = customCdSpec ?? cdDemo.spectrum;
  const activeCdBuf = customCdBuf ?? (customCdSpec ? null : cdDemo.buffer);
  const activeCdMelt = customCdMelt ?? cdDemo.melt;

  const cdResult = useMemo(
    () => analyzeCdData(activeCdSpec, activeCdBuf, activeCdMelt, cdParams),
    [activeCdSpec, activeCdBuf, activeCdMelt, cdParams],
  );

  // ── DLS State ─────────────────────────────────────────────────────────────
  const [dlsPreset, setDlsPreset] = usePersistentState<DlsPresetId>('biophysmap.dlsPreset', 'bimodal_agg');
  const dlsDemo = useMemo(() => generateDemoDls(dlsPreset), [dlsPreset]);
  const [dlsParams, setDlsParams] = usePersistentState<DlsPhysicalParams>('biophysmap.dlsParams', {
    tempC: 25.0,
    viscosityMpaS: 0.89,
    refractiveIndex: 1.33,
    wavelengthNm: 632.8,
    angleDeg: 173,
    cumulantCutoff: 0.1,
    regAlpha: 0.035,
  });
  const [autoWaterEta, setAutoWaterEta] = usePersistentState<boolean>('biophysmap.dlsAutoEta', true);
  const [dlsDistMode, setDlsDistMode] = usePersistentState<DlsDistributionMode>('biophysmap.dlsDistMode', 'overlay');
  const [customDls, setCustomDls] = useState<DlsRawInput | null>(null);

  const activeDlsRaw = customDls ?? dlsDemo.raw;
  const dlsResult = useMemo(() => analyzeDlsData(activeDlsRaw, dlsParams), [activeDlsRaw, dlsParams]);

  // ── SEC-MALS State ────────────────────────────────────────────────────────
  const [secPreset, setSecPreset] = usePersistentState<SecMalsPresetId>('biophysmap.secPreset', 'bsa_oligomer');
  const secDemo = useMemo(() => generateDemoSecMals(secPreset), [secPreset]);
  const [secParams, setSecParams] = usePersistentState<SecMalsParams>('biophysmap.secParams', {
    dndcMlG: 0.185,
    solventRi: 1.331,
    wavelengthNm: 658,
    lsCalibConst: 5.0e-5,
    riCalibConst: 1.0e-4,
    concSource: 'ri',
    uvExtinction01: 0.667,
    uvPathLengthCm: 1.0,
    secondVirialA2: 0,
    subtractBaseline: true,
  });
  const [showUvOverlay, setShowUvOverlay] = usePersistentState<boolean>('biophysmap.secShowUv', true);
  const [customSec, setCustomSec] = useState<SecMalsRawChromatogram | null>(null);
  const [secPeaks, setSecPeaks] = usePersistentState<SecPeakBound[]>(
    'biophysmap.secPeaks',
    secDemo.raw.suggestedPeaks,
  );

  const activeSecRaw = customSec ?? secDemo.raw;
  const effectiveSecPeaks = useMemo(() => {
    const vMin = activeSecRaw.volumeMl[0] ?? 0;
    const vMax = activeSecRaw.volumeMl[activeSecRaw.volumeMl.length - 1] ?? 20;
    const anyInRange = secPeaks.some((p) => p.endMl > vMin && p.startMl < vMax);
    return anyInRange ? secPeaks : activeSecRaw.suggestedPeaks;
  }, [activeSecRaw, secPeaks]);

  const secResult = useMemo(
    () => analyzeSecMals(activeSecRaw, secParams, effectiveSecPeaks),
    [activeSecRaw, secParams, effectiveSecPeaks],
  );

  // ── File Upload Handling ──────────────────────────────────────────────────
  const parseForModality = useCallback(
    async (f: File, targetModality: BiophysModality) => {
      const text = await f.text();
      if (targetModality === 'cd') {
        if (looksLikeCdMelt(text)) {
          setCustomCdMelt(parseCdMelt(text, f.name));
        } else {
          setCustomCdSpec(parseCdSpectrum(text, f.name));
        }
      } else if (targetModality === 'dls') {
        setCustomDls(parseDlsCsv(text, f.name));
      } else {
        const parsedSec = parseSecMalsCsv(text, f.name);
        setCustomSec(parsedSec);
        setSecPeaks(parsedSec.suggestedPeaks);
      }
    },
    [setSecPeaks],
  );

  const handleFiles = useCallback(
    async (files: File[]) => {
      const f = files[0];
      if (!f) return;
      setUploadError(null);
      try {
        await parseForModality(f, modality);
      } catch (err) {
        setUploadError(err instanceof Error ? err.message : 'Unable to parse biophysical data file.');
      }
    },
    [modality, parseForModality],
  );

  const handleCdBufferUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0];
    e.target.value = '';
    if (!f) return;
    setUploadError(null);
    try {
      const parsed = parseCdSpectrum(await f.text(), f.name);
      setCustomCdBuf(parsed);
      setCdParams((p) => ({ ...p, subtractBuffer: true }));
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : 'Unable to parse CD buffer file.');
    }
  };

  const handleCdMeltUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0];
    e.target.value = '';
    if (!f) return;
    setUploadError(null);
    try {
      const parsed = parseCdMelt(await f.text(), f.name);
      setCustomCdMelt(parsed);
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : 'Unable to parse CD thermal melt file.');
    }
  };

  useEffect(() => {
    if (!externalFile) return;
    void (async () => {
      setUploadError(null);
      try {
        const nameLow = externalFile.name.toLowerCase();
        const headLow = (await externalFile.text()).slice(0, 600).toLowerCase();
        let target: BiophysModality = modality;
        if (/mals|secmals|astra/.test(nameLow) || (headLow.includes('ls_signal') && headLow.includes('ri_signal'))) {
          target = 'secmals';
        } else if (/dls|zeta|correlog/.test(nameLow) || /g2_minus_1|delay_us|diameter_nm/.test(headLow)) {
          target = 'dls';
        } else if (/cd_|circular|jasco|chirascan/.test(nameLow) || /xydata|circulardichroism|cd_mdeg|wavelength_nm/.test(headLow)) {
          target = 'cd';
        }
        if (target !== modality) setModality(target);
        await parseForModality(externalFile, target);
      } catch (err) {
        setUploadError(err instanceof Error ? err.message : 'Unable to parse biophysical data file.');
      }
    })();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [externalFile]);

  // ── Publication Metadata (Methods, CSV, Code Export, Editable Fields) ─────
  const C = config.colors;

  const activeTitle =
    modality === 'cd' ? cdResult.name : modality === 'dls' ? dlsResult.name : secResult.name;

  const isSimulated =
    modality === 'cd' ? cdResult.isSimulated : modality === 'dls' ? dlsResult.isSimulated : secResult.isSimulated;

  const methodsText = useMemo(() => {
    if (modality === 'cd') {
      const simNote = cdResult.isSimulated ? ' (simulated demonstration dataset)' : '';
      const concStr =
        cdParams.concUnit === 'mg_mL'
          ? `${cdParams.concValue} mg mL⁻¹ (MRW = ${cdParams.mrwDa} Da)`
          : `${cdParams.concValue} µM (${cdParams.nResidues} residues)`;
      const htStr =
        cdResult.htCutoffNm !== null
          ? ` High-tension (HT) dynode voltage exceeded ${cdParams.htCutoffV} V below ${cdResult.htCutoffNm.toFixed(1)} nm (${cdParams.excludeAboveHt ? 'excluded from deconvolution' : 'retained in deconvolution'}).`
          : '';
      return `Far-UV circular dichroism (CD) spectra of ${cdResult.name}${simNote} (${concStr}, ${cdParams.pathLengthMm} mm path length${cdResult.bufferApplied ? ', buffer-subtracted' : ''}) were converted to Mean Residue Ellipticity ([θ]MRW, deg cm² dmol⁻¹) and deconvolved over ${cdResult.secondary.fitRangeNm[0].toFixed(0)}–${cdResult.secondary.fitRangeNm[1].toFixed(0)} nm in PandaLab BiophysMap using Lawson–Hanson non-negative least squares (NNLS) against an analytical 4-component far-UV reference basis parameterized after Greenfield & Fasman (1969), Brahms & Brahms (1980), and Reed & Reed (1997) (α-helix ${cdResult.secondary.alphaPct.toFixed(1)}%, β-sheet ${cdResult.secondary.betaPct.toFixed(1)}%, β-turn ${cdResult.secondary.turnPct.toFixed(1)}%, random coil ${cdResult.secondary.coilPct.toFixed(1)}%; raw weight sum Σw = ${cdResult.secondary.weightSum.toFixed(2)}, NRMSD = ${cdResult.secondary.nrmsd.toFixed(3)}). As an independent cross-check, [θ]₂₂₂ = ${cdResult.secondary.theta222.toFixed(0)} deg cm² dmol⁻¹ corresponded to ${cdResult.secondary.chenYangHelixPct.toFixed(1)}% α-helix by the empirical Chen, Yang & Martinez (1972) relation.${htStr} Thermal unfolding at 222 nm was fitted by Levenberg–Marquardt nonlinear least squares to a two-state Boltzmann transition, yielding Tm = ${cdResult.melt.tmC.toFixed(2)} °C (95% CI [${cdResult.melt.tmCi95[0].toFixed(2)}, ${cdResult.melt.tmCi95[1].toFixed(2)}] °C, R² = ${cdResult.melt.rSquared.toFixed(4)}; apparent van 't Hoff ΔHvH ≈ ${cdResult.melt.deltaHvHKcalMol.toFixed(1)} kcal mol⁻¹ assuming reversible two-state unfolding with ΔCp = 0).`;
    }
    if (modality === 'dls') {
      const simNote = dlsResult.isSimulated ? ' (simulated demonstration dataset)' : '';
      const modeNote =
        dlsResult.inputMode === 'size_distribution'
          ? ' from an uploaded intensity size-distribution table (theoretical correlogram reconstructed)'
          : '';
      const peakStr = dlsResult.peaks
        .map((p) => `${p.label}: ${p.diameterNm.toFixed(1)} nm (${p.intensityPct.toFixed(1)}% I, ${p.volumePct.toFixed(1)}% V)`)
        .join('; ');
      return `Dynamic light scattering (DLS) measurements of ${dlsResult.name}${simNote}${modeNote} were analyzed at T = ${dlsParams.tempC.toFixed(1)} °C (η = ${dlsParams.viscosityMpaS} mPa·s, n = ${dlsParams.refractiveIndex}, λ₀ = ${dlsParams.wavelengthNm} nm, θ = ${dlsParams.angleDeg}°, q = ${dlsResult.qM.toExponential(3)} m⁻¹) in PandaLab BiophysMap. ISO 22412:2017 cumulants analysis (weighted quadratic regression of 0.5 ln[g₂(τ)−1] vs τ with weights [g₂(τ)−1]² down to ${(dlsParams.cumulantCutoff * 100).toFixed(0)}% of intercept β = ${dlsResult.cumulants.interceptBeta.toFixed(3)}) yielded a Stokes–Einstein Z-average hydrodynamic diameter dZ = ${dlsResult.cumulants.zAvgNm.toFixed(2)} nm and polydispersity index PDI = ${dlsResult.cumulants.pdi.toFixed(3)} (Dz = ${dlsResult.cumulants.diffusionCoeffM2S.toExponential(3)} m² s⁻¹). Multi-modal intensity size distributions were inverted via CONTIN-style Tikhonov second-difference regularized Lawson–Hanson NNLS (α = ${dlsParams.regAlpha}, R² = ${dlsResult.nnlsRSquared.toFixed(4)}${peakStr ? `; ${peakStr}` : ''}). Volume (∝ I/d³) and number (∝ I/d⁶) transformations apply the Rayleigh / small-sphere Rayleigh–Gans approximation (valid for d ≪ λ₀/10; Mie optical constants are required for larger particles).`;
    }
    const simNote = secResult.isSimulated ? ' (simulated demonstration dataset)' : '';
    const pkText = secResult.peaks
      .filter((p) => Number.isFinite(p.mwKda))
      .map(
        (p) =>
          `${p.label} (${p.startMl.toFixed(2)}–${p.endMl.toFixed(2)} mL): Mw = ${p.mwKda.toFixed(1)} kDa, Mn = ${p.mnKda.toFixed(1)} kDa, Ð = ${p.dispersity.toFixed(3)} (${p.massFractionPct.toFixed(1)}% mass)`,
      )
      .join('; ');
    return `Size-exclusion chromatography coupled to multi-angle light scattering (SEC-MALS) data for ${secResult.name}${simNote} were analyzed in PandaLab BiophysMap using the Zimm formalism in the Rayleigh isotropic limit (P(θ) = 1, valid for Rg < λ₀/20) with dn/dc = ${secParams.dndcMlG} mL g⁻¹, n₀ = ${secParams.solventRi}, λ₀ = ${secParams.wavelengthNm} nm (optical constant K* = ${secResult.kStar.toExponential(3)} mol cm² g⁻²), A₂ = ${secParams.secondVirialA2} mol mL g⁻², and ${secResult.concSourceUsed === 'uv' ? `UV 280 nm concentration detection (E0.1% = ${secParams.uvExtinction01} mL mg⁻¹ cm⁻¹, l = ${secParams.uvPathLengthCm} cm)` : 'differential refractive index (dRI) concentration detection'}. Integrated peak moments: ${pkText || 'no valid slices in selected bounds'}.`;
  }, [modality, cdResult, cdParams, dlsResult, dlsParams, secResult, secParams]);

  const csvExport = useMemo(() => {
    if (modality === 'cd') {
      return {
        headers: ['Wavelength_nm', 'Raw_CD_mdeg', 'Net_CD_mdeg', 'MRE_deg_cm2_dmol', 'NNLS_Fit_MRE', 'HT_V'],
        rows: cdResult.wavelengthNm.map((w, i) => [
          w.toFixed(1),
          cdResult.rawCdMdeg[i].toFixed(3),
          cdResult.netCdMdeg[i].toFixed(3),
          cdResult.mre[i].toFixed(1),
          cdResult.secondary.fittedMre[i].toFixed(1),
          cdResult.htV ? cdResult.htV[i].toFixed(1) : '',
        ]),
        filename: 'BiophysMap_CD_spectrum.csv',
      };
    }
    if (modality === 'dls') {
      return {
        headers: ['Diameter_nm', 'Intensity_pct', 'Volume_RG_pct', 'Number_RG_pct'],
        rows: dlsResult.diameterNm.map((d, i) => [
          d.toFixed(3),
          dlsResult.intensityPct[i].toFixed(4),
          dlsResult.volumePct[i].toFixed(4),
          dlsResult.numberPct[i].toFixed(4),
        ]),
        filename: 'BiophysMap_DLS_distribution.csv',
      };
    }
    return {
      headers: ['Volume_mL', 'LS_Net', 'RI_Net', 'UV_Net', 'Conc_mg_mL', 'MolarMass_kDa'],
      rows: secResult.volumeMl.map((v, i) => [
        v.toFixed(4),
        secResult.lsNet[i].toFixed(6),
        secResult.riNet[i].toFixed(6),
        secResult.uvNet ? secResult.uvNet[i].toFixed(6) : '',
        (secResult.concGmL[i] * 1000).toFixed(5),
        secResult.peakMolarMassKda[i] !== null ? secResult.peakMolarMassKda[i]!.toFixed(3) : '',
      ]),
      filename: 'BiophysMap_SECMALS_molar_mass.csv',
    };
  }, [modality, cdResult, dlsResult, secResult]);

  const codeExport = useMemo(() => {
    if (modality === 'cd') return buildCdCodeExport(cdResult, cdParams);
    if (modality === 'dls') return buildDlsCodeExport(dlsResult, dlsParams);
    return buildSecMalsCodeExport(secResult, secParams, effectiveSecPeaks);
  }, [modality, cdResult, cdParams, dlsResult, dlsParams, secResult, secParams, effectiveSecPeaks]);

  const editableFields = useMemo(() => {
    if (modality === 'cd') return getCdEditableFields(cdResult);
    if (modality === 'dls') return getDlsEditableFields(dlsResult);
    return getSecMalsEditableFields(secResult);
  }, [modality, cdResult, dlsResult, secResult]);

  // ── Inspector Controls ────────────────────────────────────────────────────
  const analysisControls = (
    <div>
      <InspectorSection
        title="Biophysical Modality"
        right={
          isSimulated ? (
            <span className="text-[10.5px] font-medium px-1.5 py-0.5 rounded-full bg-[var(--bg-subtle)] text-[var(--text-secondary)] border border-[var(--border-hairline)]">
              Simulated demo
            </span>
          ) : (
            <span className="text-[10.5px] font-medium px-1.5 py-0.5 rounded-full bg-[var(--status-ok-soft)] text-[var(--status-ok)]">
              User data
            </span>
          )
        }
      >
        <SegmentedControl
          layoutGroup="biophys-modality"
          fullWidth
          value={modality}
          onChange={(m) => {
            setModality(m);
            setUploadError(null);
          }}
          options={[
            { value: 'cd', label: 'CD' },
            { value: 'dls', label: 'DLS' },
            { value: 'secmals', label: 'SEC-MALS' },
          ]}
        />

        <MagneticDropZone
          compact
          accept=".csv,.tsv,.txt"
          title={
            modality === 'cd'
              ? 'Drop CD spectrum or melt'
              : modality === 'dls'
                ? 'Drop g₂(τ) or size CSV'
                : 'Drop SEC-MALS CSV'
          }
          subtitle={
            modality === 'cd'
              ? 'Jasco, Chirascan, or (nm, mdeg[, HT])'
              : modality === 'dls'
                ? '(delay_us, g2_minus_1) or (d_nm, I%)'
                : '(volume_mL, LS, RI[, UV])'
          }
          formats={['.csv', '.tsv', '.txt']}
          onFiles={handleFiles}
          multiple={false}
        />

        {uploadError && (
          <p className="text-[11.5px] text-[var(--status-err)] bg-[var(--status-err-soft)] px-2.5 py-1.5 rounded-[6px] m-0">
            {uploadError}
          </p>
        )}

        {/* Modality-specific Simulated Demo Preset Switchers */}
        {modality === 'cd' && (
          <div className="space-y-1.5 pt-0.5">
            <div className="grid grid-cols-3 gap-1">
              {(
                [
                  ['myoglobin', 'α-Helical'],
                  ['igg_beta', 'β-Sheet'],
                  ['lysozyme_mixed', 'Mixed α/β'],
                ] as const
              ).map(([k, lbl]) => (
                <button
                  key={k}
                  type="button"
                  onClick={() => {
                    const demo = generateDemoCd(k);
                    setCustomCdSpec(null);
                    setCustomCdBuf(null);
                    setCustomCdMelt(null);
                    setCdPreset(k);
                    setCdParams(demo.defaultParams);
                    setUploadError(null);
                  }}
                  className={[
                    'text-[11px] font-medium py-1.5 px-1.5 rounded-[6px] border cursor-pointer transition-colors duration-150',
                    !customCdSpec && cdPreset === k
                      ? 'bg-[var(--accent)] text-white border-transparent'
                      : 'bg-[var(--bg-surface)] text-[var(--text-secondary)] border-[var(--border-hairline)] hover:text-[var(--text-primary)]',
                  ].join(' ')}
                >
                  {lbl}
                </button>
              ))}
            </div>
            <div className="grid grid-cols-2 gap-1.5">
              <button
                type="button"
                onClick={() => bufferInputRef.current?.click()}
                className="inline-flex items-center justify-center gap-1 text-[11px] font-medium py-1 px-2 rounded-[6px] bg-[var(--bg-surface)] border border-[var(--border-hairline)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] cursor-pointer"
              >
                <Upload className="w-3 h-3" />
                <span>Buffer CSV</span>
              </button>
              <button
                type="button"
                onClick={() => meltInputRef.current?.click()}
                className="inline-flex items-center justify-center gap-1 text-[11px] font-medium py-1 px-2 rounded-[6px] bg-[var(--bg-surface)] border border-[var(--border-hairline)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] cursor-pointer"
              >
                <Upload className="w-3 h-3" />
                <span>Melt CSV</span>
              </button>
              <input ref={bufferInputRef} type="file" accept=".csv,.tsv,.txt" className="hidden" onChange={handleCdBufferUpload} />
              <input ref={meltInputRef} type="file" accept=".csv,.tsv,.txt" className="hidden" onChange={handleCdMeltUpload} />
            </div>
          </div>
        )}

        {modality === 'dls' && (
          <div className="grid grid-cols-3 gap-1 pt-0.5">
            {(
              [
                ['monodisperse_mab', 'mAb Mono'],
                ['bimodal_agg', 'Mono+Agg'],
                ['lnp_vesicle', 'LNP 78nm'],
              ] as const
            ).map(([k, lbl]) => (
              <button
                key={k}
                type="button"
                onClick={() => {
                  const demo = generateDemoDls(k);
                  setCustomDls(null);
                  setDlsPreset(k);
                  setDlsParams(demo.defaultParams);
                  setUploadError(null);
                }}
                className={[
                  'text-[11px] font-medium py-1.5 px-1.5 rounded-[6px] border cursor-pointer transition-colors duration-150',
                  !customDls && dlsPreset === k
                    ? 'bg-[var(--accent)] text-white border-transparent'
                    : 'bg-[var(--bg-surface)] text-[var(--text-secondary)] border-[var(--border-hairline)] hover:text-[var(--text-primary)]',
                ].join(' ')}
              >
                {lbl}
              </button>
            ))}
          </div>
        )}

        {modality === 'secmals' && (
          <div className="grid grid-cols-3 gap-1 pt-0.5">
            {(
              [
                ['bsa_oligomer', 'BSA 1-3x'],
                ['mab_agg', 'mAb + HMW'],
                ['heterodimer_complex', '1:1 Cmplx'],
              ] as const
            ).map(([k, lbl]) => (
              <button
                key={k}
                type="button"
                onClick={() => {
                  const demo = generateDemoSecMals(k);
                  setCustomSec(null);
                  setSecPreset(k);
                  setSecParams(demo.defaultParams);
                  setSecPeaks(demo.raw.suggestedPeaks);
                  setUploadError(null);
                }}
                className={[
                  'text-[11px] font-medium py-1.5 px-1.5 rounded-[6px] border cursor-pointer transition-colors duration-150',
                  !customSec && secPreset === k
                    ? 'bg-[var(--accent)] text-white border-transparent'
                    : 'bg-[var(--bg-surface)] text-[var(--text-secondary)] border-[var(--border-hairline)] hover:text-[var(--text-primary)]',
                ].join(' ')}
              >
                {lbl}
              </button>
            ))}
          </div>
        )}
      </InspectorSection>

      {/* ── CD SPECIFIC SECTIONS ──────────────────────────────────────────── */}
      {modality === 'cd' && (
        <>
          <InspectorSection title="Optical & MRE Conversion">
            <div className="grid grid-cols-2 gap-2">
              <NumberField
                label={`Conc. (${cdParams.concUnit === 'mg_mL' ? 'mg/mL' : 'µM'})`}
                value={cdParams.concValue}
                step={0.05}
                min={0.001}
                onChange={(concValue) => setCdParams((p) => ({ ...p, concValue }))}
              />
              <div className="space-y-0.5">
                <span className="block text-[11px] text-[var(--text-secondary)]">Unit</span>
                <SegmentedControl<CdConcUnit>
                  layoutGroup="cd-conc-unit"
                  fullWidth
                  value={cdParams.concUnit}
                  onChange={(concUnit) => setCdParams((p) => ({ ...p, concUnit }))}
                  options={[
                    { value: 'mg_mL', label: 'mg/mL' },
                    { value: 'uM', label: 'µM' },
                  ]}
                />
              </div>
              <NumberField
                label="Path length (mm)"
                value={cdParams.pathLengthMm}
                step={0.1}
                min={0.05}
                onChange={(pathLengthMm) => setCdParams((p) => ({ ...p, pathLengthMm }))}
              />
              {cdParams.concUnit === 'mg_mL' ? (
                <NumberField
                  label="MRW (Da)"
                  value={cdParams.mrwDa}
                  step={0.5}
                  min={50}
                  onChange={(mrwDa) => setCdParams((p) => ({ ...p, mrwDa }))}
                />
              ) : (
                <NumberField
                  label="Residues (N)"
                  value={cdParams.nResidues}
                  step={1}
                  min={5}
                  onChange={(nResidues) => setCdParams((p) => ({ ...p, nResidues }))}
                />
              )}
            </div>

            <SliderControl
              label="HT voltage cutoff"
              value={cdParams.htCutoffV}
              min={450}
              max={800}
              step={10}
              displayValue={`${cdParams.htCutoffV} V`}
              onChange={(htCutoffV) => setCdParams((p) => ({ ...p, htCutoffV }))}
            />

            <div className="space-y-1.5 text-[11.5px] text-[var(--text-secondary)]">
              <label className="flex items-center gap-2 cursor-pointer">
                <input
                  type="checkbox"
                  checked={cdParams.excludeAboveHt}
                  onChange={(e) => setCdParams((p) => ({ ...p, excludeAboveHt: e.target.checked }))}
                />
                <span>Exclude points with HT &gt; {cdParams.htCutoffV} V from NNLS</span>
              </label>
              <label className="flex items-center gap-2 cursor-pointer">
                <input
                  type="checkbox"
                  checked={cdParams.subtractBuffer}
                  disabled={!activeCdBuf}
                  onChange={(e) => setCdParams((p) => ({ ...p, subtractBuffer: e.target.checked }))}
                />
                <span>
                  Subtract buffer{activeCdBuf ? ` (${activeCdBuf.name.slice(0, 22)})` : ' (upload Buffer CSV)'}
                </span>
              </label>
            </div>

            {/* HT Cutoff QC Alert */}
            {cdResult.htV && (
              <div
                className={[
                  'flex items-start gap-2 px-2.5 py-2 rounded-[8px] border text-[11px]',
                  cdResult.htCutoffNm !== null
                    ? 'bg-[var(--status-warn-soft)] border-transparent text-[var(--status-warn)]'
                    : 'bg-[var(--status-ok-soft)] border-transparent text-[var(--status-ok)]',
                ].join(' ')}
              >
                {cdResult.htCutoffNm !== null ? (
                  <AlertTriangle className="w-3.5 h-3.5 mt-0.5 shrink-0" />
                ) : (
                  <CheckCircle2 className="w-3.5 h-3.5 mt-0.5 shrink-0" />
                )}
                <span>
                  {cdResult.htCutoffNm !== null
                    ? `HT > ${cdParams.htCutoffV} V below ${cdResult.htCutoffNm.toFixed(1)} nm (${cdResult.htExceededCount} pts) — ${cdParams.excludeAboveHt ? 'masked out of NNLS fit' : 'included in fit; caution advised'}.`
                    : `All wavelengths within HT ≤ ${cdParams.htCutoffV} V linear detector regime.`}
                </span>
              </div>
            )}
          </InspectorSection>

          <InspectorSection title="NNLS Secondary Structure & Melt">
            <div className="divide-y divide-[var(--border-hairline)]">
              <MetricRow label="α-Helix (NNLS)" value={`${cdResult.secondary.alphaPct.toFixed(1)}%`} accent={C.blue} />
              <MetricRow label="β-Sheet (NNLS)" value={`${cdResult.secondary.betaPct.toFixed(1)}%`} accent={C.red} />
              <MetricRow label="β-Turn (NNLS)" value={`${cdResult.secondary.turnPct.toFixed(1)}%`} accent={C.teal} />
              <MetricRow label="Random coil (NNLS)" value={`${cdResult.secondary.coilPct.toFixed(1)}%`} accent={C.navy} />
              <MetricRow
                label="Chen–Yang α ([θ]₂₂₂)"
                value={`${cdResult.secondary.chenYangHelixPct.toFixed(1)}%`}
              />
              <MetricRow
                label="NRMSD / Σw"
                value={`${cdResult.secondary.nrmsd.toFixed(3)} / ${cdResult.secondary.weightSum.toFixed(2)}`}
              />
              <MetricRow
                label="Tm (Boltzmann)"
                value={`${cdResult.melt.tmC.toFixed(1)} °C`}
                accent={C.red}
              />
              <MetricRow
                label="Tm 95% CI"
                value={`[${cdResult.melt.tmCi95[0].toFixed(1)}, ${cdResult.melt.tmCi95[1].toFixed(1)}] °C`}
              />
              <MetricRow
                label="Apparent ΔHvH"
                value={`${cdResult.melt.deltaHvHKcalMol.toFixed(1)} kcal/mol`}
              />
            </div>
            <div className="flex items-start gap-1.5 text-[10.5px] leading-snug text-[var(--text-tertiary)] pt-1">
              <Info className="w-3.5 h-3.5 shrink-0 mt-0.5" />
              <span>{CD_BASIS_PROVENANCE}</span>
            </div>
          </InspectorSection>
        </>
      )}

      {/* ── DLS SPECIFIC SECTIONS ─────────────────────────────────────────── */}
      {modality === 'dls' && (
        <>
          <InspectorSection title="Optical & Solvent Parameters">
            <div className="grid grid-cols-2 gap-2">
              <NumberField
                label="Temperature (°C)"
                value={dlsParams.tempC}
                step={0.5}
                min={4}
                max={90}
                onChange={(tempC) =>
                  setDlsParams((p) => ({
                    ...p,
                    tempC,
                    viscosityMpaS: autoWaterEta ? waterViscosityMpaS(tempC) : p.viscosityMpaS,
                  }))
                }
              />
              <NumberField
                label="Viscosity η (mPa·s)"
                value={dlsParams.viscosityMpaS}
                step={0.01}
                min={0.1}
                onChange={(viscosityMpaS) => {
                  setAutoWaterEta(false);
                  setDlsParams((p) => ({ ...p, viscosityMpaS }));
                }}
              />
              <NumberField
                label="Refractive index n"
                value={dlsParams.refractiveIndex}
                step={0.005}
                min={1.0}
                max={2.0}
                onChange={(refractiveIndex) => setDlsParams((p) => ({ ...p, refractiveIndex }))}
              />
              <NumberField
                label="Laser λ₀ (nm)"
                value={dlsParams.wavelengthNm}
                step={0.1}
                min={300}
                max={1064}
                onChange={(wavelengthNm) => setDlsParams((p) => ({ ...p, wavelengthNm }))}
              />
              <NumberField
                label="Angle θ (°)"
                value={dlsParams.angleDeg}
                step={1}
                min={10}
                max={179}
                onChange={(angleDeg) => setDlsParams((p) => ({ ...p, angleDeg }))}
              />
              <div className="space-y-0.5">
                <span className="block text-[11px] text-[var(--text-secondary)]">Optics preset</span>
                <div className="grid grid-cols-2 gap-1">
                  {[173, 90].map((ang) => (
                    <button
                      key={ang}
                      type="button"
                      onClick={() => setDlsParams((p) => ({ ...p, angleDeg: ang }))}
                      className={[
                        'h-7 text-[11px] font-medium rounded-[6px] border cursor-pointer',
                        dlsParams.angleDeg === ang
                          ? 'bg-[var(--accent)] text-white border-transparent'
                          : 'bg-[var(--bg-surface)] text-[var(--text-secondary)] border-[var(--border-hairline)]',
                      ].join(' ')}
                    >
                      {ang}°
                    </button>
                  ))}
                </div>
              </div>
            </div>

            <label className="flex items-center gap-2 text-[11.5px] text-[var(--text-secondary)] cursor-pointer">
              <input
                type="checkbox"
                checked={autoWaterEta}
                onChange={(e) => {
                  setAutoWaterEta(e.target.checked);
                  if (e.target.checked) {
                    setDlsParams((p) => ({ ...p, viscosityMpaS: waterViscosityMpaS(p.tempC) }));
                  }
                }}
              />
              <span>Auto pure-water viscosity η(T)</span>
            </label>

            <div className="space-y-1">
              <span className="block text-[11px] text-[var(--text-secondary)]">Distribution weighting</span>
              <SegmentedControl<DlsDistributionMode>
                layoutGroup="dls-dist-mode"
                fullWidth
                value={dlsDistMode}
                onChange={setDlsDistMode}
                options={[
                  { value: 'overlay', label: 'All' },
                  { value: 'intensity', label: 'Int.' },
                  { value: 'volume', label: 'Vol.' },
                  { value: 'number', label: 'Num.' },
                ]}
              />
            </div>

            <SliderControl
              label="ISO 22412 cutoff"
              value={dlsParams.cumulantCutoff}
              min={0.05}
              max={0.3}
              step={0.01}
              displayValue={`${Math.round(dlsParams.cumulantCutoff * 100)}%`}
              onChange={(cumulantCutoff) => setDlsParams((p) => ({ ...p, cumulantCutoff }))}
            />

            <SliderControl
              label="CONTIN smoothing (α)"
              value={Math.log10(Math.max(0.003, dlsParams.regAlpha))}
              min={-2.5}
              max={-0.3}
              step={0.05}
              displayValue={dlsParams.regAlpha.toFixed(3)}
              onChange={(logA) => setDlsParams((p) => ({ ...p, regAlpha: Number(Math.pow(10, logA).toFixed(4)) }))}
            />
          </InspectorSection>

          <InspectorSection title="ISO 22412 Cumulants & Peaks">
            <div className="divide-y divide-[var(--border-hairline)]">
              <MetricRow
                label="Z-average (dZ)"
                value={`${dlsResult.cumulants.zAvgNm.toFixed(2)} nm`}
                accent={C.red}
              />
              <MetricRow
                label="PDI (μ₂ / Γ̄²)"
                value={`${dlsResult.cumulants.pdi.toFixed(3)} (${dlsResult.cumulants.pdi < 0.1 ? 'mono' : dlsResult.cumulants.pdi < 0.35 ? 'mod.' : 'poly'})`}
                accent={dlsResult.cumulants.pdi < 0.1 ? C.teal : C.orange}
              />
              <MetricRow label="Intercept (β)" value={dlsResult.cumulants.interceptBeta.toFixed(3)} />
              <MetricRow
                label="Diffusion Dz"
                value={`${(dlsResult.cumulants.diffusionCoeffM2S * 1e12).toFixed(2)} µm²/s`}
              />
              <MetricRow label="CONTIN NNLS R²" value={dlsResult.nnlsRSquared.toFixed(4)} />
            </div>

            {dlsResult.peaks.length > 0 && (
              <div className="space-y-1 pt-1">
                <div className="text-[11px] font-medium text-[var(--text-secondary)]">Resolved NNLS Peaks</div>
                {dlsResult.peaks.map((pk) => (
                  <div
                    key={pk.label}
                    className="px-2 py-1.5 rounded-[7px] bg-[var(--bg-surface)] border border-[var(--border-hairline)] text-[11px] space-y-0.5"
                  >
                    <div className="flex justify-between font-medium text-[var(--text-primary)]">
                      <span>{pk.label}</span>
                      <span className="font-mono tabular-nums">{pk.diameterNm.toFixed(1)} ± {pk.widthNm.toFixed(1)} nm</span>
                    </div>
                    <div className="flex justify-between font-mono text-[10.5px] text-[var(--text-secondary)] tabular-nums">
                      <span>I: {pk.intensityPct.toFixed(1)}%</span>
                      <span>V: {pk.volumePct.toFixed(1)}%</span>
                      <span>N: {pk.numberPct.toFixed(1)}%</span>
                    </div>
                  </div>
                ))}
              </div>
            )}

            <div className="flex items-start gap-1.5 text-[10.5px] leading-snug text-[var(--text-tertiary)] pt-1">
              <Info className="w-3.5 h-3.5 shrink-0 mt-0.5" />
              <span>{DLS_RAYLEIGH_GANS_NOTE}</span>
            </div>
          </InspectorSection>
        </>
      )}

      {/* ── SEC-MALS SPECIFIC SECTIONS ────────────────────────────────────── */}
      {modality === 'secmals' && (
        <>
          <InspectorSection title="Zimm Optical & Calibration">
            <div className="grid grid-cols-2 gap-2">
              <NumberField
                label="dn/dc (mL/g)"
                value={secParams.dndcMlG}
                step={0.005}
                min={0.02}
                max={0.5}
                onChange={(dndcMlG) => setSecParams((p) => ({ ...p, dndcMlG }))}
              />
              <NumberField
                label="Solvent RI (n₀)"
                value={secParams.solventRi}
                step={0.002}
                min={1.0}
                max={1.8}
                onChange={(solventRi) => setSecParams((p) => ({ ...p, solventRi }))}
              />
              <NumberField
                label="Laser λ₀ (nm)"
                value={secParams.wavelengthNm}
                step={1}
                min={400}
                max={900}
                onChange={(wavelengthNm) => setSecParams((p) => ({ ...p, wavelengthNm }))}
              />
              <NumberField
                label="A₂ (mol mL g⁻²)"
                value={secParams.secondVirialA2}
                step={1e-5}
                onChange={(secondVirialA2) => setSecParams((p) => ({ ...p, secondVirialA2 }))}
              />
              <NumberField
                label="k_LS (cm⁻¹/unit)"
                value={secParams.lsCalibConst}
                step={1e-5}
                min={1e-9}
                onChange={(lsCalibConst) => setSecParams((p) => ({ ...p, lsCalibConst }))}
              />
              <NumberField
                label="k_RI (RIU/unit)"
                value={secParams.riCalibConst}
                step={1e-5}
                min={1e-9}
                onChange={(riCalibConst) => setSecParams((p) => ({ ...p, riCalibConst }))}
              />
            </div>

            {activeSecRaw.uvSignal && (
              <div className="space-y-2 pt-1">
                <div className="space-y-0.5">
                  <span className="block text-[11px] text-[var(--text-secondary)]">Concentration detector</span>
                  <SegmentedControl<SecConcSource>
                    layoutGroup="sec-conc-src"
                    fullWidth
                    value={secParams.concSource}
                    onChange={(concSource) => setSecParams((p) => ({ ...p, concSource }))}
                    options={[
                      { value: 'ri', label: 'dRI (dn/dc)' },
                      { value: 'uv', label: 'UV (ε 0.1%)' },
                    ]}
                  />
                </div>
                <div className="grid grid-cols-2 gap-2">
                  <NumberField
                    label="UV ε0.1% (mL/mg·cm)"
                    value={secParams.uvExtinction01}
                    step={0.05}
                    min={0.05}
                    onChange={(uvExtinction01) => setSecParams((p) => ({ ...p, uvExtinction01 }))}
                  />
                  <NumberField
                    label="UV path (cm)"
                    value={secParams.uvPathLengthCm}
                    step={0.1}
                    min={0.05}
                    onChange={(uvPathLengthCm) => setSecParams((p) => ({ ...p, uvPathLengthCm }))}
                  />
                </div>
                <label className="flex items-center gap-2 text-[11.5px] text-[var(--text-secondary)] cursor-pointer">
                  <input type="checkbox" checked={showUvOverlay} onChange={(e) => setShowUvOverlay(e.target.checked)} />
                  <span>Overlay UV 280 nm trace on figure</span>
                </label>
              </div>
            )}

            <label className="flex items-center gap-2 text-[11.5px] text-[var(--text-secondary)] cursor-pointer">
              <input
                type="checkbox"
                checked={secParams.subtractBaseline}
                onChange={(e) => setSecParams((p) => ({ ...p, subtractBaseline: e.target.checked }))}
              />
              <span>Linear endpoint baseline subtraction</span>
            </label>
          </InspectorSection>

          <InspectorSection
            title="Selectable Peak Bounds"
            right={
              <div className="flex items-center gap-1">
                <button
                  type="button"
                  title="Auto-detect peaks"
                  onClick={() => setSecPeaks(autoDetectSecPeaks(activeSecRaw.volumeMl, activeSecRaw.riSignal))}
                  className="inline-flex items-center gap-1 text-[10.5px] px-1.5 py-0.5 rounded-[5px] bg-[var(--bg-subtle)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] cursor-pointer"
                >
                  <RotateCcw className="w-3 h-3" />
                  Auto
                </button>
                <button
                  type="button"
                  title="Add peak window"
                  onClick={() => {
                    const v0 = activeSecRaw.volumeMl[0] ?? 10;
                    const v1 = activeSecRaw.volumeMl[activeSecRaw.volumeMl.length - 1] ?? 16;
                    const mid = (v0 + v1) / 2;
                    setSecPeaks([
                      ...effectiveSecPeaks,
                      {
                        id: `peak_${Date.now()}`,
                        label: `Peak ${effectiveSecPeaks.length + 1}`,
                        startMl: Number((mid - 0.5).toFixed(2)),
                        endMl: Number((mid + 0.5).toFixed(2)),
                      },
                    ]);
                  }}
                  className="inline-flex items-center gap-0.5 text-[10.5px] px-1.5 py-0.5 rounded-[5px] bg-[var(--accent)] text-white cursor-pointer"
                >
                  <Plus className="w-3 h-3" />
                  Peak
                </button>
              </div>
            }
          >
            <div className="space-y-2">
              {effectiveSecPeaks.map((pk, idx) => {
                const resPk = secResult.peaks[idx];
                return (
                  <div
                    key={pk.id}
                    className="p-2 rounded-[8px] bg-[var(--bg-surface)] border border-[var(--border-hairline)] space-y-1.5"
                  >
                    <div className="flex items-center justify-between gap-1.5">
                      <input
                        type="text"
                        value={pk.label}
                        onChange={(e) => {
                          const next = effectiveSecPeaks.map((item, i) =>
                            i === idx ? { ...item, label: e.target.value } : item,
                          );
                          setSecPeaks(next);
                        }}
                        className="flex-1 h-6 px-1.5 rounded-[5px] text-[11.5px] font-medium bg-[var(--bg-subtle)] text-[var(--text-primary)] border border-transparent focus:border-[var(--accent)] outline-none"
                      />
                      {effectiveSecPeaks.length > 1 && (
                        <button
                          type="button"
                          aria-label={`Remove ${pk.label}`}
                          onClick={() => setSecPeaks(effectiveSecPeaks.filter((_, i) => i !== idx))}
                          className="p-1 text-[var(--text-tertiary)] hover:text-[var(--status-err)] cursor-pointer"
                        >
                          <Trash2 className="w-3 h-3" />
                        </button>
                      )}
                    </div>
                    <div className="grid grid-cols-2 gap-1.5">
                      <NumberField
                        label="Start (mL)"
                        value={pk.startMl}
                        step={0.05}
                        onChange={(startMl) =>
                          setSecPeaks(effectiveSecPeaks.map((item, i) => (i === idx ? { ...item, startMl } : item)))
                        }
                      />
                      <NumberField
                        label="End (mL)"
                        value={pk.endMl}
                        step={0.05}
                        onChange={(endMl) =>
                          setSecPeaks(effectiveSecPeaks.map((item, i) => (i === idx ? { ...item, endMl } : item)))
                        }
                      />
                    </div>
                    {resPk && (
                      <div className="flex flex-wrap items-center justify-between gap-1 pt-0.5 text-[10.5px] font-mono tabular-nums text-[var(--text-secondary)]">
                        <span style={{ color: C.red }} className="font-semibold">
                          Mw {Number.isFinite(resPk.mwKda) ? `${resPk.mwKda.toFixed(1)} kDa` : 'n/a'}
                        </span>
                        <span>Mn {Number.isFinite(resPk.mnKda) ? `${resPk.mnKda.toFixed(1)}` : 'n/a'}</span>
                        <span>Ð {Number.isFinite(resPk.dispersity) ? resPk.dispersity.toFixed(3) : 'n/a'}</span>
                        <span>{resPk.massFractionPct.toFixed(0)}%</span>
                      </div>
                    )}
                  </div>
                );
              })}
            </div>

            <div className="divide-y divide-[var(--border-hairline)] pt-1">
              <MetricRow label="Optical const. K*" value={`${secResult.kStar.toExponential(2)}`} />
              <MetricRow label="Conc. detector" value={secResult.concSourceUsed === 'uv' ? 'UV 280 nm' : 'dRI'} />
            </div>

            <div className="flex items-start gap-1.5 text-[10.5px] leading-snug text-[var(--text-tertiary)] pt-1">
              <Info className="w-3.5 h-3.5 shrink-0 mt-0.5" />
              <span>{SECMALS_ZIMM_NOTE}</span>
            </div>
          </InspectorSection>
        </>
      )}
    </div>
  );

  return (
    <StudioWorkbench
      analysisControls={analysisControls}
      styleState={styleState}
      onUpdateStyle={onUpdateStyle}
      editableFields={editableFields}
      labels={labels}
    >
      <PublicationFrame
        svgRef={svgRef}
        config={config}
        onChangeCvdMode={(cvdMode) => onUpdateStyle({ cvdMode })}
        labels={labels}
        baseFilename={`BiophysMap_${modality}`}
        title={`BiophysMap — ${activeTitle}`}
        studioName="BiophysMap"
        storageKey={`biophysmap.${modality}`}
        methodsText={methodsText}
        csvExport={csvExport}
        codeExport={codeExport}
      >
        {modality === 'cd' && <CdFigureSvg svgRef={svgRef} config={config} labels={labels} cd={cdResult} />}
        {modality === 'dls' && (
          <DlsFigureSvg svgRef={svgRef} config={config} labels={labels} dls={dlsResult} distMode={dlsDistMode} />
        )}
        {modality === 'secmals' && (
          <SecMalsFigureSvg
            svgRef={svgRef}
            config={config}
            labels={labels}
            sec={secResult}
            showUvOverlay={showUvOverlay}
          />
        )}
      </PublicationFrame>
    </StudioWorkbench>
  );
};

export default BiophysMapStudio;
