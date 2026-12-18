import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { AlertTriangle, CheckCircle2, Sparkles } from 'lucide-react';
import { formatPanelLabel } from '../../lib/journalPresets';
import { usePersistentState } from '../../lib/projectStore';
import { PublicationFrame } from '../../components/shared/PublicationFrame';
import { StudioWorkbench } from '../../components/shared/StudioWorkbench';
import { EditableFieldDef, useFigureLabels } from '../../components/shared/InlineFigureEditor';
import { MagneticDropZone } from '../../components/shared/MagneticDropZone';
import { InspectorSection, MetricRow, SegmentedControl } from '../../components/shared/InspectorPrimitives';
import type { StudioProps } from '../types';
import {
  BindModality,
  DEFAULT_ITC_PARAMS,
  DoseResponseModelId,
  DoseResponseResult,
  DsfResult,
  evalDoseFit,
  formatConcNm,
  formatEstimateFixed,
  formatEstimateSci,
  formatSciValue,
  generateDemoDoseResponse,
  generateDemoDsf,
  generateDemoItc,
  generateDemoSpr,
  ItcDemoPreset,
  ItcExperimentParams,
  ItcModelId,
  ItcResult,
  ParameterEstimate,
  parseBindingCsv,
  refitItcResult,
  selectItcModel,
  selectSprModel,
  SPR_MODEL_META,
  SprDemoPreset,
  SprModelId,
  SprResult,
} from './kineticsEngine';
import { buildBindMapCodeExport } from './codegen';

const SPR_MODEL_ORDER: SprModelId[] = ['langmuir1to1', 'massTransport', 'bivalent', 'heterogeneous'];

function fmtCiFixed(est: ParameterEstimate, digits = 2, unit = ''): string {
  if (!Number.isFinite(est.se) || !Number.isFinite(est.ci95[0]) || !Number.isFinite(est.ci95[1])) {
    return 'SE / CI n/a';
  }
  const u = unit ? ` ${unit}` : '';
  return `± ${est.se.toFixed(digits)}${u} · 95% CI [${est.ci95[0].toFixed(digits)}, ${est.ci95[1].toFixed(digits)}]`;
}

function fmtCiSci(est: ParameterEstimate, digits = 2): string {
  if (!Number.isFinite(est.se) || !Number.isFinite(est.ci95[0]) || !Number.isFinite(est.ci95[1])) {
    return 'SE / CI n/a';
  }
  return `± ${formatSciValue(est.se, digits)} · 95% CI [${formatSciValue(est.ci95[0], digits)}, ${formatSciValue(est.ci95[1], digits)}]`;
}

function fmtCiConc(est: ParameterEstimate): string {
  if (!Number.isFinite(est.se) || !Number.isFinite(est.ci95[0]) || !Number.isFinite(est.ci95[1])) {
    return 'SE / CI n/a';
  }
  return `± ${formatConcNm(est.se)} · 95% CI [${formatConcNm(est.ci95[0])}, ${formatConcNm(est.ci95[1])}]`;
}

function csvEstRow(name: string, est: ParameterEstimate, unit: string, sci = false): (string | number)[] {
  const fmt = (v: number) => (!Number.isFinite(v) ? '' : sci ? v.toExponential(4) : v.toFixed(4));
  return [name, fmt(est.value), fmt(est.se), fmt(est.ci95[0]), fmt(est.ci95[1]), unit];
}

const ParamRow: React.FC<{
  label: string;
  value: string;
  sub?: string;
  accent?: string;
}> = ({ label, value, sub, accent }) => (
  <div className="py-1.5">
    <div className="flex items-baseline justify-between gap-2 text-[12px]">
      <span className="text-[var(--text-secondary)]">{label}</span>
      <span
        className="font-mono text-[12px] font-medium tabular-nums text-right"
        style={{ color: accent || 'var(--text-primary)' }}
      >
        {value}
      </span>
    </div>
    {sub && (
      <div className="text-[10.5px] font-mono text-[var(--text-tertiary)] text-right tabular-nums mt-0.5">
        {sub}
      </div>
    )}
  </div>
);

const NumberField: React.FC<{
  label: string;
  value: number;
  step: number;
  min: number;
  max: number;
  onChange: (v: number) => void;
}> = ({ label, value, step, min, max, onChange }) => (
  <label className="flex flex-col gap-0.5 text-[11px] text-[var(--text-secondary)]">
    <span>{label}</span>
    <input
      type="number"
      step={step}
      min={min}
      max={max}
      value={Number.isFinite(value) ? value : ''}
      onChange={(e) => {
        const parsed = parseFloat(e.target.value);
        if (Number.isFinite(parsed) && parsed >= min && parsed <= max) onChange(parsed);
      }}
      className="h-7 px-2 rounded-[6px] bg-[var(--bg-surface)] border border-[var(--border-medium)] text-[12px] font-mono text-[var(--text-primary)] tabular-nums outline-none focus:border-[var(--accent)]"
    />
  </label>
);

export const BindMapStudio: React.FC<StudioProps> = ({ config, styleState, onUpdateStyle, externalFile }) => {
  const svgRef = useRef<SVGSVGElement | null>(null);
  const labels = useFigureLabels('bindmap');

  const [modality, setModality] = usePersistentState<BindModality>('bindmap.modality', 'spr');
  const [sprPreset, setSprPreset] = usePersistentState<SprDemoPreset>('bindmap.sprPreset', 'antibody');
  const [sprModelPref, setSprModelPref] = usePersistentState<SprModelId | 'auto'>('bindmap.sprModel', 'auto');
  const [itcPreset, setItcPreset] = usePersistentState<ItcDemoPreset>('bindmap.itcPreset', 'single');
  const [itcModelPref, setItcModelPref] = usePersistentState<ItcModelId | 'auto'>('bindmap.itcModel', 'auto');
  const [itcParams, setItcParams] = usePersistentState<ItcExperimentParams>('bindmap.itcParams', DEFAULT_ITC_PARAMS);
  const [doseModel, setDoseModel] = usePersistentState<DoseResponseModelId>('bindmap.doseModel', '4pl');

  const [customSpr, setCustomSpr] = useState<SprResult | null>(null);
  const [customItc, setCustomItc] = useState<ItcResult | null>(null);
  const [customDsf, setCustomDsf] = useState<DsfResult | null>(null);
  const [customDose, setCustomDose] = useState<DoseResponseResult | null>(null);
  const [uploadError, setUploadError] = useState<string | null>(null);

  const demoSprBase = useMemo(() => generateDemoSpr(sprPreset), [sprPreset]);
  const demoItcBase = useMemo(() => generateDemoItc(itcPreset, itcParams), [itcPreset, itcParams]);
  const demoDsf = useMemo(() => generateDemoDsf(), []);
  const demoDoseBase = useMemo(() => generateDemoDoseResponse('4pl'), []);

  // Apply selected SPR model without recomputing ODEs
  const spr = useMemo(() => {
    const base = customSpr || demoSprBase;
    const target = sprModelPref === 'auto' ? base.recommendedModel : sprModelPref;
    return target === base.selectedModel ? base : selectSprModel(base, target);
  }, [customSpr, demoSprBase, sprModelPref]);

  // Apply updated ITC experimental parameters (for custom upload) and model choice
  const customItcRefitted = useMemo(() => {
    if (!customItc) return null;
    const sameParams =
      customItc.params.cellConcUm === itcParams.cellConcUm &&
      customItc.params.syringeConcUm === itcParams.syringeConcUm &&
      customItc.params.tempK === itcParams.tempK &&
      customItc.params.injVolUl === itcParams.injVolUl &&
      customItc.params.cellVolUl === itcParams.cellVolUl;
    return sameParams ? customItc : refitItcResult(customItc, itcParams);
  }, [customItc, itcParams]);

  const itc = useMemo(() => {
    const base = customItcRefitted || demoItcBase;
    const target = itcModelPref === 'auto' ? base.recommendedModel : itcModelPref;
    return target === base.selectedModel ? base : selectItcModel(base, target);
  }, [customItcRefitted, demoItcBase, itcModelPref]);

  const dsf = customDsf || demoDsf;

  const ic50 = useMemo<DoseResponseResult>(() => {
    const base = customDose || demoDoseBase;
    return base.selectedModel === doseModel ? base : { ...base, selectedModel: doseModel };
  }, [customDose, demoDoseBase, doseModel]);

  const handleFiles = useCallback(
    async (files: File[]) => {
      const f = files[0];
      if (!f) return;
      setUploadError(null);
      try {
        const text = await f.text();
        const parsed = parseBindingCsv(text, f.name, modality, {
          sprModel: sprModelPref === 'auto' ? undefined : sprModelPref,
          itcParams,
          itcModel: itcModelPref === 'auto' ? undefined : itcModelPref,
          doseModel,
        });
        if (parsed.spr) {
          setCustomSpr(parsed.spr);
          setSprModelPref('auto');
        }
        if (parsed.itc) {
          setCustomItc(parsed.itc);
          setItcModelPref('auto');
        }
        if (parsed.dsf) setCustomDsf(parsed.dsf);
        if (parsed.ic50) setCustomDose(parsed.ic50);
      } catch (err) {
        setUploadError(err instanceof Error ? err.message : 'Unable to parse binding file.');
      }
    },
    [modality, sprModelPref, itcParams, itcModelPref, doseModel],
  );

  useEffect(() => {
    if (externalFile) void handleFiles([externalFile]);
  }, [externalFile, handleFiles]);

  const C = config.colors;
  const J = config.journal;
  const W = config.widthPt;
  const hs = config.heightScale;
  const pad = 12;
  const gap = 12;
  const wide = W >= 360;
  const fMin = (pt: number) => Number(Math.max(5.0, pt).toFixed(2));

  // Scale plot heights using config.heightScale while preserving readable text margins
  const H =
    modality === 'spr'
      ? Math.round((wide ? 216 : 362) * hs)
      : modality === 'itc'
        ? Math.round((wide ? 218 : 346) * hs)
        : modality === 'dsf'
          ? Math.round((wide ? (dsf.titration ? 178 : 172) : dsf.titration ? 395 : 276) * hs)
          : Math.round((wide ? 198 : 330) * hs);

  const activeName =
    modality === 'spr' ? spr.name : modality === 'itc' ? itc.name : modality === 'dsf' ? dsf.name : ic50.name;

  const codeExport = useMemo(
    () => buildBindMapCodeExport(modality, { spr, itc, dsf, ic50 }),
    [modality, spr, itc, dsf, ic50],
  );

  // ── Publication Methods & SI Text ─────────────────────────────────────────
  const methodsText = useMemo(() => {
    if (modality === 'spr') {
      const f = spr.activeFit;
      const modelDesc =
        spr.selectedModel === 'langmuir1to1'
          ? 'a 1:1 Langmuir binding model'
          : spr.selectedModel === 'massTransport'
            ? 'a two-compartment mass-transport-limited model (rapid-equilibration inner-compartment approximation, Myszka et al. 1998, integrated by 4th-order Runge-Kutta with exact dissociation-boundary splitting)'
            : spr.selectedModel === 'bivalent'
              ? 'a coupled two-state bivalent analyte (avidity) model integrated by 4th-order Runge-Kutta'
              : 'a two-site heterogeneous ligand binding model';
      const extraText =
        spr.selectedModel === 'massTransport' && f.km
          ? `, km = ${formatEstimateSci(f.km, 2, `${spr.unit} M⁻¹s⁻¹`)}`
          : spr.selectedModel === 'bivalent' && f.ka2 && f.kd2
            ? `, ka2 = ${formatEstimateSci(f.ka2, 2, `${spr.unit}⁻¹s⁻¹`)}, kd2 = ${formatEstimateSci(f.kd2, 2, 's⁻¹')}`
            : spr.selectedModel === 'heterogeneous' && f.kd2Nm && f.rmax1 && f.rmax2
              ? `, Site-2 KD = ${formatEstimateFixed(f.kd2Nm, 2, 'nM')} (Rmax,1 = ${formatEstimateFixed(f.rmax1, 1, spr.unit)}, Rmax,2 = ${formatEstimateFixed(f.rmax2, 1, spr.unit)})`
              : '';
      return `Surface plasmon resonance / BLI binding kinetics (${spr.name}, ${spr.traces.length} analyte concentrations from ${spr.traces[0]?.label} to ${spr.traces[spr.traces.length - 1]?.label}, dissociation at t = ${spr.dissocTime} s) were globally fitted in PandaLab BindMap via Nelder-Mead initialization followed by bounded Levenberg-Marquardt nonlinear least squares to ${modelDesc}. Parameter standard errors and exact Student-t 95% confidence intervals were obtained from the numeric Jacobian covariance matrix σ²(JᵀJ)⁻¹ (with covariance-propagated log-ratio CIs for KD = koff/kon), yielding kon = ${formatEstimateSci(f.ka, 2, 'M⁻¹s⁻¹')}, koff = ${formatEstimateSci(f.kd, 2, 's⁻¹')}, equilibrium KD = ${formatEstimateFixed(f.kdNm, 2, 'nM')}, Rmax = ${formatEstimateFixed(f.rmax, 1, spr.unit)}${extraText}, steady-state KD = ${formatEstimateFixed(spr.steadyStateKdNmEst, 2, 'nM')}, R² = ${f.rSquared.toFixed(4)}, and χ² = ${f.chi2.toFixed(2)}. Four candidate kinetic models (1:1 Langmuir, 1:1 + mass transport, bivalent analyte, heterogeneous ligand) were compared by Gaussian-likelihood AICc and BIC; ${SPR_MODEL_META[spr.recommendedModel].label} achieved the lowest BIC (${spr.models[spr.recommendedModel].bic.toFixed(1)}).`;
    }
    if (modality === 'itc') {
      const f = itc.activeFit;
      const p = itc.params;
      const s1 = f.site1;
      const sourceNote =
        itc.sourceMode === 'raw_power' && !itc.rawPowerIsSchematic
          ? 'Raw differential power peaks were baseline-corrected and integrated by the trapezoidal rule'
          : 'Pre-integrated molar heats were imported (the upper power trace is a schematic reconstruction from integrated heats)';
      const site2Str = f.site2
        ? ` Site 2 yielded N₂ = ${formatEstimateFixed(f.site2.nStoich, 2)}, KD₂ = ${formatEstimateFixed(f.site2.kdNm, 1, 'nM')}, ΔH₂ = ${formatEstimateFixed(f.site2.deltaH, 2, 'kcal mol⁻¹')}, −TΔS₂ = ${formatEstimateFixed(f.site2.negTdeltaS, 2, 'kcal mol⁻¹')}, and ΔG₂ = ${formatEstimateFixed(f.site2.deltaG, 2, 'kcal mol⁻¹')}.`
        : '';
      return `Isothermal titration calorimetry (${itc.name}; [Cell] = ${p.cellConcUm} µM, [Syringe] = ${p.syringeConcUm} µM, T = ${p.tempK.toFixed(2)} K, injection volume = ${p.injVolUl} µL, cell volume = ${p.cellVolUl} µL) was analyzed in PandaLab BindMap. ${sourceNote} and fitted via Nelder-Mead + Levenberg-Marquardt nonlinear least squares to the ${f.modelLabel} discrete overflow-cell model${itc.selectedModel === 'twoSite' ? ' (exact Newton-Raphson free-ligand equilibrium solver)' : ''}. Asymptotic SE and Student-t 95% CIs from Jacobian covariance yielded N = ${formatEstimateFixed(s1.nStoich, 2)}, KD = ${formatEstimateFixed(s1.kdNm, 1, 'nM')}, ΔH = ${formatEstimateFixed(s1.deltaH, 2, 'kcal mol⁻¹')}, −TΔS = ${formatEstimateFixed(s1.negTdeltaS, 2, 'kcal mol⁻¹')}, and ΔG = ${formatEstimateFixed(s1.deltaG, 2, 'kcal mol⁻¹')} (R² = ${f.rSquared.toFixed(4)}, BIC = ${f.bic.toFixed(1)} vs ${itc.models[itc.selectedModel === 'singleSite' ? 'twoSite' : 'singleSite'].bic.toFixed(1)} for the alternative model).${site2Str}`;
    }
    if (modality === 'dsf') {
      const titrStr = dsf.titration
        ? ` Across ${dsf.titration.points.length} ligand concentrations, Boltzmann Tm values fitted to a hyperbolic thermal-shift saturation curve yielded ΔTm,max = ${formatEstimateFixed(dsf.titration.deltaTmMax, 2, '°C')} and apparent midpoint EC50,DSF = ${formatEstimateFixed(dsf.titration.ec50Um, 2, 'µM')} at Tm (R² = ${dsf.titration.rSquared.toFixed(4)}; note EC50,DSF reflects affinity at elevated unfolding temperature rather than isothermal 25 °C KD).`
        : '';
      return `NanoDSF intrinsic tryptophan fluorescence thermal unfolding (${dsf.name}, F350/F330 ratio, ${dsf.temps[0]?.toFixed(0)}–${dsf.temps[dsf.temps.length - 1]?.toFixed(0)} °C) was analyzed in PandaLab BindMap by fitting a two-state Boltzmann sigmoid with sloped pre- and post-transition baselines (Santoro & Bolen 1988) via Levenberg-Marquardt nonlinear least squares alongside a 5-point Savitzky-Golay first-derivative peak with parabolic refinement. Jacobian covariance 95% CIs yielded Tm(Apo) = ${formatEstimateFixed(dsf.tmApoEst, 2, '°C')} (1st-deriv: ${dsf.tmApoDeriv.toFixed(2)} °C) and Tm(+Ligand) = ${formatEstimateFixed(dsf.tmLigEst, 2, '°C')} (1st-deriv: ${dsf.tmLigDeriv.toFixed(2)} °C), corresponding to ΔTm = ${formatEstimateFixed(dsf.deltaTmEst, 2, '°C')} (1st-deriv ΔTm = ${dsf.deltaTmDeriv >= 0 ? '+' : ''}${dsf.deltaTmDeriv.toFixed(2)} °C).${titrStr}`;
    }
    const compSummaries = ic50.compounds
      .map((c) => {
        const f = ic50.selectedModel === '5pl' ? c.fit5pl : c.fit4pl;
        const pot = f.direction === 'inhibition' ? 'IC50' : 'EC50';
        const asym = f.asymmetry ? `, s = ${formatEstimateFixed(f.asymmetry, 2)}` : '';
        return `${c.compound}: ${pot} = ${formatConcNm(f.ic50Nm.value)} ± ${formatConcNm(f.ic50Nm.se)} (95% CI: ${formatConcNm(f.ic50Nm.ci95[0])}–${formatConcNm(f.ic50Nm.ci95[1])}), Hill = ${formatEstimateFixed(f.hill, 2)}, Top = ${f.top.value.toFixed(1)}, Bottom = ${f.bottom.value.toFixed(1)}${asym} (R² = ${f.rSquared.toFixed(4)})`;
      })
      .join('; ');
    return `Dose-response curves (${ic50.name}, ${ic50.compounds.length} compound${ic50.compounds.length === 1 ? '' : 's'}) were fitted to all individual replicate observations in PandaLab BindMap using ${ic50.selectedModel === '5pl' ? '5-parameter Richards asymmetric logistic regression parameterized directly in true half-maximal potency' : '4-parameter logistic (Hill-Langmuir) nonlinear regression'} (Nelder-Mead + Levenberg-Marquardt). Exact parameter SEs and Student-t 95% CIs were computed via numeric Jacobian covariance σ²(JᵀJ)⁻¹: ${compSummaries}. Plotted markers represent replicate observations overlaid with mean ± SD.`;
  }, [modality, spr, itc, dsf, ic50]);

  // ── CSV Export with SE & 95% CI for every fitted parameter ────────────────
  const csvData = useMemo(() => {
    if (modality === 'spr') {
      const f = spr.activeFit;
      const rows: (string | number)[][] = [
        csvEstRow('kon', f.ka, 'M^-1 s^-1', true),
        csvEstRow('koff', f.kd, 's^-1', true),
        csvEstRow('KD (kinetic)', f.kdNm, 'nM'),
        csvEstRow('Rmax', f.rmax, spr.unit),
      ];
      if (f.km) rows.push(csvEstRow('km (mass transport)', f.km, `${spr.unit} M^-1 s^-1`, true));
      if (f.ka2 && spr.selectedModel === 'bivalent') rows.push(csvEstRow('ka2 (cross-link)', f.ka2, `${spr.unit}^-1 s^-1`, true));
      if (f.ka2 && spr.selectedModel === 'heterogeneous') rows.push(csvEstRow('kon,2 (site 2)', f.ka2, 'M^-1 s^-1', true));
      if (f.kd2) rows.push(csvEstRow('koff,2 / kd2', f.kd2, 's^-1', true));
      if (f.kd2Nm) rows.push(csvEstRow('KD,2 (site 2)', f.kd2Nm, 'nM'));
      if (f.rmax1) rows.push(csvEstRow('Rmax,1 (site 1)', f.rmax1, spr.unit));
      if (f.rmax2) rows.push(csvEstRow('Rmax,2 (site 2)', f.rmax2, spr.unit));
      rows.push(csvEstRow('KD (steady-state)', spr.steadyStateKdNmEst, 'nM'));
      rows.push(csvEstRow('Rmax (steady-state)', spr.steadyStateRmaxEst, spr.unit));
      rows.push(['Chi2', f.chi2.toFixed(4), '', '', '', `${spr.unit}^2`]);
      rows.push(['R^2', f.rSquared.toFixed(5), '', '', '', '']);
      rows.push(['AICc', f.aicc.toFixed(2), '', '', '', '']);
      rows.push(['BIC', f.bic.toFixed(2), '', '', '', `Recommended: ${SPR_MODEL_META[spr.recommendedModel].label}`]);
      return {
        headers: ['Parameter', 'Estimate', 'SE', 'CI95_Low', 'CI95_High', 'Unit'],
        rows,
        filename: `BindMap_SPR_${spr.selectedModel}_params.csv`,
      };
    }
    if (modality === 'itc') {
      const f = itc.activeFit;
      const rows: (string | number)[][] = [
        csvEstRow('N (Site 1)', f.site1.nStoich, ''),
        csvEstRow('KD (Site 1)', f.site1.kdNm, 'nM'),
        csvEstRow('DeltaH (Site 1)', f.site1.deltaH, 'kcal/mol'),
        csvEstRow('DeltaG (Site 1)', f.site1.deltaG, 'kcal/mol'),
        csvEstRow('-TDeltaS (Site 1)', f.site1.negTdeltaS, 'kcal/mol'),
      ];
      if (f.site2) {
        rows.push(csvEstRow('N (Site 2)', f.site2.nStoich, ''));
        rows.push(csvEstRow('KD (Site 2)', f.site2.kdNm, 'nM'));
        rows.push(csvEstRow('DeltaH (Site 2)', f.site2.deltaH, 'kcal/mol'));
        rows.push(csvEstRow('DeltaG (Site 2)', f.site2.deltaG, 'kcal/mol'));
        rows.push(csvEstRow('-TDeltaS (Site 2)', f.site2.negTdeltaS, 'kcal/mol'));
      }
      rows.push(['R^2', f.rSquared.toFixed(5), '', '', '', '']);
      rows.push(['AICc', f.aicc.toFixed(2), '', '', '', '']);
      rows.push(['BIC', f.bic.toFixed(2), '', '', '', `Model: ${f.modelLabel}`]);
      return {
        headers: ['Parameter', 'Estimate', 'SE', 'CI95_Low', 'CI95_High', 'Unit'],
        rows,
        filename: `BindMap_ITC_${itc.selectedModel}_params.csv`,
      };
    }
    if (modality === 'dsf') {
      const rows: (string | number)[][] = dsf.curves.map((c) => [
        c.label,
        c.concUm !== null ? c.concUm : '',
        c.tmBoltzmann.value.toFixed(3),
        Number.isFinite(c.tmBoltzmann.se) ? c.tmBoltzmann.se.toFixed(3) : '',
        Number.isFinite(c.tmBoltzmann.ci95[0]) ? c.tmBoltzmann.ci95[0].toFixed(3) : '',
        Number.isFinite(c.tmBoltzmann.ci95[1]) ? c.tmBoltzmann.ci95[1].toFixed(3) : '',
        c.tmDeriv.toFixed(3),
        c.rSquared.toFixed(5),
      ]);
      rows.push([
        'DeltaTm (Max vs Apo)',
        '',
        dsf.deltaTmEst.value.toFixed(3),
        Number.isFinite(dsf.deltaTmEst.se) ? dsf.deltaTmEst.se.toFixed(3) : '',
        Number.isFinite(dsf.deltaTmEst.ci95[0]) ? dsf.deltaTmEst.ci95[0].toFixed(3) : '',
        Number.isFinite(dsf.deltaTmEst.ci95[1]) ? dsf.deltaTmEst.ci95[1].toFixed(3) : '',
        dsf.deltaTmDeriv.toFixed(3),
        '',
      ]);
      return {
        headers: ['Condition', 'Conc_uM', 'Tm_Boltz_C', 'SE_C', 'CI95_Low_C', 'CI95_High_C', 'Tm_Deriv_C', 'R2'],
        rows,
        filename: `BindMap_NanoDSF_Tm_summary.csv`,
      };
    }
    const rows: (string | number)[][] = ic50.compounds.map((c) => {
      const f = ic50.selectedModel === '5pl' ? c.fit5pl : c.fit4pl;
      return [
        c.compound,
        f.modelId.toUpperCase(),
        f.direction === 'inhibition' ? 'IC50' : 'EC50',
        f.ic50Nm.value.toFixed(3),
        Number.isFinite(f.ic50Nm.se) ? f.ic50Nm.se.toFixed(3) : '',
        Number.isFinite(f.ic50Nm.ci95[0]) ? f.ic50Nm.ci95[0].toFixed(3) : '',
        Number.isFinite(f.ic50Nm.ci95[1]) ? f.ic50Nm.ci95[1].toFixed(3) : '',
        f.hill.value.toFixed(3),
        Number.isFinite(f.hill.se) ? f.hill.se.toFixed(3) : '',
        f.bottom.value.toFixed(2),
        Number.isFinite(f.bottom.se) ? f.bottom.se.toFixed(2) : '',
        f.top.value.toFixed(2),
        Number.isFinite(f.top.se) ? f.top.se.toFixed(2) : '',
        f.asymmetry ? f.asymmetry.value.toFixed(3) : '',
        f.rSquared.toFixed(5),
        f.aicc.toFixed(2),
        f.bic.toFixed(2),
      ];
    });
    return {
      headers: [
        'Compound',
        'Model',
        'Potency_Type',
        'XC50_nM',
        'XC50_SE_nM',
        'XC50_CI95_Low_nM',
        'XC50_CI95_High_nM',
        'Hill',
        'Hill_SE',
        'Bottom',
        'Bottom_SE',
        'Top',
        'Top_SE',
        'Asymmetry_s',
        'R2',
        'AICc',
        'BIC',
      ],
      rows,
      filename: `BindMap_DoseResponse_${ic50.selectedModel}.csv`,
    };
  }, [modality, spr, itc, dsf, ic50]);

  // ── Editable SVG Fields Registry ──────────────────────────────────────────
  const editableFields: EditableFieldDef[] = useMemo(() => {
    if (modality === 'spr') {
      return [
        ...spr.traces.slice(-4).reverse().map((tr) => ({
          key: `spr_conc_${tr.concNm}`,
          label: `Trace Legend (${tr.label})`,
          group: 'Legend' as const,
          defaultValue: tr.label,
        })),
        ...spr.isoCandidates.map((c, i) => ({
          key: `iso_${i}`,
          label: `Iso-Affinity Legend ${i + 1}`,
          group: 'Legend' as const,
          defaultValue: c.name,
        })),
        { key: 'spr_x', label: 'Sensorgram X-Axis', group: 'Axes', defaultValue: 'Time (s)' },
        { key: 'spr_y', label: 'Sensorgram Y-Axis', group: 'Axes', defaultValue: `Response (${spr.unit})` },
        { key: 'ss_x', label: 'Steady-State X-Axis', group: 'Axes', defaultValue: 'Analyte (nM)' },
        { key: 'ss_y', label: 'Steady-State Y-Axis', group: 'Axes', defaultValue: `Req (${spr.unit})` },
        { key: 'iso_x', label: 'Iso-Affinity X-Axis', group: 'Axes', defaultValue: 'kon (M⁻¹s⁻¹)' },
        { key: 'iso_y', label: 'Iso-Affinity Y-Axis', group: 'Axes', defaultValue: 'koff (s⁻¹)' },
        { key: 'spr_p0', label: 'Panel a Subtitle', group: 'Panels', defaultValue: `${spr.activeFit.modelLabel} · KD = ${spr.kdNm.toFixed(2)} nM` },
        { key: 'spr_p1', label: 'Panel b Subtitle', group: 'Panels', defaultValue: 'Steady-state affinity' },
        { key: 'spr_p2', label: 'Panel c Subtitle', group: 'Panels', defaultValue: 'Iso-affinity kinetic map' },
      ];
    }
    if (modality === 'itc') {
      return [
        { key: 'itc_pwr_y', label: 'Power Y-Axis', group: 'Axes', defaultValue: 'µcal/s' },
        { key: 'itc_heat_y', label: 'Heat Y-Axis', group: 'Axes', defaultValue: 'kcal/mol' },
        { key: 'itc_x', label: 'Isotherm X-Axis', group: 'Axes', defaultValue: 'Molar Ratio [Ligand] / [Protein]' },
        { key: 'itc_y', label: 'Energy Y-Axis', group: 'Axes', defaultValue: 'Energy (kcal mol⁻¹)' },
        {
          key: 'itc_p0',
          label: 'Panel a Subtitle',
          group: 'Panels',
          defaultValue: `${itc.activeFit.modelLabel} (KD = ${itc.kdNm.toFixed(1)} nM, N = ${itc.nStoich.toFixed(2)})${itc.rawPowerIsSchematic ? ' · schematic power' : ''}`,
        },
        { key: 'itc_p1', label: 'Panel b Subtitle', group: 'Panels', defaultValue: 'Thermodynamic signature (±95% CI)' },
      ];
    }
    if (modality === 'dsf') {
      const fields: EditableFieldDef[] = [
        { key: 'dsf_apo', label: 'Apo Legend', group: 'Legend', defaultValue: `Apo ${dsf.tmApo.toFixed(1)}°C` },
        { key: 'dsf_lig', label: 'Ligand Legend', group: 'Legend', defaultValue: `+Lig ${dsf.tmLig.toFixed(1)}°C` },
        { key: 'dsf_x', label: 'Temperature X-Axis', group: 'Axes', defaultValue: 'Temperature (°C)' },
        { key: 'dsf_y0', label: 'Ratio Y-Axis', group: 'Axes', defaultValue: 'Ratio F350/F330' },
        { key: 'dsf_y1', label: 'Derivative Y-Axis', group: 'Axes', defaultValue: 'd(F350/F330)/dT' },
        { key: 'dsf_p0', label: 'Panel a Subtitle', group: 'Panels', defaultValue: 'Two-state Boltzmann unfolding (F350/F330)' },
        { key: 'dsf_p1', label: 'Panel b Subtitle', group: 'Panels', defaultValue: `First derivative (ΔTm = ${dsf.deltaTm >= 0 ? '+' : ''}${dsf.deltaTm.toFixed(1)} °C)` },
      ];
      if (dsf.titration) {
        fields.push(
          { key: 'dsf_titr_x', label: 'Titration X-Axis', group: 'Axes', defaultValue: '[Ligand] (µM)' },
          { key: 'dsf_titr_y', label: 'Titration Y-Axis', group: 'Axes', defaultValue: 'Tm (°C)' },
          { key: 'dsf_p2', label: 'Panel c Subtitle', group: 'Panels', defaultValue: `Thermal-shift titration (EC50,DSF = ${dsf.titration.ec50Um.value.toFixed(1)} µM)` },
        );
      }
      return fields;
    }
    return [
      ...ic50.compounds.map((c, i) => ({
        key: `dr_comp_${i}`,
        label: `Compound Legend ${i + 1}`,
        group: 'Legend' as const,
        defaultValue: c.compound,
      })),
      { key: 'dr_x', label: 'Concentration X-Axis', group: 'Axes', defaultValue: 'Concentration (nM)' },
      { key: 'dr_y', label: 'Response Y-Axis', group: 'Axes', defaultValue: ic50.responseLabel },
      { key: 'dr_pot_x', label: 'Potency X-Axis', group: 'Axes', defaultValue: 'Potency IC50 / EC50 (nM, 95% CI)' },
      { key: 'dr_p0', label: 'Panel a Subtitle', group: 'Panels', defaultValue: `${ic50.selectedModel.toUpperCase()} dose-response (replicates + mean ± SD)` },
      { key: 'dr_p1', label: 'Panel b Subtitle', group: 'Panels', defaultValue: 'Potency estimates & 95% CIs' },
    ];
  }, [modality, spr, itc, dsf, ic50]);

  // ── Left Inspector Controls ───────────────────────────────────────────────
  const analysisControls = (
    <div>
      <InspectorSection title="Biophysical Modality">
        <SegmentedControl
          layoutGroup="bind-modality"
          fullWidth
          value={modality}
          onChange={(m) => {
            setModality(m);
            setUploadError(null);
          }}
          options={[
            { value: 'spr', label: 'SPR/BLI' },
            { value: 'itc', label: 'ITC' },
            { value: 'dsf', label: 'DSF' },
            { value: 'ic50', label: 'IC50' },
          ]}
        />

        <MagneticDropZone
          compact
          accept=".csv,.tsv,.txt"
          title={`Drop ${modality === 'ic50' ? 'Dose-Response' : modality.toUpperCase()} CSV`}
          subtitle={
            modality === 'spr'
              ? 'Time_s + concentration columns (nM / µM)'
              : modality === 'itc'
                ? 'Raw Time/Power (µcal/s or µW) OR MolarRatio/Heat'
                : modality === 'dsf'
                  ? 'Temp_C + Apo & ligand conc columns'
                  : 'compound, concentration, response[, replicate]'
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

        {modality === 'spr' && (
          <div className="space-y-2 pt-1">
            <div className="text-[11px] font-medium text-[var(--text-tertiary)]">Demo datasets</div>
            <div className="grid grid-cols-2 gap-1.5">
              {(
                [
                  ['antibody', 'mAb–PD-1 (1:1)'],
                  ['smallmol', 'KRAS (1:1)'],
                  ['mtl', 'Mass Transport'],
                  ['bivalent', 'Bivalent IgG'],
                  ['heterogeneous', 'Heterogeneous'],
                ] as const
              ).map(([k, lbl]) => (
                <button
                  key={k}
                  type="button"
                  onClick={() => {
                    setCustomSpr(null);
                    setSprPreset(k);
                    setSprModelPref('auto');
                  }}
                  className={[
                    'text-[11px] font-medium py-1.5 px-2 rounded-[6px] border cursor-pointer transition-colors duration-150',
                    !customSpr && sprPreset === k
                      ? 'bg-[var(--accent)] text-white border-transparent'
                      : 'bg-[var(--bg-surface)] text-[var(--text-secondary)] border-[var(--border-hairline)] hover:text-[var(--text-primary)]',
                  ].join(' ')}
                >
                  {lbl}
                </button>
              ))}
            </div>
          </div>
        )}

        {modality === 'itc' && (
          <div className="grid grid-cols-2 gap-1.5 pt-1">
            {(
              [
                ['single', 'Single-Site Demo'],
                ['twosite', 'Two-Site Demo'],
              ] as const
            ).map(([k, lbl]) => (
              <button
                key={k}
                type="button"
                onClick={() => {
                  setCustomItc(null);
                  setItcPreset(k);
                  setItcModelPref('auto');
                  if (k === 'single') {
                    setItcParams(DEFAULT_ITC_PARAMS);
                  } else {
                    setItcParams({ cellConcUm: 25, syringeConcUm: 380, tempK: 298.15, injVolUl: 2.0, cellVolUl: 200 });
                  }
                }}
                className={[
                  'text-[11.5px] font-medium py-1.5 px-2 rounded-[6px] border cursor-pointer transition-colors duration-150',
                  !customItc && itcPreset === k
                    ? 'bg-[var(--accent)] text-white border-transparent'
                    : 'bg-[var(--bg-surface)] text-[var(--text-secondary)] border-[var(--border-hairline)] hover:text-[var(--text-primary)]',
                ].join(' ')}
              >
                {lbl}
              </button>
            ))}
          </div>
        )}

        {modality === 'ic50' && (
          <div className="pt-1 space-y-1.5">
            <div className="text-[11px] font-medium text-[var(--text-tertiary)]">Logistic regression model</div>
            <SegmentedControl
              layoutGroup="bind-dose-model"
              fullWidth
              value={doseModel}
              onChange={setDoseModel}
              options={[
                { value: '4pl', label: '4PL (Hill)' },
                { value: '5pl', label: '5PL (Richards)' },
              ]}
            />
          </div>
        )}
      </InspectorSection>

      {/* SPR Kinetic Model Selector with AIC/BIC Recommendation */}
      {modality === 'spr' && (
        <InspectorSection
          title="Kinetic Binding Model"
          right={
            <span className="inline-flex items-center gap-1 text-[10.5px] font-medium px-1.5 py-0.5 rounded bg-[var(--status-ok-soft)] text-[var(--status-ok)]">
              <Sparkles className="w-3 h-3" />
              Best: {SPR_MODEL_META[spr.recommendedModel].shortLabel}
            </span>
          }
        >
          <div className="space-y-1">
            {SPR_MODEL_ORDER.map((id) => {
              const m = spr.models[id];
              const isSelected = spr.selectedModel === id;
              return (
                <button
                  key={id}
                  type="button"
                  onClick={() => setSprModelPref(id)}
                  className={[
                    'w-full text-left px-2.5 py-1.5 rounded-[7px] border cursor-pointer transition-colors duration-150 flex items-center justify-between gap-2',
                    isSelected
                      ? 'bg-[var(--accent-soft)] border-[var(--accent)] text-[var(--text-primary)]'
                      : 'bg-[var(--bg-surface)] border-[var(--border-hairline)] text-[var(--text-secondary)] hover:border-[var(--border-medium)]',
                  ].join(' ')}
                >
                  <div className="min-w-0">
                    <div className="text-[11.5px] font-medium flex items-center gap-1.5">
                      <span>{m.modelLabel}</span>
                      {m.recommended && (
                        <span className="text-[9.5px] px-1 py-0.2 rounded bg-[var(--status-ok-soft)] text-[var(--status-ok)] font-semibold">
                          BIC★
                        </span>
                      )}
                    </div>
                    <div className="text-[10px] text-[var(--text-tertiary)] font-mono tabular-nums">
                      k={m.k} · R²={m.rSquared.toFixed(4)} · ΔBIC={m.deltaBic.toFixed(1)}
                    </div>
                  </div>
                  <span className="text-[10.5px] font-mono tabular-nums text-[var(--text-secondary)] shrink-0">
                    AICc {m.aicc.toFixed(0)}
                  </span>
                </button>
              );
            })}
          </div>
        </InspectorSection>
      )}

      {/* ITC Experimental Conditions & Model Selection */}
      {modality === 'itc' && (
        <InspectorSection
          title="ITC Conditions & Model"
          right={
            <span className="text-[10.5px] font-medium text-[var(--status-ok)]">
              BIC★ {itc.recommendedModel === 'twoSite' ? '2-Site' : '1-Site'}
            </span>
          }
        >
          <SegmentedControl
            layoutGroup="bind-itc-model"
            fullWidth
            value={itc.selectedModel}
            onChange={(m) => setItcModelPref(m)}
            options={[
              { value: 'singleSite', label: 'Single-Site' },
              { value: 'twoSite', label: 'Two Sets of Sites' },
            ]}
          />
          <div className="grid grid-cols-2 gap-2 pt-1">
            <NumberField
              label="Cell [M]₀ (µM)"
              value={itcParams.cellConcUm}
              step={1}
              min={0.1}
              max={10000}
              onChange={(cellConcUm) => setItcParams((p) => ({ ...p, cellConcUm }))}
            />
            <NumberField
              label="Syringe [L]s (µM)"
              value={itcParams.syringeConcUm}
              step={5}
              min={1}
              max={100000}
              onChange={(syringeConcUm) => setItcParams((p) => ({ ...p, syringeConcUm }))}
            />
            <NumberField
              label="Temperature (K)"
              value={itcParams.tempK}
              step={0.5}
              min={273.15}
              max={373.15}
              onChange={(tempK) => setItcParams((p) => ({ ...p, tempK }))}
            />
            <NumberField
              label="Inj. Vol (µL)"
              value={itcParams.injVolUl}
              step={0.2}
              min={0.1}
              max={50}
              onChange={(injVolUl) => setItcParams((p) => ({ ...p, injVolUl }))}
            />
          </div>
          {itc.peakWindows.length > 0 && (
            <div className="text-[11px] text-[var(--status-ok)] bg-[var(--status-ok-soft)] px-2 py-1 rounded-[6px]">
              Integrated {itc.peakWindows.length} peaks from raw differential power trace
            </div>
          )}
        </InspectorSection>
      )}

      {/* Fitted Parameters with Exact SE & 95% CI */}
      <InspectorSection title="Fitted Parameters (SE & 95% CI)">
        {modality === 'spr' && (
          <div className="divide-y divide-[var(--border-hairline)]">
            <ParamRow
              label={spr.selectedModel === 'heterogeneous' ? 'KD,1 (high-affinity)' : 'KD (kinetic)'}
              value={`${spr.kdNmEst.value.toFixed(2)} nM`}
              sub={fmtCiFixed(spr.kdNmEst, 2, 'nM')}
              accent={C.red}
            />
            <ParamRow
              label={spr.selectedModel === 'bivalent' ? 'ka1' : 'kon'}
              value={`${formatSciValue(spr.kaEst.value)} M⁻¹s⁻¹`}
              sub={fmtCiSci(spr.kaEst)}
            />
            <ParamRow
              label={spr.selectedModel === 'bivalent' ? 'kd1' : 'koff'}
              value={`${formatSciValue(spr.kdEst.value)} s⁻¹`}
              sub={fmtCiSci(spr.kdEst)}
            />
            <ParamRow
              label="Rmax"
              value={`${spr.rmaxEst.value.toFixed(1)} ${spr.unit}`}
              sub={fmtCiFixed(spr.rmaxEst, 2, spr.unit)}
            />
            {spr.activeFit.km && (
              <ParamRow
                label="km (mass transp.)"
                value={`${formatSciValue(spr.activeFit.km.value)} ${spr.unit}·M⁻¹s⁻¹`}
                sub={fmtCiSci(spr.activeFit.km)}
                accent={C.teal}
              />
            )}
            {spr.activeFit.ka2 && spr.selectedModel === 'bivalent' && (
              <>
                <ParamRow
                  label="ka2 (cross-link)"
                  value={`${formatSciValue(spr.activeFit.ka2.value)} ${spr.unit}⁻¹s⁻¹`}
                  sub={fmtCiSci(spr.activeFit.ka2)}
                />
                {spr.activeFit.kd2 && (
                  <ParamRow
                    label="kd2 (arm release)"
                    value={`${formatSciValue(spr.activeFit.kd2.value)} s⁻¹`}
                    sub={fmtCiSci(spr.activeFit.kd2)}
                  />
                )}
              </>
            )}
            {spr.activeFit.kd2Nm && spr.selectedModel === 'heterogeneous' && (
              <ParamRow
                label="KD,2 (site 2)"
                value={`${spr.activeFit.kd2Nm.value.toFixed(2)} nM`}
                sub={fmtCiFixed(spr.activeFit.kd2Nm, 2, 'nM')}
                accent={C.navy}
              />
            )}
            <ParamRow
              label="KD (steady-state)"
              value={`${spr.steadyStateKdNmEst.value.toFixed(2)} nM`}
              sub={fmtCiFixed(spr.steadyStateKdNmEst, 2, 'nM')}
            />
            <MetricRow label="Goodness of fit" value={`R² = ${spr.rSquared.toFixed(4)} · χ² = ${spr.chi2.toFixed(2)}`} />
          </div>
        )}

        {modality === 'itc' && (
          <div className="divide-y divide-[var(--border-hairline)]">
            <ParamRow
              label={itc.activeFit.site2 ? 'KD,1 (Site 1)' : 'KD (Wiseman)'}
              value={formatConcNm(itc.kdNmEst.value)}
              sub={fmtCiConc(itc.kdNmEst)}
              accent={C.red}
            />
            <ParamRow
              label={itc.activeFit.site2 ? 'Stoichiometry N₁' : 'Stoichiometry (N)'}
              value={itc.nStoichEst.value.toFixed(3)}
              sub={fmtCiFixed(itc.nStoichEst, 3)}
            />
            <ParamRow
              label={itc.activeFit.site2 ? 'ΔH₁' : 'ΔH'}
              value={`${itc.deltaHEst.value.toFixed(2)} kcal/mol`}
              sub={fmtCiFixed(itc.deltaHEst, 2)}
              accent={C.blue}
            />
            <ParamRow
              label={itc.activeFit.site2 ? '−TΔS₁' : '−TΔS'}
              value={`${itc.negTdeltaSEst.value.toFixed(2)} kcal/mol`}
              sub={fmtCiFixed(itc.negTdeltaSEst, 2)}
              accent={C.teal}
            />
            <ParamRow
              label={itc.activeFit.site2 ? 'ΔG₁' : 'ΔG'}
              value={`${itc.deltaGEst.value.toFixed(2)} kcal/mol`}
              sub={fmtCiFixed(itc.deltaGEst, 2)}
              accent={C.navy}
            />
            {itc.activeFit.site2 && (
              <>
                <ParamRow
                  label="KD,2 (Site 2)"
                  value={formatConcNm(itc.activeFit.site2.kdNm.value)}
                  sub={fmtCiConc(itc.activeFit.site2.kdNm)}
                  accent={C.orange}
                />
                <ParamRow
                  label="N₂ / ΔH₂"
                  value={`${itc.activeFit.site2.nStoich.value.toFixed(2)} · ${itc.activeFit.site2.deltaH.value.toFixed(2)} kcal/mol`}
                  sub={`N₂ ${fmtCiFixed(itc.activeFit.site2.nStoich, 2)}`}
                />
              </>
            )}
            <MetricRow label="Wiseman c / R²" value={`c = ${itc.activeFit.site1.cValue.toFixed(1)} · R² = ${itc.rSquared.toFixed(4)}`} />
          </div>
        )}

        {modality === 'dsf' && (
          <div className="divide-y divide-[var(--border-hairline)]">
            <ParamRow
              label="Tm Apo (Boltz.)"
              value={`${dsf.tmApoEst.value.toFixed(2)} °C`}
              sub={`${fmtCiFixed(dsf.tmApoEst, 2, '°C')} · 1st-deriv ${dsf.tmApoDeriv.toFixed(2)} °C`}
              accent={C.navy}
            />
            <ParamRow
              label="Tm +Lig (Boltz.)"
              value={`${dsf.tmLigEst.value.toFixed(2)} °C`}
              sub={`${fmtCiFixed(dsf.tmLigEst, 2, '°C')} · 1st-deriv ${dsf.tmLigDeriv.toFixed(2)} °C`}
              accent={C.red}
            />
            <ParamRow
              label="ΔTm (Boltz.)"
              value={`${dsf.deltaTmEst.value >= 0 ? '+' : ''}${dsf.deltaTmEst.value.toFixed(2)} °C`}
              sub={`${fmtCiFixed(dsf.deltaTmEst, 2, '°C')} · 1st-deriv ${dsf.deltaTmDeriv >= 0 ? '+' : ''}${dsf.deltaTmDeriv.toFixed(2)} °C`}
              accent={C.teal}
            />
            {dsf.titration && (
              <>
                <ParamRow
                  label="EC50,DSF (shift)"
                  value={`${dsf.titration.ec50Um.value.toFixed(2)} µM`}
                  sub={fmtCiFixed(dsf.titration.ec50Um, 2, 'µM')}
                  accent={C.blue}
                />
                <ParamRow
                  label="ΔTm,max (fit)"
                  value={`${dsf.titration.deltaTmMax.value >= 0 ? '+' : ''}${dsf.titration.deltaTmMax.value.toFixed(2)} °C`}
                  sub={fmtCiFixed(dsf.titration.deltaTmMax, 2, '°C')}
                />
              </>
            )}
          </div>
        )}

        {modality === 'ic50' && (
          <div className="divide-y divide-[var(--border-hairline)]">
            {ic50.compounds.map((comp, idx) => {
              const f = ic50.selectedModel === '5pl' ? comp.fit5pl : comp.fit4pl;
              const col = C.categorical[idx % C.categorical.length];
              const potLbl = f.direction === 'inhibition' ? 'IC50' : 'EC50';
              return (
                <div key={comp.compound} className="py-1.5 space-y-0.5">
                  <div className="flex items-center justify-between text-[11.5px] font-semibold">
                    <span className="inline-flex items-center gap-1.5 text-[var(--text-primary)] truncate">
                      <span className="w-2 h-2 rounded-full shrink-0" style={{ backgroundColor: col }} />
                      {comp.compound}
                    </span>
                    <span className="text-[10px] font-mono text-[var(--text-tertiary)]">
                      rec: {comp.recommendedModel.toUpperCase()}
                    </span>
                  </div>
                  <ParamRow
                    label={potLbl}
                    value={formatConcNm(f.ic50Nm.value)}
                    sub={fmtCiConc(f.ic50Nm)}
                    accent={col}
                  />
                  <ParamRow
                    label={`Hill${f.asymmetry ? ' / s' : ''}`}
                    value={f.asymmetry ? `${f.hill.value.toFixed(2)} / ${f.asymmetry.value.toFixed(2)}` : f.hill.value.toFixed(2)}
                    sub={`Hill ${fmtCiFixed(f.hill, 2)} · R² ${f.rSquared.toFixed(3)}`}
                  />
                </div>
              );
            })}
          </div>
        )}
      </InspectorSection>

      {modality === 'spr' && (
        <InspectorSection title="Automated QC Diagnostics">
          <div className="space-y-1.5">
            {spr.qcFlags.map((flag) => (
              <div
                key={flag.label}
                className="flex items-start gap-2 px-2.5 py-2 rounded-[8px] bg-[var(--bg-surface)] border border-[var(--border-hairline)]"
              >
                {flag.status === 'pass' ? (
                  <CheckCircle2 className="w-3.5 h-3.5 text-[var(--status-ok)] mt-0.5 shrink-0" />
                ) : (
                  <AlertTriangle className="w-3.5 h-3.5 text-[var(--status-warn)] mt-0.5 shrink-0" />
                )}
                <div className="min-w-0">
                  <div className="text-[12px] font-medium text-[var(--text-primary)] leading-tight">{flag.label}</div>
                  <div className="text-[11px] text-[var(--text-secondary)]">{flag.detail}</div>
                </div>
              </div>
            ))}
          </div>
        </InspectorSection>
      )}
    </div>
  );

  // ── Companion Publication Parameter & Model-Comparison Tables ─────────────
  const footerTables = useMemo(() => {
    const thCls = 'text-left font-semibold text-[11px] text-[var(--text-secondary)] py-1.5 px-2.5 border-b border-[var(--border-hairline)]';
    const tdCls = 'text-[11.5px] font-mono tabular-nums text-[var(--text-primary)] py-1.5 px-2.5 border-b border-[var(--border-hairline)]';

    if (modality === 'spr') {
      const f = spr.activeFit;
      const paramRows: { name: string; est: ParameterEstimate; unit: string; sci?: boolean }[] = [
        { name: spr.selectedModel === 'bivalent' ? 'ka1' : 'kon', est: f.ka, unit: 'M⁻¹s⁻¹', sci: true },
        { name: spr.selectedModel === 'bivalent' ? 'kd1' : 'koff', est: f.kd, unit: 's⁻¹', sci: true },
        { name: spr.selectedModel === 'heterogeneous' ? 'KD,1 (Site 1)' : 'KD (kinetic)', est: f.kdNm, unit: 'nM' },
        { name: 'Rmax', est: f.rmax, unit: spr.unit },
      ];
      if (f.km) paramRows.push({ name: 'km (mass transport)', est: f.km, unit: `${spr.unit}·M⁻¹s⁻¹`, sci: true });
      if (f.ka2 && spr.selectedModel === 'bivalent') paramRows.push({ name: 'ka2 (cross-linking)', est: f.ka2, unit: `${spr.unit}⁻¹s⁻¹`, sci: true });
      if (f.ka2 && spr.selectedModel === 'heterogeneous') paramRows.push({ name: 'kon,2 (Site 2)', est: f.ka2, unit: 'M⁻¹s⁻¹', sci: true });
      if (f.kd2) paramRows.push({ name: spr.selectedModel === 'bivalent' ? 'kd2 (arm release)' : 'koff,2 (Site 2)', est: f.kd2, unit: 's⁻¹', sci: true });
      if (f.kd2Nm) paramRows.push({ name: 'KD,2 (Site 2)', est: f.kd2Nm, unit: 'nM' });
      if (f.rmax1) paramRows.push({ name: 'Rmax,1 (Site 1)', est: f.rmax1, unit: spr.unit });
      if (f.rmax2) paramRows.push({ name: 'Rmax,2 (Site 2)', est: f.rmax2, unit: spr.unit });
      paramRows.push({ name: 'KD (steady-state)', est: spr.steadyStateKdNmEst, unit: 'nM' });

      return (
        <div className="grid grid-cols-1 xl:grid-cols-2 gap-3">
          <div className="rounded-[var(--radius-md)] bg-[var(--bg-surface)] border border-[var(--border-hairline)] overflow-x-auto">
            <div className="px-3 py-2 border-b border-[var(--border-hairline)] text-[12px] font-semibold text-[var(--text-primary)]">
              Parameter Estimates ({f.modelLabel}, Exact Jacobian 95% CI)
            </div>
            <table className="w-full border-collapse">
              <thead>
                <tr>
                  <th className={thCls}>Parameter</th>
                  <th className={thCls}>Estimate</th>
                  <th className={thCls}>SE</th>
                  <th className={thCls}>95% CI</th>
                  <th className={thCls}>Unit</th>
                </tr>
              </thead>
              <tbody>
                {paramRows.map((row) => (
                  <tr key={row.name}>
                    <td className={`${tdCls} font-sans font-medium`}>{row.name}</td>
                    <td className={tdCls}>{row.sci ? formatSciValue(row.est.value) : row.est.value.toFixed(2)}</td>
                    <td className={tdCls}>
                      {!Number.isFinite(row.est.se) ? 'n/a' : row.sci ? formatSciValue(row.est.se) : row.est.se.toFixed(2)}
                    </td>
                    <td className={tdCls}>
                      {!Number.isFinite(row.est.ci95[0])
                        ? 'n/a'
                        : row.sci
                          ? `${formatSciValue(row.est.ci95[0])} – ${formatSciValue(row.est.ci95[1])}`
                          : `${row.est.ci95[0].toFixed(2)} – ${row.est.ci95[1].toFixed(2)}`}
                    </td>
                    <td className={`${tdCls} text-[var(--text-secondary)]`}>{row.unit}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="rounded-[var(--radius-md)] bg-[var(--bg-surface)] border border-[var(--border-hairline)] overflow-x-auto">
            <div className="px-3 py-2 border-b border-[var(--border-hairline)] flex items-center justify-between text-[12px] font-semibold text-[var(--text-primary)]">
              <span>Global Kinetic Model Comparison (AICc / BIC)</span>
              <span className="text-[11px] font-normal text-[var(--text-secondary)]">Click row to switch model</span>
            </div>
            <table className="w-full border-collapse">
              <thead>
                <tr>
                  <th className={thCls}>Model</th>
                  <th className={thCls}>k</th>
                  <th className={thCls}>R²</th>
                  <th className={thCls}>χ²</th>
                  <th className={thCls}>AICc</th>
                  <th className={thCls}>BIC (ΔBIC)</th>
                  <th className={thCls}>wAIC</th>
                </tr>
              </thead>
              <tbody>
                {SPR_MODEL_ORDER.map((id) => {
                  const m = spr.models[id];
                  const active = spr.selectedModel === id;
                  return (
                    <tr
                      key={id}
                      onClick={() => setSprModelPref(id)}
                      className={[
                        'cursor-pointer transition-colors',
                        active ? 'bg-[var(--accent-soft)]' : 'hover:bg-[var(--bg-hover)]',
                      ].join(' ')}
                    >
                      <td className={`${tdCls} font-sans font-medium`}>
                        <span>{m.modelLabel}</span>
                        {m.recommended && (
                          <span className="ml-1.5 text-[9.5px] px-1.5 py-0.5 rounded-full bg-[var(--status-ok-soft)] text-[var(--status-ok)] font-semibold">
                            Best
                          </span>
                        )}
                      </td>
                      <td className={tdCls}>{m.k}</td>
                      <td className={tdCls}>{m.rSquared.toFixed(4)}</td>
                      <td className={tdCls}>{m.chi2.toFixed(2)}</td>
                      <td className={tdCls}>{m.aicc.toFixed(1)}</td>
                      <td className={tdCls}>
                        {m.bic.toFixed(1)} ({m.deltaBic === 0 ? '0.0' : `+${m.deltaBic.toFixed(1)}`})
                      </td>
                      <td className={tdCls}>{m.akaikeWeight.toFixed(3)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      );
    }

    if (modality === 'itc') {
      const f = itc.activeFit;
      const sites = f.site2
        ? [
            { label: 'Site 1', s: f.site1 },
            { label: 'Site 2', s: f.site2 },
          ]
        : [{ label: 'Site 1', s: f.site1 }];
      return (
        <div className="rounded-[var(--radius-md)] bg-[var(--bg-surface)] border border-[var(--border-hairline)] overflow-x-auto">
          <div className="px-3 py-2 border-b border-[var(--border-hairline)] flex flex-wrap items-center justify-between gap-2 text-[12px] font-semibold text-[var(--text-primary)]">
            <span>ITC Thermodynamic Table ({f.modelLabel} · Exact 95% CI)</span>
            <span className="text-[11px] font-normal font-mono text-[var(--text-secondary)]">
              1-Site BIC = {itc.models.singleSite.bic.toFixed(1)} · 2-Site BIC = {itc.models.twoSite.bic.toFixed(1)} (Recommended:{' '}
              {itc.recommendedModel === 'twoSite' ? 'Two Sets of Sites' : 'Single-Site'})
            </span>
          </div>
          <table className="w-full border-collapse">
            <thead>
              <tr>
                <th className={thCls}>Site</th>
                <th className={thCls}>N (95% CI)</th>
                <th className={thCls}>KD (95% CI)</th>
                <th className={thCls}>ΔH kcal/mol (95% CI)</th>
                <th className={thCls}>−TΔS kcal/mol (95% CI)</th>
                <th className={thCls}>ΔG kcal/mol (95% CI)</th>
              </tr>
            </thead>
            <tbody>
              {sites.map(({ label, s }) => (
                <tr key={label}>
                  <td className={`${tdCls} font-sans font-medium`}>{label}</td>
                  <td className={tdCls}>{formatEstimateFixed(s.nStoich, 2)}</td>
                  <td className={tdCls}>
                    {formatConcNm(s.kdNm.value)} ± {formatConcNm(s.kdNm.se)} ({formatConcNm(s.kdNm.ci95[0])}–{formatConcNm(s.kdNm.ci95[1])})
                  </td>
                  <td className={tdCls}>{formatEstimateFixed(s.deltaH, 2)}</td>
                  <td className={tdCls}>{formatEstimateFixed(s.negTdeltaS, 2)}</td>
                  <td className={tdCls}>{formatEstimateFixed(s.deltaG, 2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      );
    }

    if (modality === 'dsf') {
      return (
        <div className="rounded-[var(--radius-md)] bg-[var(--bg-surface)] border border-[var(--border-hairline)] overflow-x-auto">
          <div className="px-3 py-2 border-b border-[var(--border-hairline)] text-[12px] font-semibold text-[var(--text-primary)]">
            NanoDSF Unfolding Summary (Two-State Boltzmann Sloped-Baseline Fit vs First-Derivative Peak)
          </div>
          <table className="w-full border-collapse">
            <thead>
              <tr>
                <th className={thCls}>Condition</th>
                <th className={thCls}>[Ligand] (µM)</th>
                <th className={thCls}>Tm Boltz. (°C)</th>
                <th className={thCls}>SE (°C)</th>
                <th className={thCls}>95% CI (°C)</th>
                <th className={thCls}>Tm 1st-Deriv (°C)</th>
                <th className={thCls}>ΔTm vs Apo (°C)</th>
                <th className={thCls}>R²</th>
              </tr>
            </thead>
            <tbody>
              {dsf.curves.map((c) => {
                const dtm = c.tmBoltzmann.value - dsf.tmApo;
                return (
                  <tr key={c.label}>
                    <td className={`${tdCls} font-sans font-medium`}>{c.label}</td>
                    <td className={tdCls}>{c.concUm !== null ? c.concUm : '—'}</td>
                    <td className={tdCls}>{c.tmBoltzmann.value.toFixed(2)}</td>
                    <td className={tdCls}>{Number.isFinite(c.tmBoltzmann.se) ? c.tmBoltzmann.se.toFixed(2) : 'n/a'}</td>
                    <td className={tdCls}>
                      {Number.isFinite(c.tmBoltzmann.ci95[0])
                        ? `${c.tmBoltzmann.ci95[0].toFixed(2)} – ${c.tmBoltzmann.ci95[1].toFixed(2)}`
                        : 'n/a'}
                    </td>
                    <td className={tdCls}>{c.tmDeriv.toFixed(2)}</td>
                    <td className={tdCls}>{dtm >= 0 ? `+${dtm.toFixed(2)}` : dtm.toFixed(2)}</td>
                    <td className={tdCls}>{c.rSquared.toFixed(4)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      );
    }

    return (
      <div className="rounded-[var(--radius-md)] bg-[var(--bg-surface)] border border-[var(--border-hairline)] overflow-x-auto">
        <div className="px-3 py-2 border-b border-[var(--border-hairline)] text-[12px] font-semibold text-[var(--text-primary)]">
          Dose-Response Parameter Table ({ic50.selectedModel.toUpperCase()} Nonlinear Regression · Exact 95% CI)
        </div>
        <table className="w-full border-collapse">
          <thead>
            <tr>
              <th className={thCls}>Compound</th>
              <th className={thCls}>IC50 / EC50 (95% CI)</th>
              <th className={thCls}>Hill (95% CI)</th>
              <th className={thCls}>Bottom ± SE</th>
              <th className={thCls}>Top ± SE</th>
              {ic50.selectedModel === '5pl' && <th className={thCls}>Asymmetry s</th>}
              <th className={thCls}>R²</th>
              <th className={thCls}>AICc (4PL / 5PL)</th>
            </tr>
          </thead>
          <tbody>
            {ic50.compounds.map((c, idx) => {
              const f = ic50.selectedModel === '5pl' ? c.fit5pl : c.fit4pl;
              const col = C.categorical[idx % C.categorical.length];
              return (
                <tr key={c.compound}>
                  <td className={`${tdCls} font-sans font-medium`}>
                    <span className="inline-block w-2 h-2 rounded-full mr-1.5" style={{ backgroundColor: col }} />
                    {c.compound}
                  </td>
                  <td className={tdCls}>
                    {formatConcNm(f.ic50Nm.value)} ({formatConcNm(f.ic50Nm.ci95[0])}–{formatConcNm(f.ic50Nm.ci95[1])})
                  </td>
                  <td className={tdCls}>{formatEstimateFixed(f.hill, 2)}</td>
                  <td className={tdCls}>
                    {f.bottom.value.toFixed(1)} ± {Number.isFinite(f.bottom.se) ? f.bottom.se.toFixed(1) : 'n/a'}
                  </td>
                  <td className={tdCls}>
                    {f.top.value.toFixed(1)} ± {Number.isFinite(f.top.se) ? f.top.se.toFixed(1) : 'n/a'}
                  </td>
                  {ic50.selectedModel === '5pl' && (
                    <td className={tdCls}>{f.asymmetry ? formatEstimateFixed(f.asymmetry, 2) : '—'}</td>
                  )}
                  <td className={tdCls}>{f.rSquared.toFixed(4)}</td>
                  <td className={tdCls}>
                    {c.fit4pl.aicc.toFixed(1)} / {c.fit5pl.aicc.toFixed(1)} ({c.recommendedModel.toUpperCase()})
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    );
  }, [modality, spr, itc, dsf, ic50, C.categorical, setSprModelPref]);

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
        baseFilename={`BindMap_${modality}`}
        title={`BindMap — ${activeName}`}
        studioName="BindMap"
        storageKey={`bindmap.${modality}`}
        methodsText={methodsText}
        csvExport={csvData}
        codeExport={codeExport}
        footerExtra={footerTables}
      >
        <svg
          ref={svgRef}
          viewBox={`0 0 ${W} ${H}`}
          className="w-full h-auto block select-none"
          style={{ fontFamily: J.fontFamily }}
        >
          {!config.transparentBg && <rect data-bg="paper" x={0} y={0} width={W} height={H} fill="#FFFFFF" />}

          {/* ── SPR / BLI MULTI-PANEL PLATE ─────────────────────────────── */}
          {modality === 'spr' &&
            (() => {
              const col1W = wide ? (W - pad * 2 - gap * 2) * 0.44 : W - pad * 2;
              const col2W = wide ? (W - pad * 2 - gap * 2) * 0.27 : (W - pad * 2 - gap) / 2;
              const col3W = wide ? (W - pad * 2 - gap * 2) * 0.29 : (W - pad * 2 - gap) / 2;

              // Panel a: Global Sensorgrams + Residual strip (scaled by heightScale)
              const ax = pad + 26;
              const ay = pad + 18;
              const aw = col1W - 32;
              const ah = Math.round(112 * hs);
              const resY = ay + ah + 14;
              const resH = Math.round(36 * hs);

              const maxT = Math.max(1, ...spr.traces[0].times);
              const maxR = Math.max(spr.rmax * 1.12, ...spr.traces.flatMap((t) => t.responses), 1);
              const maxAbsRes = Math.max(2, ...spr.traces.flatMap((t) => t.residuals.map(Math.abs)));
              const tx = (t: number) => ax + (t / maxT) * aw;
              const ty = (r: number) => ay + ah - (Math.max(0, Math.min(maxR, r)) / maxR) * ah;
              const ry = (r: number) => resY + resH / 2 - (r / (maxAbsRes * 1.15)) * (resH / 2);

              // Panel b: Steady-state isotherm
              const bx0 = wide ? pad + col1W + gap : pad;
              const by0 = wide ? pad : resY + resH + 26;
              const bx = bx0 + 26;
              const by = by0 + 18;
              const bw = col2W - 32;
              const bh = Math.round(134 * hs);
              const maxC = Math.max(...spr.traces.map((t) => t.concNm)) * 1.12;

              // Panel c: Iso-affinity map (auto-ranged to keep Lead centered)
              const cx0 = wide ? bx0 + col2W + gap : pad + col2W + gap;
              const cy0 = wide ? pad : resY + resH + 26;
              const cx = cx0 + 28;
              const cy = cy0 + 18;
              const cw = col3W - 34;
              const ch = Math.round(134 * hs);
              const kaCenter = Math.round(Math.log10(Math.max(1e3, spr.ka)));
              const kdCenter = Math.round(Math.log10(Math.max(1e-5, spr.kd)));
              const logKaMin = Math.min(4, kaCenter - 1.5);
              const logKaMax = Math.max(7, kaCenter + 1.5);
              const logKdMin = Math.min(-4.5, kdCenter - 1.8);
              const logKdMax = Math.max(-1, kdCenter + 1.6);
              const mapKa = (ka: number) => cx + ((Math.log10(Math.max(1e-9, ka)) - logKaMin) / (logKaMax - logKaMin)) * cw;
              const mapKd = (kd: number) => cy + ch - ((Math.log10(Math.max(1e-9, kd)) - logKdMin) / (logKdMax - logKdMin)) * ch;

              const seriesPalette = [...C.categorical, C.darkCharcoal];
              const p0Default = `${spr.activeFit.modelLabel} · KD = ${spr.kdNm.toFixed(2)} nM`;

              return (
                <>
                  {/* PANEL a: Sensorgrams + Residual Strip */}
                  <g>
                    <text data-panel-label="true" x={pad} y={pad + 8} fontSize={J.panelLabelPt} fontWeight="bold" fill={C.charcoal}>
                      {formatPanelLabel(0, J)}
                    </text>
                    <text
                      x={pad + 11}
                      y={pad + 8}
                      fontSize={J.annotationPt}
                      fill={C.muted}
                      {...labels.bindSvgText('spr_p0', 'Panel a Subtitle', p0Default)}
                    >
                      {labels.get('spr_p0', p0Default)}
                    </text>

                    {/* Dissociation vertical dashed line */}
                    <line
                      x1={tx(spr.dissocTime)}
                      y1={ay}
                      x2={tx(spr.dissocTime)}
                      y2={ay + ah}
                      stroke={C.muted}
                      strokeWidth={0.55}
                      strokeDasharray="2.5,2"
                    />
                    <text x={tx(spr.dissocTime) + 2.5} y={ay + 7} fontSize={fMin(5)} fill={C.muted}>
                      Dissoc. ({spr.dissocTime} s)
                    </text>

                    {/* Raw curves + overlaid global ODE fit + residuals */}
                    {spr.traces.map((tr, idx) => {
                      const col = seriesPalette[idx % seriesPalette.length];
                      const rawPts = tr.times.map((t, i) => `${tx(t).toFixed(1)},${ty(tr.responses[i]).toFixed(1)}`).join(' ');
                      const fitPts = tr.times.map((t, i) => `${tx(t).toFixed(1)},${ty(tr.fitted[i]).toFixed(1)}`).join(' ');
                      const resPts = tr.times.map((t, i) => `${tx(t).toFixed(1)},${ry(tr.residuals[i]).toFixed(1)}`).join(' ');
                      return (
                        <g key={tr.concNm}>
                          <polyline points={rawPts} fill="none" stroke={col} strokeWidth={J.dataStrokePt} strokeOpacity={0.55} />
                          <polyline points={fitPts} fill="none" stroke={C.charcoal} strokeWidth={0.75 * config.lineScale} />
                          <polyline points={resPts} fill="none" stroke={col} strokeWidth={0.65} strokeOpacity={0.8} />
                        </g>
                      );
                    })}

                    {/* Compact legend in top right of panel a */}
                    {spr.traces.slice(-4).reverse().map((tr, k) => {
                      const idx = spr.traces.indexOf(tr);
                      const lKey = `spr_conc_${tr.concNm}`;
                      return (
                        <g key={tr.concNm} transform={`translate(${ax + aw - 38}, ${ay + 12 + k * 8.5})`}>
                          <line x1={0} y1={0} x2={8} y2={0} stroke={seriesPalette[idx % seriesPalette.length]} strokeWidth={J.dataStrokePt} />
                          <text
                            x={11}
                            y={2}
                            fontSize={fMin(J.legendPt)}
                            fill={C.charcoal}
                            {...labels.bindSvgText(lKey, `Trace Legend (${tr.label})`, tr.label)}
                          >
                            {labels.get(lKey, tr.label)}
                          </text>
                        </g>
                      );
                    })}

                    {/* Axes for Sensorgram */}
                    <line x1={ax} y1={ay} x2={ax} y2={ay + ah} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
                    <line x1={ax} y1={ay + ah} x2={ax + aw} y2={ay + ah} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
                    {[0, 0.5, 1].map((f) => (
                      <g key={f}>
                        <line x1={ax - 2} y1={ay + (1 - f) * ah} x2={ax} y2={ay + (1 - f) * ah} stroke={C.charcoal} strokeWidth={0.5} />
                        <text x={ax - 4} y={ay + (1 - f) * ah + 1.8} textAnchor="end" fontSize={fMin(J.tickLabelPt)} fill={C.charcoal}>
                          {Math.round(f * maxR)}
                        </text>
                      </g>
                    ))}
                    <text
                      x={pad + 6}
                      y={ay + ah / 2}
                      textAnchor="middle"
                      fontSize={J.axisTitlePt}
                      fill={C.charcoal}
                      transform={`rotate(-90 ${pad + 6} ${ay + ah / 2})`}
                      {...labels.bindSvgText('spr_y', 'Sensorgram Y-Axis', `Response (${spr.unit})`)}
                    >
                      {labels.get('spr_y', `Response (${spr.unit})`)}
                    </text>

                    {/* Residual Strip Axes */}
                    <line x1={ax} y1={resY + resH / 2} x2={ax + aw} y2={resY + resH / 2} stroke={C.grid} strokeWidth={0.6} />
                    <line x1={ax} y1={resY} x2={ax} y2={resY + resH} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
                    <line x1={ax} y1={resY + resH} x2={ax + aw} y2={resY + resH} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
                    <text x={ax - 4} y={resY + 4} textAnchor="end" fontSize={fMin(5)} fill={C.muted}>
                      +{maxAbsRes.toFixed(0)}
                    </text>
                    <text x={ax - 4} y={resY + resH / 2 + 1.5} textAnchor="end" fontSize={fMin(5)} fill={C.muted}>
                      0
                    </text>
                    <text x={ax - 4} y={resY + resH} textAnchor="end" fontSize={fMin(5)} fill={C.muted}>
                      -{maxAbsRes.toFixed(0)}
                    </text>
                    <text
                      x={pad + 6}
                      y={resY + resH / 2}
                      textAnchor="middle"
                      fontSize={fMin(5.5)}
                      fill={C.muted}
                      transform={`rotate(-90 ${pad + 6} ${resY + resH / 2})`}
                    >
                      Resid.
                    </text>
                    {[0, 0.5, 1].map((f) => (
                      <g key={f}>
                        <line x1={ax + f * aw} y1={resY + resH} x2={ax + f * aw} y2={resY + resH + 2} stroke={C.charcoal} strokeWidth={0.5} />
                        <text x={ax + f * aw} y={resY + resH + 8} textAnchor="middle" fontSize={fMin(J.tickLabelPt)} fill={C.charcoal}>
                          {Math.round(f * maxT)}
                        </text>
                      </g>
                    ))}
                    <text
                      x={ax + aw / 2}
                      y={resY + resH + 16}
                      textAnchor="middle"
                      fontSize={J.axisTitlePt}
                      fill={C.charcoal}
                      {...labels.bindSvgText('spr_x', 'Sensorgram X-Axis', 'Time (s)')}
                    >
                      {labels.get('spr_x', 'Time (s)')}
                    </text>
                  </g>

                  {/* PANEL b: Steady-State Equilibrium Affinity */}
                  <g>
                    <text data-panel-label="true" x={bx0} y={by0 + 8} fontSize={J.panelLabelPt} fontWeight="bold" fill={C.charcoal}>
                      {formatPanelLabel(1, J)}
                    </text>
                    <text
                      x={bx0 + 11}
                      y={by0 + 8}
                      fontSize={J.annotationPt}
                      fill={C.muted}
                      {...labels.bindSvgText('spr_p1', 'Panel b Subtitle', 'Steady-state affinity')}
                    >
                      {labels.get('spr_p1', 'Steady-state affinity')}
                    </text>

                    <polyline
                      points={Array.from({ length: 44 }, (_, k) => {
                        const c = (k / 43) * maxC;
                        const r = (spr.steadyStateRmax * c) / (spr.steadyStateKdNm + c);
                        return `${(bx + (c / maxC) * bw).toFixed(1)},${(by + bh - (Math.min(maxR, r) / maxR) * bh).toFixed(1)}`;
                      }).join(' ')}
                      fill="none"
                      stroke={C.navy}
                      strokeWidth={J.dataStrokePt}
                    />
                    {spr.steadyStateKdNm < maxC && (
                      <line
                        x1={bx + (spr.steadyStateKdNm / maxC) * bw}
                        y1={by + bh - (Math.min(maxR, spr.steadyStateRmax * 0.5) / maxR) * bh}
                        x2={bx + (spr.steadyStateKdNm / maxC) * bw}
                        y2={by + bh}
                        stroke={C.red}
                        strokeWidth={0.7}
                        strokeDasharray="2,2"
                      />
                    )}
                    {spr.traces.map((tr) => {
                      const idx = tr.times.findIndex((t) => t >= spr.dissocTime);
                      const req = tr.responses[idx >= 0 ? idx : tr.responses.length - 1] || 0;
                      return (
                        <circle
                          key={tr.concNm}
                          cx={bx + (tr.concNm / maxC) * bw}
                          cy={by + bh - (Math.max(0, Math.min(maxR, req)) / maxR) * bh}
                          r={2.2}
                          fill={C.blue}
                          stroke={C.charcoal}
                          strokeWidth={0.5}
                        />
                      );
                    })}
                    <text x={bx + bw - 3} y={by + bh - 14} textAnchor="end" fontSize={fMin(J.annotationPt)} fontWeight="bold" fill={C.red}>
                      KD = {spr.steadyStateKdNm.toFixed(1)} nM
                    </text>
                    {Number.isFinite(spr.steadyStateKdNmEst.ci95[0]) && (
                      <text x={bx + bw - 3} y={by + bh - 6} textAnchor="end" fontSize={fMin(5)} fill={C.muted}>
                        95% CI {spr.steadyStateKdNmEst.ci95[0].toFixed(1)}–{spr.steadyStateKdNmEst.ci95[1].toFixed(1)} nM
                      </text>
                    )}
                    <line x1={bx} y1={by} x2={bx} y2={by + bh} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
                    <line x1={bx} y1={by + bh} x2={bx + bw} y2={by + bh} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
                    {[0, 0.5, 1].map((f) => (
                      <g key={f}>
                        <text x={bx + f * bw} y={by + bh + 8} textAnchor="middle" fontSize={fMin(J.tickLabelPt)} fill={C.charcoal}>
                          {Math.round(f * maxC)}
                        </text>
                        <text x={bx - 3.5} y={by + (1 - f) * bh + 1.8} textAnchor="end" fontSize={fMin(J.tickLabelPt)} fill={C.charcoal}>
                          {Math.round(f * maxR)}
                        </text>
                      </g>
                    ))}
                    <text
                      x={bx + bw / 2}
                      y={by + bh + 16}
                      textAnchor="middle"
                      fontSize={J.axisTitlePt}
                      fill={C.charcoal}
                      {...labels.bindSvgText('ss_x', 'Steady-State X-Axis', 'Analyte (nM)')}
                    >
                      {labels.get('ss_x', 'Analyte (nM)')}
                    </text>
                    <text
                      x={bx0 + 6}
                      y={by + bh / 2}
                      textAnchor="middle"
                      fontSize={J.axisTitlePt}
                      fill={C.charcoal}
                      transform={`rotate(-90 ${bx0 + 6} ${by + bh / 2})`}
                      {...labels.bindSvgText('ss_y', 'Steady-State Y-Axis', `Req (${spr.unit})`)}
                    >
                      {labels.get('ss_y', `Req (${spr.unit})`)}
                    </text>
                  </g>

                  {/* PANEL c: Iso-Affinity kon / koff Kinetic Map */}
                  <g>
                    <text data-panel-label="true" x={cx0} y={cy0 + 8} fontSize={J.panelLabelPt} fontWeight="bold" fill={C.charcoal}>
                      {formatPanelLabel(2, J)}
                    </text>
                    <text
                      x={cx0 + 11}
                      y={cy0 + 8}
                      fontSize={J.annotationPt}
                      fill={C.muted}
                      {...labels.bindSvgText('spr_p2', 'Panel c Subtitle', 'Iso-affinity kinetic map')}
                    >
                      {labels.get('spr_p2', 'Iso-affinity kinetic map')}
                    </text>

                    {[
                      { kdM: 1e-9, lbl: '1 nM' },
                      { kdM: 1e-8, lbl: '10 nM' },
                      { kdM: 1e-7, lbl: '100 nM' },
                    ].map(({ kdM, lbl }) => {
                      const logKD = Math.log10(kdM);
                      const pts: [number, number][] = [];
                      for (let lka = logKaMin; lka <= logKaMax; lka += 0.25) {
                        const lkd = lka + logKD;
                        if (lkd >= logKdMin && lkd <= logKdMax) {
                          pts.push([mapKa(Math.pow(10, lka)), mapKd(Math.pow(10, lkd))]);
                        }
                      }
                      if (pts.length < 2) return null;
                      const last = pts[pts.length - 1];
                      return (
                        <g key={lbl}>
                          <line x1={pts[0][0]} y1={pts[0][1]} x2={last[0]} y2={last[1]} stroke={C.grid} strokeWidth={0.7} strokeDasharray="2.5,2" />
                          <text x={last[0] - 2} y={last[1] - 2} textAnchor="end" fontSize={fMin(5)} fill={C.muted}>
                            {lbl}
                          </text>
                        </g>
                      );
                    })}

                    {/* Exact 95% CI crosshairs on Lead point */}
                    {Number.isFinite(spr.kaEst.ci95[0]) && Number.isFinite(spr.kdEst.ci95[0]) && (() => {
                      const xLo = Math.max(cx + 2, Math.min(cx + cw - 2, mapKa(spr.kaEst.ci95[0])));
                      const xHi = Math.max(cx + 2, Math.min(cx + cw - 2, mapKa(spr.kaEst.ci95[1])));
                      const yLo = Math.max(cy + 2, Math.min(cy + ch - 2, mapKd(spr.kdEst.ci95[0])));
                      const yHi = Math.max(cy + 2, Math.min(cy + ch - 2, mapKd(spr.kdEst.ci95[1])));
                      const px = Math.max(cx + 4, Math.min(cx + cw - 4, mapKa(spr.ka)));
                      const py = Math.max(cy + 4, Math.min(cy + ch - 4, mapKd(spr.kd)));
                      return (
                        <g>
                          <line x1={xLo} y1={py} x2={xHi} y2={py} stroke={C.red} strokeWidth={0.8} />
                          <line x1={px} y1={yLo} x2={px} y2={yHi} stroke={C.red} strokeWidth={0.8} />
                        </g>
                      );
                    })()}

                    {spr.isoCandidates.map((cand, cIdx) => {
                      const px = Math.max(cx + 4, Math.min(cx + cw - 4, mapKa(cand.ka)));
                      const py = Math.max(cy + 4, Math.min(cy + ch - 4, mapKd(cand.kd)));
                      const alignRight = px > cx + cw * 0.55;
                      const dy = cand.highlight ? -5.5 : 1.8;
                      const lblText = labels.get(`iso_${cIdx}`, cand.name);
                      return (
                        <g key={cand.name}>
                          <circle
                            cx={px}
                            cy={py}
                            r={cand.highlight ? 3.2 : 2.1}
                            fill={cand.highlight ? C.red : C.teal}
                            stroke="#FFFFFF"
                            strokeWidth={0.7}
                          />
                          <text
                            x={cand.highlight ? px : alignRight ? px - 4.5 : px + 4.5}
                            y={py + dy}
                            textAnchor={cand.highlight ? 'middle' : alignRight ? 'end' : 'start'}
                            fontSize={fMin(5.2)}
                            fontWeight={cand.highlight ? 'bold' : 'normal'}
                            fill={cand.highlight ? C.red : C.charcoal}
                            stroke="#FFFFFF"
                            strokeWidth={1.8}
                            paintOrder="stroke"
                            {...labels.bindSvgText(`iso_${cIdx}`, `Iso-Affinity Legend ${cIdx + 1}`, cand.name)}
                          >
                            {lblText}
                          </text>
                        </g>
                      );
                    })}

                    <line x1={cx} y1={cy} x2={cx} y2={cy + ch} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
                    <line x1={cx} y1={cy + ch} x2={cx + cw} y2={cy + ch} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
                    {Array.from({ length: Math.floor(logKaMax) - Math.ceil(logKaMin) + 1 }, (_, i) => Math.ceil(logKaMin) + i).map((e) => (
                      <text key={e} x={mapKa(Math.pow(10, e))} y={cy + ch + 8} textAnchor="middle" fontSize={fMin(J.tickLabelPt)} fill={C.charcoal}>
                        10^{e}
                      </text>
                    ))}
                    {Array.from({ length: Math.floor(logKdMax) - Math.ceil(logKdMin) + 1 }, (_, i) => Math.ceil(logKdMin) + i).map((e) => (
                      <text key={e} x={cx - 3.5} y={mapKd(Math.pow(10, e)) + 1.8} textAnchor="end" fontSize={fMin(J.tickLabelPt)} fill={C.charcoal}>
                        10^{e}
                      </text>
                    ))}
                    <text
                      x={cx + cw / 2}
                      y={cy + ch + 16}
                      textAnchor="middle"
                      fontSize={J.axisTitlePt}
                      fill={C.charcoal}
                      {...labels.bindSvgText('iso_x', 'Iso-Affinity X-Axis', 'kon (M⁻¹s⁻¹)')}
                    >
                      {labels.get('iso_x', 'kon (M⁻¹s⁻¹)')}
                    </text>
                    <text
                      x={cx0 + 6}
                      y={cy + ch / 2}
                      textAnchor="middle"
                      fontSize={J.axisTitlePt}
                      fill={C.charcoal}
                      transform={`rotate(-90 ${cx0 + 6} ${cy + ch / 2})`}
                      {...labels.bindSvgText('iso_y', 'Iso-Affinity Y-Axis', 'koff (s⁻¹)')}
                    >
                      {labels.get('iso_y', 'koff (s⁻¹)')}
                    </text>
                  </g>
                </>
              );
            })()}

          {/* ── ITC THERMOGRAM + ISOTHERM + THERMODYNAMIC SIGNATURE ─────── */}
          {modality === 'itc' &&
            (() => {
              const leftW = wide ? (W - pad * 2 - gap) * 0.64 : W - pad * 2;
              const rightX = wide ? pad + leftW + gap : pad;
              const rightW = wide ? W - rightX - pad : W - pad * 2;

              const ax = pad + 30;
              const topY = pad + 18;
              const topH = Math.round(58 * hs);
              const botY = topY + topH + 14;
              const botH = Math.round(92 * hs);
              const aw = leftW - 36;

              const minP = Math.min(-0.05, ...itc.rawPowerUcal);
              const maxP = Math.max(0.05, ...itc.rawPowerUcal);
              const pRange = Math.max(0.1, maxP - minP);
              const maxT = Math.max(1, ...itc.rawTimeMin);
              const mapTime = (t: number) => ax + (t / maxT) * aw;
              const mapPwr = (p: number) => topY + topH - 4 - ((p - minP) / pRange) * (topH - 8);
              const rawPts = itc.rawTimeMin
                .map((t, i) => `${mapTime(t).toFixed(1)},${mapPwr(itc.rawPowerUcal[i]).toFixed(1)}`)
                .join(' ');

              const maxX = Math.max(1, ...itc.molarRatios) * 1.06;
              const allHeats = [...itc.heatsKcalMol, ...itc.fittedHeats, 0];
              const minH = Math.min(...allHeats) - Math.max(0.8, Math.abs(Math.min(...allHeats)) * 0.1);
              const maxH = Math.max(...allHeats) + Math.max(0.8, Math.abs(Math.max(...allHeats)) * 0.15);
              const hSpan = Math.max(1, maxH - minH);
              const mapX = (x: number) => ax + (x / maxX) * aw;
              const mapH = (h: number) => botY + botH - 4 - ((h - minH) / hSpan) * (botH - 8);

              // Panel b: Thermodynamic signature (Site 1, or Site 1 + Site 2 grouped)
              const bx = rightX + 28;
              const by = wide ? pad + 18 : botY + botH + 30;
              const bw = rightW - 34;
              const bh = Math.round(158 * hs);
              const s1 = itc.activeFit.site1;
              const s2 = itc.activeFit.site2;
              const groups = [
                { lbl: 'ΔG', est1: s1.deltaG, est2: s2?.deltaG, col: C.navy },
                { lbl: 'ΔH', est1: s1.deltaH, est2: s2?.deltaH, col: C.blue },
                { lbl: '−TΔS', est1: s1.negTdeltaS, est2: s2?.negTdeltaS, col: C.teal },
              ];
              const barVals = groups.flatMap((g) => [
                g.est1.value,
                ...(Number.isFinite(g.est1.ci95[0]) ? g.est1.ci95 : []),
                ...(g.est2 ? [g.est2.value, ...(Number.isFinite(g.est2.ci95[0]) ? g.est2.ci95 : [])] : []),
              ]);
              const maxBarPos = Math.max(4, ...barVals.filter((v) => v > 0), 0) * 1.25;
              const maxBarNeg = Math.max(4, ...barVals.filter((v) => v < 0).map(Math.abs), 0) * 1.25;
              const totalBarSpan = maxBarPos + maxBarNeg;
              const mapBarY = (v: number) => by + 8 + ((maxBarPos - v) / totalBarSpan) * (bh - 16);
              const zeroY = mapBarY(0);

              const itcP0Def = `${itc.activeFit.modelLabel} (KD = ${formatConcNm(itc.kdNm, 1)}, N = ${itc.nStoich.toFixed(2)})${itc.rawPowerIsSchematic ? ' · schematic power' : ''}`;

              return (
                <>
                  <g>
                    <text data-panel-label="true" x={pad} y={pad + 8} fontSize={J.panelLabelPt} fontWeight="bold" fill={C.charcoal}>
                      {formatPanelLabel(0, J)}
                    </text>
                    <text
                      x={pad + 11}
                      y={pad + 8}
                      fontSize={J.annotationPt}
                      fill={C.muted}
                      {...labels.bindSvgText('itc_p0', 'Panel a Subtitle', itcP0Def)}
                    >
                      {labels.get('itc_p0', itcP0Def)}
                    </text>

                    {/* Highlight integrated peak windows if integrated from raw thermogram */}
                    {itc.peakWindows.map((pw) => (
                      <rect
                        key={pw.injection}
                        x={mapTime(pw.tStartMin)}
                        y={topY + 2}
                        width={Math.max(0.8, mapTime(pw.tEndMin) - mapTime(pw.tStartMin))}
                        height={topH - 4}
                        fill={C.blue}
                        fillOpacity={0.09}
                      />
                    ))}
                    <line x1={ax} y1={mapPwr(0)} x2={ax + aw} y2={mapPwr(0)} stroke={C.grid} strokeWidth={0.5} />
                    <polyline points={rawPts} fill="none" stroke={C.charcoal} strokeWidth={0.75 * config.lineScale} />
                    {itc.rawPowerIsSchematic && (
                      <text x={ax + aw - 2} y={topY + 7} textAnchor="end" fontSize={fMin(5)} fill={C.muted}>
                        Schematic power (isotherm CSV)
                      </text>
                    )}
                    <line x1={ax} y1={topY} x2={ax} y2={topY + topH} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
                    <line x1={ax} y1={topY + topH} x2={ax + aw} y2={topY + topH} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
                    <text
                      x={pad + 6}
                      y={topY + topH / 2}
                      textAnchor="middle"
                      fontSize={fMin(J.tickLabelPt)}
                      fill={C.charcoal}
                      transform={`rotate(-90 ${pad + 6} ${topY + topH / 2})`}
                      {...labels.bindSvgText('itc_pwr_y', 'Power Y-Axis', 'µcal/s')}
                    >
                      {labels.get('itc_pwr_y', 'µcal/s')}
                    </text>

                    {/* Integrated isotherm */}
                    <line x1={ax} y1={mapH(0)} x2={ax + aw} y2={mapH(0)} stroke={C.grid} strokeWidth={0.6} strokeDasharray="2,2" />
                    <polyline
                      points={itc.molarRatios.map((x, i) => `${mapX(x).toFixed(1)},${mapH(itc.fittedHeats[i]).toFixed(1)}`).join(' ')}
                      fill="none"
                      stroke={C.red}
                      strokeWidth={J.dataStrokePt}
                    />
                    {itc.molarRatios.map((x, i) => (
                      <circle key={i} cx={mapX(x)} cy={mapH(itc.heatsKcalMol[i])} r={2.1} fill={C.blue} stroke={C.charcoal} strokeWidth={0.45} />
                    ))}
                    <line x1={ax} y1={botY} x2={ax} y2={botY + botH} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
                    <line x1={ax} y1={botY + botH} x2={ax + aw} y2={botY + botH} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
                    {[0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5].filter((v) => v <= maxX).map((v) => (
                      <text key={v} x={mapX(v)} y={botY + botH + 8} textAnchor="middle" fontSize={fMin(J.tickLabelPt)} fill={C.charcoal}>
                        {v.toFixed(1)}
                      </text>
                    ))}
                    {[minH, 0, maxH]
                      .filter((v, idx, arr) => idx === 0 || Math.abs(v - arr[idx - 1]) > hSpan * 0.18)
                      .map((v, idx) => (
                        <text key={idx} x={ax - 3.5} y={mapH(v) + 1.8} textAnchor="end" fontSize={fMin(J.tickLabelPt)} fill={C.charcoal}>
                          {v.toFixed(0)}
                        </text>
                      ))}
                    <text
                      x={ax + aw / 2}
                      y={botY + botH + 16}
                      textAnchor="middle"
                      fontSize={J.axisTitlePt}
                      fill={C.charcoal}
                      {...labels.bindSvgText('itc_x', 'Isotherm X-Axis', 'Molar Ratio [Ligand] / [Protein]')}
                    >
                      {labels.get('itc_x', 'Molar Ratio [Ligand] / [Protein]')}
                    </text>
                    <text
                      x={pad + 6}
                      y={botY + botH / 2}
                      textAnchor="middle"
                      fontSize={fMin(J.tickLabelPt)}
                      fill={C.charcoal}
                      transform={`rotate(-90 ${pad + 6} ${botY + botH / 2})`}
                      {...labels.bindSvgText('itc_heat_y', 'Heat Y-Axis', 'kcal/mol')}
                    >
                      {labels.get('itc_heat_y', 'kcal/mol')}
                    </text>
                  </g>

                  {/* Panel b: Thermodynamic Signature with 95% CI error bars */}
                  <g>
                    <text data-panel-label="true" x={rightX} y={(wide ? pad : by - 10) + 8} fontSize={J.panelLabelPt} fontWeight="bold" fill={C.charcoal}>
                      {formatPanelLabel(1, J)}
                    </text>
                    <text
                      x={rightX + 11}
                      y={(wide ? pad : by - 10) + 8}
                      fontSize={J.annotationPt}
                      fill={C.muted}
                      {...labels.bindSvgText('itc_p1', 'Panel b Subtitle', 'Thermodynamic signature (±95% CI)')}
                    >
                      {labels.get('itc_p1', 'Thermodynamic signature (±95% CI)')}
                    </text>

                    <line x1={bx} y1={zeroY} x2={bx + bw} y2={zeroY} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
                    <line x1={bx} y1={by} x2={bx} y2={by + bh} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
                    {[-25, -20, -15, -10, -5, 0, 5, 10, 15, 20].filter((v) => v >= -maxBarNeg * 0.95 && v <= maxBarPos * 0.95).map((v) => (
                      <g key={v}>
                        <line x1={bx - 2} y1={mapBarY(v)} x2={bx} y2={mapBarY(v)} stroke={C.charcoal} strokeWidth={0.5} />
                        <text x={bx - 3.5} y={mapBarY(v) + 1.8} textAnchor="end" fontSize={fMin(J.tickLabelPt)} fill={C.charcoal}>
                          {v}
                        </text>
                      </g>
                    ))}

                    {groups.map((g, i) => {
                      const slotW = bw / 3;
                      const cxSlot = bx + i * slotW + slotW / 2;
                      const renderBar = (est: ParameterEstimate, xLeft: number, barW: number, fill: string, opacity = 1) => {
                        const yVal = mapBarY(est.value);
                        const yTop = Math.min(zeroY, yVal);
                        const hPx = Math.max(0.5, Math.abs(yVal - zeroY));
                        const hasCi = Number.isFinite(est.ci95[0]) && Number.isFinite(est.ci95[1]);
                        const ciLoY = hasCi ? Math.max(by + 2, Math.min(by + bh - 2, mapBarY(est.ci95[0]))) : yVal;
                        const ciHiY = hasCi ? Math.max(by + 2, Math.min(by + bh - 2, mapBarY(est.ci95[1]))) : yVal;
                        return (
                          <g>
                            <rect x={xLeft} y={yTop} width={barW} height={hPx} fill={fill} fillOpacity={opacity} />
                            {hasCi && (
                              <g stroke={C.charcoal} strokeWidth={0.7}>
                                <line x1={xLeft + barW / 2} y1={ciLoY} x2={xLeft + barW / 2} y2={ciHiY} />
                                <line x1={xLeft + barW / 2 - 2.2} y1={ciLoY} x2={xLeft + barW / 2 + 2.2} y2={ciLoY} />
                                <line x1={xLeft + barW / 2 - 2.2} y1={ciHiY} x2={xLeft + barW / 2 + 2.2} y2={ciHiY} />
                              </g>
                            )}
                            <text
                              x={xLeft + barW / 2}
                              y={est.value >= 0 ? Math.min(yTop, ciHiY) - 2.5 : Math.max(yTop + hPx, ciLoY) + 6.5}
                              textAnchor="middle"
                              fontSize={fMin(5)}
                              fontWeight="bold"
                              fill={fill}
                            >
                              {est.value.toFixed(1)}
                            </text>
                          </g>
                        );
                      };

                      return (
                        <g key={g.lbl}>
                          {g.est2 ? (
                            <>
                              {renderBar(g.est1, cxSlot - slotW * 0.34, slotW * 0.3, g.col, 1)}
                              {renderBar(g.est2, cxSlot + slotW * 0.04, slotW * 0.3, g.col, 0.45)}
                            </>
                          ) : (
                            renderBar(g.est1, cxSlot - slotW * 0.25, slotW * 0.5, g.col, 1)
                          )}
                          <text x={cxSlot} y={by + bh + 9} textAnchor="middle" fontSize={fMin(J.tickLabelPt)} fill={C.charcoal}>
                            {g.lbl}
                          </text>
                        </g>
                      );
                    })}
                    {s2 && (
                      <text x={bx + bw} y={by + 7} textAnchor="end" fontSize={fMin(5)} fill={C.muted}>
                        Solid: Site 1 · Light: Site 2
                      </text>
                    )}
                    <text
                      x={rightX + 6}
                      y={by + bh / 2}
                      textAnchor="middle"
                      fontSize={J.axisTitlePt}
                      fill={C.charcoal}
                      transform={`rotate(-90 ${rightX + 6} ${by + bh / 2})`}
                      {...labels.bindSvgText('itc_y', 'Energy Y-Axis', 'Energy (kcal mol⁻¹)')}
                    >
                      {labels.get('itc_y', 'Energy (kcal mol⁻¹)')}
                    </text>
                  </g>
                </>
              );
            })()}

          {/* ── NANODSF BOLTZMANN + DERIVATIVE + MULTI-CONC SHIFT ───────── */}
          {modality === 'dsf' &&
            (() => {
              const hasTitr = !!dsf.titration;
              const nCols = wide ? (hasTitr ? 3 : 2) : 1;
              const colW = wide ? (W - pad * 2 - gap * (nCols - 1)) / nCols : W - pad * 2;
              const panelH = Math.round(118 * hs);

              const minT = Math.min(...dsf.temps);
              const maxT = Math.max(...dsf.temps);
              const allRatios = dsf.curves.flatMap((c) => c.ratio);
              const minR = Math.min(...allRatios) * 0.96;
              const maxR = Math.max(...allRatios) * 1.04;
              const allDerivs = dsf.curves.flatMap((c) => c.deriv);
              const minD = Math.min(0, ...allDerivs) * 1.15;
              const maxD = Math.max(0.005, ...allDerivs) * 1.15;
              const dSpan = Math.max(0.005, maxD - minD);

              const p1x0 = pad, p1y0 = pad;
              const p1x = p1x0 + 28, p1y = p1y0 + 18, p1w = colW - 34;

              const p2x0 = wide ? pad + colW + gap : pad;
              const p2y0 = wide ? pad : p1y + panelH + 26;
              const p2x = p2x0 + 28, p2y = p2y0 + 18, p2w = colW - 34;

              const p3x0 = wide ? pad + (colW + gap) * 2 : pad;
              const p3y0 = wide ? pad : p2y + panelH + 26;
              const p3x = p3x0 + 28, p3y = p3y0 + 18, p3w = colW - 34;

              const mapX1 = (t: number) => p1x + ((t - minT) / Math.max(1, maxT - minT)) * p1w;
              const mapY1 = (v: number) => p1y + panelH - ((v - minR) / Math.max(1e-4, maxR - minR)) * panelH;
              const mapX2 = (t: number) => p2x + ((t - minT) / Math.max(1, maxT - minT)) * p2w;
              const mapY2 = (v: number) => p2y + panelH - ((v - minD) / dSpan) * panelH;

              const curveColors = [C.navy, C.blue, C.teal, C.orange, C.red];

              return (
                <>
                  {/* Panel a: Unfolding ratio + Boltzmann fits */}
                  <g>
                    <text data-panel-label="true" x={p1x0} y={p1y0 + 8} fontSize={J.panelLabelPt} fontWeight="bold" fill={C.charcoal}>
                      {formatPanelLabel(0, J)}
                    </text>
                    <text
                      x={p1x0 + 11}
                      y={p1y0 + 8}
                      fontSize={J.annotationPt}
                      fill={C.muted}
                      {...labels.bindSvgText('dsf_p0', 'Panel a Subtitle', 'Two-state Boltzmann unfolding (F350/F330)')}
                    >
                      {labels.get('dsf_p0', 'Two-state Boltzmann unfolding (F350/F330)')}
                    </text>

                    {dsf.curves.map((curve, idx) => {
                      const isEnd = idx === 0 || idx === dsf.curves.length - 1;
                      const col = idx === 0 ? C.navy : idx === dsf.curves.length - 1 ? C.red : curveColors[idx % curveColors.length];
                      const rawPts = dsf.temps.map((t, i) => `${mapX1(t).toFixed(1)},${mapY1(curve.ratio[i]).toFixed(1)}`).join(' ');
                      const fitPts = dsf.temps.map((t, i) => `${mapX1(t).toFixed(1)},${mapY1(curve.fitted[i]).toFixed(1)}`).join(' ');
                      return (
                        <g key={curve.label}>
                          <polyline points={rawPts} fill="none" stroke={col} strokeWidth={isEnd ? J.dataStrokePt : 0.75} strokeOpacity={isEnd ? 0.55 : 0.45} />
                          <polyline points={fitPts} fill="none" stroke={col} strokeWidth={isEnd ? J.dataStrokePt : 0.75} />
                        </g>
                      );
                    })}

                    <line x1={p1x} y1={p1y} x2={p1x} y2={p1y + panelH} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
                    <line x1={p1x} y1={p1y + panelH} x2={p1x + p1w} y2={p1y + panelH} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
                    {[30, 50, 70, 90].filter((t) => t >= minT && t <= maxT).map((t) => (
                      <text key={t} x={mapX1(t)} y={p1y + panelH + 8} textAnchor="middle" fontSize={fMin(J.tickLabelPt)} fill={C.charcoal}>
                        {t}
                      </text>
                    ))}
                    {[0, 0.5, 1].map((f) => (
                      <text key={f} x={p1x - 3.5} y={p1y + (1 - f) * panelH + 1.8} textAnchor="end" fontSize={fMin(J.tickLabelPt)} fill={C.charcoal}>
                        {(minR + f * (maxR - minR)).toFixed(2)}
                      </text>
                    ))}
                    <text
                      x={p1x + p1w / 2}
                      y={p1y + panelH + 16}
                      textAnchor="middle"
                      fontSize={J.axisTitlePt}
                      fill={C.charcoal}
                      {...labels.bindSvgText('dsf_x', 'Temperature X-Axis', 'Temperature (°C)')}
                    >
                      {labels.get('dsf_x', 'Temperature (°C)')}
                    </text>
                    <text
                      x={p1x0 + 6}
                      y={p1y + panelH / 2}
                      textAnchor="middle"
                      fontSize={J.axisTitlePt}
                      fill={C.charcoal}
                      transform={`rotate(-90 ${p1x0 + 6} ${p1y + panelH / 2})`}
                      {...labels.bindSvgText('dsf_y0', 'Ratio Y-Axis', 'Ratio F350/F330')}
                    >
                      {labels.get('dsf_y0', 'Ratio F350/F330')}
                    </text>
                  </g>

                  {/* Panel b: First Derivative Tm Shift */}
                  <g>
                    <text data-panel-label="true" x={p2x0} y={p2y0 + 8} fontSize={J.panelLabelPt} fontWeight="bold" fill={C.charcoal}>
                      {formatPanelLabel(1, J)}
                    </text>
                    <text
                      x={p2x0 + 11}
                      y={p2y0 + 8}
                      fontSize={J.annotationPt}
                      fill={C.muted}
                      {...labels.bindSvgText('dsf_p1', 'Panel b Subtitle', `First derivative (ΔTm = ${dsf.deltaTm >= 0 ? '+' : ''}${dsf.deltaTm.toFixed(1)} °C)`)}
                    >
                      {labels.get('dsf_p1', `First derivative (ΔTm = ${dsf.deltaTm >= 0 ? '+' : ''}${dsf.deltaTm.toFixed(1)} °C)`)}
                    </text>

                    <line x1={mapX2(dsf.tmApo)} y1={p2y} x2={mapX2(dsf.tmApo)} y2={p2y + panelH} stroke={C.navy} strokeWidth={0.7} strokeDasharray="2.5,2" />
                    <line x1={mapX2(dsf.tmLig)} y1={p2y} x2={mapX2(dsf.tmLig)} y2={p2y + panelH} stroke={C.red} strokeWidth={0.7} strokeDasharray="2.5,2" />
                    {dsf.curves.map((curve, idx) => {
                      const isEnd = idx === 0 || idx === dsf.curves.length - 1;
                      const col = idx === 0 ? C.navy : idx === dsf.curves.length - 1 ? C.red : curveColors[idx % curveColors.length];
                      return (
                        <polyline
                          key={curve.label}
                          points={dsf.temps.map((t, i) => `${mapX2(t).toFixed(1)},${mapY2(curve.deriv[i]).toFixed(1)}`).join(' ')}
                          fill="none"
                          stroke={col}
                          strokeWidth={isEnd ? J.dataStrokePt : 0.7}
                          strokeOpacity={isEnd ? 1 : 0.5}
                        />
                      );
                    })}

                    <text
                      x={mapX2(dsf.tmApo) + (dsf.tmApo <= dsf.tmLig ? -3 : 3)}
                      y={p2y + 10}
                      textAnchor={dsf.tmApo <= dsf.tmLig ? 'end' : 'start'}
                      fontSize={fMin(5.5)}
                      fontWeight="bold"
                      fill={C.navy}
                      {...labels.bindSvgText('dsf_apo', 'Apo Legend', `Apo ${dsf.tmApo.toFixed(1)}°C`)}
                    >
                      {labels.get('dsf_apo', `Apo ${dsf.tmApo.toFixed(1)}°C`)}
                    </text>
                    <text
                      x={mapX2(dsf.tmLig) + (dsf.tmLig >= dsf.tmApo ? 3 : -3)}
                      y={p2y + 10}
                      textAnchor={dsf.tmLig >= dsf.tmApo ? 'start' : 'end'}
                      fontSize={fMin(5.5)}
                      fontWeight="bold"
                      fill={C.red}
                      {...labels.bindSvgText('dsf_lig', 'Ligand Legend', `+Lig ${dsf.tmLig.toFixed(1)}°C`)}
                    >
                      {labels.get('dsf_lig', `+Lig ${dsf.tmLig.toFixed(1)}°C`)}
                    </text>

                    <line x1={p2x} y1={p2y} x2={p2x} y2={p2y + panelH} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
                    <line x1={p2x} y1={p2y + panelH} x2={p2x + p2w} y2={p2y + panelH} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
                    {[30, 50, 70, 90].filter((t) => t >= minT && t <= maxT).map((t) => (
                      <text key={t} x={mapX2(t)} y={p2y + panelH + 8} textAnchor="middle" fontSize={fMin(J.tickLabelPt)} fill={C.charcoal}>
                        {t}
                      </text>
                    ))}
                    <text x={p2x + p2w / 2} y={p2y + panelH + 16} textAnchor="middle" fontSize={J.axisTitlePt} fill={C.charcoal}>
                      {labels.get('dsf_x', 'Temperature (°C)')}
                    </text>
                    <text
                      x={p2x0 + 6}
                      y={p2y + panelH / 2}
                      textAnchor="middle"
                      fontSize={J.axisTitlePt}
                      fill={C.charcoal}
                      transform={`rotate(-90 ${p2x0 + 6} ${p2y + panelH / 2})`}
                      {...labels.bindSvgText('dsf_y1', 'Derivative Y-Axis', 'd(F350/F330)/dT')}
                    >
                      {labels.get('dsf_y1', 'd(F350/F330)/dT')}
                    </text>
                  </g>

                  {/* Panel c: Multi-concentration Tm vs [Ligand] thermal-shift plot */}
                  {dsf.titration && (() => {
                    const titr = dsf.titration;
                    const posPts = titr.points.filter((pt) => pt.concUm > 0);
                    const logMin = Math.floor(Math.log10(Math.min(...posPts.map((pt) => pt.concUm)))) - 0.8;
                    const logMax = Math.ceil(Math.log10(Math.max(...posPts.map((pt) => pt.concUm)))) + 0.2;
                    const tmVals = titr.points.flatMap((pt) => [pt.tmBoltz.value, pt.tmDeriv]);
                    const tmMin = Math.floor(Math.min(...tmVals) - 1.5);
                    const tmMax = Math.ceil(Math.max(...tmVals) + 1.5);
                    const mapLogC = (cUm: number) => {
                      const lc = cUm <= 0 ? logMin : Math.log10(cUm);
                      return p3x + ((lc - logMin) / Math.max(1, logMax - logMin)) * p3w;
                    };
                    const mapTm = (tm: number) => p3y + panelH - ((tm - tmMin) / Math.max(1, tmMax - tmMin)) * panelH;

                    const fitCurvePts = Array.from({ length: 48 }, (_, k) => {
                      const lc = logMin + (k / 47) * (logMax - logMin);
                      const c = Math.pow(10, lc);
                      const tm = titr.tm0.value + (titr.deltaTmMax.value * c) / (titr.ec50Um.value + c);
                      return `${mapLogC(c).toFixed(1)},${mapTm(tm).toFixed(1)}`;
                    }).join(' ');

                    const p2Default = `Thermal-shift titration (EC50,DSF = ${titr.ec50Um.value.toFixed(1)} µM)`;
                    return (
                      <g>
                        <text data-panel-label="true" x={p3x0} y={p3y0 + 8} fontSize={J.panelLabelPt} fontWeight="bold" fill={C.charcoal}>
                          {formatPanelLabel(2, J)}
                        </text>
                        <text
                          x={p3x0 + 11}
                          y={p3y0 + 8}
                          fontSize={J.annotationPt}
                          fill={C.muted}
                          {...labels.bindSvgText('dsf_p2', 'Panel c Subtitle', p2Default)}
                        >
                          {labels.get('dsf_p2', p2Default)}
                        </text>

                        <polyline points={fitCurvePts} fill="none" stroke={C.teal} strokeWidth={J.dataStrokePt} />
                        {titr.points.map((pt) => {
                          const px = mapLogC(pt.concUm);
                          const py = mapTm(pt.tmBoltz.value);
                          const hasCi = Number.isFinite(pt.tmBoltz.ci95[0]) && Number.isFinite(pt.tmBoltz.ci95[1]);
                          return (
                            <g key={pt.label}>
                              {hasCi && (
                                <line
                                  x1={px}
                                  y1={mapTm(pt.tmBoltz.ci95[0])}
                                  x2={px}
                                  y2={mapTm(pt.tmBoltz.ci95[1])}
                                  stroke={C.charcoal}
                                  strokeWidth={0.7}
                                />
                              )}
                              <circle cx={px} cy={py} r={2.2} fill={C.red} stroke="#FFFFFF" strokeWidth={0.5} />
                              {/* Open square for 1st-derivative Tm */}
                              <rect
                                x={px - 1.6}
                                y={mapTm(pt.tmDeriv) - 1.6}
                                width={3.2}
                                height={3.2}
                                fill="none"
                                stroke={C.navy}
                                strokeWidth={0.6}
                              />
                            </g>
                          );
                        })}

                        <text x={p3x + p3w - 2} y={p3y + panelH - 12} textAnchor="end" fontSize={fMin(5)} fill={C.red}>
                          ● Boltz. Tm (±95% CI)
                        </text>
                        <text x={p3x + p3w - 2} y={p3y + panelH - 5} textAnchor="end" fontSize={fMin(5)} fill={C.navy}>
                          □ 1st-deriv Tm
                        </text>

                        <line x1={p3x} y1={p3y} x2={p3x} y2={p3y + panelH} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
                        <line x1={p3x} y1={p3y + panelH} x2={p3x + p3w} y2={p3y + panelH} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
                        {titr.points.some((pt) => pt.concUm <= 0) && (
                          <text x={mapLogC(0)} y={p3y + panelH + 8} textAnchor="middle" fontSize={fMin(J.tickLabelPt)} fill={C.charcoal}>
                            Apo
                          </text>
                        )}
                        {[-1, 0, 1, 2, 3].filter((e) => e >= logMin + 0.35 && e <= logMax).map((e) => (
                          <text key={e} x={mapLogC(Math.pow(10, e))} y={p3y + panelH + 8} textAnchor="middle" fontSize={fMin(J.tickLabelPt)} fill={C.charcoal}>
                            {e < 0 ? Math.pow(10, e).toFixed(1) : Math.pow(10, e).toFixed(0)}
                          </text>
                        ))}
                        {[0, 0.5, 1].map((f) => (
                          <text key={f} x={p3x - 3.5} y={p3y + (1 - f) * panelH + 1.8} textAnchor="end" fontSize={fMin(J.tickLabelPt)} fill={C.charcoal}>
                            {(tmMin + f * (tmMax - tmMin)).toFixed(0)}
                          </text>
                        ))}
                        <text
                          x={p3x + p3w / 2}
                          y={p3y + panelH + 16}
                          textAnchor="middle"
                          fontSize={J.axisTitlePt}
                          fill={C.charcoal}
                          {...labels.bindSvgText('dsf_titr_x', 'Titration X-Axis', '[Ligand] (µM)')}
                        >
                          {labels.get('dsf_titr_x', '[Ligand] (µM)')}
                        </text>
                        <text
                          x={p3x0 + 6}
                          y={p3y + panelH / 2}
                          textAnchor="middle"
                          fontSize={J.axisTitlePt}
                          fill={C.charcoal}
                          transform={`rotate(-90 ${p3x0 + 6} ${p3y + panelH / 2})`}
                          {...labels.bindSvgText('dsf_titr_y', 'Titration Y-Axis', 'Tm (°C)')}
                        >
                          {labels.get('dsf_titr_y', 'Tm (°C)')}
                        </text>
                      </g>
                    );
                  })()}
                </>
              );
            })()}

          {/* ── DOSE-RESPONSE (4PL / 5PL) MULTI-COMPOUND PLATE ──────────── */}
          {modality === 'ic50' &&
            (() => {
              const leftW = wide ? (W - pad * 2 - gap) * 0.62 : W - pad * 2;
              const rightX = wide ? pad + leftW + gap : pad;
              const rightW = wide ? W - rightX - pad : W - pad * 2;

              const ax = pad + 28;
              const ay = pad + 18;
              const aw = leftW - 34;
              const ah = Math.round(142 * hs);

              const hasVeh = ic50.compounds.some((c) => c.concSummaries.some((s) => s.concNm <= 0));
              const logMin = Math.floor(Math.log10(Math.max(1e-4, ic50.minPosConcNm))) - (hasVeh ? 0.8 : 0.4);
              const logMax = Math.ceil(Math.log10(Math.max(1, ic50.maxConcNm))) + 0.3;
              const yMin = Math.min(0, Math.floor(ic50.minResp - 8));
              const yMax = Math.max(105, Math.ceil(ic50.maxResp + 8));
              const mapX = (cNm: number) =>
                ax + ((cNm <= 0 ? 0 : (Math.log10(Math.max(Math.pow(10, logMin), cNm)) - logMin) / Math.max(1, logMax - logMin))) * aw;
              const mapY = (y: number) => ay + ah - ((y - yMin) / Math.max(1, yMax - yMin)) * ah;

              // Panel b: Potency forest/interval plot (log IC50 with 95% CI)
              const bx = rightX + 54;
              const by = wide ? pad + 18 : ay + ah + 32;
              const bw = Math.max(50, rightW - 62);
              const bh = Math.round(142 * hs);

              const activeFits = ic50.compounds.map((c) => (ic50.selectedModel === '5pl' ? c.fit5pl : c.fit4pl));
              const ciVals = activeFits.flatMap((f) => [
                f.ic50Nm.value,
                ...(Number.isFinite(f.ic50Nm.ci95[0]) && f.ic50Nm.ci95[0] > 0 ? [f.ic50Nm.ci95[0]] : []),
                ...(Number.isFinite(f.ic50Nm.ci95[1]) && f.ic50Nm.ci95[1] > 0 ? [f.ic50Nm.ci95[1]] : []),
              ]);
              const potLogMin = Math.floor(Math.log10(Math.max(1e-3, Math.min(...ciVals)))) - 0.4;
              const potLogMax = Math.ceil(Math.log10(Math.max(1, Math.max(...ciVals)))) + 0.5;
              const mapPotX = (cNm: number) =>
                bx + ((Math.log10(Math.max(1e-6, cNm)) - potLogMin) / Math.max(1, potLogMax - potLogMin)) * bw;

              const drP0Def = `${ic50.selectedModel.toUpperCase()} dose-response (replicates + mean ± SD)`;

              return (
                <>
                  {/* Panel a: Overlaid Dose-Response Curves */}
                  <g>
                    <text data-panel-label="true" x={pad} y={pad + 8} fontSize={J.panelLabelPt} fontWeight="bold" fill={C.charcoal}>
                      {formatPanelLabel(0, J)}
                    </text>
                    <text
                      x={pad + 11}
                      y={pad + 8}
                      fontSize={J.annotationPt}
                      fill={C.muted}
                      {...labels.bindSvgText('dr_p0', 'Panel a Subtitle', drP0Def)}
                    >
                      {labels.get('dr_p0', drP0Def)}
                    </text>

                    {/* Horizontal 50% response guide */}
                    {50 >= yMin && 50 <= yMax && (
                      <line x1={ax} y1={mapY(50)} x2={ax + aw} y2={mapY(50)} stroke={C.grid} strokeWidth={0.65} strokeDasharray="2.5,2" />
                    )}

                    {ic50.compounds.map((comp, idx) => {
                      const col = C.categorical[idx % C.categorical.length];
                      const fit = activeFits[idx];
                      const curvePts = Array.from({ length: 64 }, (_, k) => {
                        const lc = logMin + (k / 63) * (logMax - logMin);
                        const c = Math.pow(10, lc);
                        const y = evalDoseFit(fit, c);
                        return `${mapX(c).toFixed(1)},${mapY(Math.max(yMin, Math.min(yMax, y))).toFixed(1)}`;
                      }).join(' ');

                      const icX = mapX(fit.ic50Nm.value);
                      const icY = mapY(0.5 * (fit.top.value + fit.bottom.value));

                      return (
                        <g key={comp.compound}>
                          {/* Individual replicate dots */}
                          {comp.points.map((pt, pIdx) => {
                            const jitter = ((pIdx % 3) - 1) * 1.4;
                            return (
                              <circle
                                key={pIdx}
                                cx={mapX(pt.concNm) + jitter}
                                cy={mapY(pt.response)}
                                r={1.45}
                                fill={col}
                                fillOpacity={0.38}
                              />
                            );
                          })}
                          {/* Mean +/- SD error bars & markers */}
                          {comp.concSummaries.map((s) => {
                              const mx = mapX(s.concNm);
                              const my = mapY(s.mean);
                              const sdLo = mapY(Math.max(yMin, s.mean - s.sd));
                              const sdHi = mapY(Math.min(yMax, s.mean + s.sd));
                              return (
                                <g key={s.concNm}>
                                  {s.n > 1 && Number.isFinite(s.sd) && s.sd > 0 && (
                                    <g stroke={col} strokeWidth={0.65}>
                                      <line x1={mx} y1={sdLo} x2={mx} y2={sdHi} />
                                      <line x1={mx - 1.8} y1={sdLo} x2={mx + 1.8} y2={sdLo} />
                                      <line x1={mx - 1.8} y1={sdHi} x2={mx + 1.8} y2={sdHi} />
                                    </g>
                                  )}
                                  <circle cx={mx} cy={my} r={2.0} fill={col} stroke="#FFFFFF" strokeWidth={0.5} />
                                </g>
                              );
                            })}
                          {/* Fitted 4PL / 5PL curve */}
                          <polyline points={curvePts} fill="none" stroke={col} strokeWidth={J.dataStrokePt} />
                          {/* IC50 drop line */}
                          {icX >= ax && icX <= ax + aw && (
                            <line
                              x1={icX}
                              y1={icY}
                              x2={icX}
                              y2={ay + ah}
                              stroke={col}
                              strokeWidth={0.6}
                              strokeDasharray="2,2"
                              strokeOpacity={0.75}
                            />
                          )}
                        </g>
                      );
                    })}

                    {/* Compact editable legend */}
                    {ic50.compounds.slice(0, 5).map((comp, idx) => {
                      const col = C.categorical[idx % C.categorical.length];
                      const fit = activeFits[idx];
                      return (
                        <g key={comp.compound} transform={`translate(${ax + 6}, ${ay + ah - 8 - (Math.min(5, ic50.compounds.length) - 1 - idx) * 9})`}>
                          <line x1={0} y1={0} x2={9} y2={0} stroke={col} strokeWidth={J.dataStrokePt} />
                          <circle cx={4.5} cy={0} r={1.8} fill={col} />
                          <text
                            x={12}
                            y={2}
                            fontSize={fMin(J.legendPt)}
                            fill={C.charcoal}
                            {...labels.bindSvgText(`dr_comp_${idx}`, `Compound Legend ${idx + 1}`, comp.compound)}
                          >
                            {labels.get(`dr_comp_${idx}`, comp.compound)} ({formatConcNm(fit.ic50Nm.value, 1)})
                          </text>
                        </g>
                      );
                    })}

                    {/* Axes */}
                    <line x1={ax} y1={ay} x2={ax} y2={ay + ah} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
                    <line x1={ax} y1={ay + ah} x2={ax + aw} y2={ay + ah} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
                    {hasVeh && (
                      <text x={ax} y={ay + ah + 8} textAnchor="middle" fontSize={fMin(J.tickLabelPt)} fill={C.charcoal}>
                        Veh
                      </text>
                    )}
                    {Array.from({ length: Math.floor(logMax) - Math.ceil(logMin) + 1 }, (_, i) => Math.ceil(logMin) + i).map((e) => {
                      const x = mapX(Math.pow(10, e));
                      if (x < ax + (hasVeh ? 12 : 0) || x > ax + aw) return null;
                      return (
                        <g key={e}>
                          <line x1={x} y1={ay + ah} x2={x} y2={ay + ah + 2} stroke={C.charcoal} strokeWidth={0.5} />
                          <text x={x} y={ay + ah + 8} textAnchor="middle" fontSize={fMin(J.tickLabelPt)} fill={C.charcoal}>
                            {e >= 0 && e <= 3 ? Math.pow(10, e).toFixed(0) : `10^${e}`}
                          </text>
                        </g>
                      );
                    })}
                    {[0, 25, 50, 75, 100].filter((v) => v >= yMin && v <= yMax).map((v) => (
                      <g key={v}>
                        <line x1={ax - 2} y1={mapY(v)} x2={ax} y2={mapY(v)} stroke={C.charcoal} strokeWidth={0.5} />
                        <text x={ax - 3.5} y={mapY(v) + 1.8} textAnchor="end" fontSize={fMin(J.tickLabelPt)} fill={C.charcoal}>
                          {v}
                        </text>
                      </g>
                    ))}
                    <text
                      x={ax + aw / 2}
                      y={ay + ah + 16}
                      textAnchor="middle"
                      fontSize={J.axisTitlePt}
                      fill={C.charcoal}
                      {...labels.bindSvgText('dr_x', 'Concentration X-Axis', 'Concentration (nM)')}
                    >
                      {labels.get('dr_x', 'Concentration (nM)')}
                    </text>
                    <text
                      x={pad + 6}
                      y={ay + ah / 2}
                      textAnchor="middle"
                      fontSize={J.axisTitlePt}
                      fill={C.charcoal}
                      transform={`rotate(-90 ${pad + 6} ${ay + ah / 2})`}
                      {...labels.bindSvgText('dr_y', 'Response Y-Axis', ic50.responseLabel)}
                    >
                      {labels.get('dr_y', ic50.responseLabel)}
                    </text>
                  </g>

                  {/* Panel b: Potency Forest Plot with Exact 95% CI Whiskers */}
                  <g>
                    <text data-panel-label="true" x={rightX} y={(wide ? pad : by - 10) + 8} fontSize={J.panelLabelPt} fontWeight="bold" fill={C.charcoal}>
                      {formatPanelLabel(1, J)}
                    </text>
                    <text
                      x={rightX + 11}
                      y={(wide ? pad : by - 10) + 8}
                      fontSize={J.annotationPt}
                      fill={C.muted}
                      {...labels.bindSvgText('dr_p1', 'Panel b Subtitle', 'Potency estimates & 95% CIs')}
                    >
                      {labels.get('dr_p1', 'Potency estimates & 95% CIs')}
                    </text>

                    {ic50.compounds.map((comp, idx) => {
                      const col = C.categorical[idx % C.categorical.length];
                      const fit = activeFits[idx];
                      const rowH = bh / Math.max(1, ic50.compounds.length);
                      const py = by + idx * rowH + rowH * 0.5;
                      const px = Math.max(bx + 2, Math.min(bx + bw - 2, mapPotX(fit.ic50Nm.value)));
                      const hasCi =
                        Number.isFinite(fit.ic50Nm.ci95[0]) &&
                        Number.isFinite(fit.ic50Nm.ci95[1]) &&
                        fit.ic50Nm.ci95[0] > 0;
                      const ciLoX = hasCi ? Math.max(bx, Math.min(bx + bw, mapPotX(fit.ic50Nm.ci95[0]))) : px;
                      const ciHiX = hasCi ? Math.max(bx, Math.min(bx + bw, mapPotX(fit.ic50Nm.ci95[1]))) : px;

                      return (
                        <g key={comp.compound}>
                          <line x1={bx} y1={py} x2={bx + bw} y2={py} stroke={C.grid} strokeWidth={0.5} />
                          <text x={bx - 4} y={py + 1.8} textAnchor="end" fontSize={fMin(5.2)} fill={C.charcoal}>
                            {labels.get(`dr_comp_${idx}`, comp.compound).slice(0, 14)}
                          </text>
                          {hasCi && (
                            <g stroke={col} strokeWidth={1.1 * config.lineScale}>
                              <line x1={ciLoX} y1={py} x2={ciHiX} y2={py} />
                              <line x1={ciLoX} y1={py - 2.5} x2={ciLoX} y2={py + 2.5} />
                              <line x1={ciHiX} y1={py - 2.5} x2={ciHiX} y2={py + 2.5} />
                            </g>
                          )}
                          <circle cx={px} cy={py} r={2.6} fill={col} stroke="#FFFFFF" strokeWidth={0.6} />
                          <text x={px} y={py - 5} textAnchor="middle" fontSize={fMin(5)} fontWeight="bold" fill={col}>
                            {formatConcNm(fit.ic50Nm.value, 1)}
                          </text>
                          <text x={px} y={py + 9.5} textAnchor="middle" fontSize={fMin(5)} fill={C.muted}>
                            h = {fit.hill.value.toFixed(2)}
                          </text>
                        </g>
                      );
                    })}

                    <line x1={bx} y1={by} x2={bx} y2={by + bh} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
                    <line x1={bx} y1={by + bh} x2={bx + bw} y2={by + bh} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
                    {Array.from({ length: Math.floor(potLogMax) - Math.ceil(potLogMin) + 1 }, (_, i) => Math.ceil(potLogMin) + i).map((e) => {
                      const x = mapPotX(Math.pow(10, e));
                      if (x < bx || x > bx + bw) return null;
                      return (
                        <g key={e}>
                          <line x1={x} y1={by + bh} x2={x} y2={by + bh + 2} stroke={C.charcoal} strokeWidth={0.5} />
                          <text x={x} y={by + bh + 8} textAnchor="middle" fontSize={fMin(J.tickLabelPt)} fill={C.charcoal}>
                            {e >= 0 && e <= 3 ? Math.pow(10, e).toFixed(0) : `10^${e}`}
                          </text>
                        </g>
                      );
                    })}
                    <text
                      x={bx + bw / 2}
                      y={by + bh + 16}
                      textAnchor="middle"
                      fontSize={J.axisTitlePt}
                      fill={C.charcoal}
                      {...labels.bindSvgText('dr_pot_x', 'Potency X-Axis', 'Potency IC50 / EC50 (nM, 95% CI)')}
                    >
                      {labels.get('dr_pot_x', 'Potency IC50 / EC50 (nM, 95% CI)')}
                    </text>
                  </g>
                </>
              );
            })()}
        </svg>
      </PublicationFrame>
    </StudioWorkbench>
  );
};
