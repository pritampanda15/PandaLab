/**
 * BiophysMap Publication-Grade Nature-Style SVG Figure Plates
 * Strictly adheres to PandaLab STUDIO_CONTRACT.md & Nature_Figure_SKILL.md:
 *  - Coordinates in points (W = config.widthPt), heights scaled by config.heightScale
 *  - Journal typography (J.panelLabelPt bold, J.axisTitlePt, J.tickLabelPt >= 5 pt)
 *  - Active palette colors only (C = config.colors), flat vector geometry (zero filters/gradients)
 *  - Open L-axes (right secondary axis only on SEC-MALS molar mass overlay)
 *  - All panel subtitles, axis titles, and legend labels editable & draggable via useFigureLabels
 */

import React from 'react';
import { FigureConfig, formatPanelLabel } from '../../lib/journalPresets';
import { EditableFieldDef, FigureLabelController } from '../../components/shared/InlineFigureEditor';
import type { CdAnalysisResult } from './cdEngine';
import type { DlsAnalysisResult, DlsDistributionMode } from './dlsEngine';
import type { SecMalsAnalysisResult } from './secmalsEngine';

const min5 = (pt: number) => Math.max(5.0, Number(pt.toFixed(2)));

/** Generate clean human-friendly linear ticks within [min, max]. */
function niceTicks(min: number, max: number, target = 4): number[] {
  if (!Number.isFinite(min) || !Number.isFinite(max) || max <= min) return [min || 0];
  const span = max - min;
  const rough = span / Math.max(2, target);
  const mag = Math.pow(10, Math.floor(Math.log10(rough)));
  const norm = rough / mag;
  const step = norm <= 1.5 ? mag : norm <= 3.5 ? 2 * mag : norm <= 7.5 ? 5 * mag : 10 * mag;
  const start = Math.ceil((min - step * 1e-6) / step) * step;
  const ticks: number[] = [];
  for (let v = start; v <= max + step * 1e-6; v += step) {
    ticks.push(Math.abs(v) < step * 1e-6 ? 0 : Number(v.toPrecision(6)));
    if (ticks.length > 10) break;
  }
  return ticks.length >= 2 ? ticks : [min, max];
}

function fmtTick(v: number): string {
  if (Math.abs(v) < 1e-9) return '0';
  if (Math.abs(v) >= 100 || Number.isInteger(v)) return String(Math.round(v));
  if (Math.abs(v) >= 10) return v.toFixed(1).replace(/\.0$/, '');
  return v.toFixed(2).replace(/0+$/, '').replace(/\.$/, '');
}

/** Build segmented polyline strings skipping null/NaN values. */
function buildPolylineSegments(
  xs: number[],
  ys: (number | null)[],
  mapX: (x: number) => number,
  mapY: (y: number) => number,
): string[] {
  const segs: string[] = [];
  let cur: string[] = [];
  for (let i = 0; i < xs.length; i++) {
    const y = ys[i];
    if (y !== null && Number.isFinite(y) && Number.isFinite(xs[i])) {
      cur.push(`${mapX(xs[i]).toFixed(1)},${mapY(y).toFixed(1)}`);
    } else if (cur.length > 0) {
      if (cur.length >= 2) segs.push(cur.join(' '));
      cur = [];
    }
  }
  if (cur.length >= 2) segs.push(cur.join(' '));
  return segs;
}

// ─────────────────────────────────────────────────────────────────────────────
// 1. CIRCULAR DICHROISM (CD) MULTI-PANEL FIGURE
// ─────────────────────────────────────────────────────────────────────────────

export function getCdEditableFields(cd: CdAnalysisResult): EditableFieldDef[] {
  return [
    { key: 'cd_leg_obs', label: 'Observed CD Legend', group: 'Legend', defaultValue: 'Observed [θ]' },
    { key: 'cd_leg_fit', label: 'NNLS Fit Legend', group: 'Legend', defaultValue: 'NNLS fit' },
    { key: 'cd_leg_cy', label: 'Chen–Yang Ref Legend', group: 'Legend', defaultValue: `Chen–Yang α (${cd.secondary.chenYangHelixPct.toFixed(0)}%)` },
    { key: 'cd_ax_wl', label: 'Spectrum X-Axis', group: 'Axes', defaultValue: 'Wavelength (nm)' },
    { key: 'cd_ax_mre', label: 'Spectrum Y-Axis', group: 'Axes', defaultValue: '[θ]MRW (×10³ deg cm² dmol⁻¹)' },
    { key: 'cd_ax_ht', label: 'HT Strip Y-Axis', group: 'Axes', defaultValue: 'HT (V)' },
    { key: 'cd_ax_ss_y', label: 'Structure Y-Axis', group: 'Axes', defaultValue: 'Secondary structure (%)' },
    { key: 'cd_ax_melt_x', label: 'Melt X-Axis', group: 'Axes', defaultValue: 'Temperature (°C)' },
    { key: 'cd_ax_melt_y', label: 'Melt Y-Axis', group: 'Axes', defaultValue: '[θ]222 (×10³)' },
    { key: 'cd_p0', label: 'Panel a Subtitle', group: 'Panels', defaultValue: `Far-UV CD spectrum · NRMSD = ${cd.secondary.nrmsd.toFixed(3)}` },
    { key: 'cd_p1', label: 'Panel b Subtitle', group: 'Panels', defaultValue: 'NNLS deconvolution' },
    { key: 'cd_p2', label: 'Panel c Subtitle', group: 'Panels', defaultValue: `Thermal melt · Tm = ${cd.melt.tmC.toFixed(1)} °C` },
  ];
}

export const CdFigureSvg: React.FC<{
  svgRef: React.RefObject<SVGSVGElement | null>;
  config: FigureConfig;
  labels: FigureLabelController;
  cd: CdAnalysisResult;
}> = ({ svgRef, config, labels, cd }) => {
  const C = config.colors;
  const J = config.journal;
  const W = config.widthPt;
  const hs = config.heightScale;
  const pad = 12;
  const gap = 12;
  const threeCol = W >= 420;
  const twoRow = !threeCol && W >= 240;

  const specPlotH = Math.round(112 * hs);
  const htStripH = cd.htV ? Math.round(34 * hs) : 0;
  const htGap = cd.htV ? 12 : 0;
  const panelATotalH = 18 + specPlotH + htGap + htStripH + 22;
  const sidePlotH = Math.round(126 * hs);
  const sideTotalH = 18 + sidePlotH + 26;

  const H = threeCol
    ? Math.max(panelATotalH, sideTotalH) + pad * 2
    : twoRow
      ? pad * 2 + panelATotalH + gap + sideTotalH
      : pad * 2 + panelATotalH + gap + sideTotalH + gap + sideTotalH;

  // Panel bounding boxes
  const availW = W - pad * 2;
  const col1W = threeCol ? (availW - gap * 2) * 0.45 : availW;
  const col2W = threeCol ? (availW - gap * 2) * 0.25 : twoRow ? (availW - gap) * 0.47 : availW;
  const col3W = threeCol ? (availW - gap * 2) * 0.30 : twoRow ? (availW - gap) * 0.53 : availW;

  // Panel a geometry
  const ax0 = pad;
  const ay0 = pad;
  const ax = ax0 + 30;
  const ay = ay0 + 18;
  const aw = Math.max(40, col1W - 36);
  const ah = specPlotH;
  const htY = ay + ah + htGap;

  // Panel b geometry
  const bx0 = threeCol ? pad + col1W + gap : pad;
  const by0 = threeCol ? pad : pad + panelATotalH + gap;
  const bx = bx0 + 26;
  const by = by0 + 18;
  const bw = Math.max(40, col2W - 32);
  const bh = threeCol ? specPlotH + htGap + htStripH - 4 : sidePlotH;

  // Panel c geometry
  const cx0 = threeCol ? bx0 + col2W + gap : twoRow ? pad + col2W + gap : pad;
  const cy0 = threeCol ? pad : twoRow ? by0 : by0 + sideTotalH + gap;
  const cx = cx0 + 28;
  const cy = cy0 + 18;
  const cw = Math.max(40, col3W - 34);
  const ch = bh;

  // Data ranges for Panel a (MRE in units of 10^3 deg cm^2 dmol^-1)
  const wlMin = Math.min(...cd.wavelengthNm);
  const wlMax = Math.max(...cd.wavelengthNm);
  const mreK = cd.mre.map((v) => v / 1000);
  const fitK = cd.secondary.fittedMre.map((v) => v / 1000);
  const rawMinM = Math.min(...mreK, ...fitK, -5);
  const rawMaxM = Math.max(...mreK, ...fitK, 5);
  const mPad = Math.max(2, (rawMaxM - rawMinM) * 0.1);
  const mMin = Math.floor((rawMinM - mPad) / 5) * 5;
  const mMax = Math.ceil((rawMaxM + mPad) / 5) * 5;

  const mapWl = (wl: number) => ax + ((wl - wlMin) / Math.max(1, wlMax - wlMin)) * aw;
  const mapMre = (vK: number) => ay + ah - ((vK - mMin) / Math.max(1e-6, mMax - mMin)) * ah;

  const mreTicks = niceTicks(mMin, mMax, 4);
  const wlTicks = niceTicks(wlMin, wlMax, 5);

  // HT strip scaling
  const htMax = cd.htV ? Math.max(cd.htCutoffV * 1.15, ...cd.htV.filter(Number.isFinite), 700) : 800;
  const htMin = 150;
  const mapHt = (v: number) => htY + htStripH - ((Math.max(htMin, Math.min(htMax, v)) - htMin) / Math.max(1, htMax - htMin)) * htStripH;

  // Panel b secondary structure bars
  const ssBars = [
    { key: 'alpha', label: 'α-Helix', pct: cd.secondary.alphaPct, color: C.blue },
    { key: 'beta', label: 'β-Sheet', pct: cd.secondary.betaPct, color: C.red },
    { key: 'turn', label: 'β-Turn', pct: cd.secondary.turnPct, color: C.teal },
    { key: 'coil', label: 'Coil', pct: cd.secondary.coilPct, color: C.navy },
  ];
  const ssMax = Math.max(60, Math.ceil((Math.max(...ssBars.map((b) => b.pct), cd.secondary.chenYangHelixPct) + 12) / 20) * 20);
  const mapSsY = (pct: number) => by + bh - (Math.min(ssMax, Math.max(0, pct)) / ssMax) * bh;

  // Panel c thermal melt ranges (in 10^3 deg cm^2 dmol^-1)
  const meltTMin = Math.min(...cd.melt.tempC);
  const meltTMax = Math.max(...cd.melt.tempC);
  const meltYK = cd.melt.mre222.map((v) => v / 1000);
  const smoothYK = cd.melt.smoothMre222.map((v) => v / 1000);
  const myRawMin = Math.min(...meltYK, ...smoothYK);
  const myRawMax = Math.max(...meltYK, ...smoothYK);
  const myPad = Math.max(1.2, (myRawMax - myRawMin) * 0.14);
  const myMin = myRawMin - myPad;
  const myMax = myRawMax + myPad;
  const mapMeltX = (t: number) => cx + ((t - meltTMin) / Math.max(1, meltTMax - meltTMin)) * cw;
  const mapMeltY = (vK: number) => cy + ch - ((vK - myMin) / Math.max(1e-6, myMax - myMin)) * ch;
  const meltXTicks = niceTicks(meltTMin, meltTMax, 4);
  const meltYTicks = niceTicks(myMin, myMax, 4);

  const tmX = mapMeltX(cd.melt.tmC);
  const ciLoX = Number.isFinite(cd.melt.tmCi95[0]) ? Math.max(cx, Math.min(cx + cw, mapMeltX(cd.melt.tmCi95[0]))) : tmX;
  const ciHiX = Number.isFinite(cd.melt.tmCi95[1]) ? Math.max(cx, Math.min(cx + cw, mapMeltX(cd.melt.tmCi95[1]))) : tmX;

  const obsPts = cd.wavelengthNm.map((w, i) => `${mapWl(w).toFixed(1)},${mapMre(mreK[i]).toFixed(1)}`).join(' ');
  const fitPts = cd.wavelengthNm.map((w, i) => `${mapWl(w).toFixed(1)},${mapMre(fitK[i]).toFixed(1)}`).join(' ');
  const htPts = cd.htV
    ? cd.wavelengthNm
        .map((w, i) => (Number.isFinite(cd.htV![i]) ? `${mapWl(w).toFixed(1)},${mapHt(cd.htV![i]).toFixed(1)}` : null))
        .filter((s): s is string => s !== null)
        .join(' ')
    : '';

  const p0Fallback = `Far-UV CD spectrum · NRMSD = ${cd.secondary.nrmsd.toFixed(3)}`;
  const p2Fallback = `Thermal melt · Tm = ${cd.melt.tmC.toFixed(1)} °C`;
  const cyLegFallback = `Chen–Yang α (${cd.secondary.chenYangHelixPct.toFixed(0)}%)`;

  return (
    <svg
      ref={svgRef}
      viewBox={`0 0 ${W} ${H}`}
      className="w-full h-auto block select-none"
      style={{ fontFamily: J.fontFamily }}
    >
      {!config.transparentBg && <rect data-bg="paper" x={0} y={0} width={W} height={H} fill="#FFFFFF" />}

      {/* ── PANEL a: Far-UV CD Spectrum + Aligned HT Voltage Strip ── */}
      <g>
        <text data-panel-label="true" x={ax0} y={ay0 + 8} fontSize={J.panelLabelPt} fontWeight="bold" fill={C.charcoal}>
          {formatPanelLabel(0, J)}
        </text>
        <text
          x={ax0 + 11}
          y={ay0 + 8}
          fontSize={J.annotationPt}
          fill={C.muted}
          {...labels.bindSvgText('cd_p0', 'Panel a Subtitle', p0Fallback)}
        >
          {labels.get('cd_p0', p0Fallback)}
        </text>

        {/* High-HT warning zone shading */}
        {cd.htCutoffNm !== null && cd.htCutoffNm > wlMin && (
          <g>
            <rect
              x={ax}
              y={ay}
              width={Math.max(0, mapWl(cd.htCutoffNm) - ax)}
              height={ah}
              fill={C.red}
              fillOpacity={0.08}
            />
            <line
              x1={mapWl(cd.htCutoffNm)}
              y1={ay}
              x2={mapWl(cd.htCutoffNm)}
              y2={ay + ah}
              stroke={C.red}
              strokeWidth={0.6}
              strokeDasharray="2.5,2"
            />
            <text
              x={mapWl(cd.htCutoffNm) + 2.5}
              y={ay + 7}
              fontSize={min5(J.tickLabelPt * 0.92)}
              fill={C.red}
            >
              HT&gt;{cd.htCutoffV}V ({cd.htCutoffNm.toFixed(0)} nm)
            </text>
          </g>
        )}

        {/* Zero reference line */}
        {mMin < 0 && mMax > 0 && (
          <line x1={ax} y1={mapMre(0)} x2={ax + aw} y2={mapMre(0)} stroke={C.grid} strokeWidth={0.65} strokeDasharray="2,2" />
        )}

        {/* Observed CD spectrum & NNLS reconstruction */}
        <polyline points={obsPts} fill="none" stroke={C.blue} strokeWidth={J.dataStrokePt * 1.15} />
        <polyline points={fitPts} fill="none" stroke={C.red} strokeWidth={J.dataStrokePt * 0.9} strokeDasharray="3,1.8" />

        {/* Compact legend (top-right inside plot a) */}
        <g transform={`translate(${ax + aw - 56}, ${ay + 8})`}>
          <line x1={0} y1={0} x2={9} y2={0} stroke={C.blue} strokeWidth={J.dataStrokePt * 1.1} />
          <text
            x={12}
            y={2}
            fontSize={J.legendPt}
            fill={C.charcoal}
            {...labels.bindSvgText('cd_leg_obs', 'Observed CD Legend', 'Observed [θ]')}
          >
            {labels.get('cd_leg_obs', 'Observed [θ]')}
          </text>
          <line x1={0} y1={9} x2={9} y2={9} stroke={C.red} strokeWidth={J.dataStrokePt * 0.9} strokeDasharray="3,1.8" />
          <text
            x={12}
            y={11}
            fontSize={J.legendPt}
            fill={C.charcoal}
            {...labels.bindSvgText('cd_leg_fit', 'NNLS Fit Legend', 'NNLS fit')}
          >
            {labels.get('cd_leg_fit', 'NNLS fit')}
          </text>
        </g>

        {/* Open L-axes for CD spectrum */}
        <line x1={ax} y1={ay} x2={ax} y2={ay + ah} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
        <line x1={ax} y1={ay + ah} x2={ax + aw} y2={ay + ah} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
        {mreTicks.map((t) => (
          <g key={t}>
            <line x1={ax - 2} y1={mapMre(t)} x2={ax} y2={mapMre(t)} stroke={C.charcoal} strokeWidth={0.5} />
            <text x={ax - 3.5} y={mapMre(t) + 1.8} textAnchor="end" fontSize={J.tickLabelPt} fill={C.charcoal}>
              {fmtTick(t)}
            </text>
          </g>
        ))}
        <text
          x={ax0 + 7}
          y={ay + ah / 2}
          textAnchor="middle"
          fontSize={J.axisTitlePt}
          fill={C.charcoal}
          transform={`rotate(-90 ${ax0 + 7} ${ay + ah / 2})`}
          {...labels.bindSvgText('cd_ax_mre', 'Spectrum Y-Axis', '[θ]MRW (×10³ deg cm² dmol⁻¹)')}
        >
          {labels.get('cd_ax_mre', '[θ]MRW (×10³ deg cm² dmol⁻¹)')}
        </text>

        {/* Aligned HT dynode voltage strip (if HT present) */}
        {cd.htV ? (
          <g>
            {/* HT cutoff line */}
            <line
              x1={ax}
              y1={mapHt(cd.htCutoffV)}
              x2={ax + aw}
              y2={mapHt(cd.htCutoffV)}
              stroke={C.red}
              strokeWidth={0.55}
              strokeDasharray="2.5,2"
            />
            <polyline points={htPts} fill="none" stroke={C.navy} strokeWidth={J.dataStrokePt * 0.8} />
            <line x1={ax} y1={htY} x2={ax} y2={htY + htStripH} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
            <line x1={ax} y1={htY + htStripH} x2={ax + aw} y2={htY + htStripH} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
            {[200, cd.htCutoffV].map((hv) => (
              <g key={hv}>
                <line x1={ax - 2} y1={mapHt(hv)} x2={ax} y2={mapHt(hv)} stroke={C.charcoal} strokeWidth={0.5} />
                <text x={ax - 3.5} y={mapHt(hv) + 1.8} textAnchor="end" fontSize={min5(J.tickLabelPt * 0.92)} fill={hv === cd.htCutoffV ? C.red : C.charcoal}>
                  {hv}
                </text>
              </g>
            ))}
            <text
              x={ax0 + 7}
              y={htY + htStripH / 2}
              textAnchor="middle"
              fontSize={min5(J.tickLabelPt)}
              fill={C.charcoal}
              transform={`rotate(-90 ${ax0 + 7} ${htY + htStripH / 2})`}
              {...labels.bindSvgText('cd_ax_ht', 'HT Strip Y-Axis', 'HT (V)')}
            >
              {labels.get('cd_ax_ht', 'HT (V)')}
            </text>
            {wlTicks.map((wl) => (
              <g key={wl}>
                <line x1={mapWl(wl)} y1={htY + htStripH} x2={mapWl(wl)} y2={htY + htStripH + 2} stroke={C.charcoal} strokeWidth={0.5} />
                <text x={mapWl(wl)} y={htY + htStripH + 8} textAnchor="middle" fontSize={J.tickLabelPt} fill={C.charcoal}>
                  {Math.round(wl)}
                </text>
              </g>
            ))}
            <text
              x={ax + aw / 2}
              y={htY + htStripH + 17}
              textAnchor="middle"
              fontSize={J.axisTitlePt}
              fill={C.charcoal}
              {...labels.bindSvgText('cd_ax_wl', 'Spectrum X-Axis', 'Wavelength (nm)')}
            >
              {labels.get('cd_ax_wl', 'Wavelength (nm)')}
            </text>
          </g>
        ) : (
          <g>
            {wlTicks.map((wl) => (
              <g key={wl}>
                <line x1={mapWl(wl)} y1={ay + ah} x2={mapWl(wl)} y2={ay + ah + 2} stroke={C.charcoal} strokeWidth={0.5} />
                <text x={mapWl(wl)} y={ay + ah + 8} textAnchor="middle" fontSize={J.tickLabelPt} fill={C.charcoal}>
                  {Math.round(wl)}
                </text>
              </g>
            ))}
            <text
              x={ax + aw / 2}
              y={ay + ah + 17}
              textAnchor="middle"
              fontSize={J.axisTitlePt}
              fill={C.charcoal}
              {...labels.bindSvgText('cd_ax_wl', 'Spectrum X-Axis', 'Wavelength (nm)')}
            >
              {labels.get('cd_ax_wl', 'Wavelength (nm)')}
            </text>
          </g>
        )}
      </g>

      {/* ── PANEL b: Secondary-Structure Composition (NNLS + Chen–Yang) ── */}
      <g>
        <text data-panel-label="true" x={bx0} y={by0 + 8} fontSize={J.panelLabelPt} fontWeight="bold" fill={C.charcoal}>
          {formatPanelLabel(1, J)}
        </text>
        <text
          x={bx0 + 11}
          y={by0 + 8}
          fontSize={J.annotationPt}
          fill={C.muted}
          {...labels.bindSvgText('cd_p1', 'Panel b Subtitle', 'NNLS deconvolution')}
        >
          {labels.get('cd_p1', 'NNLS deconvolution')}
        </text>

        {/* Horizontal subtle guide lines */}
        {niceTicks(0, ssMax, 4).map((t) => (
          <g key={t}>
            {t > 0 && <line x1={bx} y1={mapSsY(t)} x2={bx + bw} y2={mapSsY(t)} stroke={C.grid} strokeWidth={0.45} />}
            <line x1={bx - 2} y1={mapSsY(t)} x2={bx} y2={mapSsY(t)} stroke={C.charcoal} strokeWidth={0.5} />
            <text x={bx - 3.5} y={mapSsY(t) + 1.8} textAnchor="end" fontSize={J.tickLabelPt} fill={C.charcoal}>
              {Math.round(t)}
            </text>
          </g>
        ))}

        {/* Flat NPG bars */}
        {ssBars.map((bar, i) => {
          const slotW = bw / ssBars.length;
          const barW = slotW * 0.56;
          const x = bx + i * slotW + (slotW - barW) / 2;
          const y = mapSsY(bar.pct);
          const h = Math.max(0.5, by + bh - y);
          return (
            <g key={bar.key}>
              <rect x={x} y={y} width={barW} height={h} fill={bar.color} />
              <text x={x + barW / 2} y={Math.max(by + 6, y - 3)} textAnchor="middle" fontSize={min5(J.tickLabelPt)} fontWeight="bold" fill={C.charcoal}>
                {bar.pct.toFixed(0)}%
              </text>
              <text x={x + barW / 2} y={by + bh + 8.5} textAnchor="middle" fontSize={min5(J.tickLabelPt * 0.94)} fill={C.charcoal}>
                {bar.label}
              </text>
            </g>
          );
        })}

        {/* Chen-Yang [theta]_222 cross-check marker on alpha-helix slot */}
        {(() => {
          const slotW = bw / ssBars.length;
          const xCenter = bx + slotW / 2;
          const yCy = mapSsY(cd.secondary.chenYangHelixPct);
          return (
            <g>
              <line x1={xCenter - slotW * 0.34} y1={yCy} x2={xCenter + slotW * 0.34} y2={yCy} stroke={C.charcoal} strokeWidth={1.1} strokeDasharray="2,1.5" />
              <circle cx={xCenter} cy={yCy} r={2} fill="#FFFFFF" stroke={C.charcoal} strokeWidth={0.85} />
            </g>
          );
        })()}

        {/* Compact Chen-Yang + sum(w) callout inside upper right */}
        <g transform={`translate(${bx + bw - 2}, ${by + 7})`}>
          <text
            x={0}
            y={0}
            textAnchor="end"
            fontSize={min5(J.legendPt * 0.94)}
            fill={C.charcoal}
            {...labels.bindSvgText('cd_leg_cy', 'Chen–Yang Ref Legend', cyLegFallback)}
          >
            {labels.get('cd_leg_cy', cyLegFallback)}
          </text>
          <text x={0} y={8} textAnchor="end" fontSize={min5(J.legendPt * 0.92)} fill={C.muted}>
            Σw = {cd.secondary.weightSum.toFixed(2)}
          </text>
        </g>

        <line x1={bx} y1={by} x2={bx} y2={by + bh} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
        <line x1={bx} y1={by + bh} x2={bx + bw} y2={by + bh} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
        <text
          x={bx0 + 7}
          y={by + bh / 2}
          textAnchor="middle"
          fontSize={J.axisTitlePt}
          fill={C.charcoal}
          transform={`rotate(-90 ${bx0 + 7} ${by + bh / 2})`}
          {...labels.bindSvgText('cd_ax_ss_y', 'Structure Y-Axis', 'Secondary structure (%)')}
        >
          {labels.get('cd_ax_ss_y', 'Secondary structure (%)')}
        </text>
      </g>

      {/* ── PANEL c: Thermal Melt ([theta]_222 vs T) Two-State Boltzmann Fit ── */}
      <g>
        <text data-panel-label="true" x={cx0} y={cy0 + 8} fontSize={J.panelLabelPt} fontWeight="bold" fill={C.charcoal}>
          {formatPanelLabel(2, J)}
        </text>
        <text
          x={cx0 + 11}
          y={cy0 + 8}
          fontSize={J.annotationPt}
          fill={C.muted}
          {...labels.bindSvgText('cd_p2', 'Panel c Subtitle', p2Fallback)}
        >
          {labels.get('cd_p2', p2Fallback)}
        </text>

        {/* Tm 95% CI shaded vertical band */}
        {ciHiX > ciLoX + 0.3 && (
          <rect x={ciLoX} y={cy} width={ciHiX - ciLoX} height={ch} fill={C.red} fillOpacity={0.14} />
        )}
        {/* Vertical Tm drop line */}
        {tmX >= cx && tmX <= cx + cw && (
          <line x1={tmX} y1={cy} x2={tmX} y2={cy + ch} stroke={C.red} strokeWidth={0.75} strokeDasharray="2.5,2" />
        )}

        {/* Two-state Boltzmann fitted curve */}
        <polyline
          points={cd.melt.smoothTempC
            .map((t, i) => `${mapMeltX(t).toFixed(1)},${mapMeltY(smoothYK[i]).toFixed(1)}`)
            .join(' ')}
          fill="none"
          stroke={C.red}
          strokeWidth={J.dataStrokePt * 1.1}
        />

        {/* Observed melt data points */}
        {cd.melt.tempC.map((t, i) => (
          <circle
            key={i}
            cx={mapMeltX(t)}
            cy={mapMeltY(meltYK[i])}
            r={1.75}
            fill={C.teal}
            stroke={C.charcoal}
            strokeWidth={0.4}
          />
        ))}

        {/* Tm ± 95% CI annotation */}
        <text x={cx + 4} y={cy + 9} fontSize={min5(J.annotationPt * 0.94)} fontWeight="bold" fill={C.red}>
          Tm = {cd.melt.tmC.toFixed(1)} °C
        </text>
        {Number.isFinite(cd.melt.tmCi95[0]) && (
          <text x={cx + 4} y={cy + 17} fontSize={min5(J.tickLabelPt * 0.95)} fill={C.muted}>
            95% CI [{cd.melt.tmCi95[0].toFixed(1)}, {cd.melt.tmCi95[1].toFixed(1)}]
          </text>
        )}
        <text x={cx + cw - 2} y={cy + ch - 5} textAnchor="end" fontSize={min5(J.tickLabelPt * 0.95)} fill={C.muted}>
          R² = {cd.melt.rSquared.toFixed(3)}
        </text>

        <line x1={cx} y1={cy} x2={cx} y2={cy + ch} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
        <line x1={cx} y1={cy + ch} x2={cx + cw} y2={cy + ch} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
        {meltXTicks.map((t) => (
          <g key={t}>
            <line x1={mapMeltX(t)} y1={cy + ch} x2={mapMeltX(t)} y2={cy + ch + 2} stroke={C.charcoal} strokeWidth={0.5} />
            <text x={mapMeltX(t)} y={cy + ch + 8.5} textAnchor="middle" fontSize={J.tickLabelPt} fill={C.charcoal}>
              {Math.round(t)}
            </text>
          </g>
        ))}
        {meltYTicks.map((v) => (
          <g key={v}>
            <line x1={cx - 2} y1={mapMeltY(v)} x2={cx} y2={mapMeltY(v)} stroke={C.charcoal} strokeWidth={0.5} />
            <text x={cx - 3.5} y={mapMeltY(v) + 1.8} textAnchor="end" fontSize={J.tickLabelPt} fill={C.charcoal}>
              {fmtTick(v)}
            </text>
          </g>
        ))}
        <text
          x={cx + cw / 2}
          y={cy + ch + 18}
          textAnchor="middle"
          fontSize={J.axisTitlePt}
          fill={C.charcoal}
          {...labels.bindSvgText('cd_ax_melt_x', 'Melt X-Axis', 'Temperature (°C)')}
        >
          {labels.get('cd_ax_melt_x', 'Temperature (°C)')}
        </text>
        <text
          x={cx0 + 7}
          y={cy + ch / 2}
          textAnchor="middle"
          fontSize={J.axisTitlePt}
          fill={C.charcoal}
          transform={`rotate(-90 ${cx0 + 7} ${cy + ch / 2})`}
          {...labels.bindSvgText('cd_ax_melt_y', 'Melt Y-Axis', '[θ]222 (×10³)')}
        >
          {labels.get('cd_ax_melt_y', '[θ]222 (×10³)')}
        </text>
      </g>
    </svg>
  );
};

// ─────────────────────────────────────────────────────────────────────────────
// 2. DYNAMIC LIGHT SCATTERING (DLS) MULTI-PANEL FIGURE
// ─────────────────────────────────────────────────────────────────────────────

export function getDlsEditableFields(dls: DlsAnalysisResult): EditableFieldDef[] {
  return [
    { key: 'dls_leg_obs', label: 'Correlogram Observed', group: 'Legend', defaultValue: 'Observed g2(τ)−1' },
    { key: 'dls_leg_cum', label: 'Cumulants Fit Legend', group: 'Legend', defaultValue: 'ISO 22412 cumulants' },
    { key: 'dls_leg_nnls', label: 'CONTIN NNLS Legend', group: 'Legend', defaultValue: 'Reg. NNLS fit' },
    { key: 'dls_leg_int', label: 'Intensity Dist. Legend', group: 'Legend', defaultValue: 'Intensity (%)' },
    { key: 'dls_leg_vol', label: 'Volume Dist. Legend', group: 'Legend', defaultValue: 'Volume (RG)' },
    { key: 'dls_leg_num', label: 'Number Dist. Legend', group: 'Legend', defaultValue: 'Number (RG)' },
    { key: 'dls_ax_tau', label: 'Correlogram X-Axis', group: 'Axes', defaultValue: 'Delay time τ (µs)' },
    { key: 'dls_ax_g2', label: 'Correlogram Y-Axis', group: 'Axes', defaultValue: 'Autocorrelation g2(τ) − 1' },
    { key: 'dls_ax_d', label: 'Distribution X-Axis', group: 'Axes', defaultValue: 'Hydrodynamic diameter dH (nm)' },
    { key: 'dls_ax_pct', label: 'Distribution Y-Axis', group: 'Axes', defaultValue: 'Relative weight (%)' },
    {
      key: 'dls_p0',
      label: 'Panel a Subtitle',
      group: 'Panels',
      defaultValue: `Autocorrelation · dZ = ${dls.cumulants.zAvgNm.toFixed(1)} nm, PDI = ${dls.cumulants.pdi.toFixed(3)}`,
    },
    { key: 'dls_p1', label: 'Panel b Subtitle', group: 'Panels', defaultValue: 'Regularized NNLS size distribution' },
  ];
}

export const DlsFigureSvg: React.FC<{
  svgRef: React.RefObject<SVGSVGElement | null>;
  config: FigureConfig;
  labels: FigureLabelController;
  dls: DlsAnalysisResult;
  distMode: DlsDistributionMode;
}> = ({ svgRef, config, labels, dls, distMode }) => {
  const C = config.colors;
  const J = config.journal;
  const W = config.widthPt;
  const hs = config.heightScale;
  const pad = 12;
  const gap = 14;
  const sideBySide = W >= 325;

  const mainH = Math.round(118 * hs);
  const resH = Math.round(30 * hs);
  const resGap = 11;
  const panelATotal = 18 + mainH + resGap + resH + 22;
  const distH = sideBySide ? mainH + resGap + resH : Math.round(134 * hs);
  const panelBTotal = 18 + distH + 22;

  const H = sideBySide ? pad * 2 + Math.max(panelATotal, panelBTotal) : pad * 2 + panelATotal + gap + panelBTotal;
  const halfW = sideBySide ? (W - pad * 2 - gap) / 2 : W - pad * 2;

  // Panel a coordinates
  const ax0 = pad;
  const ay0 = pad;
  const ax = ax0 + 28;
  const ay = ay0 + 18;
  const aw = Math.max(40, halfW - 34);
  const resY = ay + mainH + resGap;

  // Panel b coordinates
  const bx0 = sideBySide ? pad + halfW + gap : pad;
  const by0 = sideBySide ? pad : pad + panelATotal + gap;
  const bx = bx0 + 28;
  const by = by0 + 18;
  const bw = Math.max(40, halfW - 34);
  const bh = distH;

  // Log-time scaling for Panel a
  const logTauMin = Math.floor(Math.log10(Math.max(0.1, Math.min(...dls.delayUs))));
  const logTauMax = Math.ceil(Math.log10(Math.max(10, Math.max(...dls.delayUs))));
  const mapTau = (tUs: number) =>
    ax + ((Math.log10(Math.max(1e-3, tUs)) - logTauMin) / Math.max(1, logTauMax - logTauMin)) * aw;

  const yMax = Math.max(1.0, Math.ceil(Math.max(...dls.g2Minus1, dls.cumulants.interceptBeta) * 5) / 5);
  const mapG2 = (v: number) => ay + mainH - (Math.max(-0.05, Math.min(yMax, v)) / yMax) * mainH;

  const maxRes = Math.max(0.015, ...dls.nnlsResiduals.map(Math.abs)) * 1.2;
  const mapRes = (r: number) => resY + resH / 2 - (Math.max(-maxRes, Math.min(maxRes, r)) / maxRes) * (resH / 2);

  const tauDecades: number[] = [];
  for (let e = logTauMin; e <= logTauMax; e++) tauDecades.push(e);

  const cumSegs = buildPolylineSegments(dls.delayUs, dls.cumulants.fittedG2Minus1, mapTau, mapG2);
  const nnlsPts = dls.delayUs.map((t, i) => `${mapTau(t).toFixed(1)},${mapG2(dls.nnlsFittedG2Minus1[i]).toFixed(1)}`).join(' ');
  const resPts = dls.delayUs.map((t, i) => `${mapTau(t).toFixed(1)},${mapRes(dls.nnlsResiduals[i]).toFixed(1)}`).join(' ');

  // Panel b scaling: log10(diameter_nm)
  const logDMin = Math.floor(Math.log10(Math.max(0.5, Math.min(...dls.diameterNm))));
  const logDMax = Math.ceil(Math.log10(Math.max(100, Math.max(...dls.diameterNm))));
  const mapD = (d: number) =>
    bx + ((Math.log10(Math.max(0.1, d)) - logDMin) / Math.max(1, logDMax - logDMin)) * bw;

  const showInt = distMode === 'intensity' || distMode === 'overlay';
  const showVol = distMode === 'volume' || distMode === 'overlay';
  const showNum = distMode === 'number' || distMode === 'overlay';
  const activeVals = [
    ...(showInt ? dls.intensityPct : []),
    ...(showVol ? dls.volumePct : []),
    ...(showNum ? dls.numberPct : []),
  ];
  const pctMax = Math.max(15, Math.ceil((Math.max(10, ...activeVals) * 1.18) / 5) * 5);
  const mapPct = (v: number) => by + bh - (Math.max(0, Math.min(pctMax, v)) / pctMax) * bh;
  const pctTicks = niceTicks(0, pctMax, 4);

  const dDecades: number[] = [];
  for (let e = logDMin; e <= logDMax; e++) dDecades.push(e);

  const intPts = dls.diameterNm.map((d, i) => `${mapD(d).toFixed(1)},${mapPct(dls.intensityPct[i]).toFixed(1)}`).join(' ');
  const intArea = `${mapD(dls.diameterNm[0]).toFixed(1)},${(by + bh).toFixed(1)} ${intPts} ${mapD(dls.diameterNm[dls.diameterNm.length - 1]).toFixed(1)},${(by + bh).toFixed(1)}`;
  const volPts = dls.diameterNm.map((d, i) => `${mapD(d).toFixed(1)},${mapPct(dls.volumePct[i]).toFixed(1)}`).join(' ');
  const numPts = dls.diameterNm.map((d, i) => `${mapD(d).toFixed(1)},${mapPct(dls.numberPct[i]).toFixed(1)}`).join(' ');

  const p0Fallback = `Autocorrelation · dZ = ${dls.cumulants.zAvgNm.toFixed(1)} nm, PDI = ${dls.cumulants.pdi.toFixed(3)}`;

  return (
    <svg
      ref={svgRef}
      viewBox={`0 0 ${W} ${H}`}
      className="w-full h-auto block select-none"
      style={{ fontFamily: J.fontFamily }}
    >
      {!config.transparentBg && <rect data-bg="paper" x={0} y={0} width={W} height={H} fill="#FFFFFF" />}

      {/* ── PANEL a: Autocorrelation g2(tau) - 1 + Cumulants & NNLS Fits + Residuals ── */}
      <g>
        <text data-panel-label="true" x={ax0} y={ay0 + 8} fontSize={J.panelLabelPt} fontWeight="bold" fill={C.charcoal}>
          {formatPanelLabel(0, J)}
        </text>
        <text
          x={ax0 + 11}
          y={ay0 + 8}
          fontSize={J.annotationPt}
          fill={C.muted}
          {...labels.bindSvgText('dls_p0', 'Panel a Subtitle', p0Fallback)}
        >
          {labels.get('dls_p0', p0Fallback)}
        </text>

        {/* ISO 22412 cumulants cutoff vertical guide */}
        {dls.cumulants.cutoffTauUs > 0 && (
          <g>
            <line
              x1={mapTau(dls.cumulants.cutoffTauUs)}
              y1={ay}
              x2={mapTau(dls.cumulants.cutoffTauUs)}
              y2={ay + mainH}
              stroke={C.muted}
              strokeWidth={0.55}
              strokeDasharray="2,2"
            />
            <text
              x={Math.min(ax + aw - 2, mapTau(dls.cumulants.cutoffTauUs) + 2)}
              y={ay + mainH - 4}
              fontSize={min5(J.tickLabelPt * 0.92)}
              fill={C.muted}
            >
              cutoff
            </text>
          </g>
        )}

        {/* Observed g2(tau) - 1 markers */}
        {dls.delayUs.map((t, i) => (
          <circle
            key={i}
            cx={mapTau(t)}
            cy={mapG2(dls.g2Minus1[i])}
            r={1.45}
            fill={C.blue}
            fillOpacity={0.78}
            stroke={C.charcoal}
            strokeWidth={0.3}
          />
        ))}

        {/* CONTIN-style regularized NNLS fit */}
        <polyline points={nnlsPts} fill="none" stroke={C.navy} strokeWidth={J.dataStrokePt * 1.05} />

        {/* ISO 22412 Cumulants quadratic fit */}
        {cumSegs.map((seg, idx) => (
          <polyline
            key={idx}
            points={seg}
            fill="none"
            stroke={C.red}
            strokeWidth={J.dataStrokePt * 0.95}
            strokeDasharray="3.2,1.8"
          />
        ))}

        {/* Compact legend (top right) */}
        <g transform={`translate(${ax + aw - 76}, ${ay + 8})`}>
          <circle cx={4} cy={0} r={1.8} fill={C.blue} stroke={C.charcoal} strokeWidth={0.35} />
          <text x={11} y={2} fontSize={J.legendPt} fill={C.charcoal} {...labels.bindSvgText('dls_leg_obs', 'Correlogram Observed', 'Observed g2(τ)−1')}>
            {labels.get('dls_leg_obs', 'Observed g2(τ)−1')}
          </text>
          <line x1={0} y1={9} x2={8} y2={9} stroke={C.red} strokeWidth={J.dataStrokePt * 0.95} strokeDasharray="3,1.5" />
          <text x={11} y={11} fontSize={J.legendPt} fill={C.charcoal} {...labels.bindSvgText('dls_leg_cum', 'Cumulants Fit Legend', 'ISO 22412 cumulants')}>
            {labels.get('dls_leg_cum', 'ISO 22412 cumulants')}
          </text>
          <line x1={0} y1={18} x2={8} y2={18} stroke={C.navy} strokeWidth={J.dataStrokePt * 1.05} />
          <text x={11} y={20} fontSize={J.legendPt} fill={C.charcoal} {...labels.bindSvgText('dls_leg_nnls', 'CONTIN NNLS Legend', 'Reg. NNLS fit')}>
            {labels.get('dls_leg_nnls', 'Reg. NNLS fit')}
          </text>
        </g>

        {/* Main correlogram open L-axes */}
        <line x1={ax} y1={ay} x2={ax} y2={ay + mainH} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
        <line x1={ax} y1={ay + mainH} x2={ax + aw} y2={ay + mainH} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
        {niceTicks(0, yMax, 4).map((t) => (
          <g key={t}>
            <line x1={ax - 2} y1={mapG2(t)} x2={ax} y2={mapG2(t)} stroke={C.charcoal} strokeWidth={0.5} />
            <text x={ax - 3.5} y={mapG2(t) + 1.8} textAnchor="end" fontSize={J.tickLabelPt} fill={C.charcoal}>
              {t.toFixed(1)}
            </text>
          </g>
        ))}
        <text
          x={ax0 + 7}
          y={ay + mainH / 2}
          textAnchor="middle"
          fontSize={J.axisTitlePt}
          fill={C.charcoal}
          transform={`rotate(-90 ${ax0 + 7} ${ay + mainH / 2})`}
          {...labels.bindSvgText('dls_ax_g2', 'Correlogram Y-Axis', 'Autocorrelation g2(τ) − 1')}
        >
          {labels.get('dls_ax_g2', 'Autocorrelation g2(τ) − 1')}
        </text>

        {/* Residual strip */}
        <line x1={ax} y1={resY + resH / 2} x2={ax + aw} y2={resY + resH / 2} stroke={C.grid} strokeWidth={0.6} />
        <polyline points={resPts} fill="none" stroke={C.teal} strokeWidth={0.75} />
        <line x1={ax} y1={resY} x2={ax} y2={resY + resH} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
        <line x1={ax} y1={resY + resH} x2={ax + aw} y2={resY + resH} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
        <text x={ax - 3.5} y={resY + resH / 2 + 1.5} textAnchor="end" fontSize={min5(J.tickLabelPt * 0.92)} fill={C.muted}>
          0
        </text>
        <text x={ax0 + 7} y={resY + resH / 2} textAnchor="middle" fontSize={min5(J.tickLabelPt * 0.95)} fill={C.muted} transform={`rotate(-90 ${ax0 + 7} ${resY + resH / 2})`}>
          Resid.
        </text>

        {tauDecades.map((e) => {
          const x = mapTau(Math.pow(10, e));
          return (
            <g key={e}>
              <line x1={x} y1={resY + resH} x2={x} y2={resY + resH + 2} stroke={C.charcoal} strokeWidth={0.5} />
              <text x={x} y={resY + resH + 8.5} textAnchor="middle" fontSize={J.tickLabelPt} fill={C.charcoal}>
                10^{e}
              </text>
            </g>
          );
        })}
        <text
          x={ax + aw / 2}
          y={resY + resH + 17}
          textAnchor="middle"
          fontSize={J.axisTitlePt}
          fill={C.charcoal}
          {...labels.bindSvgText('dls_ax_tau', 'Correlogram X-Axis', 'Delay time τ (µs)')}
        >
          {labels.get('dls_ax_tau', 'Delay time τ (µs)')}
        </text>
      </g>

      {/* ── PANEL b: Regularized NNLS Size Distribution (Intensity / Volume / Number) ── */}
      <g>
        <text data-panel-label="true" x={bx0} y={by0 + 8} fontSize={J.panelLabelPt} fontWeight="bold" fill={C.charcoal}>
          {formatPanelLabel(1, J)}
        </text>
        <text
          x={bx0 + 11}
          y={by0 + 8}
          fontSize={J.annotationPt}
          fill={C.muted}
          {...labels.bindSvgText('dls_p1', 'Panel b Subtitle', 'Regularized NNLS size distribution')}
        >
          {labels.get('dls_p1', 'Regularized NNLS size distribution')}
        </text>

        {/* Subtle horizontal guides */}
        {pctTicks.map((t) => (
          <g key={t}>
            {t > 0 && <line x1={bx} y1={mapPct(t)} x2={bx + bw} y2={mapPct(t)} stroke={C.grid} strokeWidth={0.45} />}
            <line x1={bx - 2} y1={mapPct(t)} x2={bx} y2={mapPct(t)} stroke={C.charcoal} strokeWidth={0.5} />
            <text x={bx - 3.5} y={mapPct(t) + 1.8} textAnchor="end" fontSize={J.tickLabelPt} fill={C.charcoal}>
              {fmtTick(t)}
            </text>
          </g>
        ))}

        {/* Z-average vertical reference marker */}
        {Number.isFinite(dls.cumulants.zAvgNm) && dls.cumulants.zAvgNm >= Math.pow(10, logDMin) && dls.cumulants.zAvgNm <= Math.pow(10, logDMax) && (
          <g>
            <line
              x1={mapD(dls.cumulants.zAvgNm)}
              y1={by}
              x2={mapD(dls.cumulants.zAvgNm)}
              y2={by + bh}
              stroke={C.charcoal}
              strokeWidth={0.6}
              strokeDasharray="2,2"
            />
            <text
              x={Math.min(bx + bw - 34, mapD(dls.cumulants.zAvgNm) + 2.5)}
              y={by + 7}
              fontSize={min5(J.tickLabelPt * 0.94)}
              fontWeight="bold"
              fill={C.charcoal}
            >
              dZ {dls.cumulants.zAvgNm.toFixed(1)} nm
            </text>
          </g>
        )}

        {/* Distribution curves */}
        {showInt && (
          <g>
            <polygon points={intArea} fill={C.blue} fillOpacity={0.14} />
            <polyline points={intPts} fill="none" stroke={C.blue} strokeWidth={J.dataStrokePt * 1.15} />
          </g>
        )}
        {showVol && (
          <polyline
            points={volPts}
            fill="none"
            stroke={C.red}
            strokeWidth={J.dataStrokePt * 1.0}
            strokeDasharray={distMode === 'overlay' ? '3.5,1.8' : undefined}
          />
        )}
        {showNum && (
          <polyline
            points={numPts}
            fill="none"
            stroke={C.teal}
            strokeWidth={J.dataStrokePt * 0.95}
            strokeDasharray={distMode === 'overlay' ? '1.5,1.5' : undefined}
          />
        )}

        {/* Legend (top right) */}
        <g transform={`translate(${bx + bw - 56}, ${by + 16})`}>
          {showInt && (
            <g transform="translate(0, 0)">
              <line x1={0} y1={0} x2={9} y2={0} stroke={C.blue} strokeWidth={J.dataStrokePt * 1.1} />
              <text x={12} y={2} fontSize={J.legendPt} fill={C.charcoal} {...labels.bindSvgText('dls_leg_int', 'Intensity Dist. Legend', 'Intensity (%)')}>
                {labels.get('dls_leg_int', 'Intensity (%)')}
              </text>
            </g>
          )}
          {showVol && (
            <g transform={`translate(0, ${showInt ? 9 : 0})`}>
              <line x1={0} y1={0} x2={9} y2={0} stroke={C.red} strokeWidth={J.dataStrokePt} strokeDasharray={distMode === 'overlay' ? '3.5,1.8' : undefined} />
              <text x={12} y={2} fontSize={J.legendPt} fill={C.charcoal} {...labels.bindSvgText('dls_leg_vol', 'Volume Dist. Legend', 'Volume (RG)')}>
                {labels.get('dls_leg_vol', 'Volume (RG)')}
              </text>
            </g>
          )}
          {showNum && (
            <g transform={`translate(0, ${(showInt ? 9 : 0) + (showVol ? 9 : 0)})`}>
              <line x1={0} y1={0} x2={9} y2={0} stroke={C.teal} strokeWidth={J.dataStrokePt} strokeDasharray={distMode === 'overlay' ? '1.5,1.5' : undefined} />
              <text x={12} y={2} fontSize={J.legendPt} fill={C.charcoal} {...labels.bindSvgText('dls_leg_num', 'Number Dist. Legend', 'Number (RG)')}>
                {labels.get('dls_leg_num', 'Number (RG)')}
              </text>
            </g>
          )}
        </g>

        {/* Peak annotations */}
        {dls.peaks.slice(0, 2).map((pk, idx) => (
          <text
            key={pk.label}
            x={bx + bw - 2}
            y={by + bh - 12 + idx * 8}
            textAnchor="end"
            fontSize={min5(J.tickLabelPt * 0.94)}
            fill={C.muted}
          >
            {pk.label}: {pk.diameterNm.toFixed(1)} nm ({pk.intensityPct.toFixed(0)}% I)
          </text>
        ))}

        {/* Open L-axes */}
        <line x1={bx} y1={by} x2={bx} y2={by + bh} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
        <line x1={bx} y1={by + bh} x2={bx + bw} y2={by + bh} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
        {dDecades.map((e) => {
          const val = Math.pow(10, e);
          const x = mapD(val);
          return (
            <g key={e}>
              <line x1={x} y1={by + bh} x2={x} y2={by + bh + 2} stroke={C.charcoal} strokeWidth={0.5} />
              <text x={x} y={by + bh + 8.5} textAnchor="middle" fontSize={J.tickLabelPt} fill={C.charcoal}>
                {val >= 1000 ? `10^${e}` : String(val)}
              </text>
            </g>
          );
        })}
        <text
          x={bx + bw / 2}
          y={by + bh + 17}
          textAnchor="middle"
          fontSize={J.axisTitlePt}
          fill={C.charcoal}
          {...labels.bindSvgText('dls_ax_d', 'Distribution X-Axis', 'Hydrodynamic diameter dH (nm)')}
        >
          {labels.get('dls_ax_d', 'Hydrodynamic diameter dH (nm)')}
        </text>
        <text
          x={bx0 + 7}
          y={by + bh / 2}
          textAnchor="middle"
          fontSize={J.axisTitlePt}
          fill={C.charcoal}
          transform={`rotate(-90 ${bx0 + 7} ${by + bh / 2})`}
          {...labels.bindSvgText('dls_ax_pct', 'Distribution Y-Axis', 'Relative weight (%)')}
        >
          {labels.get('dls_ax_pct', 'Relative weight (%)')}
        </text>
      </g>
    </svg>
  );
};

// ─────────────────────────────────────────────────────────────────────────────
// 3. SEC-MALS MULTI-PANEL FIGURE
// ─────────────────────────────────────────────────────────────────────────────

export function getSecMalsEditableFields(sec: SecMalsAnalysisResult): EditableFieldDef[] {
  const fields: EditableFieldDef[] = [
    { key: 'sec_leg_ls', label: 'LS Signal Legend', group: 'Legend', defaultValue: 'LS (90°)' },
    { key: 'sec_leg_ri', label: 'dRI Signal Legend', group: 'Legend', defaultValue: 'dRI' },
    ...(sec.uvNet ? [{ key: 'sec_leg_uv', label: 'UV 280 Legend', group: 'Legend' as const, defaultValue: 'UV 280' }] : []),
    { key: 'sec_leg_mw', label: 'Molar Mass Legend', group: 'Legend', defaultValue: 'M (kDa)' },
    { key: 'sec_leg_mw_bar', label: 'Peak Mw Legend', group: 'Legend', defaultValue: 'Mw' },
    { key: 'sec_leg_mn_bar', label: 'Peak Mn Legend', group: 'Legend', defaultValue: 'Mn' },
    { key: 'sec_ax_vol', label: 'Chromatogram X-Axis', group: 'Axes', defaultValue: 'Elution volume (mL)' },
    { key: 'sec_ax_sig', label: 'Left Y-Axis (Signal)', group: 'Axes', defaultValue: 'Normalized detector signal' },
    { key: 'sec_ax_mw', label: 'Right Y-Axis (Molar Mass)', group: 'Axes', defaultValue: 'Molar mass (kDa)' },
    { key: 'sec_ax_b_y', label: 'Peak Summary Y-Axis', group: 'Axes', defaultValue: 'Molar mass (kDa)' },
    { key: 'sec_p0', label: 'Panel a Subtitle', group: 'Panels', defaultValue: 'SEC-MALS chromatogram & slice molar mass' },
    { key: 'sec_p1', label: 'Panel b Subtitle', group: 'Panels', defaultValue: 'Peak Mw, Mn & dispersity (Ð)' },
  ];
  return fields;
}

export const SecMalsFigureSvg: React.FC<{
  svgRef: React.RefObject<SVGSVGElement | null>;
  config: FigureConfig;
  labels: FigureLabelController;
  sec: SecMalsAnalysisResult;
  showUvOverlay: boolean;
}> = ({ svgRef, config, labels, sec, showUvOverlay }) => {
  const C = config.colors;
  const J = config.journal;
  const W = config.widthPt;
  const hs = config.heightScale;
  const pad = 12;
  const gap = 14;
  const sideBySide = W >= 335;

  const plotH = Math.round(142 * hs);
  const panelTotalH = 18 + plotH + 24;
  const H = sideBySide ? pad * 2 + panelTotalH : pad * 2 + panelTotalH * 2 + gap;

  const col1W = sideBySide ? (W - pad * 2 - gap) * 0.64 : W - pad * 2;
  const col2W = sideBySide ? (W - pad * 2 - gap) * 0.36 : W - pad * 2;

  // Panel a coordinates (extra right padding for secondary Molar Mass y-axis)
  const ax0 = pad;
  const ay0 = pad;
  const ax = ax0 + 28;
  const ay = ay0 + 18;
  const aw = Math.max(50, col1W - 58);
  const ah = plotH;

  // Panel b coordinates
  const bx0 = sideBySide ? pad + col1W + gap : pad;
  const by0 = sideBySide ? pad : pad + panelTotalH + gap;
  const bx = bx0 + 28;
  const by = by0 + 18;
  const bw = Math.max(50, col2W - 34);
  const bh = plotH;

  // Panel a scales
  const vMin = Math.min(...sec.volumeMl);
  const vMax = Math.max(...sec.volumeMl);
  const mapV = (v: number) => ax + ((v - vMin) / Math.max(1e-6, vMax - vMin)) * aw;

  const lsMax = Math.max(1e-9, ...sec.lsNet);
  const riMax = Math.max(1e-9, ...sec.riNet);
  const uvMax = sec.uvNet ? Math.max(1e-9, ...sec.uvNet) : 1;

  const lsNorm = sec.lsNet.map((v) => v / lsMax);
  const riNorm = sec.riNet.map((v) => v / riMax);
  const uvNorm = sec.uvNet ? sec.uvNet.map((v) => v / uvMax) : null;

  const sigMin = -0.04;
  const sigMax = 1.12;
  const mapSig = (s: number) => ay + ah - ((Math.max(sigMin, Math.min(sigMax, s)) - sigMin) / (sigMax - sigMin)) * ah;

  // Right axis Molar Mass scale (kDa)
  const validMs = sec.peakMolarMassKda.filter((v): v is number => v !== null && Number.isFinite(v));
  const peakMws = sec.peaks.map((p) => p.mwKda).filter(Number.isFinite);
  const maxM = Math.max(20, ...validMs, ...peakMws) * 1.2;
  const mwTicks = niceTicks(0, maxM, 4);
  const mwAxisMax = Math.max(maxM, mwTicks[mwTicks.length - 1] ?? maxM);
  const mapMwA = (kda: number) => ay + ah - (Math.max(0, Math.min(mwAxisMax, kda)) / mwAxisMax) * ah;

  const vTicks = niceTicks(vMin, vMax, 5);
  const lsPts = sec.volumeMl.map((v, i) => `${mapV(v).toFixed(1)},${mapSig(lsNorm[i]).toFixed(1)}`).join(' ');
  const riPts = sec.volumeMl.map((v, i) => `${mapV(v).toFixed(1)},${mapSig(riNorm[i]).toFixed(1)}`).join(' ');
  const uvPts = uvNorm ? sec.volumeMl.map((v, i) => `${mapV(v).toFixed(1)},${mapSig(uvNorm[i]).toFixed(1)}`).join(' ') : '';
  const mwSegs = buildPolylineSegments(sec.volumeMl, sec.peakMolarMassKda, mapV, mapMwA);

  // Panel b scaling (Peak Mw vs Mn)
  const validPeaks = sec.peaks.filter((p) => Number.isFinite(p.mwKda) && p.mwKda > 0);
  const bMaxM = Math.max(30, ...validPeaks.map((p) => p.mwKda * 1.24));
  const bTicks = niceTicks(0, bMaxM, 4);
  const bAxisMax = Math.max(bMaxM, bTicks[bTicks.length - 1] ?? bMaxM);
  const mapMwB = (kda: number) => by + bh - (Math.max(0, Math.min(bAxisMax, kda)) / bAxisMax) * bh;

  const peakWindowPalette = [C.orange, C.teal, C.blue, C.navy];

  return (
    <svg
      ref={svgRef}
      viewBox={`0 0 ${W} ${H}`}
      className="w-full h-auto block select-none"
      style={{ fontFamily: J.fontFamily }}
    >
      {!config.transparentBg && <rect data-bg="paper" x={0} y={0} width={W} height={H} fill="#FFFFFF" />}

      {/* ── PANEL a: Chromatogram (LS, dRI, optional UV) + Molar Mass Overlay ── */}
      <g>
        <text data-panel-label="true" x={ax0} y={ay0 + 8} fontSize={J.panelLabelPt} fontWeight="bold" fill={C.charcoal}>
          {formatPanelLabel(0, J)}
        </text>
        <text
          x={ax0 + 11}
          y={ay0 + 8}
          fontSize={J.annotationPt}
          fill={C.muted}
          {...labels.bindSvgText('sec_p0', 'Panel a Subtitle', 'SEC-MALS chromatogram & slice molar mass')}
        >
          {labels.get('sec_p0', 'SEC-MALS chromatogram & slice molar mass')}
        </text>

        {/* Shaded selectable peak windows */}
        {sec.peaks.map((pk, idx) => {
          const x1 = Math.max(ax, Math.min(ax + aw, mapV(pk.startMl)));
          const x2 = Math.max(ax, Math.min(ax + aw, mapV(pk.endMl)));
          if (x2 <= x1) return null;
          const col = peakWindowPalette[idx % peakWindowPalette.length];
          return (
            <g key={pk.id}>
              <rect x={x1} y={ay} width={x2 - x1} height={ah} fill={col} fillOpacity={0.10} />
              <line x1={x1} y1={ay} x2={x1} y2={ay + ah} stroke={col} strokeWidth={0.45} strokeDasharray="2,2" />
              <line x1={x2} y1={ay} x2={x2} y2={ay + ah} stroke={col} strokeWidth={0.45} strokeDasharray="2,2" />
              <text x={(x1 + x2) / 2} y={ay + 7} textAnchor="middle" fontSize={min5(J.tickLabelPt * 0.92)} fill={C.muted}>
                {pk.label}
              </text>
            </g>
          );
        })}

        {/* Zero baseline */}
        <line x1={ax} y1={mapSig(0)} x2={ax + aw} y2={mapSig(0)} stroke={C.grid} strokeWidth={0.55} />

        {/* Detector traces */}
        <polyline points={riPts} fill="none" stroke={C.blue} strokeWidth={J.dataStrokePt * 1.1} />
        <polyline points={lsPts} fill="none" stroke={C.navy} strokeWidth={J.dataStrokePt * 1.0} strokeDasharray="3.2,1.6" />
        {showUvOverlay && uvPts && (
          <polyline points={uvPts} fill="none" stroke={C.teal} strokeWidth={J.dataStrokePt * 0.85} strokeDasharray="1.5,1.5" />
        )}

        {/* Molar mass trace across each selected peak (right y-axis) */}
        {mwSegs.map((seg, idx) => (
          <polyline key={idx} points={seg} fill="none" stroke={C.red} strokeWidth={J.dataStrokePt * 1.45} strokeLinecap="round" />
        ))}

        {/* Direct kDa labels above each peak molar mass plateau */}
        {sec.peaks.map((pk) => {
          if (!Number.isFinite(pk.mwKda) || pk.sliceCount === 0) return null;
          const px = mapV(pk.apexMl);
          const py = Math.max(ay + 14, mapMwA(pk.mwKda) - 4);
          return (
            <text
              key={`${pk.id}_lbl`}
              x={px}
              y={py}
              textAnchor="middle"
              fontSize={min5(J.tickLabelPt * 0.96)}
              fontWeight="bold"
              fill={C.red}
              stroke="#FFFFFF"
              strokeWidth={1.6}
              paintOrder="stroke"
            >
              {pk.mwKda.toFixed(1)} kDa
            </text>
          );
        })}

        {/* Compact top-left legend inside Panel a */}
        <g transform={`translate(${ax + 5}, ${ay + 15})`}>
          <line x1={0} y1={0} x2={8} y2={0} stroke={C.navy} strokeWidth={J.dataStrokePt} strokeDasharray="3,1.5" />
          <text x={11} y={2} fontSize={J.legendPt} fill={C.charcoal} {...labels.bindSvgText('sec_leg_ls', 'LS Signal Legend', 'LS (90°)')}>
            {labels.get('sec_leg_ls', 'LS (90°)')}
          </text>
          <line x1={0} y1={8.5} x2={8} y2={8.5} stroke={C.blue} strokeWidth={J.dataStrokePt * 1.1} />
          <text x={11} y={10.5} fontSize={J.legendPt} fill={C.charcoal} {...labels.bindSvgText('sec_leg_ri', 'dRI Signal Legend', 'dRI')}>
            {labels.get('sec_leg_ri', 'dRI')}
          </text>
          {showUvOverlay && sec.uvNet && (
            <g transform="translate(0, 17)">
              <line x1={0} y1={0} x2={8} y2={0} stroke={C.teal} strokeWidth={J.dataStrokePt * 0.9} strokeDasharray="1.5,1.5" />
              <text x={11} y={2} fontSize={J.legendPt} fill={C.charcoal} {...labels.bindSvgText('sec_leg_uv', 'UV 280 Legend', 'UV 280')}>
                {labels.get('sec_leg_uv', 'UV 280')}
              </text>
            </g>
          )}
          <g transform={`translate(0, ${showUvOverlay && sec.uvNet ? 25.5 : 17})`}>
            <line x1={0} y1={0} x2={8} y2={0} stroke={C.red} strokeWidth={J.dataStrokePt * 1.4} />
            <text x={11} y={2} fontSize={J.legendPt} fill={C.red} fontWeight="bold" {...labels.bindSvgText('sec_leg_mw', 'Molar Mass Legend', 'M (kDa)')}>
              {labels.get('sec_leg_mw', 'M (kDa)')}
            </text>
          </g>
        </g>

        {/* Left y-axis (Normalized Signal), Bottom x-axis (Volume), Right y-axis (Molar Mass) */}
        <line x1={ax} y1={ay} x2={ax} y2={ay + ah} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
        <line x1={ax} y1={ay + ah} x2={ax + aw} y2={ay + ah} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
        <line x1={ax + aw} y1={ay} x2={ax + aw} y2={ay + ah} stroke={C.red} strokeWidth={J.axisStrokePt} />

        {[0, 0.5, 1.0].map((s) => (
          <g key={s}>
            <line x1={ax - 2} y1={mapSig(s)} x2={ax} y2={mapSig(s)} stroke={C.charcoal} strokeWidth={0.5} />
            <text x={ax - 3.5} y={mapSig(s) + 1.8} textAnchor="end" fontSize={J.tickLabelPt} fill={C.charcoal}>
              {s.toFixed(1)}
            </text>
          </g>
        ))}

        {mwTicks.map((m) => (
          <g key={m}>
            <line x1={ax + aw} y1={mapMwA(m)} x2={ax + aw + 2} y2={mapMwA(m)} stroke={C.red} strokeWidth={0.5} />
            <text x={ax + aw + 3.5} y={mapMwA(m) + 1.8} textAnchor="start" fontSize={J.tickLabelPt} fill={C.red}>
              {fmtTick(m)}
            </text>
          </g>
        ))}

        {vTicks.map((v) => (
          <g key={v}>
            <line x1={mapV(v)} y1={ay + ah} x2={mapV(v)} y2={ay + ah + 2} stroke={C.charcoal} strokeWidth={0.5} />
            <text x={mapV(v)} y={ay + ah + 8.5} textAnchor="middle" fontSize={J.tickLabelPt} fill={C.charcoal}>
              {fmtTick(v)}
            </text>
          </g>
        ))}

        <text
          x={ax + aw / 2}
          y={ay + ah + 17.5}
          textAnchor="middle"
          fontSize={J.axisTitlePt}
          fill={C.charcoal}
          {...labels.bindSvgText('sec_ax_vol', 'Chromatogram X-Axis', 'Elution volume (mL)')}
        >
          {labels.get('sec_ax_vol', 'Elution volume (mL)')}
        </text>
        <text
          x={ax0 + 7}
          y={ay + ah / 2}
          textAnchor="middle"
          fontSize={J.axisTitlePt}
          fill={C.charcoal}
          transform={`rotate(-90 ${ax0 + 7} ${ay + ah / 2})`}
          {...labels.bindSvgText('sec_ax_sig', 'Left Y-Axis (Signal)', 'Normalized detector signal')}
        >
          {labels.get('sec_ax_sig', 'Normalized detector signal')}
        </text>
        <text
          x={ax + aw + 24}
          y={ay + ah / 2}
          textAnchor="middle"
          fontSize={J.axisTitlePt}
          fill={C.red}
          transform={`rotate(90 ${ax + aw + 24} ${ay + ah / 2})`}
          {...labels.bindSvgText('sec_ax_mw', 'Right Y-Axis (Molar Mass)', 'Molar mass (kDa)')}
        >
          {labels.get('sec_ax_mw', 'Right Y-Axis (Molar Mass)')}
        </text>
      </g>

      {/* ── PANEL b: Peak Mw / Mn Comparison & Dispersity Summary ── */}
      <g>
        <text data-panel-label="true" x={bx0} y={by0 + 8} fontSize={J.panelLabelPt} fontWeight="bold" fill={C.charcoal}>
          {formatPanelLabel(1, J)}
        </text>
        <text
          x={bx0 + 11}
          y={by0 + 8}
          fontSize={J.annotationPt}
          fill={C.muted}
          {...labels.bindSvgText('sec_p1', 'Panel b Subtitle', 'Peak Mw, Mn & dispersity (Ð)')}
        >
          {labels.get('sec_p1', 'Peak Mw, Mn & dispersity (Ð)')}
        </text>

        {bTicks.map((t) => (
          <g key={t}>
            {t > 0 && <line x1={bx} y1={mapMwB(t)} x2={bx + bw} y2={mapMwB(t)} stroke={C.grid} strokeWidth={0.45} />}
            <line x1={bx - 2} y1={mapMwB(t)} x2={bx} y2={mapMwB(t)} stroke={C.charcoal} strokeWidth={0.5} />
            <text x={bx - 3.5} y={mapMwB(t) + 1.8} textAnchor="end" fontSize={J.tickLabelPt} fill={C.charcoal}>
              {fmtTick(t)}
            </text>
          </g>
        ))}

        {/* Grouped Mw & Mn bars per peak */}
        {validPeaks.map((pk, idx) => {
          const slotW = bw / Math.max(1, validPeaks.length);
          const barW = Math.min(18, slotW * 0.28);
          const cxBar = bx + idx * slotW + slotW / 2;
          const xMw = cxBar - barW - 1;
          const xMn = cxBar + 1;
          const yMw = mapMwB(pk.mwKda);
          const yMn = mapMwB(pk.mnKda);
          const hMw = Math.max(0.5, by + bh - yMw);
          const hMn = Math.max(0.5, by + bh - yMn);

          return (
            <g key={pk.id}>
              <rect x={xMw} y={yMw} width={barW} height={hMw} fill={C.red} />
              <rect x={xMn} y={yMn} width={barW} height={hMn} fill={C.navy} />
              <text
                x={cxBar}
                y={Math.max(by + 7, Math.min(yMw, yMn) - 9)}
                textAnchor="middle"
                fontSize={min5(J.tickLabelPt * 0.94)}
                fontWeight="bold"
                fill={C.charcoal}
              >
                {pk.mwKda.toFixed(1)} kDa
              </text>
              <text
                x={cxBar}
                y={Math.max(by + 14, Math.min(yMw, yMn) - 2)}
                textAnchor="middle"
                fontSize={min5(J.tickLabelPt * 0.9)}
                fill={C.muted}
              >
                Ð={pk.dispersity.toFixed(3)} · {pk.massFractionPct.toFixed(0)}%
              </text>
              <text x={cxBar} y={by + bh + 8.5} textAnchor="middle" fontSize={min5(J.tickLabelPt * 0.95)} fill={C.charcoal}>
                {pk.label}
              </text>
            </g>
          );
        })}

        {/* Compact Mw / Mn key */}
        <g transform={`translate(${bx + bw - 48}, ${by + 7})`}>
          <rect x={0} y={-4} width={6} height={5} fill={C.red} />
          <text x={8.5} y={0.5} fontSize={min5(J.legendPt)} fill={C.charcoal} {...labels.bindSvgText('sec_leg_mw_bar', 'Peak Mw Legend', 'Mw')}>
            {labels.get('sec_leg_mw_bar', 'Mw')}
          </text>
          <rect x={24} y={-4} width={6} height={5} fill={C.navy} />
          <text x={32.5} y={0.5} fontSize={min5(J.legendPt)} fill={C.charcoal} {...labels.bindSvgText('sec_leg_mn_bar', 'Peak Mn Legend', 'Mn')}>
            {labels.get('sec_leg_mn_bar', 'Mn')}
          </text>
        </g>

        <line x1={bx} y1={by} x2={bx} y2={by + bh} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
        <line x1={bx} y1={by + bh} x2={bx + bw} y2={by + bh} stroke={C.charcoal} strokeWidth={J.axisStrokePt} />
        <text
          x={bx0 + 7}
          y={by + bh / 2}
          textAnchor="middle"
          fontSize={J.axisTitlePt}
          fill={C.charcoal}
          transform={`rotate(-90 ${bx0 + 7} ${by + bh / 2})`}
          {...labels.bindSvgText('sec_ax_b_y', 'Peak Summary Y-Axis', 'Molar mass (kDa)')}
        >
          {labels.get('sec_ax_b_y', 'Molar mass (kDa)')}
        </text>
      </g>
    </svg>
  );
};
