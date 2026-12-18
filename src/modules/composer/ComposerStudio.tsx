import React, { useMemo, useRef, useState } from 'react';
import { ArrowDown, ArrowUp, LayoutGrid, Plus, Trash2 } from 'lucide-react';
import { formatPanelLabel } from '../../lib/journalPresets';
import {
  addComposerPanel,
  clearComposer,
  ComposerPanel,
  moveComposerPanel,
  removeComposerPanel,
  useComposerPanels,
} from '../../lib/composerStore';
import { usePersistentState } from '../../lib/projectStore';
import { PublicationFrame } from '../../components/shared/PublicationFrame';
import { StudioWorkbench } from '../../components/shared/StudioWorkbench';
import { EditableFieldDef, useFigureLabels } from '../../components/shared/InlineFigureEditor';
import { InspectorSection, MetricRow, SegmentedControl, SliderControl } from '../../components/shared/InspectorPrimitives';
import type { StudioProps } from '../types';

type LayoutPreset = '2col' | '1col' | '3col' | 'hero-top';

/** Extract inner SVG markup and strip any nested data-panel-label elements if relabelling */
function extractInnerSvg(svgText: string, stripOriginalPanelLabels: boolean): { inner: string; vbW: number; vbH: number } {
  if (typeof DOMParser === 'undefined') return { inner: '', vbW: 300, vbH: 200 };
  const doc = new DOMParser().parseFromString(svgText, 'image/svg+xml');
  const root = doc.documentElement;
  const vb = (root.getAttribute('viewBox') || '0 0 300 200').trim().split(/[\s,]+/).map(Number);
  const vbW = vb[2] > 0 ? vb[2] : 300;
  const vbH = vb[3] > 0 ? vb[3] : 200;
  if (stripOriginalPanelLabels) {
    root.querySelectorAll('[data-panel-label="true"]').forEach((el) => el.remove());
  }
  // Remove embedded style/bg rects so composed figure uses unified white sheet & typography
  root.querySelectorAll('style').forEach((el) => el.remove());
  const ser = new XMLSerializer();
  const inner = Array.from(root.childNodes)
    .map((n) => ser.serializeToString(n))
    .join('');
  return { inner, vbW, vbH };
}

function makeDemoPanel(studio: string, title: string, accent: string, kind: 'curve' | 'bars'): Omit<ComposerPanel, 'id' | 'createdAt'> {
  const svgText =
    kind === 'curve'
      ? `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 240 150"><rect x="0" y="0" width="240" height="150" fill="#FFFFFF"/><line x1="34" y1="16" x2="34" y2="122" stroke="#424242" stroke-width="0.7"/><line x1="34" y1="122" x2="226" y2="122" stroke="#424242" stroke-width="0.7"/><polyline points="34,120 62,82 95,54 134,38 175,32 224,29" fill="none" stroke="${accent}" stroke-width="1.3"/><polyline points="34,120 62,100 95,84 134,74 175,70 224,68" fill="none" stroke="#3C5488" stroke-width="1.0"/><text x="130" y="140" text-anchor="middle" font-size="7" fill="#424242">Time (s)</text><text x="12" y="70" text-anchor="middle" font-size="7" fill="#424242" transform="rotate(-90 12 70)">Response (RU)</text></svg>`
      : `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 240 150"><rect x="0" y="0" width="240" height="150" fill="#FFFFFF"/><line x1="34" y1="16" x2="34" y2="122" stroke="#424242" stroke-width="0.7"/><line x1="34" y1="122" x2="226" y2="122" stroke="#424242" stroke-width="0.7"/><rect x="64" y="42" width="38" height="80" fill="#4DBBD5" fill-opacity="0.35" stroke="#4DBBD5" stroke-width="0.9"/><rect x="148" y="88" width="38" height="34" fill="${accent}" fill-opacity="0.35" stroke="${accent}" stroke-width="0.9"/><text x="83" y="135" text-anchor="middle" font-size="6.5" fill="#424242">Vehicle</text><text x="167" y="135" text-anchor="middle" font-size="6.5" fill="#424242">Treated</text><text x="12" y="70" text-anchor="middle" font-size="7" fill="#424242" transform="rotate(-90 12 70)">Relative signal</text></svg>`;
  return { title, studio, svgText, widthPt: 240, heightPt: 150 };
}

export const ComposerStudio: React.FC<StudioProps> = ({ config, styleState, onUpdateStyle }) => {
  const svgRef = useRef<SVGSVGElement | null>(null);
  const panels = useComposerPanels();
  const labels = useFigureLabels('composer');
  const [layout, setLayout] = usePersistentState<LayoutPreset>('composer.layout', '2col');
  const [gapPt, setGapPt] = usePersistentState<number>('composer.gap', 10);
  const [relabel, setRelabel] = usePersistentState<boolean>('composer.relabel', true);
  const [showTitles, setShowTitles] = usePersistentState<boolean>('composer.showTitles', true);
  const [stripNested, setStripNested] = useState(false);

  const W = config.widthPt;
  const pad = 10;
  const J = config.journal;
  const C = config.colors;

  const parsedPanels = useMemo(
    () =>
      panels.map((p) => ({
        panel: p,
        ...extractInnerSvg(p.svgText, stripNested),
      })),
    [panels, stripNested],
  );

  // Compute multi-panel grid slots in exact journal points
  const placed = useMemo(() => {
    if (parsedPanels.length === 0) return { boxes: [] as { item: (typeof parsedPanels)[number]; x: number; y: number; w: number; h: number; idx: number }[], totalH: 180 };

    const cols = layout === '1col' ? 1 : layout === '3col' ? 3 : 2;
    const boxes: { item: (typeof parsedPanels)[number]; x: number; y: number; w: number; h: number; idx: number }[] = [];
    const headerH = relabel || showTitles ? 12 : 0;

    let cursorY = pad;
    let i = 0;

    if (layout === 'hero-top' && parsedPanels.length > 0) {
      const first = parsedPanels[0];
      const slotW = W - pad * 2;
      const contentH = Math.min(240, slotW * (first.vbH / Math.max(1, first.vbW))) * config.heightScale;
      boxes.push({ item: first, x: pad, y: cursorY, w: slotW, h: contentH + headerH, idx: 0 });
      cursorY += contentH + headerH + gapPt;
      i = 1;
    }

    while (i < parsedPanels.length) {
      const rowItems = parsedPanels.slice(i, i + cols);
      const slotW = (W - pad * 2 - gapPt * (cols - 1)) / cols;
      let rowMaxH = 60;
      const rowEntries = rowItems.map((item, cIdx) => {
        const aspect = item.vbH / Math.max(1, item.vbW);
        const h = slotW * aspect * config.heightScale;
        if (h > rowMaxH) rowMaxH = h;
        return { item, cIdx, idx: i + cIdx, h };
      });
      rowEntries.forEach(({ item, cIdx, idx }) => {
        boxes.push({
          item,
          x: pad + cIdx * (slotW + gapPt),
          y: cursorY,
          w: slotW,
          h: rowMaxH + headerH,
          idx,
        });
      });
      cursorY += rowMaxH + headerH + gapPt;
      i += cols;
    }

    return { boxes, totalH: Number(Math.max(120, cursorY - gapPt + pad).toFixed(2)) };
  }, [parsedPanels, layout, W, gapPt, relabel, showTitles, config.heightScale]);

  const editableFields: EditableFieldDef[] = [
    { key: 'fig_caption', label: 'Figure Header', group: 'Panels', defaultValue: '' },
    ...panels.map((p, i) => ({
      key: `panel_title_${p.id}`,
      label: `Panel ${formatPanelLabel(i, J)} Title`,
      group: 'Panels' as const,
      defaultValue: p.title,
    })),
  ];

  const methodsText = panels.length
    ? `Multi-panel figure composed in PandaLab Figure Composer (${config.journal.name}, ${config.widthMm} mm ${config.column} column, ${panels.length} panels: ${panels.map((p, i) => `${formatPanelLabel(i, J)}, ${p.studio}`).join('; ')}). Vector geometry and editable typography were preserved at 1:1 print point scale.`
    : 'Add panels from any studio using the "Add to Composer" button in the top plate toolbar to assemble a unified multi-panel journal figure.';

  const analysisControls = (
    <div>
      <InspectorSection
        title={`Composed Panels (${panels.length})`}
        right={
          panels.length > 0 ? (
            <button
              type="button"
              onClick={clearComposer}
              className="text-[11px] text-[var(--status-err)] hover:underline cursor-pointer"
            >
              Clear all
            </button>
          ) : null
        }
      >
        {panels.length === 0 ? (
          <div className="space-y-2">
            <p className="text-[12px] text-[var(--text-secondary)] leading-relaxed m-0">
              Open any studio and click <strong>Add to Composer</strong> to collect panels from different assays onto one journal page.
            </p>
            <button
              type="button"
              onClick={() => {
                addComposerPanel(makeDemoPanel('BindMap', 'SPR Sensorgram (Demo)', C.red, 'curve'));
                addComposerPanel(makeDemoPanel('BlotMap', 'Immunoblot Quantification (Demo)', C.red, 'bars'));
              }}
              className="w-full inline-flex items-center justify-center gap-1.5 py-1.5 px-3 rounded-[8px] bg-[var(--accent)] text-white text-[12px] font-medium hover:bg-[var(--accent-hover)] cursor-pointer"
            >
              <Plus className="w-3.5 h-3.5" />
              Load 2-panel demo plate
            </button>
          </div>
        ) : (
          <div className="space-y-1.5">
            {panels.map((p, idx) => (
              <div
                key={p.id}
                className="flex items-center justify-between gap-2 px-2.5 py-2 rounded-[8px] bg-[var(--bg-surface)] border border-[var(--border-hairline)]"
              >
                <div className="min-w-0">
                  <div className="text-[12px] font-medium text-[var(--text-primary)] truncate">
                    <span className="font-bold mr-1.5 text-[var(--accent)]">{formatPanelLabel(idx, J)}</span>
                    {labels.get(`panel_title_${p.id}`, p.title)}
                  </div>
                  <div className="text-[10.5px] text-[var(--text-tertiary)] tabular-nums">
                    {p.studio} · {Math.round(p.widthPt)} × {Math.round(p.heightPt)} pt
                  </div>
                </div>
                <div className="flex items-center gap-0.5 shrink-0">
                  <button
                    type="button"
                    disabled={idx === 0}
                    onClick={() => moveComposerPanel(p.id, -1)}
                    aria-label="Move panel earlier"
                    className="p-1 rounded text-[var(--text-secondary)] hover:bg-[var(--bg-hover)] disabled:opacity-30 cursor-pointer"
                  >
                    <ArrowUp className="w-3.5 h-3.5" />
                  </button>
                  <button
                    type="button"
                    disabled={idx === panels.length - 1}
                    onClick={() => moveComposerPanel(p.id, 1)}
                    aria-label="Move panel later"
                    className="p-1 rounded text-[var(--text-secondary)] hover:bg-[var(--bg-hover)] disabled:opacity-30 cursor-pointer"
                  >
                    <ArrowDown className="w-3.5 h-3.5" />
                  </button>
                  <button
                    type="button"
                    onClick={() => removeComposerPanel(p.id)}
                    aria-label="Remove panel"
                    className="p-1 rounded text-[var(--status-err)] hover:bg-[var(--status-err-soft)] cursor-pointer"
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                  </button>
                </div>
              </div>
            ))}
          </div>
        )}
      </InspectorSection>

      <InspectorSection title="Page Layout">
        <SegmentedControl<LayoutPreset>
          layoutGroup="composer-layout"
          fullWidth
          value={layout}
          onChange={setLayout}
          options={[
            { value: '2col', label: '2-Col' },
            { value: '3col', label: '3-Col' },
            { value: '1col', label: 'Stack' },
            { value: 'hero-top', label: 'Hero+2' },
          ]}
        />
        <SliderControl
          label="Panel spacing"
          value={gapPt}
          min={4}
          max={24}
          step={2}
          displayValue={`${gapPt} pt`}
          onChange={setGapPt}
        />
        <label className="flex items-center justify-between text-[12px] cursor-pointer">
          <span className="text-[var(--text-secondary)]">Auto-label panels ({J.panelLabelCase === 'lower' ? 'a, b, c' : 'A, B, C'})</span>
          <input type="checkbox" checked={relabel} onChange={(e) => setRelabel(e.target.checked)} className="accent-[var(--accent)] w-4 h-4 cursor-pointer" />
        </label>
        <label className="flex items-center justify-between text-[12px] cursor-pointer">
          <span className="text-[var(--text-secondary)]">Show panel titles</span>
          <input type="checkbox" checked={showTitles} onChange={(e) => setShowTitles(e.target.checked)} className="accent-[var(--accent)] w-4 h-4 cursor-pointer" />
        </label>
        <label className="flex items-center justify-between text-[12px] cursor-pointer">
          <span className="text-[var(--text-secondary)]">Strip sub-panel letters</span>
          <input type="checkbox" checked={stripNested} onChange={(e) => setStripNested(e.target.checked)} className="accent-[var(--accent)] w-4 h-4 cursor-pointer" />
        </label>
      </InspectorSection>

      <InspectorSection title="Sheet Summary">
        <div className="divide-y divide-[var(--border-hairline)]">
          <MetricRow label="Target width" value={`${config.widthMm} mm`} />
          <MetricRow label="Max height limit" value={`${J.maxHeightMm} mm`} />
          <MetricRow label="Panels" value={String(panels.length)} />
        </div>
      </InspectorSection>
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
        baseFilename="PandaLab_Composed_Figure"
        title="Figure Composer — Multi-Studio Publication Plate"
        studioName="Composer"
        storageKey="composer"
        methodsText={methodsText}
      >
        <svg
          ref={svgRef}
          viewBox={`0 0 ${W} ${placed.totalH}`}
          className="w-full h-auto block select-none"
          style={{ fontFamily: J.fontFamily }}
        >
          {!config.transparentBg && <rect data-bg="paper" x={0} y={0} width={W} height={placed.totalH} fill="#FFFFFF" />}

          {placed.boxes.length === 0 ? (
            <g>
              <rect x={pad} y={pad} width={W - pad * 2} height={placed.totalH - pad * 2} rx={4} fill="none" stroke={C.grid} strokeWidth={0.8} strokeDasharray="3,2" />
              <text x={W / 2} y={placed.totalH / 2 - 4} textAnchor="middle" fontSize={J.axisTitlePt} fontWeight="bold" fill={C.charcoal}>
                No panels in Figure Composer yet
              </text>
              <text x={W / 2} y={placed.totalH / 2 + 8} textAnchor="middle" fontSize={J.annotationPt} fill={C.muted}>
                Click "Add to Composer" inside any PandaLab studio, or click "Load 2-panel demo plate" on the left.
              </text>
            </g>
          ) : (
            placed.boxes.map(({ item, x, y, w, h, idx }) => {
              const headerH = relabel || showTitles ? 12 : 0;
              const innerH = h - headerH;
              const panelLetter = formatPanelLabel(idx, J);
              const titleText = labels.get(`panel_title_${item.panel.id}`, item.panel.title);
              return (
                <g key={item.panel.id}>
                  {relabel && (
                    <text
                      data-panel-label="true"
                      x={x}
                      y={y + 8}
                      fontSize={J.panelLabelPt}
                      fontWeight="bold"
                      fill={C.charcoal}
                    >
                      {panelLetter}
                    </text>
                  )}
                  {showTitles && (
                    <text
                      x={x + (relabel ? 12 : 0)}
                      y={y + 8}
                      fontSize={J.annotationPt}
                      fill={C.muted}
                      {...labels.bindSvgText(`panel_title_${item.panel.id}`, `Panel ${panelLetter} Title`, item.panel.title)}
                    >
                      {titleText}
                    </text>
                  )}
                  <svg
                    x={x}
                    y={y + headerH}
                    width={w}
                    height={innerH}
                    viewBox={`0 0 ${item.vbW} ${item.vbH}`}
                    preserveAspectRatio="xMidYMid meet"
                    dangerouslySetInnerHTML={{ __html: item.inner }}
                  />
                </g>
              );
            })
          )}
        </svg>
      </PublicationFrame>
    </StudioWorkbench>
  );
};

export default ComposerStudio;
