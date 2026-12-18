import React from 'react';
import { RotateCcw } from 'lucide-react';
import {
  FONT_FAMILIES,
  FontFamilyChoice,
  PALETTE_LIST,
  StyleOverrides,
} from '../../lib/journalPresets';
import { InspectorSection, SegmentedControl, SliderControl } from './InspectorPrimitives';
import { EditableFieldDef, FigureLabelController } from './InlineFigureEditor';

interface StyleAndLegendPanelProps {
  styleState: StyleOverrides;
  onUpdateStyle: (patch: Partial<StyleOverrides>) => void;
  editableFields: EditableFieldDef[];
  labels: FigureLabelController;
}

const COLOR_SLOTS: { key: 'blue' | 'red' | 'teal' | 'navy' | 'orange'; label: string }[] = [
  { key: 'blue', label: 'Series 1' },
  { key: 'red', label: 'Accent / Sig' },
  { key: 'teal', label: 'Series 3' },
  { key: 'navy', label: 'Ref / Control' },
  { key: 'orange', label: 'Series 5' },
];

export const StyleAndLegendPanel: React.FC<StyleAndLegendPanelProps> = ({
  styleState,
  onUpdateStyle,
  editableFields,
  labels,
}) => {
  const activePalette = PALETTE_LIST.find((p) => p.id === styleState.paletteId) || PALETTE_LIST[0];
  const hasCustomColors = Object.keys(styleState.customSlots).length > 0;

  const groupedFields = {
    Legend: editableFields.filter((f) => f.group === 'Legend'),
    Axes: editableFields.filter((f) => f.group === 'Axes'),
    Panels: editableFields.filter((f) => f.group === 'Panels'),
  };

  return (
    <div>
      {/* 7 Scientific Color Palettes (BioGrace Parity) */}
      <InspectorSection
        title="Color Palettes (7)"
        right={
          hasCustomColors ? (
            <button
              type="button"
              onClick={() => onUpdateStyle({ customSlots: {} })}
              className="inline-flex items-center gap-1 text-[11px] font-medium text-[var(--accent)] hover:underline cursor-pointer"
            >
              <RotateCcw className="w-3 h-3" />
              Reset
            </button>
          ) : null
        }
      >
        <div className="space-y-1.5">
          {PALETTE_LIST.map((pal) => {
            const selected = pal.id === styleState.paletteId;
            return (
              <button
                key={pal.id}
                type="button"
                onClick={() => onUpdateStyle({ paletteId: pal.id, customSlots: {} })}
                className={[
                  'w-full text-left rounded-[9px] px-2.5 py-2 border transition-colors duration-150 cursor-pointer',
                  selected
                    ? 'bg-[var(--accent-soft)] border-[var(--accent)]'
                    : 'bg-[var(--bg-surface)] border-[var(--border-hairline)] hover:border-[var(--border-medium)]',
                ].join(' ')}
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="text-[12px] font-semibold text-[var(--text-primary)]">{pal.name}</span>
                  <div className="flex items-center gap-1">
                    {pal.colors.categorical.map((hex, i) => (
                      <span
                        key={i}
                        className="w-3.5 h-3.5 rounded-[4px] border border-black/10"
                        style={{ backgroundColor: hex }}
                      />
                    ))}
                  </div>
                </div>
                <div className="text-[10.5px] text-[var(--text-tertiary)] mt-0.5 flex items-center justify-between">
                  <span className="truncate">{pal.subtitle}</span>
                  {pal.cvdSafe && (
                    <span className="text-[10px] font-medium text-[var(--status-ok)] shrink-0 ml-1">CVD-safe</span>
                  )}
                </div>
              </button>
            );
          })}
        </div>

        {/* Fine Per-Series Hex Swatch Overrides */}
        <div className="pt-2">
          <div className="text-[11px] text-[var(--text-secondary)] mb-1.5">Custom series hex colors</div>
          <div className="grid grid-cols-5 gap-1.5">
            {COLOR_SLOTS.map((slot) => {
              const currentHex = styleState.customSlots[slot.key] || activePalette.colors[slot.key];
              return (
                <label
                  key={slot.key}
                  title={`${slot.label}: ${currentHex}`}
                  className="flex flex-col items-center gap-1 cursor-pointer"
                >
                  <span
                    className="w-full h-6 rounded-[6px] border border-[var(--border-medium)] block overflow-hidden relative"
                    style={{ backgroundColor: currentHex }}
                  >
                    <input
                      type="color"
                      value={currentHex}
                      onChange={(e) =>
                        onUpdateStyle({
                          customSlots: { ...styleState.customSlots, [slot.key]: e.target.value },
                        })
                      }
                      className="opacity-0 absolute inset-0 w-full h-full cursor-pointer"
                    />
                  </span>
                  <span className="text-[9.5px] text-[var(--text-tertiary)] truncate w-full text-center">
                    {slot.label.split(' ')[0]}
                  </span>
                </label>
              );
            })}
          </div>
        </div>
      </InspectorSection>

      {/* Editable Legends, Axes & Panel Titles */}
      <InspectorSection
        title="Editable Legends & Labels"
        right={
          labels.hasCustom ? (
            <button
              type="button"
              onClick={labels.resetAll}
              className="inline-flex items-center gap-1 text-[11px] font-medium text-[var(--accent)] hover:underline cursor-pointer"
            >
              <RotateCcw className="w-3 h-3" />
              Reset
            </button>
          ) : (
            <span className="text-[10.5px] text-[var(--text-tertiary)]">Click figure text too</span>
          )
        }
      >
        <div className="space-y-3">
          {(['Legend', 'Axes', 'Panels'] as const).map((group) => {
            const list = groupedFields[group];
            if (!list.length) return null;
            return (
              <div key={group} className="space-y-1.5">
                <div className="text-[11px] font-medium text-[var(--text-secondary)]">{group}</div>
                {list.map((f) => (
                  <label key={f.key} className="block space-y-0.5">
                    <span className="text-[10.5px] text-[var(--text-tertiary)]">{f.label}</span>
                    <input
                      type="text"
                      value={labels.get(f.key, f.defaultValue)}
                      onChange={(e) => labels.set(f.key, e.target.value)}
                      className="w-full h-7 px-2 rounded-[6px] text-[12px] bg-[var(--bg-surface)] border border-[var(--border-hairline)] focus:border-[var(--accent)] text-[var(--text-primary)] outline-none"
                    />
                  </label>
                ))}
              </div>
            );
          })}
        </div>
      </InspectorSection>

      {/* Typography, Stroke & Export Settings */}
      <InspectorSection title="Typography & Export Specs">
        <div className="space-y-2.5">
          <div className="space-y-1">
            <span className="text-[11.5px] text-[var(--text-secondary)]">Font family</span>
            <SegmentedControl<FontFamilyChoice>
              layoutGroup="style-font-family"
              fullWidth
              value={styleState.fontFamily}
              onChange={(fontFamily) => onUpdateStyle({ fontFamily })}
              options={(Object.keys(FONT_FAMILIES) as FontFamilyChoice[]).map((k) => ({
                value: k,
                label: k === 'sans-serif' ? 'Sans' : k === 'serif' ? 'Serif' : 'Mono',
              }))}
            />
          </div>

          <SliderControl
            label="Font size scale"
            value={styleState.fontScale}
            min={0.85}
            max={1.25}
            step={0.05}
            displayValue={`${Math.round(styleState.fontScale * 100)}%`}
            onChange={(fontScale) => onUpdateStyle({ fontScale })}
          />

          <SliderControl
            label="Stroke line weight"
            value={styleState.lineScale}
            min={0.75}
            max={1.6}
            step={0.05}
            displayValue={`${styleState.lineScale.toFixed(2)}×`}
            onChange={(lineScale) => onUpdateStyle({ lineScale })}
          />

          <SliderControl
            label="Panel height (aspect)"
            value={styleState.heightScale ?? 1}
            min={0.8}
            max={1.5}
            step={0.05}
            displayValue={`${Math.round((styleState.heightScale ?? 1) * 100)}%`}
            onChange={(heightScale) => onUpdateStyle({ heightScale })}
          />

          <div className="space-y-1">
            <span className="text-[11.5px] text-[var(--text-secondary)]">Raster export resolution</span>
            <SegmentedControl<'300' | '600' | '1200'>
              layoutGroup="style-dpi"
              fullWidth
              value={String(styleState.dpi) as '300' | '600' | '1200'}
              onChange={(v) => onUpdateStyle({ dpi: Number(v) as 300 | 600 | 1200 })}
              options={[
                { value: '300', label: '300 DPI' },
                { value: '600', label: '600 DPI' },
                { value: '1200', label: '1200 DPI' },
              ]}
            />
          </div>

          <label className="flex items-center justify-between text-[12px] cursor-pointer pt-0.5">
            <span className="text-[var(--text-secondary)]">Transparent export background</span>
            <input
              type="checkbox"
              checked={styleState.transparentBg}
              onChange={(e) => onUpdateStyle({ transparentBg: e.target.checked })}
              className="accent-[var(--accent)] w-4 h-4 rounded cursor-pointer"
            />
          </label>
        </div>
      </InspectorSection>
    </div>
  );
};
