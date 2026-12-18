import React, { useState } from 'react';
import { Palette, PanelLeftClose, PanelLeftOpen, SlidersHorizontal } from 'lucide-react';
import { StyleOverrides } from '../../lib/journalPresets';
import { EditableFieldDef, FigureLabelController } from './InlineFigureEditor';
import { StyleAndLegendPanel } from './StyleAndLegendPanel';

interface StudioWorkbenchProps {
  analysisControls: React.ReactNode;
  styleState: StyleOverrides;
  onUpdateStyle: (patch: Partial<StyleOverrides>) => void;
  editableFields: EditableFieldDef[];
  labels: FigureLabelController;
  children: React.ReactNode;
}

/**
 * Full-Bleed macOS Split-View Workbench (BioGrace architecture).
 * Left: Docked collapsible inspector switching between Analysis Controls and Palette/Legend styling.
 * Right: Edge-to-edge expansive publication canvas covering 100% of available dashboard width.
 */
export const StudioWorkbench: React.FC<StudioWorkbenchProps> = ({
  analysisControls,
  styleState,
  onUpdateStyle,
  editableFields,
  labels,
  children,
}) => {
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [inspectorTab, setInspectorTab] = useState<'analysis' | 'style'>('analysis');

  return (
    <div className="w-full flex-1 flex flex-col lg:flex-row items-stretch min-h-[calc(100vh-88px)]">
      {/* Left Docked Collapsible Inspector */}
      {sidebarOpen && (
        <aside className="w-full lg:w-[332px] lg:shrink-0 bg-[var(--bg-sidebar)] border-b lg:border-b-0 lg:border-r border-[var(--border-hairline)] lg:sticky lg:top-[88px] lg:h-[calc(100vh-88px)] lg:overflow-y-auto px-4 py-3">
          {/* Inspector Header + Tab Switcher */}
          <div className="flex items-center justify-between gap-2 pb-2.5 border-b border-[var(--border-hairline)]">
            <div className="inline-flex items-center rounded-[8px] bg-[var(--bg-subtle)] p-0.5 flex-1">
              <button
                type="button"
                onClick={() => setInspectorTab('analysis')}
                className={[
                  'flex-1 inline-flex items-center justify-center gap-1.5 py-1 px-2 rounded-[6px] text-[12px] font-medium transition-colors duration-150 cursor-pointer',
                  inspectorTab === 'analysis'
                    ? 'bg-[var(--bg-surface)] text-[var(--text-primary)] shadow-[var(--shadow-sm)]'
                    : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]',
                ].join(' ')}
              >
                <SlidersHorizontal className="w-3.5 h-3.5" strokeWidth={1.8} />
                <span>Analysis</span>
              </button>
              <button
                type="button"
                onClick={() => setInspectorTab('style')}
                className={[
                  'flex-1 inline-flex items-center justify-center gap-1.5 py-1 px-2 rounded-[6px] text-[12px] font-medium transition-colors duration-150 cursor-pointer',
                  inspectorTab === 'style'
                    ? 'bg-[var(--bg-surface)] text-[var(--text-primary)] shadow-[var(--shadow-sm)]'
                    : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]',
                ].join(' ')}
              >
                <Palette className="w-3.5 h-3.5" strokeWidth={1.8} />
                <span>Palette &amp; Legend</span>
              </button>
            </div>

            <button
              type="button"
              onClick={() => setSidebarOpen(false)}
              title="Collapse inspector to expand full dashboard"
              aria-label="Hide inspector sidebar"
              className="hidden lg:inline-flex items-center justify-center w-7 h-7 rounded-[7px] text-[var(--text-tertiary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-hover)] transition-colors duration-150 cursor-pointer shrink-0"
            >
              <PanelLeftClose className="w-4 h-4" strokeWidth={1.75} />
            </button>
          </div>

          {inspectorTab === 'analysis' ? (
            analysisControls
          ) : (
            <StyleAndLegendPanel
              styleState={styleState}
              onUpdateStyle={onUpdateStyle}
              editableFields={editableFields}
              labels={labels}
            />
          )}
        </aside>
      )}

      {/* Expansive Full-Width Main Canvas */}
      <section className="flex-1 min-w-0 p-4 sm:p-5 lg:p-6 space-y-3">
        {!sidebarOpen && (
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => setSidebarOpen(true)}
              className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-[7px] bg-[var(--bg-surface)] border border-[var(--border-medium)] text-[12px] font-medium text-[var(--text-primary)] hover:bg-[var(--bg-hover)] transition-colors duration-150 cursor-pointer"
            >
              <PanelLeftOpen className="w-3.5 h-3.5 text-[var(--text-secondary)]" strokeWidth={1.8} />
              <span>Show Inspector</span>
            </button>
          </div>
        )}
        {children}
      </section>
    </div>
  );
};
