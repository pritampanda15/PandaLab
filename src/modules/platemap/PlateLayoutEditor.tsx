import React, { useMemo, useState } from 'react';
import { Eraser, RotateCcw, Sparkles, Wand2 } from 'lucide-react';
import type { PaletteColors } from '../../lib/journalPresets';
import {
  applySerialDilution,
  PlateAnalysisResult,
  PlateDataset,
  PlateLayoutMap,
  ROW_LETTERS,
  wellId,
  WellAssignment,
  WellRole,
} from './plateEngine';

interface PlateLayoutEditorProps {
  dataset: PlateDataset;
  layout: PlateLayoutMap;
  analysis: PlateAnalysisResult;
  colors: PaletteColors;
  selectedWell: string | null;
  onSelectWell: (wid: string) => void;
  onChangeLayout: (next: PlateLayoutMap) => void;
  onResetLayout: () => void;
}

const ROLE_META: { role: WellRole; label: string; short: string }[] = [
  { role: 'standard', label: 'Standard', short: 'Std' },
  { role: 'unknown', label: 'Unknown', short: 'Unk' },
  { role: 'blank', label: 'Blank', short: 'Blk' },
  { role: 'pos_ctrl', label: 'Pos Ctrl', short: 'Pos' },
  { role: 'neg_ctrl', label: 'Neg Ctrl', short: 'Neg' },
  { role: 'empty', label: 'Empty', short: 'Clr' },
];

function roleAccent(role: WellRole, C: PaletteColors): string {
  switch (role) {
    case 'standard':
      return C.blue;
    case 'unknown':
      return C.teal;
    case 'pos_ctrl':
      return C.red;
    case 'neg_ctrl':
      return C.navy;
    case 'blank':
      return C.muted;
    default:
      return 'transparent';
  }
}

function fmtCompact(v: number | null | undefined): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return '—';
  if (Math.abs(v) >= 10000) return `${(v / 1000).toFixed(1)}k`;
  if (Math.abs(v) >= 100) return v.toFixed(0);
  if (Math.abs(v) >= 10) return v.toFixed(1);
  return v.toFixed(3);
}

export const PlateLayoutEditor: React.FC<PlateLayoutEditorProps> = ({
  dataset,
  layout,
  analysis,
  colors,
  selectedWell,
  onSelectWell,
  onChangeLayout,
  onResetLayout,
}) => {
  const [brushRole, setBrushRole] = useState<WellRole>('unknown');
  const [brushConc, setBrushConc] = useState<string>('100');
  const [brushSample, setBrushSample] = useState<string>('Sample 1');
  const [brushDilution, setBrushDilution] = useState<string>('1');
  const [brushCompoundConc, setBrushCompoundConc] = useState<string>('');
  const [isPainting, setIsPainting] = useState(false);
  const [hoveredWell, setHoveredWell] = useState<string | null>(null);

  // Serial dilution auto-fill controls
  const [serialOpen, setSerialOpen] = useState(false);
  const [serialRole, setSerialRole] = useState<'standard' | 'unknown'>(dataset.format === 384 ? 'unknown' : 'standard');
  const [serialDirection, setSerialDirection] = useState<'down' | 'right'>(dataset.format === 384 ? 'right' : 'down');
  const [serialTopConc, setSerialTopConc] = useState<string>(dataset.format === 384 ? '30000' : '1000');
  const [serialFactor, setSerialFactor] = useState<string>(dataset.format === 384 ? '3' : '2');
  const [serialSteps, setSerialSteps] = useState<string>(dataset.format === 384 ? '10' : '8');
  const [serialReps, setSerialReps] = useState<string>('2');
  const [serialName, setSerialName] = useState<string>('Compound A');

  const unknownWellLookup = useMemo(() => {
    const m = new Map<string, (typeof analysis.unknownWells)[number]>();
    for (const u of analysis.unknownWells) m.set(u.wellId, u);
    return m;
  }, [analysis.unknownWells]);

  const buildAssignment = (): WellAssignment => {
    if (brushRole === 'standard') {
      const c = parseFloat(brushConc);
      return { role: 'standard', conc: Number.isFinite(c) && c > 0 ? c : 100 };
    }
    if (brushRole === 'unknown') {
      const d = parseFloat(brushDilution);
      const cc = parseFloat(brushCompoundConc);
      return {
        role: 'unknown',
        sampleName: brushSample.trim() || 'Sample 1',
        dilution: Number.isFinite(d) && d > 0 ? d : 1,
        ...(Number.isFinite(cc) && cc > 0 ? { conc: cc } : {}),
      };
    }
    return { role: brushRole };
  };

  const paintWell = (wid: string) => {
    onSelectWell(wid);
    const next = { ...layout };
    if (brushRole === 'empty') {
      delete next[wid];
    } else {
      next[wid] = buildAssignment();
    }
    onChangeLayout(next);
  };

  const paintRow = (r: number) => {
    const next = { ...layout };
    for (let c = 0; c < dataset.cols; c++) {
      const wid = wellId(r, c);
      if (brushRole === 'empty') delete next[wid];
      else next[wid] = buildAssignment();
    }
    onChangeLayout(next);
  };

  const paintCol = (c: number) => {
    const next = { ...layout };
    for (let r = 0; r < dataset.rows; r++) {
      const wid = wellId(r, c);
      if (brushRole === 'empty') delete next[wid];
      else next[wid] = buildAssignment();
    }
    onChangeLayout(next);
  };

  const handleApplySerial = () => {
    const anchor = selectedWell || 'A1';
    const r = Math.max(0, ROW_LETTERS.indexOf(anchor[0] || 'A'));
    const c = Math.max(0, parseInt(anchor.slice(1), 10) - 1 || 0);
    const topConc = parseFloat(serialTopConc);
    const factor = parseFloat(serialFactor);
    const steps = parseInt(serialSteps, 10);
    const reps = parseInt(serialReps, 10);
    if (!(topConc > 0) || !(factor > 1) || !(steps >= 2)) return;

    const updated = applySerialDilution(layout, {
      startRow: r,
      startCol: c,
      direction: serialDirection,
      topConc,
      dilutionFactor: factor,
      steps,
      replicates: Number.isFinite(reps) && reps >= 1 ? reps : 1,
      role: serialRole,
      sampleName: serialRole === 'unknown' ? serialName : undefined,
      format: dataset.format,
    });
    onChangeLayout(updated);
  };

  const applyQuickTemplate = (kind: 'std8' | 'blanks' | 'hts_ctrls' | 'clear') => {
    if (kind === 'clear') {
      onChangeLayout({});
      return;
    }
    if (kind === 'std8') {
      onChangeLayout(
        applySerialDilution(layout, {
          startRow: 0,
          startCol: 0,
          direction: 'down',
          topConc: 1000,
          dilutionFactor: 2,
          steps: 8,
          replicates: 2,
          role: 'standard',
          format: dataset.format,
        }),
      );
      return;
    }
    if (kind === 'blanks') {
      const next = { ...layout };
      for (let r = 0; r < 4; r++) next[wellId(r, 2)] = { role: 'blank' };
      onChangeLayout(next);
      return;
    }
    if (kind === 'hts_ctrls') {
      const next = { ...layout };
      const cEnd = dataset.cols - 1;
      for (let r = 0; r < dataset.rows; r++) {
        next[wellId(r, 0)] = { role: 'pos_ctrl' };
        next[wellId(r, 1)] = { role: 'pos_ctrl' };
        next[wellId(r, cEnd - 1)] = { role: 'neg_ctrl' };
        next[wellId(r, cEnd)] = { role: 'neg_ctrl' };
      }
      onChangeLayout(next);
    }
  };

  const inspectId = hoveredWell || selectedWell || 'A1';
  const inspectR = Math.max(0, ROW_LETTERS.indexOf(inspectId[0] || 'A'));
  const inspectC = Math.max(0, (parseInt(inspectId.slice(1), 10) || 1) - 1);
  const inspectAssign = layout[inspectId];
  const inspectNet = analysis.netGrid[inspectR]?.[inspectC] ?? null;
  const inspectUnk = unknownWellLookup.get(inspectId);

  const is384 = dataset.format === 384;

  return (
    <div
      className="rounded-[var(--radius-md)] bg-[var(--bg-surface)] border border-[var(--border-hairline)] p-3.5 space-y-3 select-none"
      onPointerUp={() => setIsPainting(false)}
      onPointerLeave={() => setIsPainting(false)}
    >
      {/* Header + Hover Well Readout */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <span className="text-[12.5px] font-semibold text-[var(--text-primary)]">
            Interactive {dataset.format}-Well Plate Layout Editor
          </span>
          <span className="text-[11px] text-[var(--text-tertiary)]">
            Click or drag wells · click row/column headers to fill
          </span>
        </div>
        <div className="text-[11.5px] font-mono text-[var(--text-secondary)] tabular-nums bg-[var(--bg-subtle)] px-2.5 py-0.5 rounded-[6px]">
          <strong className="text-[var(--text-primary)]">{inspectId}</strong>
          {' · '}
          {inspectAssign?.role ? inspectAssign.role.replace('_', ' ') : 'empty'}
          {inspectAssign?.sampleName ? ` (${inspectAssign.sampleName}, ${inspectAssign.dilution ?? 1}×)` : ''}
          {inspectAssign?.conc ? ` · ${fmtCompact(inspectAssign.conc)} ${dataset.concUnit}` : ''}
          {' · '}
          {fmtCompact(inspectNet)} {dataset.signalUnit}
          {inspectUnk && Number.isFinite(inspectUnk.adjustedConc)
            ? ` → ${fmtCompact(inspectUnk.adjustedConc)} ${dataset.concUnit}`
            : ''}
        </div>
      </div>

      {/* Paint Brush Role Bar + Role Parameters */}
      <div className="flex flex-wrap items-center gap-2">
        <div className="inline-flex flex-wrap items-center gap-1 rounded-[8px] bg-[var(--bg-subtle)] p-1">
          {ROLE_META.map((m) => {
            const active = brushRole === m.role;
            const col = roleAccent(m.role, colors);
            return (
              <button
                key={m.role}
                type="button"
                onClick={() => setBrushRole(m.role)}
                className={[
                  'inline-flex items-center gap-1.5 px-2 py-1 rounded-[6px] text-[11.5px] font-medium cursor-pointer transition-colors duration-150',
                  active
                    ? 'bg-[var(--bg-surface)] text-[var(--text-primary)] shadow-[var(--shadow-sm)]'
                    : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]',
                ].join(' ')}
              >
                {m.role !== 'empty' ? (
                  <span className="w-2.5 h-2.5 rounded-full shrink-0" style={{ backgroundColor: col }} />
                ) : (
                  <Eraser className="w-3 h-3 text-[var(--text-tertiary)]" />
                )}
                <span>{m.label}</span>
              </button>
            );
          })}
        </div>

        {/* Context-sensitive brush inputs */}
        {brushRole === 'standard' && (
          <label className="inline-flex items-center gap-1.5 text-[11.5px] text-[var(--text-secondary)]">
            <span>Conc ({dataset.concUnit}):</span>
            <input
              type="number"
              step="any"
              value={brushConc}
              onChange={(e) => setBrushConc(e.target.value)}
              className="w-24 h-7 px-2 rounded-[6px] text-[12px] font-mono bg-[var(--bg-subtle)] border border-[var(--border-hairline)] text-[var(--text-primary)]"
            />
          </label>
        )}

        {brushRole === 'unknown' && (
          <div className="flex flex-wrap items-center gap-2 text-[11.5px] text-[var(--text-secondary)]">
            <label className="inline-flex items-center gap-1">
              <span>Sample:</span>
              <input
                type="text"
                value={brushSample}
                onChange={(e) => setBrushSample(e.target.value)}
                className="w-28 h-7 px-2 rounded-[6px] text-[12px] bg-[var(--bg-subtle)] border border-[var(--border-hairline)] text-[var(--text-primary)]"
              />
            </label>
            <label className="inline-flex items-center gap-1">
              <span>Dilution:</span>
              <input
                type="number"
                min="0.01"
                step="any"
                value={brushDilution}
                onChange={(e) => setBrushDilution(e.target.value)}
                className="w-16 h-7 px-2 rounded-[6px] text-[12px] font-mono bg-[var(--bg-subtle)] border border-[var(--border-hairline)] text-[var(--text-primary)]"
              />
            </label>
            <label className="inline-flex items-center gap-1" title="Optional: set concentration for dose-response compounds">
              <span>Conc (opt.):</span>
              <input
                type="number"
                step="any"
                placeholder="—"
                value={brushCompoundConc}
                onChange={(e) => setBrushCompoundConc(e.target.value)}
                className="w-20 h-7 px-2 rounded-[6px] text-[12px] font-mono bg-[var(--bg-subtle)] border border-[var(--border-hairline)] text-[var(--text-primary)]"
              />
            </label>
          </div>
        )}

        {/* Quick Actions */}
        <div className="ml-auto flex flex-wrap items-center gap-1.5">
          <button
            type="button"
            onClick={() => setSerialOpen((v) => !v)}
            className={[
              'inline-flex items-center gap-1 px-2.5 py-1 rounded-[6px] text-[11.5px] font-medium border cursor-pointer transition-colors',
              serialOpen
                ? 'bg-[var(--accent)] text-white border-transparent'
                : 'bg-[var(--bg-subtle)] text-[var(--text-primary)] border-[var(--border-hairline)] hover:bg-[var(--bg-hover)]',
            ].join(' ')}
          >
            <Wand2 className="w-3.5 h-3.5" />
            <span>Serial Auto-Fill</span>
          </button>

          {!is384 ? (
            <>
              <button
                type="button"
                onClick={() => applyQuickTemplate('std8')}
                className="px-2 py-1 rounded-[6px] text-[11px] font-medium bg-[var(--bg-subtle)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] cursor-pointer"
              >
                8-pt Std (1–2)
              </button>
              <button
                type="button"
                onClick={() => applyQuickTemplate('blanks')}
                className="px-2 py-1 rounded-[6px] text-[11px] font-medium bg-[var(--bg-subtle)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] cursor-pointer"
              >
                Blanks (A3:D3)
              </button>
            </>
          ) : (
            <button
              type="button"
              onClick={() => applyQuickTemplate('hts_ctrls')}
              className="px-2 py-1 rounded-[6px] text-[11px] font-medium bg-[var(--bg-subtle)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] cursor-pointer"
            >
              Pos/Neg Ctrls
            </button>
          )}

          <button
            type="button"
            onClick={() => applyQuickTemplate('clear')}
            className="px-2 py-1 rounded-[6px] text-[11px] font-medium bg-[var(--bg-subtle)] text-[var(--text-secondary)] hover:text-[var(--status-err)] cursor-pointer"
          >
            Clear
          </button>
          <button
            type="button"
            onClick={onResetLayout}
            className="inline-flex items-center gap-1 px-2 py-1 rounded-[6px] text-[11px] font-medium bg-[var(--bg-subtle)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] cursor-pointer"
          >
            <RotateCcw className="w-3 h-3" />
            <span>Reset</span>
          </button>
        </div>
      </div>

      {/* Expandable Serial Dilution Auto-Fill Toolbar */}
      {serialOpen && (
        <div className="flex flex-wrap items-end gap-2.5 p-2.5 rounded-[8px] bg-[var(--bg-subtle)] border border-[var(--border-hairline)] text-[11.5px]">
          <div className="flex flex-col gap-0.5">
            <span className="text-[10.5px] text-[var(--text-tertiary)]">Start Well</span>
            <span className="h-7 px-2 inline-flex items-center rounded-[6px] font-mono font-semibold bg-[var(--bg-surface)] border border-[var(--border-hairline)] text-[var(--text-primary)]">
              {selectedWell || 'A1'}
            </span>
          </div>
          <label className="flex flex-col gap-0.5">
            <span className="text-[10.5px] text-[var(--text-tertiary)]">Role</span>
            <select
              value={serialRole}
              onChange={(e) => setSerialRole(e.target.value as 'standard' | 'unknown')}
              className="h-7 px-2 rounded-[6px] bg-[var(--bg-surface)] border border-[var(--border-hairline)] text-[var(--text-primary)]"
            >
              <option value="standard">Standard</option>
              <option value="unknown">Compound</option>
            </select>
          </label>
          {serialRole === 'unknown' && (
            <label className="flex flex-col gap-0.5">
              <span className="text-[10.5px] text-[var(--text-tertiary)]">Compound Name</span>
              <input
                type="text"
                value={serialName}
                onChange={(e) => setSerialName(e.target.value)}
                className="w-28 h-7 px-2 rounded-[6px] bg-[var(--bg-surface)] border border-[var(--border-hairline)] text-[var(--text-primary)]"
              />
            </label>
          )}
          <label className="flex flex-col gap-0.5">
            <span className="text-[10.5px] text-[var(--text-tertiary)]">Direction</span>
            <select
              value={serialDirection}
              onChange={(e) => setSerialDirection(e.target.value as 'down' | 'right')}
              className="h-7 px-2 rounded-[6px] bg-[var(--bg-surface)] border border-[var(--border-hairline)] text-[var(--text-primary)]"
            >
              <option value="down">Down ↓ (rows)</option>
              <option value="right">Right → (cols)</option>
            </select>
          </label>
          <label className="flex flex-col gap-0.5">
            <span className="text-[10.5px] text-[var(--text-tertiary)]">Top ({dataset.concUnit})</span>
            <input
              type="number"
              step="any"
              value={serialTopConc}
              onChange={(e) => setSerialTopConc(e.target.value)}
              className="w-20 h-7 px-2 rounded-[6px] font-mono bg-[var(--bg-surface)] border border-[var(--border-hairline)] text-[var(--text-primary)]"
            />
          </label>
          <label className="flex flex-col gap-0.5">
            <span className="text-[10.5px] text-[var(--text-tertiary)]">Fold (1:k)</span>
            <input
              type="number"
              step="any"
              min="1.1"
              value={serialFactor}
              onChange={(e) => setSerialFactor(e.target.value)}
              className="w-16 h-7 px-2 rounded-[6px] font-mono bg-[var(--bg-surface)] border border-[var(--border-hairline)] text-[var(--text-primary)]"
            />
          </label>
          <label className="flex flex-col gap-0.5">
            <span className="text-[10.5px] text-[var(--text-tertiary)]">Steps</span>
            <input
              type="number"
              min="2"
              max={dataset.cols}
              value={serialSteps}
              onChange={(e) => setSerialSteps(e.target.value)}
              className="w-14 h-7 px-2 rounded-[6px] font-mono bg-[var(--bg-surface)] border border-[var(--border-hairline)] text-[var(--text-primary)]"
            />
          </label>
          <label className="flex flex-col gap-0.5">
            <span className="text-[10.5px] text-[var(--text-tertiary)]">Reps</span>
            <input
              type="number"
              min="1"
              max="8"
              value={serialReps}
              onChange={(e) => setSerialReps(e.target.value)}
              className="w-14 h-7 px-2 rounded-[6px] font-mono bg-[var(--bg-surface)] border border-[var(--border-hairline)] text-[var(--text-primary)]"
            />
          </label>
          <button
            type="button"
            onClick={handleApplySerial}
            className="inline-flex items-center gap-1 h-7 px-3 rounded-[6px] text-[11.5px] font-medium bg-[var(--accent)] text-white hover:bg-[var(--accent-hover)] cursor-pointer"
          >
            <Sparkles className="w-3.5 h-3.5" />
            <span>Fill from {selectedWell || 'A1'}</span>
          </button>
        </div>
      )}

      {/* Interactive Well Grid */}
      <div className="overflow-x-auto">
        <div
          className="inline-grid gap-[2px]"
          style={{
            gridTemplateColumns: `22px repeat(${dataset.cols}, ${is384 ? '24px' : 'minmax(38px, 1fr)'})`,
          }}
        >
          {/* Corner spacer */}
          <div />
          {/* Column headers (click to fill column) */}
          {Array.from({ length: dataset.cols }, (_, c) => (
            <button
              key={`col-${c}`}
              type="button"
              onClick={() => paintCol(c)}
              title={`Fill column ${c + 1} with ${brushRole}`}
              className="h-5 text-[10px] font-mono font-semibold text-[var(--text-tertiary)] hover:text-[var(--accent)] hover:bg-[var(--bg-subtle)] rounded cursor-pointer"
            >
              {c + 1}
            </button>
          ))}

          {/* Rows */}
          {Array.from({ length: dataset.rows }, (_, r) => (
            <React.Fragment key={`row-${r}`}>
              <button
                type="button"
                onClick={() => paintRow(r)}
                title={`Fill row ${ROW_LETTERS[r]} with ${brushRole}`}
                className="text-[10px] font-mono font-semibold text-[var(--text-tertiary)] hover:text-[var(--accent)] hover:bg-[var(--bg-subtle)] rounded cursor-pointer flex items-center justify-center"
              >
                {ROW_LETTERS[r]}
              </button>
              {Array.from({ length: dataset.cols }, (_, c) => {
                const wid = wellId(r, c);
                const cell = layout[wid];
                const role: WellRole = cell?.role ?? 'empty';
                const accent = roleAccent(role, colors);
                const netVal = analysis.netGrid[r]?.[c];
                const isSel = selectedWell === wid;
                const unkRes = unknownWellLookup.get(wid);
                const isOor = unkRes && (unkRes.flag === 'below_lloq' || unkRes.flag === 'above_uloq');

                const tag =
                  role === 'standard'
                    ? cell?.conc
                      ? fmtCompact(cell.conc)
                      : 'Std'
                    : role === 'unknown'
                      ? is384
                        ? 'DR'
                        : (cell?.sampleName || 'U').slice(0, 5)
                      : role === 'blank'
                        ? 'Blk'
                        : role === 'pos_ctrl'
                          ? '+'
                          : role === 'neg_ctrl'
                            ? '−'
                            : '';

                return (
                  <button
                    key={wid}
                    type="button"
                    onPointerDown={(e) => {
                      e.preventDefault();
                      setIsPainting(true);
                      paintWell(wid);
                    }}
                    onPointerEnter={() => {
                      setHoveredWell(wid);
                      if (isPainting) paintWell(wid);
                    }}
                    onClick={() => onSelectWell(wid)}
                    style={{
                      borderColor: isSel ? 'var(--accent)' : role !== 'empty' ? accent : 'var(--border-hairline)',
                      backgroundColor: role !== 'empty' ? `${accent}18` : 'var(--bg-subtle)',
                    }}
                    className={[
                      'relative flex flex-col items-center justify-center rounded-[4px] border transition-colors cursor-pointer leading-none overflow-hidden',
                      is384 ? 'h-5 text-[8.5px]' : 'h-8 text-[9.5px] px-0.5',
                      isSel ? 'ring-1 ring-[var(--accent)]' : '',
                    ].join(' ')}
                    title={`${wid}: ${role}${cell?.sampleName ? ` (${cell.sampleName})` : ''}${cell?.conc ? ` @ ${cell.conc} ${dataset.concUnit}` : ''} · ${fmtCompact(netVal)} ${dataset.signalUnit}`}
                  >
                    {role !== 'empty' && (
                      <span
                        className="font-semibold truncate max-w-full"
                        style={{ color: accent === 'transparent' ? 'var(--text-primary)' : accent }}
                      >
                        {tag}
                      </span>
                    )}
                    {!is384 && (
                      <span className="text-[8.5px] font-mono text-[var(--text-tertiary)] tabular-nums mt-0.5">
                        {fmtCompact(netVal)}
                      </span>
                    )}
                    {isOor && (
                      <span
                        className="absolute top-0.5 right-0.5 w-1.5 h-1.5 rounded-full"
                        style={{ backgroundColor: colors.red }}
                      />
                    )}
                  </button>
                );
              })}
            </React.Fragment>
          ))}
        </div>
      </div>
    </div>
  );
};
