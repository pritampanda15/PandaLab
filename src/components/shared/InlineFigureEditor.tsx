import React, { useCallback, useEffect, useRef, useState } from 'react';
import { AnimatePresence, motion } from 'motion/react';
import { Check, Pencil, X } from 'lucide-react';
import { usePersistentState } from '../../lib/projectStore';

export interface EditableFieldDef {
  key: string;
  label: string;
  group: 'Legend' | 'Axes' | 'Panels';
  defaultValue: string;
}

export interface ActiveFigureEdit {
  key: string;
  label: string;
  value: string;
}

export interface LabelOffset {
  dx: number;
  dy: number;
}

export interface FigureLabelController {
  overrides: Record<string, string>;
  offsets: Record<string, LabelOffset>;
  activeEdit: ActiveFigureEdit | null;
  get: (key: string, fallback: string) => string;
  set: (key: string, value: string) => void;
  setOffset: (key: string, offset: LabelOffset) => void;
  startEdit: (key: string, label: string, currentValue: string) => void;
  closeEdit: () => void;
  resetAll: () => void;
  hasCustom: boolean;
  /**
   * Spread onto any SVG <text> element: click to edit inline, drag to reposition
   * (stored as SVG dx/dy so exports, PDF and EPS keep the exact placement).
   */
  bindSvgText: (
    key: string,
    label: string,
    fallback: string,
  ) => {
    onClick: (e: React.MouseEvent) => void;
    onPointerDown: (e: React.PointerEvent<SVGTextElement>) => void;
    dx: number | undefined;
    dy: number | undefined;
    style: React.CSSProperties;
    className: string;
  };
}

const DRAG_THRESHOLD_PX = 3;

/**
 * Editable + draggable figure label controller.
 * @param storageKey  Project-store namespace; label text and drag offsets persist across reloads
 *                    and are included in `.pandalab.json` project files.
 */
export function useFigureLabels(storageKey = 'figure'): FigureLabelController {
  const [overrides, setOverrides] = usePersistentState<Record<string, string>>(`${storageKey}.labels`, {});
  const [offsets, setOffsets] = usePersistentState<Record<string, LabelOffset>>(`${storageKey}.offsets`, {});
  const [activeEdit, setActiveEdit] = useState<ActiveFigureEdit | null>(null);
  const suppressClickRef = useRef(false);

  const get = useCallback(
    (key: string, fallback: string) => (key in overrides ? overrides[key] : fallback),
    [overrides],
  );

  const set = useCallback(
    (key: string, value: string) => setOverrides((prev) => ({ ...prev, [key]: value })),
    [setOverrides],
  );

  const setOffset = useCallback(
    (key: string, offset: LabelOffset) => setOffsets((prev) => ({ ...prev, [key]: offset })),
    [setOffsets],
  );

  const startEdit = useCallback((key: string, label: string, currentValue: string) => {
    setActiveEdit({ key, label, value: currentValue });
  }, []);

  const closeEdit = useCallback(() => setActiveEdit(null), []);

  const resetAll = useCallback(() => {
    setOverrides({});
    setOffsets({});
    setActiveEdit(null);
  }, [setOverrides, setOffsets]);

  const bindSvgText = useCallback(
    (key: string, label: string, fallback: string) => {
      const current = key in overrides ? overrides[key] : fallback;
      const off = offsets[key];
      return {
        onClick: (e: React.MouseEvent) => {
          e.stopPropagation();
          if (suppressClickRef.current) {
            suppressClickRef.current = false;
            return;
          }
          setActiveEdit({ key, label, value: current });
        },
        onPointerDown: (e: React.PointerEvent<SVGTextElement>) => {
          if (e.button !== 0) return;
          e.stopPropagation();
          const el = e.currentTarget;
          const ctm = el.getScreenCTM();
          if (!ctm) return;
          const inv = ctm.inverse();
          const startX = e.clientX;
          const startY = e.clientY;
          const base = offsets[key] ?? { dx: 0, dy: 0 };
          let moved = false;
          let latest = base;

          const toLocal = (cx: number, cy: number) => {
            const p = new DOMPoint(cx, cy).matrixTransform(inv);
            return { x: p.x, y: p.y };
          };
          const origin = toLocal(startX, startY);

          const onMove = (ev: PointerEvent) => {
            if (!moved && Math.hypot(ev.clientX - startX, ev.clientY - startY) < DRAG_THRESHOLD_PX) return;
            moved = true;
            const cur = toLocal(ev.clientX, ev.clientY);
            latest = {
              dx: Number((base.dx + (cur.x - origin.x)).toFixed(2)),
              dy: Number((base.dy + (cur.y - origin.y)).toFixed(2)),
            };
            // Live, zero-re-render DOM update during drag
            el.setAttribute('dx', String(latest.dx));
            el.setAttribute('dy', String(latest.dy));
          };
          const onUp = () => {
            window.removeEventListener('pointermove', onMove);
            window.removeEventListener('pointerup', onUp);
            if (moved) {
              suppressClickRef.current = true;
              setOffsets((prev) => ({ ...prev, [key]: latest }));
              // Clear the suppression on the next tick in case no click event fires
              setTimeout(() => {
                suppressClickRef.current = false;
              }, 0);
            }
          };
          window.addEventListener('pointermove', onMove);
          window.addEventListener('pointerup', onUp);
        },
        dx: off ? off.dx : undefined,
        dy: off ? off.dy : undefined,
        style: { cursor: 'move' } as React.CSSProperties,
        className: 'wet-editable-svg-text',
      };
    },
    [overrides, offsets, setOffsets],
  );

  return {
    overrides,
    offsets,
    activeEdit,
    get,
    set,
    setOffset,
    startEdit,
    closeEdit,
    resetAll,
    hasCustom: Object.keys(overrides).length > 0 || Object.keys(offsets).length > 0,
    bindSvgText,
  };
}

interface InlineFigureEditorProps {
  activeEdit: ActiveFigureEdit | null;
  onCommit: (key: string, nextValue: string) => void;
  onClose: () => void;
}

/**
 * Floating glass inline figure text editor.
 * Appears over the publication plate when clicking any legend, axis, or panel label.
 */
export const InlineFigureEditor: React.FC<InlineFigureEditorProps> = ({ activeEdit, onCommit, onClose }) => {
  const [draft, setDraft] = useState('');
  const inputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    if (activeEdit) {
      setDraft(activeEdit.value);
      const id = setTimeout(() => {
        inputRef.current?.focus();
        inputRef.current?.select();
      }, 20);
      return () => clearTimeout(id);
    }
  }, [activeEdit]);

  const commit = () => {
    if (!activeEdit) return;
    onCommit(activeEdit.key, draft);
    onClose();
  };

  return (
    <AnimatePresence>
      {activeEdit && (
        <motion.div
          initial={{ opacity: 0, y: -8, scale: 0.98 }}
          animate={{ opacity: 1, y: 0, scale: 1 }}
          exit={{ opacity: 0, y: -6, scale: 0.98 }}
          transition={{ type: 'spring', bounce: 0, duration: 0.24 }}
          className="absolute top-3 left-1/2 -translate-x-1/2 z-30 w-[min(94%,480px)] rounded-[14px] border border-[var(--border-medium)] p-3 shadow-[var(--shadow-lg)] space-y-2"
          style={{
            backgroundColor: 'var(--bg-toolbar)',
            backdropFilter: 'saturate(180%) blur(20px)',
            WebkitBackdropFilter: 'saturate(180%) blur(20px)',
          }}
        >
          <div className="flex items-center justify-between text-[11.5px]">
            <span className="inline-flex items-center gap-1.5 font-semibold text-[var(--text-primary)]">
              <Pencil className="w-3 h-3 text-[var(--accent)]" strokeWidth={2} />
              Editing {activeEdit.label}
            </span>
            <span className="text-[11px] text-[var(--text-tertiary)]">Enter to apply · Esc to close · drag text to move</span>
          </div>
          <div className="flex items-center gap-1.5">
            <input
              ref={inputRef}
              type="text"
              value={draft}
              onChange={(e) => {
                setDraft(e.target.value);
                onCommit(activeEdit.key, e.target.value);
              }}
              onKeyDown={(e) => {
                if (e.key === 'Enter') commit();
                if (e.key === 'Escape') onClose();
              }}
              className="flex-1 h-8 px-2.5 rounded-[8px] text-[12.5px] bg-[var(--bg-surface)] border border-[var(--border-medium)] text-[var(--text-primary)] outline-none focus:border-[var(--accent)]"
            />
            <button
              type="button"
              onClick={commit}
              className="inline-flex items-center gap-1 h-8 px-3 rounded-[8px] text-[12px] font-medium bg-[var(--accent)] text-white hover:bg-[var(--accent-hover)] cursor-pointer"
            >
              <Check className="w-3.5 h-3.5" strokeWidth={2} />
              Done
            </button>
            <button
              type="button"
              aria-label="Close inline editor"
              onClick={onClose}
              className="w-8 h-8 inline-flex items-center justify-center rounded-[8px] bg-[var(--bg-subtle)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] cursor-pointer"
            >
              <X className="w-3.5 h-3.5" strokeWidth={2} />
            </button>
          </div>
        </motion.div>
      )}
    </AnimatePresence>
  );
};
