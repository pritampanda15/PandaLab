import React, { useEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { ArrowUpRight, Square, Trash2, Type, MousePointer2 } from 'lucide-react';
import { usePersistentState } from '../../lib/projectStore';
import { FigureConfig } from '../../lib/journalPresets';

export type AnnotationTool = 'select' | 'text' | 'arrow' | 'bracket' | 'box';

interface BaseAnno {
  id: string;
  color: string;
}
interface TextAnno extends BaseAnno {
  type: 'text';
  x: number;
  y: number;
  text: string;
  bold: boolean;
}
interface ArrowAnno extends BaseAnno {
  type: 'arrow';
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}
interface BracketAnno extends BaseAnno {
  type: 'bracket';
  x1: number;
  x2: number;
  y: number;
  text: string;
}
interface BoxAnno extends BaseAnno {
  type: 'box';
  x: number;
  y: number;
  w: number;
  h: number;
}
export type Annotation = TextAnno | ArrowAnno | BracketAnno | BoxAnno;

interface AnnotationLayerProps {
  svgRef: React.RefObject<SVGSVGElement | null>;
  storageKey: string;
  config: FigureConfig;
}

function uid() {
  return `a-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 6)}`;
}

function toSvgPoint(svg: SVGSVGElement, clientX: number, clientY: number) {
  const ctm = svg.getScreenCTM();
  if (!ctm) return { x: 0, y: 0 };
  const p = new DOMPoint(clientX, clientY).matrixTransform(ctm.inverse());
  return { x: Number(p.x.toFixed(2)), y: Number(p.y.toFixed(2)) };
}

/**
 * Publication annotation layer: free text, arrows, significance brackets, and boxes.
 * Rendered via a React portal *inside* the studio's own <svg>, so annotations are part of
 * the vector figure and are included in SVG / PDF / EPS / PNG / TIFF exports automatically.
 * Selection chrome and capture surfaces carry data-ui="true" and are stripped on export.
 */
export const AnnotationLayer: React.FC<AnnotationLayerProps> = ({ svgRef, storageKey, config }) => {
  const [annos, setAnnos] = usePersistentState<Annotation[]>(`${storageKey}.annotations`, []);
  const [tool, setTool] = useState<AnnotationTool>('select');
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [draft, setDraft] = useState<Annotation | null>(null);
  const [host, setHost] = useState<SVGSVGElement | null>(null);
  const dragRef = useRef<{ id: string; sx: number; sy: number; orig: Annotation } | null>(null);

  useEffect(() => {
    if (svgRef.current !== host) setHost(svgRef.current);
  });

  const C = config.colors;
  const J = config.journal;
  const selected = annos.find((a) => a.id === selectedId) || null;

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (!selectedId) return;
      const target = e.target as HTMLElement | null;
      if (target && (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA')) return;
      if (e.key === 'Delete' || e.key === 'Backspace') {
        setAnnos((prev) => prev.filter((a) => a.id !== selectedId));
        setSelectedId(null);
      }
      if (e.key === 'Escape') setSelectedId(null);
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [selectedId, setAnnos]);

  const updateAnno = (id: string, patch: Partial<Annotation>) => {
    setAnnos((prev) => prev.map((a) => (a.id === id ? ({ ...a, ...patch } as Annotation) : a)));
  };

  const vb = host?.viewBox?.baseVal;
  const vbW = vb?.width || 500;
  const vbH = vb?.height || 300;

  const onCapturePointerDown = (e: React.PointerEvent<SVGRectElement>) => {
    if (!host) return;
    e.stopPropagation();
    const p = toSvgPoint(host, e.clientX, e.clientY);
    if (tool === 'text') {
      const a: TextAnno = { id: uid(), type: 'text', x: p.x, y: p.y, text: 'Annotation', bold: false, color: C.charcoal };
      setAnnos((prev) => [...prev, a]);
      setSelectedId(a.id);
      setTool('select');
      return;
    }
    const start =
      tool === 'arrow'
        ? ({ id: uid(), type: 'arrow', x1: p.x, y1: p.y, x2: p.x, y2: p.y, color: C.charcoal } as ArrowAnno)
        : tool === 'bracket'
          ? ({ id: uid(), type: 'bracket', x1: p.x, x2: p.x, y: p.y, text: 'P < 0.05', color: C.charcoal } as BracketAnno)
          : ({ id: uid(), type: 'box', x: p.x, y: p.y, w: 0, h: 0, color: C.red } as BoxAnno);
    setDraft(start);
    (e.currentTarget as SVGRectElement).setPointerCapture(e.pointerId);
  };

  const onCapturePointerMove = (e: React.PointerEvent<SVGRectElement>) => {
    if (!host || !draft) return;
    const p = toSvgPoint(host, e.clientX, e.clientY);
    if (draft.type === 'arrow') setDraft({ ...draft, x2: p.x, y2: p.y });
    else if (draft.type === 'bracket') setDraft({ ...draft, x2: p.x });
    else if (draft.type === 'box') setDraft({ ...draft, w: p.x - draft.x, h: p.y - draft.y });
  };

  const onCapturePointerUp = () => {
    if (!draft) return;
    let finalA: Annotation = draft;
    if (draft.type === 'box') {
      finalA = {
        ...draft,
        x: Math.min(draft.x, draft.x + draft.w),
        y: Math.min(draft.y, draft.y + draft.h),
        w: Math.abs(draft.w),
        h: Math.abs(draft.h),
      };
    }
    if (draft.type === 'bracket') {
      finalA = { ...draft, x1: Math.min(draft.x1, draft.x2), x2: Math.max(draft.x1, draft.x2) };
    }
    const big =
      (finalA.type === 'arrow' && Math.hypot(finalA.x2 - finalA.x1, finalA.y2 - finalA.y1) > 4) ||
      (finalA.type === 'bracket' && finalA.x2 - finalA.x1 > 4) ||
      (finalA.type === 'box' && finalA.w > 3 && finalA.h > 3);
    if (big) {
      setAnnos((prev) => [...prev, finalA]);
      setSelectedId(finalA.id);
    }
    setDraft(null);
    setTool('select');
  };

  const startMove = (e: React.PointerEvent, a: Annotation) => {
    if (!host || tool !== 'select') return;
    e.stopPropagation();
    setSelectedId(a.id);
    const p = toSvgPoint(host, e.clientX, e.clientY);
    dragRef.current = { id: a.id, sx: p.x, sy: p.y, orig: a };
    const onMove = (ev: PointerEvent) => {
      const d = dragRef.current;
      if (!d || !host) return;
      const q = toSvgPoint(host, ev.clientX, ev.clientY);
      const dx = q.x - d.sx;
      const dy = q.y - d.sy;
      const o = d.orig;
      if (o.type === 'text') updateAnno(o.id, { x: o.x + dx, y: o.y + dy });
      else if (o.type === 'arrow') updateAnno(o.id, { x1: o.x1 + dx, y1: o.y1 + dy, x2: o.x2 + dx, y2: o.y2 + dy });
      else if (o.type === 'bracket') updateAnno(o.id, { x1: o.x1 + dx, x2: o.x2 + dx, y: o.y + dy });
      else if (o.type === 'box') updateAnno(o.id, { x: o.x + dx, y: o.y + dy });
    };
    const onUp = () => {
      dragRef.current = null;
      window.removeEventListener('pointermove', onMove);
      window.removeEventListener('pointerup', onUp);
    };
    window.addEventListener('pointermove', onMove);
    window.addEventListener('pointerup', onUp);
  };

  const renderAnno = (a: Annotation, isDraft = false) => {
    const sw = Math.max(0.6, 0.85 * config.lineScale);
    const common = {
      style: { cursor: tool === 'select' && !isDraft ? 'move' : 'crosshair' } as React.CSSProperties,
      onPointerDown: isDraft ? undefined : (e: React.PointerEvent) => startMove(e, a),
    };
    if (a.type === 'text') {
      return (
        <text
          key={a.id}
          x={a.x}
          y={a.y}
          fontSize={J.annotationPt}
          fontWeight={a.bold ? 'bold' : 'normal'}
          fill={a.color}
          {...common}
        >
          {a.text}
        </text>
      );
    }
    if (a.type === 'arrow') {
      const ang = Math.atan2(a.y2 - a.y1, a.x2 - a.x1);
      const hl = 3.6;
      const hw = 1.9;
      const bx = a.x2 - Math.cos(ang) * hl;
      const by = a.y2 - Math.sin(ang) * hl;
      const p1 = `${(bx + Math.sin(ang) * hw).toFixed(2)},${(by - Math.cos(ang) * hw).toFixed(2)}`;
      const p2 = `${(bx - Math.sin(ang) * hw).toFixed(2)},${(by + Math.cos(ang) * hw).toFixed(2)}`;
      return (
        <g key={a.id} {...common}>
          <line x1={a.x1} y1={a.y1} x2={bx} y2={by} stroke={a.color} strokeWidth={sw} />
          <polygon points={`${a.x2.toFixed(2)},${a.y2.toFixed(2)} ${p1} ${p2}`} fill={a.color} />
          {/* generous invisible hit target (UI only) */}
          <line data-ui="true" x1={a.x1} y1={a.y1} x2={a.x2} y2={a.y2} stroke="transparent" strokeWidth={6} />
        </g>
      );
    }
    if (a.type === 'bracket') {
      const tick = 3;
      return (
        <g key={a.id} {...common}>
          <polyline
            points={`${a.x1},${a.y + tick} ${a.x1},${a.y} ${a.x2},${a.y} ${a.x2},${a.y + tick}`}
            fill="none"
            stroke={a.color}
            strokeWidth={sw * 0.8}
          />
          <text x={(a.x1 + a.x2) / 2} y={a.y - 2} textAnchor="middle" fontSize={J.legendPt} fill={a.color}>
            {a.text}
          </text>
          <rect data-ui="true" x={a.x1} y={a.y - 9} width={Math.max(1, a.x2 - a.x1)} height={13} fill="transparent" />
        </g>
      );
    }
    return (
      <g key={a.id} {...common}>
        <rect x={a.x} y={a.y} width={a.w} height={a.h} fill="none" stroke={a.color} strokeWidth={sw} strokeDasharray="2.5,1.5" />
        <rect data-ui="true" x={a.x} y={a.y} width={a.w} height={a.h} fill="transparent" />
      </g>
    );
  };

  const selectionBox = (() => {
    if (!selected || !host) return null;
    let x = 0;
    let y = 0;
    let w = 0;
    let h = 0;
    if (selected.type === 'text') {
      const approxW = selected.text.length * J.annotationPt * 0.55;
      x = selected.x - 2;
      y = selected.y - J.annotationPt - 1;
      w = approxW + 4;
      h = J.annotationPt + 4;
    } else if (selected.type === 'arrow') {
      x = Math.min(selected.x1, selected.x2) - 2;
      y = Math.min(selected.y1, selected.y2) - 2;
      w = Math.abs(selected.x2 - selected.x1) + 4;
      h = Math.abs(selected.y2 - selected.y1) + 4;
    } else if (selected.type === 'bracket') {
      x = selected.x1 - 2;
      y = selected.y - 10;
      w = selected.x2 - selected.x1 + 4;
      h = 15;
    } else {
      x = selected.x - 2;
      y = selected.y - 2;
      w = selected.w + 4;
      h = selected.h + 4;
    }
    return (
      <rect
        data-ui="true"
        x={x}
        y={y}
        width={w}
        height={h}
        fill="none"
        stroke="#0071E3"
        strokeWidth={0.6}
        strokeDasharray="2,1.5"
        pointerEvents="none"
      />
    );
  })();

  const portal = host
    ? createPortal(
        <g data-annotations="true">
          {annos.map((a) => renderAnno(a))}
          {draft && renderAnno(draft, true)}
          {selectionBox}
          {tool !== 'select' && (
            <rect
              data-ui="true"
              x={0}
              y={0}
              width={vbW}
              height={vbH}
              fill="rgba(0,113,227,0.03)"
              style={{ cursor: 'crosshair' }}
              onPointerDown={onCapturePointerDown}
              onPointerMove={onCapturePointerMove}
              onPointerUp={onCapturePointerUp}
            />
          )}
        </g>,
        host,
      )
    : null;

  const toolBtn = (t: AnnotationTool, label: string, Icon: React.ComponentType<{ className?: string; strokeWidth?: number }>) => (
    <button
      key={t}
      type="button"
      title={label}
      onClick={() => setTool(t)}
      className={[
        'inline-flex items-center gap-1 px-2 py-0.5 rounded-[6px] text-[11px] font-medium transition-colors duration-150 cursor-pointer',
        tool === t
          ? 'bg-[var(--accent)] text-white'
          : 'bg-[var(--bg-subtle)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]',
      ].join(' ')}
    >
      <Icon className="w-3 h-3" strokeWidth={1.9} />
      {label}
    </button>
  );

  return (
    <>
      {portal}
      <div className="flex flex-wrap items-center gap-1">
        <span className="text-[11.5px] font-medium text-[var(--text-secondary)] mr-1">Annotate:</span>
        {toolBtn('select', 'Select', MousePointer2)}
        {toolBtn('text', 'Text', Type)}
        {toolBtn('arrow', 'Arrow', ArrowUpRight)}
        <button
          type="button"
          title="Significance bracket"
          onClick={() => setTool('bracket')}
          className={[
            'inline-flex items-center gap-1 px-2 py-0.5 rounded-[6px] text-[11px] font-medium transition-colors duration-150 cursor-pointer',
            tool === 'bracket'
              ? 'bg-[var(--accent)] text-white'
              : 'bg-[var(--bg-subtle)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]',
          ].join(' ')}
        >
          <span className="font-mono text-[10px] leading-none">⊓</span>
          Bracket
        </button>
        {toolBtn('box', 'Box', Square)}

        {selected && (
          <div className="inline-flex items-center gap-1.5 ml-2 pl-2 border-l border-[var(--border-hairline)]">
            {(selected.type === 'text' || selected.type === 'bracket') && (
              <input
                type="text"
                value={selected.text}
                onChange={(e) => updateAnno(selected.id, { text: e.target.value })}
                aria-label="Annotation text"
                className="h-6 w-40 px-1.5 rounded-[6px] text-[11.5px] bg-[var(--bg-surface)] border border-[var(--border-medium)] text-[var(--text-primary)] outline-none focus:border-[var(--accent)]"
              />
            )}
            {selected.type === 'text' && (
              <button
                type="button"
                onClick={() => updateAnno(selected.id, { bold: !selected.bold })}
                className={[
                  'h-6 px-1.5 rounded-[6px] text-[11px] font-bold cursor-pointer',
                  selected.bold ? 'bg-[var(--accent)] text-white' : 'bg-[var(--bg-subtle)] text-[var(--text-secondary)]',
                ].join(' ')}
              >
                B
              </button>
            )}
            <div className="inline-flex items-center gap-0.5">
              {[C.charcoal, C.red, C.blue, C.teal, C.navy].map((hex) => (
                <button
                  key={hex}
                  type="button"
                  aria-label={`Annotation color ${hex}`}
                  onClick={() => updateAnno(selected.id, { color: hex })}
                  className={[
                    'w-4 h-4 rounded-[4px] border cursor-pointer',
                    selected.color === hex ? 'border-[var(--text-primary)]' : 'border-black/10',
                  ].join(' ')}
                  style={{ backgroundColor: hex }}
                />
              ))}
            </div>
            <button
              type="button"
              aria-label="Delete annotation"
              onClick={() => {
                setAnnos((prev) => prev.filter((a) => a.id !== selected.id));
                setSelectedId(null);
              }}
              className="h-6 w-6 inline-flex items-center justify-center rounded-[6px] bg-[var(--bg-subtle)] text-[var(--status-err)] cursor-pointer"
            >
              <Trash2 className="w-3 h-3" strokeWidth={1.9} />
            </button>
          </div>
        )}
        {annos.length > 0 && !selected && (
          <button
            type="button"
            onClick={() => setAnnos([])}
            className="ml-1 text-[11px] text-[var(--text-tertiary)] hover:text-[var(--status-err)] cursor-pointer"
          >
            Clear {annos.length}
          </button>
        )}
      </div>
    </>
  );
};
