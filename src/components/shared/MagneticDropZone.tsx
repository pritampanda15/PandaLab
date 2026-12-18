import React, { useEffect, useRef, useState } from 'react';
import { motion, useMotionTemplate, useMotionValue, useReducedMotion, useSpring } from 'motion/react';
import { Upload } from 'lucide-react';

const MAGNET_DISTANCE = 180;
const MAX_MAGNET_OFFSET = 10;
const MAGNET_SPRING = { damping: 24, mass: 0.65, stiffness: 280 };

interface MagneticDropZoneProps {
  accept: string;
  title: string;
  subtitle: string;
  formats: string[];
  onFiles: (files: File[]) => void;
  compact?: boolean;
  multiple?: boolean;
}

export const MagneticDropZone: React.FC<MagneticDropZoneProps> = ({
  accept,
  title,
  subtitle,
  formats,
  onFiles,
  compact = false,
  multiple = true,
}) => {
  const zoneRef = useRef<HTMLButtonElement>(null);
  const inputRef = useRef<HTMLInputElement>(null);
  const reducedMotion = useReducedMotion();
  const [isDraggingOver, setIsDraggingOver] = useState(false);
  const [isWindowDragging, setIsWindowDragging] = useState(false);

  const rawX = useMotionValue(0);
  const rawY = useMotionValue(0);
  const rawScale = useMotionValue(1);
  const springX = useSpring(rawX, MAGNET_SPRING);
  const springY = useSpring(rawY, MAGNET_SPRING);
  const springScale = useSpring(rawScale, MAGNET_SPRING);
  const transform = useMotionTemplate`translate3d(${springX}px, ${springY}px, 0) scale(${springScale})`;

  useEffect(() => {
    const reset = () => {
      rawX.set(0);
      rawY.set(0);
      rawScale.set(1);
      setIsWindowDragging(false);
      setIsDraggingOver(false);
    };

    const handleWindowDragOver = (e: DragEvent) => {
      if (!e.dataTransfer || !Array.from(e.dataTransfer.types).includes('Files')) return;
      e.preventDefault();
      setIsWindowDragging(true);
      if (reducedMotion || !zoneRef.current) return;
      const rect = zoneRef.current.getBoundingClientRect();
      const cx = rect.left + rect.width / 2;
      const cy = rect.top + rect.height / 2;
      const dx = e.clientX - cx;
      const dy = e.clientY - cy;
      const dist = Math.hypot(dx, dy);
      if (dist < MAGNET_DISTANCE) {
        const strength = (1 - dist / MAGNET_DISTANCE) * MAX_MAGNET_OFFSET;
        const angle = Math.atan2(dy, dx);
        rawX.set(Math.cos(angle) * strength);
        rawY.set(Math.sin(angle) * strength);
        rawScale.set(1.015);
      } else {
        rawX.set(0);
        rawY.set(0);
        rawScale.set(1);
      }
    };

    const handleWindowDrop = () => reset();
    const handleWindowDragLeave = (e: DragEvent) => {
      if (e.clientX <= 0 || e.clientY <= 0 || e.clientX >= window.innerWidth || e.clientY >= window.innerHeight) {
        reset();
      }
    };

    window.addEventListener('dragover', handleWindowDragOver);
    window.addEventListener('drop', handleWindowDrop);
    window.addEventListener('dragleave', handleWindowDragLeave);
    return () => {
      window.removeEventListener('dragover', handleWindowDragOver);
      window.removeEventListener('drop', handleWindowDrop);
      window.removeEventListener('dragleave', handleWindowDragLeave);
    };
  }, [rawX, rawY, rawScale, reducedMotion]);

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDraggingOver(false);
    setIsWindowDragging(false);
    rawX.set(0);
    rawY.set(0);
    rawScale.set(1);
    const list = Array.from(e.dataTransfer.files);
    if (list.length > 0) onFiles(list);
  };

  const handleChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const list = Array.from(e.target.files || []);
    if (list.length > 0) onFiles(list);
    e.target.value = '';
  };

  return (
    <motion.button
      ref={zoneRef}
      type="button"
      style={{ transform: reducedMotion ? undefined : transform }}
      onClick={() => inputRef.current?.click()}
      onDragEnter={(e) => {
        e.preventDefault();
        setIsDraggingOver(true);
      }}
      onDragOver={(e) => {
        e.preventDefault();
        setIsDraggingOver(true);
      }}
      onDragLeave={() => setIsDraggingOver(false)}
      onDrop={handleDrop}
      className={[
        'group w-full text-left rounded-[var(--radius-md)] border border-dashed transition-colors duration-150 cursor-pointer',
        compact ? 'px-3.5 py-3' : 'px-5 py-5',
        isDraggingOver
          ? 'border-[var(--accent)] bg-[var(--accent-soft)]'
          : isWindowDragging
            ? 'border-[var(--accent)] bg-[var(--bg-surface)]'
            : 'border-[var(--border-medium)] bg-[var(--bg-surface)] hover:border-[var(--border-strong)] hover:bg-[var(--bg-hover)]',
      ].join(' ')}
    >
      <input
        ref={inputRef}
        type="file"
        accept={accept}
        multiple={multiple}
        onChange={handleChange}
        className="hidden"
        aria-label={title}
      />
      <div className="flex items-start gap-3">
        <div
          className={[
            'shrink-0 flex items-center justify-center rounded-[var(--radius-sm)] transition-colors duration-150',
            compact ? 'w-8 h-8' : 'w-9 h-9',
            isDraggingOver
              ? 'bg-[var(--accent)] text-white'
              : 'bg-[var(--bg-subtle)] text-[var(--text-secondary)] group-hover:text-[var(--text-primary)]',
          ].join(' ')}
        >
          <Upload className="w-4 h-4" strokeWidth={1.75} />
        </div>
        <div className="min-w-0 flex-1">
          <div className="text-[13px] font-medium text-[var(--text-primary)] leading-snug">
            {isDraggingOver ? 'Release to load locally in browser' : title}
          </div>
          <div className="text-[12px] text-[var(--text-secondary)] mt-0.5 leading-snug">
            {subtitle}
          </div>
          <div className="flex flex-wrap gap-1.5 mt-2">
            {formats.map((f) => (
              <span
                key={f}
                className="text-[11px] font-mono px-1.5 py-0.5 rounded bg-[var(--bg-subtle)] text-[var(--text-secondary)]"
              >
                {f}
              </span>
            ))}
          </div>
        </div>
      </div>
    </motion.button>
  );
};
