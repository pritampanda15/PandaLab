import React from 'react';
import { motion } from 'motion/react';

export interface SegmentedOption<T extends string> {
  value: T;
  label: string;
}

interface SegmentedControlProps<T extends string> {
  options: SegmentedOption<T>[];
  value: T;
  onChange: (value: T) => void;
  layoutGroup: string;
  size?: 'sm' | 'md';
  fullWidth?: boolean;
}

export function SegmentedControl<T extends string>({
  options,
  value,
  onChange,
  layoutGroup,
  size = 'sm',
  fullWidth = false,
}: SegmentedControlProps<T>) {
  return (
    <div
      className={[
        'inline-flex items-center rounded-[8px] bg-[var(--bg-subtle)] p-0.5',
        fullWidth ? 'w-full' : '',
      ].join(' ')}
      role="tablist"
    >
      {options.map((opt) => {
        const active = opt.value === value;
        return (
          <button
            key={opt.value}
            type="button"
            role="tab"
            aria-selected={active}
            onClick={() => onChange(opt.value)}
            className={[
              'relative z-10 font-medium rounded-[6px] transition-colors duration-150 cursor-pointer select-none',
              fullWidth ? 'flex-1 text-center' : '',
              size === 'sm' ? 'px-2.5 py-1 text-[12px]' : 'px-3 py-1.5 text-[12.5px]',
              active ? 'text-[var(--text-primary)]' : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]',
            ].join(' ')}
          >
            {active && (
              <motion.span
                layoutId={layoutGroup}
                transition={{ type: 'spring', bounce: 0, duration: 0.32 }}
                className="absolute inset-0 -z-10 rounded-[6px] bg-[var(--bg-surface)] shadow-[var(--shadow-sm)] border border-[var(--border-hairline)]"
              />
            )}
            {opt.label}
          </button>
        );
      })}
    </div>
  );
}

interface InspectorSectionProps {
  title: string;
  right?: React.ReactNode;
  children: React.ReactNode;
}

export const InspectorSection: React.FC<InspectorSectionProps> = ({ title, right, children }) => (
  <div className="py-3.5 border-b border-[var(--border-hairline)] last:border-b-0 space-y-2.5">
    <div className="flex items-center justify-between gap-2">
      <h3 className="text-[12.5px] font-semibold text-[var(--text-primary)] m-0">{title}</h3>
      {right}
    </div>
    {children}
  </div>
);

interface SliderControlProps {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  displayValue: string;
  onChange: (v: number) => void;
}

export const SliderControl: React.FC<SliderControlProps> = ({
  label,
  value,
  min,
  max,
  step,
  displayValue,
  onChange,
}) => (
  <div className="space-y-1">
    <div className="flex items-center justify-between text-[12px]">
      <span className="text-[var(--text-secondary)]">{label}</span>
      <span className="font-mono text-[11.5px] text-[var(--text-primary)] tabular-nums">{displayValue}</span>
    </div>
    <input
      type="range"
      className="wet-slider w-full"
      min={min}
      max={max}
      step={step}
      value={value}
      onChange={(e) => onChange(parseFloat(e.target.value))}
    />
  </div>
);

export const MetricRow: React.FC<{ label: string; value: string; accent?: string }> = ({ label, value, accent }) => (
  <div className="flex items-baseline justify-between gap-2 text-[12px] py-1">
    <span className="text-[var(--text-secondary)]">{label}</span>
    <span
      className="font-mono text-[12px] font-medium tabular-nums"
      style={{ color: accent || 'var(--text-primary)' }}
    >
      {value}
    </span>
  </div>
);
