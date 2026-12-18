import React, { useState } from 'react';
import { AnimatePresence, motion } from 'motion/react';
import { Check, Copy, Download, X } from 'lucide-react';

export interface CodeExportBundle {
  r?: string;
  python?: string;
  cli?: string;
  /** Plain-text parameter log for Supplementary Information */
  params?: string;
}

interface CodeExportSheetProps {
  open: boolean;
  onClose: () => void;
  bundle: CodeExportBundle;
  baseFilename: string;
}

type TabKey = 'r' | 'python' | 'cli' | 'params';

const TAB_META: Record<TabKey, { label: string; ext: string }> = {
  r: { label: 'R', ext: 'R' },
  python: { label: 'Python', ext: 'py' },
  cli: { label: 'CLI', ext: 'sh' },
  params: { label: 'Parameter log', ext: 'txt' },
};

/** Reproducibility sheet: copy or download the equivalent R / Python / CLI analysis script. */
export const CodeExportSheet: React.FC<CodeExportSheetProps> = ({ open, onClose, bundle, baseFilename }) => {
  const tabs = (Object.keys(TAB_META) as TabKey[]).filter((k) => !!bundle[k]);
  const [active, setActive] = useState<TabKey>(tabs[0] ?? 'r');
  const [copied, setCopied] = useState(false);
  const current = tabs.includes(active) ? active : tabs[0];
  const code = current ? bundle[current] ?? '' : '';

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(code);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      // ignore
    }
  };

  const download = () => {
    if (!current) return;
    const blob = new Blob([code], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${baseFilename}_reproduce.${TAB_META[current].ext}`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  };

  return (
    <AnimatePresence>
      {open && (
        <motion.div
          className="fixed inset-0 z-50 flex items-center justify-center p-4"
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          transition={{ duration: 0.15 }}
        >
          <div className="absolute inset-0 bg-black/25" onClick={onClose} />
          <motion.div
            role="dialog"
            aria-label="Reproducible analysis code"
            initial={{ y: 12, opacity: 0, scale: 0.98 }}
            animate={{ y: 0, opacity: 1, scale: 1 }}
            exit={{ y: 8, opacity: 0, scale: 0.98 }}
            transition={{ type: 'spring', bounce: 0, duration: 0.28 }}
            className="relative w-[min(920px,96vw)] max-h-[86vh] flex flex-col rounded-[16px] bg-[var(--bg-surface)] border border-[var(--border-medium)] shadow-[var(--shadow-lg)]"
          >
            <div className="flex items-center justify-between gap-3 px-4 py-3 border-b border-[var(--border-hairline)]">
              <div>
                <div className="text-[14px] font-semibold text-[var(--text-primary)]">Reproducible analysis code</div>
                <div className="text-[11.5px] text-[var(--text-secondary)]">
                  Same parameters as the current figure — paste into R, Python, or a shell for SI reproducibility.
                </div>
              </div>
              <button
                type="button"
                onClick={onClose}
                aria-label="Close code sheet"
                className="w-8 h-8 inline-flex items-center justify-center rounded-[8px] bg-[var(--bg-subtle)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] cursor-pointer"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            <div className="flex flex-wrap items-center justify-between gap-2 px-4 py-2 border-b border-[var(--border-hairline)]">
              <div className="inline-flex items-center rounded-[8px] bg-[var(--bg-subtle)] p-0.5">
                {tabs.map((t) => (
                  <button
                    key={t}
                    type="button"
                    onClick={() => setActive(t)}
                    className={[
                      'px-2.5 py-1 rounded-[6px] text-[12px] font-medium cursor-pointer',
                      current === t
                        ? 'bg-[var(--bg-surface)] text-[var(--text-primary)] shadow-[var(--shadow-sm)]'
                        : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]',
                    ].join(' ')}
                  >
                    {TAB_META[t].label}
                  </button>
                ))}
              </div>
              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  onClick={copy}
                  className="inline-flex items-center gap-1 text-[12px] font-medium px-2.5 py-1 rounded-[7px] bg-[var(--bg-subtle)] text-[var(--text-primary)] cursor-pointer"
                >
                  {copied ? <Check className="w-3.5 h-3.5 text-[var(--status-ok)]" /> : <Copy className="w-3.5 h-3.5" />}
                  {copied ? 'Copied' : 'Copy'}
                </button>
                <button
                  type="button"
                  onClick={download}
                  className="inline-flex items-center gap-1 text-[12px] font-medium px-2.5 py-1 rounded-[7px] bg-[var(--accent)] text-white cursor-pointer"
                >
                  <Download className="w-3.5 h-3.5" />
                  Download
                </button>
              </div>
            </div>
            <pre className="flex-1 overflow-auto m-0 px-4 py-3 text-[12px] leading-relaxed font-mono text-[var(--text-primary)] bg-[var(--bg-sidebar)] rounded-b-[16px] whitespace-pre">
              {code || 'No code available for this view.'}
            </pre>
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  );
};
