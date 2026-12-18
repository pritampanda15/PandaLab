import type { FigureConfig, StyleOverrides } from '../lib/journalPresets';

/** Props contract every PandaLab studio component must accept. */
export interface StudioProps {
  config: FigureConfig;
  styleState: StyleOverrides;
  onUpdateStyle: (patch: Partial<StyleOverrides>) => void;
  /** File routed from the universal drop zone on the overview page */
  externalFile?: File | null;
}
