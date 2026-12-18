/**
 * PandaLab Project Store
 * Lightweight global, serializable settings store (useSyncExternalStore) persisted to localStorage
 * and exportable / importable as a `.pandalab.json` project file (also imports legacy `.wetmap.json`).
 *
 * Studios call `usePersistentState('flowmap.gates', initialValue)` for any JSON-serializable setting
 * (gates, thresholds, label overrides, selected presets). Large binary data (Float32Array events,
 * image pixels) must NOT be stored here.
 */
import { useCallback, useSyncExternalStore } from 'react';

const STORAGE_KEY = 'pandalab:project:v1';
const LEGACY_STORAGE_KEY = 'wetmap:project:v1';
const PROJECT_VERSION = 1;

type Listener = () => void;

let state: Record<string, unknown> = loadInitial();
const listeners = new Set<Listener>();

function loadInitial(): Record<string, unknown> {
  if (typeof window === 'undefined' || !window.localStorage) return {};
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY) ?? window.localStorage.getItem(LEGACY_STORAGE_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw);
    return parsed && typeof parsed === 'object' && parsed.slices ? parsed.slices : {};
  } catch {
    return {};
  }
}

let persistTimer: ReturnType<typeof setTimeout> | null = null;
function schedulePersist() {
  if (typeof window === 'undefined' || !window.localStorage) return;
  if (persistTimer) clearTimeout(persistTimer);
  persistTimer = setTimeout(() => {
    try {
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify({ version: PROJECT_VERSION, slices: state }));
    } catch {
      // Quota exceeded — project remains in memory and can still be exported to file
    }
  }, 250);
}

function emit() {
  listeners.forEach((l) => l());
}

export function subscribeProject(listener: Listener): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

export function getProjectSlice<T>(key: string, fallback: T): T {
  return key in state ? (state[key] as T) : fallback;
}

export function setProjectSlice<T>(key: string, value: T) {
  state = { ...state, [key]: value };
  schedulePersist();
  emit();
}

export function usePersistentState<T>(key: string, initial: T): [T, (next: T | ((prev: T) => T)) => void] {
  const value = useSyncExternalStore(
    subscribeProject,
    () => (key in state ? (state[key] as T) : initial),
    () => initial,
  );
  const setValue = useCallback(
    (next: T | ((prev: T) => T)) => {
      const prev = key in state ? (state[key] as T) : initial;
      const resolved = typeof next === 'function' ? (next as (p: T) => T)(prev) : next;
      setProjectSlice(key, resolved);
    },
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [key],
  );
  return [value, setValue];
}

export interface PandaLabProjectFile {
  format: 'pandalab-project' | 'wetmap-project';
  version: number;
  savedAt: string;
  app: string;
  slices: Record<string, unknown>;
}

/** @deprecated Use PandaLabProjectFile */
export type WetMapProjectFile = PandaLabProjectFile;

export function exportProjectJson(): string {
  const file: PandaLabProjectFile = {
    format: 'pandalab-project',
    version: PROJECT_VERSION,
    savedAt: new Date().toISOString(),
    app: 'PandaLab',
    slices: state,
  };
  return JSON.stringify(file, null, 2);
}

export function importProjectJson(text: string): { ok: true; keys: number } | { ok: false; error: string } {
  try {
    const parsed = JSON.parse(text) as Partial<PandaLabProjectFile>;
    const validFormat = parsed.format === 'pandalab-project' || parsed.format === 'wetmap-project';
    if (!validFormat || !parsed.slices || typeof parsed.slices !== 'object') {
      return { ok: false, error: 'Not a PandaLab project file (.pandalab.json).' };
    }
    state = { ...parsed.slices };
    schedulePersist();
    emit();
    return { ok: true, keys: Object.keys(state).length };
  } catch (err) {
    return { ok: false, error: err instanceof Error ? err.message : 'Invalid JSON.' };
  }
}

export function resetProject() {
  state = {};
  schedulePersist();
  emit();
}

export function projectSliceCount(): number {
  return Object.keys(state).length;
}
