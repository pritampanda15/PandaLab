/**
 * Figure Composer Store
 * Holds publication panel snapshots (serialized vector SVG) sent from any studio's
 * "Add to Composer" action, so multi-studio figures can be assembled on one journal page.
 */
import { useSyncExternalStore } from 'react';

export interface ComposerPanel {
  id: string;
  title: string;
  studio: string;
  svgText: string;     // standalone serialized SVG (viewBox in pt)
  widthPt: number;
  heightPt: number;
  createdAt: number;
}

const STORAGE_KEY = 'pandalab:composer:v1';
const LEGACY_STORAGE_KEY = 'wetmap:composer:v1';
type Listener = () => void;

let panels: ComposerPanel[] = load();
const listeners = new Set<Listener>();

function load(): ComposerPanel[] {
  if (typeof window === 'undefined' || !window.localStorage) return [];
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY) ?? window.localStorage.getItem(LEGACY_STORAGE_KEY);
    const parsed = raw ? JSON.parse(raw) : [];
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

function persist() {
  if (typeof window === 'undefined' || !window.localStorage) return;
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(panels));
  } catch {
    // Large embedded rasters may exceed quota; composer stays usable in memory
  }
}

function emit() {
  persist();
  listeners.forEach((l) => l());
}

export function subscribeComposer(l: Listener) {
  listeners.add(l);
  return () => listeners.delete(l);
}

export function getComposerPanels(): ComposerPanel[] {
  return panels;
}

export function addComposerPanel(p: Omit<ComposerPanel, 'id' | 'createdAt'>): ComposerPanel {
  const panel: ComposerPanel = {
    ...p,
    id: `panel-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 7)}`,
    createdAt: Date.now(),
  };
  panels = [...panels, panel];
  emit();
  return panel;
}

export function removeComposerPanel(id: string) {
  panels = panels.filter((p) => p.id !== id);
  emit();
}

export function moveComposerPanel(id: string, dir: -1 | 1) {
  const idx = panels.findIndex((p) => p.id === id);
  const j = idx + dir;
  if (idx < 0 || j < 0 || j >= panels.length) return;
  const next = [...panels];
  [next[idx], next[j]] = [next[j], next[idx]];
  panels = next;
  emit();
}

export function clearComposer() {
  panels = [];
  emit();
}

export function useComposerPanels(): ComposerPanel[] {
  return useSyncExternalStore(subscribeComposer, getComposerPanels, getComposerPanels);
}
