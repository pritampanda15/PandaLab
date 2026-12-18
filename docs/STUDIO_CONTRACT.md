# PandaLab Studio Contract (for module builders)

PandaLab is a Vite + React 19 + TypeScript + Tailwind v4 app.
Dev server is already running at http://127.0.0.1:5178 (HMR). Do NOT start another server.

## Hard rules
1. **Only edit files inside your own module folder** (`src/modules/<yours>/`) plus your own test file
   `src/__tests__/<yours>.test.ts`, plus any extra file explicitly assigned to you.
   Shared files (`src/App.tsx`, `src/lib/*`, `src/components/shared/*`, `package.json`, `index.css`)
   are owned by the coordinator. If you need a change there, message the coordinator instead.
2. **Never run `npm install`.** Already installed: `umap-js`, `openchemlib`, `utif2`, `fast-xml-parser`,
   `pako`, `jspdf`, `svg2pdf.js`, `motion`, `lucide-react`. Ask the coordinator if you need more.
3. Verify with `npx tsc --noEmit` (fix every error in YOUR files; ignore errors in files you don't own)
   and `npx vitest run src/__tests__/<yours>.test.ts`. Do not run `npm run build`.
4. Never fake science. If a computation is an approximation or a schematic, label it as such in the UI
   and the Methods text. Never invent numbers presented as real measurements.

## Studio component contract
Each studio exports a named React component taking `StudioProps` from `src/modules/types.ts`:
```ts
{ config: FigureConfig; styleState: StyleOverrides; onUpdateStyle(patch); externalFile?: File | null }
```
Follow the structure of `src/modules/bindmap/BindMapStudio.tsx` exactly:
```tsx
const svgRef = useRef<SVGSVGElement | null>(null);
const labels = useFigureLabels('<studio-key>');             // persistent editable+draggable labels
useEffect(() => { if (externalFile) void handleFiles([externalFile]); }, [externalFile, handleFiles]);
return (
  <StudioWorkbench analysisControls={...} styleState={styleState} onUpdateStyle={onUpdateStyle}
                   editableFields={editableFields} labels={labels}>
    <PublicationFrame svgRef={svgRef} config={config} labels={labels}
        onChangeCvdMode={(cvdMode) => onUpdateStyle({ cvdMode })}
        baseFilename="..." title="..." studioName="<Name>" storageKey="<studio-key>.<view>"
        methodsText={...} csvExport={...} codeExport={{ r, python, cli, params }}>
      <svg ref={svgRef} viewBox={`0 0 ${W} ${H}`} className="w-full h-auto block select-none"
           style={{ fontFamily: J.fontFamily }}>
        {!config.transparentBg && <rect data-bg="paper" x={0} y={0} width={W} height={H} fill="#FFFFFF" />}
        ...panels...
      </svg>
    </PublicationFrame>
  </StudioWorkbench>
);
```
Shared building blocks: `MagneticDropZone`, `InspectorSection`, `MetricRow`, `SegmentedControl`,
`SliderControl` (`src/components/shared/*`).

## Figure rules (Nature_Figure_SKILL.md)
- SVG coordinates are **points**: `W = config.widthPt`. Multiply plot heights by `config.heightScale`.
- Fonts: `J = config.journal` → `J.panelLabelPt` (panel letters, bold, `data-panel-label="true"`,
  text from `formatPanelLabel(i, J)`), `J.axisTitlePt`, `J.annotationPt`, `J.tickLabelPt`, `J.legendPt`.
  Never go below 5 pt. Sequences use `J.sequenceFont` + `className="seq-mono"`.
- Colors: `C = config.colors` (`blue, red, teal, navy, orange, charcoal, muted, grid, categorical[]`).
  Never hard-code series colors. Strokes: `J.axisStrokePt`, data lines `J.dataStrokePt`
  (already scaled by line weight).
- Open L-axes (no top/right spines), no gradients/shadows/filters, flat vectors.
- Every axis title, legend entry and panel subtitle must be editable:
  `<text ... {...labels.bindSvgText(key, 'Human label', fallback)}>{labels.get(key, fallback)}</text>`
  and listed in `editableFields` (`group: 'Legend' | 'Axes' | 'Panels'`).
- Dense point clouds: rasterize to a PNG data URL `<image>` and keep axes/text vector.
- Interactive-only overlays (handles, hit areas, draft shapes) must carry `data-ui="true"` so exports strip them.

## Statistics & persistence
- Use `src/lib/stats.ts` (exact t/F/χ² distributions, Welch/Student/paired t, ANOVA, linear regression with
  CIs, `nonlinearParamUncertainty` for fitted-parameter SE/95% CI, BH/Holm, `formatP`). No ad-hoc P approximations.
- Persist user settings (gates, thresholds, layouts, templates) with
  `usePersistentState('<studio-key>.<name>', initial)` from `src/lib/projectStore.ts` (JSON-serializable only;
  never store raw event arrays or pixels).
- Heavy computation (> ~50 ms) goes in a Web Worker: `new Worker(new URL('./x.worker.ts', import.meta.url), { type: 'module' })`.

## Code export
Provide `codeExport` with an R script, a Python script, and a parameter log reproducing the analysis with
real packages (e.g. flowCore/CATALYST, drc, nmrglue, scikit-image). Generate them in `src/modules/<yours>/codegen.ts`.

## Report back
When done, send the coordinator: files created/changed, features implemented, anything approximated or
not feasible (and why), test results, and any shared-file change requests.
