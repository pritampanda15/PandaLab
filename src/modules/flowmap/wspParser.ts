/**
 * FlowJo Workspace (.wsp / Gating-ML 2.0) XML Importer
 * Powered by `fast-xml-parser`.
 *
 * Supports importing hierarchical parent -> child gate trees containing:
 *  - PolygonGate (gating:PolygonGate)
 *  - RectangleGate (gating:RectangleGate, 1D or 2D)
 *  - EllipsoidGate (gating:EllipsoidGate — both Gating-ML mean/covarianceMatrix/distanceSquare
 *    and FlowJo foci/edge vertex representations)
 *
 * Documented transform & scaling limitations:
 *  - FlowJo v10 workspaces commonly apply per-channel Logicle / Biexponential transforms
 *    (`transforms:biex` with widthBasis, pos, neg, maxValue) or FlowJo channel display units.
 *  - PandaLab represents fluorescence channels on a unified hyperbolic arcsine scale `asinh(x / cofactor)`
 *    normalized to each channel's [0.5%, 99.6%] robust display range (or linear bounds for scatter).
 *  - Imported gate coordinates are mapped from raw compensated space through PandaLab's active channel
 *    asinh/linear scale (with `Comp-` channel prefix stripping). Exact FlowJo logicle curvature near
 *    zero and negative decade widths may shift boundaries slightly; users should verify imported gates
 *    visually and fine-tune vertices directly on the plot.
 */

import { XMLParser } from 'fast-xml-parser';
import { FcsChannel, FcsDataset, rawToNormalized, resolveChannel } from './fcsParser';
import { GateColorSlot, GateNode } from './gatingEngine';

export interface WspTransformMeta {
  channel: string;
  type: 'linear' | 'biex' | 'fasinh' | 'log' | 'unknown';
  minRange?: number;
  maxRange?: number;
  width?: number;
  pos?: number;
}

export interface WspImportResult {
  workspaceName: string;
  sampleName: string;
  gates: GateNode[];
  transforms: WspTransformMeta[];
  parsedCount: number;
  skippedCount: number;
  warnings: string[];
  transformNote: string;
}

const COLOR_CYCLE: GateColorSlot[] = ['navy', 'teal', 'blue', 'red', 'orange'];

function asArray<T>(val: T | T[] | undefined | null): T[] {
  if (val === undefined || val === null) return [];
  return Array.isArray(val) ? val : [val];
}

function stripCompPrefix(name: string): string {
  return name.replace(/^Comp-/i, '').trim();
}

function numAttr(obj: Record<string, unknown> | undefined, ...keys: string[]): number | undefined {
  if (!obj || typeof obj !== 'object') return undefined;
  for (const k of keys) {
    const v = obj[k];
    if (typeof v === 'number' && Number.isFinite(v)) return v;
    if (typeof v === 'string' && v.trim() !== '') {
      const n = Number(v);
      if (Number.isFinite(n)) return n;
    }
  }
  return undefined;
}

function strAttr(obj: Record<string, unknown> | undefined, ...keys: string[]): string {
  if (!obj || typeof obj !== 'object') return '';
  for (const k of keys) {
    const v = obj[k];
    if (typeof v === 'string' && v.trim() !== '') return v.trim();
    if (typeof v === 'number') return String(v);
  }
  return '';
}

function extractDimensionName(dimNode: Record<string, unknown>): string {
  const fcsDim = (dimNode['fcs-dimension'] || dimNode['fcsDimension'] || dimNode['parameter']) as
    | Record<string, unknown>
    | undefined;
  if (fcsDim) {
    const n = strAttr(fcsDim, '@_name', 'name');
    if (n) return n;
  }
  return strAttr(dimNode, '@_name', '@_parameter', 'name');
}

function mapCoordToNorm(
  rawVal: number,
  channelName: string,
  dataset: FcsDataset | null,
  cofactor: number,
  transforms: Map<string, WspTransformMeta>,
): { norm: number; matched: boolean; channelShortName: string } {
  const cleanName = stripCompPrefix(channelName);
  let matchedCh: FcsChannel | null = null;
  if (dataset) {
    const q = cleanName.toLowerCase();
    matchedCh =
      dataset.channels.find((c) => c.shortName.toLowerCase() === q) ||
      dataset.channels.find((c) => c.stainName.toLowerCase() === q) ||
      dataset.channels.find((c) => c.displayLabel.toLowerCase() === q) ||
      null;
  }

  if (matchedCh) {
    const n = rawToNormalized(rawVal, matchedCh, cofactor);
    return {
      norm: Math.max(0, Math.min(1, n)),
      matched: true,
      channelShortName: matchedCh.shortName,
    };
  }

  // Fallback mapping when channel isn't present in active dataset
  const tf = transforms.get(cleanName.toLowerCase()) || transforms.get(channelName.toLowerCase());
  const isScatter = /fsc|ssc|time/i.test(cleanName) || tf?.type === 'linear';
  if (isScatter) {
    const maxR = tf?.maxRange ?? 262144;
    const minR = tf?.minRange ?? 0;
    const n = (rawVal - minR) / Math.max(1e-6, maxR - minR);
    return { norm: Math.max(0, Math.min(1, n)), matched: false, channelShortName: cleanName };
  }
  const tVal = Math.asinh(rawVal / Math.max(1, cofactor));
  // Default FlowJo-compatible asinh display range [-1.15, 5.25] (~ -200 to 15,000 FI at c=150)
  const n = (tVal - -1.15) / (5.25 - -1.15);
  return { norm: Math.max(0, Math.min(1, n)), matched: false, channelShortName: cleanName };
}

function parseTransformList(node: Record<string, unknown> | undefined): WspTransformMeta[] {
  if (!node || typeof node !== 'object') return [];
  const out: WspTransformMeta[] = [];
  const kinds: [string, WspTransformMeta['type']][] = [
    ['linear', 'linear'],
    ['biex', 'biex'],
    ['fasinh', 'fasinh'],
    ['log', 'log'],
  ];
  for (const [tag, type] of kinds) {
    for (const item of asArray(node[tag] as Record<string, unknown> | Record<string, unknown>[])) {
      if (!item || typeof item !== 'object') continue;
      const paramNode = item.parameter as Record<string, unknown> | undefined;
      const ch = strAttr(paramNode, '@_name', 'name') || strAttr(item, '@_name', '@_parameter');
      if (!ch) continue;
      out.push({
        channel: stripCompPrefix(ch),
        type,
        minRange: numAttr(item, '@_minRange', '@_min'),
        maxRange: numAttr(item, '@_maxRange', '@_max'),
        width: numAttr(item, '@_width'),
        pos: numAttr(item, '@_pos'),
      });
    }
  }
  return out;
}

/**
 * Parse a FlowJo `.wsp` XML document into PandaLab `GateNode[]` definitions.
 */
export function parseFlowJoWsp(
  xmlText: string,
  dataset: FcsDataset | null = null,
  cofactor = dataset?.cofactor ?? 150,
  filename = 'workspace.wsp',
): WspImportResult {
  if (!xmlText || !xmlText.trim().startsWith('<')) {
    throw new Error(`File "${filename}" does not contain valid XML.`);
  }

  const parser = new XMLParser({
    ignoreAttributes: false,
    attributeNamePrefix: '@_',
    removeNSPrefix: true,
    parseAttributeValue: true,
    trimValues: true,
  });

  const doc = parser.parse(xmlText) as Record<string, unknown>;
  const ws = (doc.Workspace || doc['Gating-ML'] || doc) as Record<string, unknown>;
  if (!ws || typeof ws !== 'object') {
    throw new Error('Unrecognized FlowJo .wsp XML root structure.');
  }

  const warnings: string[] = [];
  const gates: GateNode[] = [];
  let parsedCount = 0;
  let skippedCount = 0;
  let colorCounter = 0;

  // Locate first Sample with a SampleNode containing subpopulations, else fallback to Groups
  const sampleListNode = ws.SampleList as Record<string, unknown> | undefined;
  const samples = asArray(sampleListNode?.Sample as Record<string, unknown> | Record<string, unknown>[]);

  let chosenSample: Record<string, unknown> | undefined;
  let rootContainer: Record<string, unknown> | undefined;
  let sampleName = filename.replace(/\.[^.]+$/, '');

  for (const s of samples) {
    const sn = s?.SampleNode as Record<string, unknown> | undefined;
    if (sn?.Subpopulations) {
      chosenSample = s;
      rootContainer = sn;
      sampleName = strAttr(sn, '@_name') || sampleName;
      break;
    }
  }

  // Fallback to Groups/GroupNode if SampleList has no gates
  if (!rootContainer) {
    const groupsNode = ws.Groups as Record<string, unknown> | undefined;
    const groupNodes = asArray(groupsNode?.GroupNode as Record<string, unknown> | Record<string, unknown>[]);
    for (const gn of groupNodes) {
      if (gn?.Subpopulations) {
        rootContainer = gn;
        sampleName = strAttr(gn, '@_name') || sampleName;
        break;
      }
    }
  }

  const transforms = parseTransformList(chosenSample?.Transformations as Record<string, unknown> | undefined);
  const tfMap = new Map<string, WspTransformMeta>();
  for (const tf of transforms) tfMap.set(tf.channel.toLowerCase(), tf);

  const hasBiex = transforms.some((t) => t.type === 'biex');
  if (hasBiex) {
    warnings.push(
      'FlowJo biexponential (logicle) transforms detected; coordinates were approximated onto PandaLab asinh(x / cofactor) axes.',
    );
  }

  const unmatchedChannels = new Set<string>();

  const nextColor = (): GateColorSlot => COLOR_CYCLE[colorCounter++ % COLOR_CYCLE.length];

  const parsePopulationNode = (popNode: Record<string, unknown>, parentId: string, pathPrefix: string) => {
    const name = strAttr(popNode, '@_name') || `Gate ${parsedCount + 1}`;
    const gateWrapper = popNode.Gate as Record<string, unknown> | undefined;
    const gateId = `wsp_${pathPrefix}_${parsedCount + 1}_${name.replace(/[^a-zA-Z0-9]+/g, '_').slice(0, 18)}`;

    let createdGate: GateNode | null = null;

    if (gateWrapper && typeof gateWrapper === 'object') {
      const polyNode = gateWrapper.PolygonGate as Record<string, unknown> | undefined;
      const rectNode = gateWrapper.RectangleGate as Record<string, unknown> | undefined;
      const ellNode = gateWrapper.EllipsoidGate as Record<string, unknown> | undefined;

      if (polyNode) {
        const dims = asArray(polyNode.dimension as Record<string, unknown> | Record<string, unknown>[]);
        const xRawName = dims[0] ? extractDimensionName(dims[0]) : 'FSC-A';
        const yRawName = dims[1] ? extractDimensionName(dims[1]) : 'SSC-A';
        const vertices = asArray(polyNode.vertex as Record<string, unknown> | Record<string, unknown>[]);
        const pts: [number, number][] = [];
        let xShort = stripCompPrefix(xRawName);
        let yShort = stripCompPrefix(yRawName);

        for (const v of vertices) {
          const coords = asArray(v.coordinate as Record<string, unknown> | Record<string, unknown>[]);
          if (coords.length >= 2) {
            const vx = numAttr(coords[0], '@_value', 'value');
            const vy = numAttr(coords[1], '@_value', 'value');
            if (vx !== undefined && vy !== undefined) {
              const mx = mapCoordToNorm(vx, xRawName, dataset, cofactor, tfMap);
              const my = mapCoordToNorm(vy, yRawName, dataset, cofactor, tfMap);
              xShort = mx.channelShortName;
              yShort = my.channelShortName;
              if (!mx.matched) unmatchedChannels.add(xRawName);
              if (!my.matched) unmatchedChannels.add(yRawName);
              pts.push([mx.norm, my.norm]);
            }
          }
        }

        if (pts.length >= 3) {
          createdGate = {
            id: gateId,
            name,
            parentId,
            xChannel: xShort,
            yChannel: yShort,
            type: 'polygon',
            colorSlot: nextColor(),
            polygon: pts,
          };
        } else {
          skippedCount++;
          warnings.push(`Skipped PolygonGate "${name}" (fewer than 3 valid vertices).`);
        }
      } else if (rectNode) {
        const dims = asArray(rectNode.dimension as Record<string, unknown> | Record<string, unknown>[]);
        if (dims.length >= 1) {
          const xDim = dims[0];
          const yDim = dims[1];
          const xRawName = extractDimensionName(xDim) || 'FSC-A';
          const yRawName = yDim ? extractDimensionName(yDim) : dataset?.channels[1]?.shortName || 'SSC-A';

          const xMinRaw = numAttr(xDim, '@_min');
          const xMaxRaw = numAttr(xDim, '@_max');
          const yMinRaw = yDim ? numAttr(yDim, '@_min') : undefined;
          const yMaxRaw = yDim ? numAttr(yDim, '@_max') : undefined;

          const mx1 =
            xMinRaw !== undefined
              ? mapCoordToNorm(xMinRaw, xRawName, dataset, cofactor, tfMap)
              : { norm: 0, matched: true, channelShortName: stripCompPrefix(xRawName) };
          const mx2 =
            xMaxRaw !== undefined
              ? mapCoordToNorm(xMaxRaw, xRawName, dataset, cofactor, tfMap)
              : { norm: 1, matched: true, channelShortName: mx1.channelShortName };
          const my1 =
            yMinRaw !== undefined
              ? mapCoordToNorm(yMinRaw, yRawName, dataset, cofactor, tfMap)
              : { norm: 0, matched: true, channelShortName: stripCompPrefix(yRawName) };
          const my2 =
            yMaxRaw !== undefined
              ? mapCoordToNorm(yMaxRaw, yRawName, dataset, cofactor, tfMap)
              : { norm: 1, matched: true, channelShortName: my1.channelShortName };

          if (!mx1.matched || !mx2.matched) unmatchedChannels.add(xRawName);
          if (yDim && (!my1.matched || !my2.matched)) unmatchedChannels.add(yRawName);
          if (!yDim) {
            warnings.push(`1D range RectangleGate "${name}" on ${mx1.channelShortName} expanded to full Y span [0, 1].`);
          }

          createdGate = {
            id: gateId,
            name,
            parentId,
            xChannel: mx1.channelShortName,
            yChannel: my1.channelShortName,
            type: 'rectangle',
            colorSlot: nextColor(),
            rect: {
              x1: Math.min(mx1.norm, mx2.norm),
              y1: Math.min(my1.norm, my2.norm),
              x2: Math.max(mx1.norm, mx2.norm),
              y2: Math.max(my1.norm, my2.norm),
            },
          };
        } else {
          skippedCount++;
          warnings.push(`Skipped RectangleGate "${name}" (no dimensions defined).`);
        }
      } else if (ellNode) {
        const dims = asArray(ellNode.dimension as Record<string, unknown> | Record<string, unknown>[]);
        const xRawName = dims[0] ? extractDimensionName(dims[0]) : 'FSC-A';
        const yRawName = dims[1] ? extractDimensionName(dims[1]) : 'SSC-A';
        let xShort = stripCompPrefix(xRawName);
        let yShort = stripCompPrefix(yRawName);

        const meanNode = ellNode.mean as Record<string, unknown> | undefined;
        const covNode = ellNode.covarianceMatrix as Record<string, unknown> | undefined;
        const distNode = ellNode.distanceSquare as Record<string, unknown> | undefined;
        const edgeNode = ellNode.edge as Record<string, unknown> | undefined;

        if (meanNode && covNode) {
          const meanCoords = asArray(meanNode.coordinate as Record<string, unknown> | Record<string, unknown>[]);
          const rows = asArray(covNode.row as Record<string, unknown> | Record<string, unknown>[]);
          const mxRaw = numAttr(meanCoords[0], '@_value', 'value');
          const myRaw = numAttr(meanCoords[1], '@_value', 'value');
          const d2 = numAttr(distNode, '@_value', 'value') ?? 1;

          const r0 = rows[0] ? asArray(rows[0].entry as Record<string, unknown> | Record<string, unknown>[]) : [];
          const r1 = rows[1] ? asArray(rows[1].entry as Record<string, unknown> | Record<string, unknown>[]) : [];
          const s00 = numAttr(r0[0], '@_value', 'value');
          const s01 = numAttr(r0[1], '@_value', 'value') ?? 0;
          const s11 = numAttr(r1[1], '@_value', 'value');

          if (mxRaw !== undefined && myRaw !== undefined && s00 !== undefined && s11 !== undefined && d2 > 0) {
            // Exact 2x2 eigen-decomposition of scaled covariance matrix (d2 * Sigma)
            const a = d2 * s00;
            const b = d2 * s01;
            const c = d2 * s11;
            const disc = Math.sqrt(Math.max(0, (a - c) * (a - c) + 4 * b * b));
            const lam1 = Math.max(1e-12, 0.5 * (a + c + disc));
            const lam2 = Math.max(1e-12, 0.5 * (a + c - disc));
            const rad1 = Math.sqrt(lam1);
            const rad2 = Math.sqrt(lam2);
            const theta = 0.5 * Math.atan2(2 * b, a - c);

            const centerM = {
              x: mapCoordToNorm(mxRaw, xRawName, dataset, cofactor, tfMap),
              y: mapCoordToNorm(myRaw, yRawName, dataset, cofactor, tfMap),
            };
            xShort = centerM.x.channelShortName;
            yShort = centerM.y.channelShortName;
            if (!centerM.x.matched) unmatchedChannels.add(xRawName);
            if (!centerM.y.matched) unmatchedChannels.add(yRawName);

            // Map axis endpoints into normalized space to obtain scale-consistent radii & angle
            const p1x = mapCoordToNorm(mxRaw + rad1 * Math.cos(theta), xRawName, dataset, cofactor, tfMap).norm;
            const p1y = mapCoordToNorm(myRaw + rad1 * Math.sin(theta), yRawName, dataset, cofactor, tfMap).norm;
            const p2x = mapCoordToNorm(mxRaw - rad2 * Math.sin(theta), xRawName, dataset, cofactor, tfMap).norm;
            const p2y = mapCoordToNorm(myRaw + rad2 * Math.cos(theta), yRawName, dataset, cofactor, tfMap).norm;

            const rx = Math.max(0.02, Math.hypot(p1x - centerM.x.norm, p1y - centerM.y.norm));
            const ry = Math.max(0.02, Math.hypot(p2x - centerM.x.norm, p2y - centerM.y.norm));
            const normAngle = Math.atan2(p1y - centerM.y.norm, p1x - centerM.x.norm);

            createdGate = {
              id: gateId,
              name,
              parentId,
              xChannel: xShort,
              yChannel: yShort,
              type: 'ellipse',
              colorSlot: nextColor(),
              ellipse: {
                cx: centerM.x.norm,
                cy: centerM.y.norm,
                rx: Math.min(0.49, rx),
                ry: Math.min(0.49, ry),
                angleRad: Number.isFinite(normAngle) ? normAngle : 0,
              },
            };
          } else {
            skippedCount++;
            warnings.push(`Skipped EllipsoidGate "${name}" (incomplete mean or covarianceMatrix).`);
          }
        } else if (edgeNode) {
          // FlowJo foci/edge 4-vertex representation
          const verts = asArray(edgeNode.vertex as Record<string, unknown> | Record<string, unknown>[]);
          const pts: [number, number][] = [];
          for (const v of verts) {
            const coords = asArray(v.coordinate as Record<string, unknown> | Record<string, unknown>[]);
            const vx = numAttr(coords[0], '@_value', 'value');
            const vy = numAttr(coords[1], '@_value', 'value');
            if (vx !== undefined && vy !== undefined) {
              const mx = mapCoordToNorm(vx, xRawName, dataset, cofactor, tfMap);
              const my = mapCoordToNorm(vy, yRawName, dataset, cofactor, tfMap);
              xShort = mx.channelShortName;
              yShort = my.channelShortName;
              pts.push([mx.norm, my.norm]);
            }
          }
          if (pts.length >= 4) {
            const cx = (pts[0][0] + pts[1][0] + pts[2][0] + pts[3][0]) / 4;
            const cy = (pts[0][1] + pts[1][1] + pts[2][1] + pts[3][1]) / 4;
            const rx = Math.max(0.02, Math.hypot(pts[0][0] - cx, pts[0][1] - cy));
            const ry = Math.max(0.02, Math.hypot(pts[2][0] - cx, pts[2][1] - cy));
            const angleRad = Math.atan2(pts[0][1] - cy, pts[0][0] - cx);
            createdGate = {
              id: gateId,
              name,
              parentId,
              xChannel: xShort,
              yChannel: yShort,
              type: 'ellipse',
              colorSlot: nextColor(),
              ellipse: { cx, cy, rx: Math.min(0.49, rx), ry: Math.min(0.49, ry), angleRad },
            };
          } else {
            skippedCount++;
            warnings.push(`Skipped EllipsoidGate "${name}" (fewer than 4 edge vertices).`);
          }
        } else {
          skippedCount++;
          warnings.push(`Skipped EllipsoidGate "${name}" (unsupported XML schema).`);
        }
      } else {
        skippedCount++;
        const gateKinds = Object.keys(gateWrapper).filter((k) => !k.startsWith('@_'));
        warnings.push(`Skipped unsupported gate "${name}" (${gateKinds.join(', ') || 'unknown type'}).`);
      }
    }

    let nextParent = parentId;
    if (createdGate) {
      // Snap channel names to active dataset if resolved
      if (dataset) {
        createdGate.xChannel = resolveChannel(dataset, createdGate.xChannel, 0).shortName;
        createdGate.yChannel = resolveChannel(dataset, createdGate.yChannel, Math.min(1, dataset.channels.length - 1)).shortName;
      }
      gates.push(createdGate);
      parsedCount++;
      nextParent = createdGate.id;
    }

    const sub = popNode.Subpopulations as Record<string, unknown> | undefined;
    const children = asArray(sub?.Population as Record<string, unknown> | Record<string, unknown>[]);
    children.forEach((child, idx) => {
      if (child && typeof child === 'object') {
        parsePopulationNode(child, nextParent, `${pathPrefix}_${idx}`);
      }
    });
  };

  if (rootContainer?.Subpopulations) {
    const sub = rootContainer.Subpopulations as Record<string, unknown>;
    const topPops = asArray(sub.Population as Record<string, unknown> | Record<string, unknown>[]);
    topPops.forEach((p, idx) => {
      if (p && typeof p === 'object') parsePopulationNode(p, 'root', `g${idx}`);
    });
  } else {
    warnings.push('No <Subpopulations>/<Population> nodes found in workspace.');
  }

  if (unmatchedChannels.size > 0) {
    warnings.push(
      `Channels not matched in active sample (${Array.from(unmatchedChannels).join(', ')}); mapped via fallback scale.`,
    );
  }

  const transformNote =
    'FlowJo .wsp gates were mapped from raw compensated space into PandaLab asinh(x / cofactor) normalized display coordinates. Because FlowJo Logicle/Biexponential negative-decade widths differ slightly from hyperbolic arcsine, verify boundary placement visually on each biaxial plot.';

  return {
    workspaceName: filename,
    sampleName,
    gates,
    transforms,
    parsedCount,
    skippedCount,
    warnings,
    transformNote,
  };
}
