/**
 * FlowMap Web Worker — executes FlowSOM (8x8 SOM + Ward metaclustering) and
 * real UMAP (umap-js) dimensionality reduction off the main UI thread.
 */

import { FlowDimRedResult, runFlowDimRedPipeline } from './flowClustering';

export interface FlowWorkerRequest {
  runId: number;
  asinhFlat: Float32Array;
  rawFlat: Float32Array;
  nEvents: number;
  nDims: number;
  totalGatedEvents: number;
  markerNames: string[];
  cofactor: number;
  gridX: number;
  gridY: number;
  k: number;
  rlen: number;
  nNeighbors: number;
  minDist: number;
  nEpochs: number;
  seed: number;
}

export type FlowWorkerResponse =
  | {
      runId: number;
      type: 'progress';
      phase: 'FlowSOM' | 'UMAP';
      percent: number;
      detail: string;
    }
  | {
      runId: number;
      type: 'result';
      result: FlowDimRedResult;
    }
  | {
      runId: number;
      type: 'error';
      message: string;
    };

interface WorkerGlobalLike {
  onmessage: ((ev: MessageEvent<FlowWorkerRequest>) => void) | null;
  postMessage: (msg: FlowWorkerResponse, transfer?: Transferable[]) => void;
}

const workerScope = self as unknown as WorkerGlobalLike;

workerScope.onmessage = (ev: MessageEvent<FlowWorkerRequest>) => {
  const req = ev.data;
  if (!req) return;
  try {
    const result = runFlowDimRedPipeline({
      asinhFlat: req.asinhFlat,
      rawFlat: req.rawFlat,
      nEvents: req.nEvents,
      nDims: req.nDims,
      totalGatedEvents: req.totalGatedEvents,
      markerNames: req.markerNames,
      cofactor: req.cofactor,
      gridX: req.gridX,
      gridY: req.gridY,
      k: req.k,
      rlen: req.rlen,
      nNeighbors: req.nNeighbors,
      minDist: req.minDist,
      nEpochs: req.nEpochs,
      seed: req.seed,
      onProgress: (phase, percent, detail) => {
        workerScope.postMessage({
          runId: req.runId,
          type: 'progress',
          phase,
          percent,
          detail,
        });
      },
    });

    workerScope.postMessage(
      {
        runId: req.runId,
        type: 'result',
        result,
      },
      [result.metaclusters.buffer, result.umap.normX.buffer, result.umap.normY.buffer],
    );
  } catch (err) {
    workerScope.postMessage({
      runId: req.runId,
      type: 'error',
      message: err instanceof Error ? err.message : 'UMAP / FlowSOM computation failed.',
    });
  }
};
