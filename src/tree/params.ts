/** Resolved tree training parameters. Numbers that are `float` in XGBoost are single precision. */
export interface TreeParams {
  learningRate: number;
  minSplitLoss: number;
  maxDepth: number;
  maxLeaves: number;
  maxBin: number;
  growPolicy: 'depthwise' | 'lossguide';
  maxCatToOnehot: number;
  maxCatThreshold: number;
  minChildWeight: number;
  regLambda: number;
  regAlpha: number;
  maxDeltaStep: number;
  subsample: number;
  samplingMethod: 'uniform' | 'gradient_based';
  colsampleBynode: number;
  colsampleBylevel: number;
  colsampleBytree: number;
  multiProjectionRatio: number;
  refreshLeaf: boolean;
  monotoneConstraints: number[];
  interactionConstraints: number[][] | null;
  sparseThreshold: number;
  maxCachedHistNode: number;
  /** Columns with a smaller share of present values are searched in both directions by the exact method. */
  optDenseCol: number;
  /** Side of missing values in the exact method. */
  defaultDirection: 'learn' | 'left' | 'right';
}

export function hasMonotone(p: TreeParams): boolean {
  return p.monotoneConstraints.some((v) => v !== 0);
}
