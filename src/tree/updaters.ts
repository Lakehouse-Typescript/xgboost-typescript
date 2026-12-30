/** The sequence of steps that grow, prune or refresh the trees of one boosting round. */
import type { Dataset } from '../data/dataset.ts';
import { fillRows } from '../data/matrix.ts';
import { invalidParam, unsupported } from '../errors.ts';
import type { Mt19937 } from '../math/random.ts';
import { HistEvaluator } from './evaluate.ts';
import { growExact } from './exact.ts';
import { GainMath } from './gain.ts';
import { growTree, type HistPool, type RowPartition } from './hist.ts';
import { hasMonotone, type TreeParams } from './params.ts';
import type { RegTree } from './regtree.ts';
import { ColumnSampler, copyGradient, RowSampler, scratchGradient, type Gradient } from './sampler.ts';

const f32 = Math.fround;

const UPDATERS = ['grow_quantile_histmaker', 'grow_histmaker', 'grow_colmaker', 'prune', 'refresh'] as const;
export type UpdaterName = (typeof UPDATERS)[number];

export interface UpdateContext {
  readonly param: TreeParams;
  readonly rng: Mt19937;
  readonly pool: HistPool;
  /** The objective has a constant hessian, which lets `approx` reuse its sketch. */
  readonly constHess: boolean;
}

/** Gradient used to find splits plus the full gradient for leaf values when they differ. */
export interface GradientPairSet {
  readonly split: Gradient;
  readonly value: Gradient | null;
}

/** Leaf of every row per tree. */
export type Positions = (Int32Array | null)[];

export function parseUpdaters(names: string): UpdaterName[] {
  return names
    .split(',')
    .map((s) => s.trim())
    .filter((s) => s !== '')
    .map((s) => {
      if (!(UPDATERS as readonly string[]).includes(s)) {
        throw invalidParam(`Unknown tree updater "${s}". Available updaters: ${UPDATERS.join(', ')}.`);
      }
      return s as UpdaterName;
    });
}

export function runUpdater(
  name: UpdaterName,
  ctx: UpdateContext,
  grad: GradientPairSet,
  data: Dataset,
  trees: readonly RegTree[],
  positions: Positions,
): void {
  switch (name) {
    case 'grow_quantile_histmaker':
      return updateHist(ctx, grad, data, trees, positions);
    case 'grow_histmaker':
      return updateApprox(ctx, grad, data, trees, positions);
    case 'grow_colmaker': {
      requireScalar(trees, 'exact');
      const out = growExact(ctx.param, data, grad.split, trees, ctx.rng);
      out.forEach((p, i) => (positions[i] = p));
      return;
    }
    case 'prune':
      return prune(ctx, data, trees, positions);
    case 'refresh':
      return refresh(ctx, grad.split, data, trees, positions);
  }
}

function requireScalar(trees: readonly RegTree[], method: string): void {
  if (trees.some((t) => t.isVector)) {
    throw unsupported(`Vector leaves need the \`hist\` tree method, \`${method}\` grows one tree per output.`);
  }
}

function checkConstraints(p: TreeParams, data: Dataset): void {
  if (p.monotoneConstraints.length > data.nCol) {
    throw invalidParam('`monotoneConstraints` has more entries than there are features.');
  }
}

function updateHist(
  ctx: UpdateContext,
  grad: GradientPairSet,
  data: Dataset,
  trees: readonly RegTree[],
  positions: Positions,
): void {
  const { param, rng } = ctx;
  checkConstraints(param, data);
  const source = grad.split;
  // A round that starts over drops the same rows once more, but must not weight them twice.
  const once = trees.length === 1 && grad.value === null && param.samplingMethod === 'uniform';
  const g = param.subsample < 1 && !once ? scratchGradient(source) : source;
  const rows = new RowSampler(param);
  const columns = new ColumnSampler();
  trees.forEach((tree, i) => {
    if (g !== source) g.data.set(source.data);
    rows.sample(g, rng);
    const bins = data.histBins(param.maxBin);
    const evaluator = new HistEvaluator(param, data.nCol, g.k, columns, rng, data.featureWeights);
    const part = growTree({ bins, pool: ctx.pool, isCat: data.isCat, param, evaluator, grad: g, rootFromHist: true }, tree);
    positions[i] = part.positions(tree);
    if (grad.value === null) {
      tree.finalizeLeaves(param.learningRate);
      return;
    }
    const value = copyGradient(grad.value);
    rows.apply(source, value);
    finalizeFromGradient(part, tree, value, evaluator, param);
  });
}

/** Computes leaf vectors from the full gradient when the structure used a reduced one. */
function finalizeFromGradient(
  part: RowPartition,
  tree: RegTree,
  value: Gradient,
  evaluator: HistEvaluator,
  param: TreeParams,
): void {
  const { n, k, data } = value;
  const leaves: number[] = [];
  for (let nid = 0; nid < tree.numNodes; ++nid) if (tree.isLeaf(nid)) leaves.push(nid);
  const weights = new Float32Array(leaves.length * k);
  leaves.forEach((nid, row) => {
    for (let t = 0; t < k; ++t) {
      let g = 0;
      let h = 0;
      for (let i = part.begin[nid]!; i < part.end[nid]!; ++i) {
        const at = 2 * (t * n + part.rows[i]!);
        g += data[at]!;
        h += data[at + 1]!;
      }
      weights[row * k + t] = evaluator.math.weight(g, h);
    }
  });
  tree.setLeafVectors(leaves, weights, param.learningRate);
}

function updateApprox(
  ctx: UpdateContext,
  grad: GradientPairSet,
  data: Dataset,
  trees: readonly RegTree[],
  positions: Positions,
): void {
  const { param, rng } = ctx;
  requireScalar(trees, 'approx');
  checkConstraints(param, data);
  // One evaluator and one row sample serve all parallel trees.
  const evaluator = new HistEvaluator(param, data.nCol, 1, new ColumnSampler(), rng, data.featureWeights);
  const g = param.subsample < 1 ? scratchGradient(grad.split) : grad.split;
  if (g !== grad.split) g.data.set(grad.split.data);
  new RowSampler(param).sample(g, rng);
  const hess = new Float32Array(g.n);
  for (let i = 0; i < g.n; ++i) hess[i] = g.data[2 * i + 1]!;
  const bins = data.approxBins(param.maxBin, hess, !ctx.constHess);
  trees.forEach((tree, i) => {
    const part = growTree({ bins, pool: ctx.pool, isCat: data.isCat, param, evaluator, grad: g, rootFromHist: false }, tree);
    positions[i] = part.positions(tree);
    tree.finalizeLeaves(param.learningRate);
  });
}

/** Leaf reached by every row. */
function leafPositions(tree: RegTree, data: Dataset): Int32Array {
  const out = new Int32Array(data.nRow);
  const row = new Float32Array(data.nCol);
  for (let r = 0; r < out.length; ++r) {
    fillRows(data.data, r, r + 1, row);
    let nid = 0;
    while (!tree.isLeaf(nid)) nid = tree.next(nid, row[tree.splitIndex[nid]!]!);
    out[r] = nid;
  }
  return out;
}

function prune(ctx: UpdateContext, data: Dataset, trees: readonly RegTree[], positions: Positions): void {
  const p = ctx.param;
  requireScalar(trees, 'prune');
  for (const tree of trees) {
    for (let start = 0; start < tree.numNodes; ++start) {
      if (!tree.isLeaf(start) || tree.isDeleted(start)) continue;
      let nid = start;
      let depth = tree.depth(nid);
      while (nid !== 0) {
        const pid = tree.parent[nid]!;
        const l = tree.left[pid]!;
        const r = tree.right[pid]!;
        const loss = tree.lossChg[pid]!;
        const balanced = tree.isLeaf(l) && r !== -1 && tree.isLeaf(r);
        if (!balanced || !(loss < p.minSplitLoss || (p.maxDepth !== 0 && depth > p.maxDepth))) break;
        tree.changeToLeaf(pid, f32(p.learningRate * tree.baseWeight[pid]!));
        nid = pid;
        --depth;
      }
    }
  }
  trees.forEach((tree, i) => {
    let pos = positions[i] ?? null;
    if (pos === null) positions[i] = pos = leafPositions(tree, data);
    for (let r = 0; r < pos.length; ++r) while (tree.isDeleted(pos[r]!)) pos[r] = tree.parent[pos[r]!]!;
  });
}

function refresh(
  ctx: UpdateContext,
  grad: Gradient,
  data: Dataset,
  trees: readonly RegTree[],
  positions: Positions,
): void {
  const p = ctx.param;
  if (trees.length === 0) return;
  if (hasMonotone(p)) throw unsupported('The `refresh` updater ignores monotone constraints, remove them to refresh.');
  if (grad.k !== 1) throw unsupported('The `refresh` updater works on trees with a single output.');
  requireScalar(trees, 'refresh');
  const math = new GainMath(p.regLambda, p.regAlpha, p.maxDeltaStep, p.minChildWeight);
  const row = new Float32Array(Math.max(data.nCol, trees[0]!.numFeature));
  trees.forEach((tree, i) => {
    const sum = new Float64Array(2 * tree.numNodes);
    const pos = new Int32Array(data.nRow);
    for (let r = 0; r < pos.length; ++r) {
      fillRows(data.data, r, r + 1, row);
      const g = grad.data[2 * r]!;
      const h = grad.data[2 * r + 1]!;
      let nid = 0;
      for (;;) {
        sum[2 * nid]! += g;
        sum[2 * nid + 1]! += h;
        if (tree.isLeaf(nid)) break;
        nid = tree.next(nid, row[tree.splitIndex[nid]!]!);
      }
      pos[r] = nid;
    }
    positions[i] = pos;
    const gain = (nid: number): number => math.gain(sum[2 * nid]!, sum[2 * nid + 1]!);
    tree.walk((nid) => {
      const w = f32(math.weight(sum[2 * nid]!, sum[2 * nid + 1]!));
      tree.baseWeight[nid] = w;
      tree.sumHess[nid] = sum[2 * nid + 1]!;
      if (tree.isLeaf(nid)) {
        if (p.refreshLeaf) tree.setLeaf(nid, f32(w * p.learningRate));
      } else {
        tree.lossChg[nid] = gain(tree.left[nid]!) + gain(tree.right[nid]!) - gain(nid);
      }
    });
  });
}
