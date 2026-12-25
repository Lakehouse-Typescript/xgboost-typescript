/**
 * SHAP values of tree ensembles, computed by integrating over the probability that a feature is
 * known with an 8 point Gauss-Legendre rule.
 */
import type { Dataset } from '../data/dataset.ts';
import { invalidModel, unsupported } from '../errors.ts';
import type { RegTree } from '../tree/regtree.ts';
import type { ModelState } from './booster.ts';
import type { Forest } from './forest.ts';
import { DOWN, EDGE, LEAF, POINTS, RETURN, runner, SECOND, STEP, writeFactors, type Steps, type Tables } from './quadrature.ts';
import { allocate, type RowReader } from './rows.ts';

const f32 = Math.fround;
const MIN_RATIO = f32(1e-12);

/** Fraction of the parent's cover that each child received. */
function coverRatios(tree: RegTree): Float32Array {
  const out = new Float32Array(tree.numNodes).fill(1);
  tree.walk((nid) => {
    if (tree.isLeaf(nid)) return;
    const parent = tree.sumHess[nid]!;
    const l = tree.left[nid]!;
    const r = tree.right[nid]!;
    if (!(parent >= 0 && tree.sumHess[l]! >= 0 && tree.sumHess[r]! >= 0)) {
      throw invalidModel('Contributions need trees whose nodes have non-negative cover.');
    }
    const ratio = (cover: number): number => (parent <= 0 ? 0.5 : Math.max(f32(cover / parent), MIN_RATIO));
    out[l] = ratio(tree.sumHess[l]!);
    out[r] = ratio(tree.sumHess[r]!);
  });
  return out;
}

/** Inner nodes and leaves with every parent before its children. */
function topDown(tree: RegTree): number[] {
  const out: number[] = [];
  tree.walk((nid) => void out.push(nid));
  return out;
}

/** Expected value of a tree with one output. */
function rootMean(tree: RegTree): number {
  const mean = new Float64Array(tree.numNodes);
  for (const nid of topDown(tree).reverse()) {
    if (tree.isLeaf(nid)) {
      mean[nid] = tree.leafValue(nid);
      continue;
    }
    const l = tree.left[nid]!;
    const r = tree.right[nid]!;
    const cover = tree.sumHess[nid]!;
    mean[nid] = cover === 0 ? 0.5 * (mean[l]! + mean[r]!) : (mean[l]! * tree.sumHess[l]! + mean[r]! * tree.sumHess[r]!) / cover;
  }
  return mean[0]!;
}

/** Expected value of one target of a tree with vector leaves. */
function vectorRootMean(tree: RegTree, target: number): number {
  let sum = 0;
  const share = new Float64Array(tree.numNodes);
  share[0] = 1;
  const open = [0];
  while (open.length > 0) {
    const nid = open.pop()!;
    if (tree.isLeaf(nid)) {
      sum += share[nid]! * tree.leafWeights[tree.right[nid]! * tree.numTargets + target]!;
      continue;
    }
    const l = tree.left[nid]!;
    const r = tree.right[nid]!;
    const cover = tree.sumHess[nid]!;
    share[l] = cover === 0 ? share[nid]! * 0.5 : (share[nid]! * tree.sumHess[l]!) / cover;
    share[r] = cover === 0 ? share[nid]! * 0.5 : (share[nid]! * tree.sumHess[r]!) / cover;
    open.push(r, l);
  }
  return sum;
}

function splitFeatures(tree: RegTree): number[] {
  const seen = new Set<number>();
  tree.walk((nid) => {
    if (!tree.isLeaf(nid)) seen.add(tree.splitIndex[nid]!);
  });
  return [...seen].sort((a, b) => a - b);
}

/** Bytes of a number, of the values at all nodes and of the factors of an edge. */
const NUMBER = 4;
const LEVEL_BYTES = NUMBER * POINTS;
const EDGE_BYTES = NUMBER * EDGE;
/** Added to the position of factors when the way down has to be divided by them. */
const DIVIDE = 1;

/** Position of the factors for a feature that is met first and leads the row elsewhere. */
const FIRST_OFF = 0;
/** Position of the factors for a feature that led the row elsewhere before. */
const STILL_OFF = EDGE_BYTES + DIVIDE;

const DEFAULT_LEFT = 1;
const CATEGORICAL = 2;

/**
 * A tree prepared for one output.
 *
 * On a path, a feature has the factor `1 / (product of its cover ratios)` as long as the row follows
 * all of its splits and 0 afterwards. That leaves at most three cases per edge, whose values at the
 * quadrature nodes do not depend on the row.
 */
class PreparedTree implements Tables {
  /** Expected value. */
  readonly mean: number;
  readonly depth: number;
  readonly features: readonly number[];
  readonly factors: Float32Array;
  readonly leaf: Float32Array;
  /** Adds the contributions of the features, in the order of {@link features}. */
  readonly steps: Steps;
  private readonly tree: RegTree;
  /** Feature of every edge as a position in {@link features}. */
  private readonly slot: Int32Array;
  /** Closest edge above that splits on the same feature, -1 when there is none. */
  private readonly previous: Int32Array;
  /** Position of the factors when the row follows the edge, or leaves the path here. */
  private readonly on: Int32Array;
  private readonly off: Int32Array;
  // Inner nodes, parents first: node, feature, threshold, flags and the edges to both children.
  private readonly node: Int32Array;
  private readonly feature: Int32Array;
  private readonly threshold: Float32Array;
  private readonly flags: Uint8Array;
  private readonly children: Int32Array;
  /** 1 for edges where the row followed all splits on the feature so far. */
  private readonly follows: Uint8Array;
  private pairwise: { readonly steps: Steps; readonly cells: Int32Array } | null = null;

  constructor(tree: RegTree, target: number) {
    this.tree = tree;
    this.mean = tree.isVector ? vectorRootMean(tree, target) : rootMean(tree);
    this.depth = tree.maxDepth();
    this.features = splitFeatures(tree);
    const slotOf = new Map(this.features.map((f, i) => [f, i]));
    const ratios = coverRatios(tree);
    const inner = topDown(tree).filter((nid) => !tree.isLeaf(nid));
    const edges = 2 * inner.length;
    this.slot = new Int32Array(edges);
    this.previous = new Int32Array(edges);
    this.on = new Int32Array(edges);
    this.off = new Int32Array(edges);
    this.leaf = new Float32Array(edges);
    this.follows = new Uint8Array(edges);

    const edgeOf = new Int32Array(tree.numNodes);
    /** Share of the cover that reaches a node. */
    const share = new Float32Array(tree.numNodes).fill(1);
    const factor = new Float32Array(edges);
    /** Latest edge on the path by feature. */
    const last = new Map<number, number>();
    const level = new Int32Array(tree.numNodes);
    const steps: number[] = [];
    const uses: [at: number, enter: number, exit: number][] = [[FIRST_OFF, 0, 1], [STILL_OFF - DIVIDE, 0, 0]];
    const use = (enter: number, exit: number): number => {
      const at = uses.length * EDGE_BYTES;
      uses.push([at, enter, exit]);
      return exit === 1 ? at : at + DIVIDE;
    };
    let count = 0;
    const enter = (nid: number): void => {
      const e = count++;
      edgeOf[nid] = e;
      const parent = tree.parent[nid]!;
      const s = slotOf.get(tree.splitIndex[parent]!)!;
      const before = last.get(s) ?? -1;
      const old = before < 0 ? 1 : factor[before]!;
      const ratio = ratios[nid]!;
      this.slot[e] = s;
      this.previous[e] = before;
      factor[e] = f32(old / ratio);
      share[nid] = share[parent]! * ratio;
      level[nid] = parent === 0 ? 0 : level[parent]! + 1;
      this.on[e] = use(factor[e]!, old);
      this.off[e] = before < 0 ? FIRST_OFF : use(0, old);
      const side = tree.right[parent] === nid ? SECOND : 0;
      if (tree.isLeaf(nid)) {
        const v = tree.isVector ? tree.leafWeights[tree.right[nid]! * tree.numTargets + target]! : tree.splitCond[nid]!;
        this.leaf[e] = share[nid]! * v;
        steps.push(LEAF + side, level[nid]! * LEVEL_BYTES, e * NUMBER, s * NUMBER, 0, 0);
      } else {
        last.set(s, e);
        steps.push(DOWN, level[nid]! * LEVEL_BYTES, e * NUMBER, s * NUMBER, 0, 0);
        open.push(~nid, tree.right[nid]!, tree.left[nid]!);
      }
    };
    const leave = (nid: number): void => {
      const e = edgeOf[nid]!;
      const s = this.slot[e]!;
      if (this.previous[e]! < 0) last.delete(s);
      else last.set(s, this.previous[e]!);
      const side = tree.right[tree.parent[nid]!] === nid ? SECOND : 0;
      steps.push(RETURN + side, level[nid]! * LEVEL_BYTES, e * NUMBER, s * NUMBER, 0, 0);
    };
    const open = inner.length === 0 ? [] : [tree.right[0]!, tree.left[0]!];
    while (open.length > 0) {
      const next = open.pop()!;
      if (next < 0) leave(~next);
      else enter(next);
    }

    this.factors = new Float32Array(uses.length * EDGE);
    for (const [at, a, b] of uses) writeFactors(this.factors, at / NUMBER, a, b);
    this.steps = { steps: Int32Array.from(steps), pairs: new Int32Array(0), sums: this.features.length };
    this.node = Int32Array.from(inner);
    this.feature = this.node.map((nid) => tree.splitIndex[nid]!);
    this.threshold = Float32Array.from(inner, (nid) => tree.splitCond[nid]!);
    this.flags = Uint8Array.from(inner, (nid) => (tree.defaultLeft[nid] === 1 ? DEFAULT_LEFT : 0) + (tree.isCat[nid] ? CATEGORICAL : 0));
    this.children = Int32Array.from(inner.flatMap((nid) => [edgeOf[tree.left[nid]!]!, edgeOf[tree.right[nid]!]!]));
  }

  /** Follows a row through the tree and selects the factors of all edges. */
  choose(x: Float32Array, at: number, chosen: Int32Array): void {
    const { node, feature, threshold, flags, children, previous, follows, on, off } = this;
    for (let i = 0; i < node.length; ++i) {
      const v = x[at + feature[i]!]!;
      const flag = flags[i]!;
      let left: boolean;
      if (v !== v) left = (flag & DEFAULT_LEFT) !== 0;
      else if ((flag & CATEGORICAL) === 0) left = v < threshold[i]!;
      else left = this.tree.next(node[i]!, v) === this.tree.left[node[i]!]!;
      for (let side = 0; side < 2; ++side) {
        const e = children[2 * i + side]!;
        const before = previous[e]!;
        const taken = left === (side === 0);
        if (before >= 0 && follows[before] === 0) {
          follows[e] = 0;
          chosen[e] = STILL_OFF;
        } else {
          follows[e] = taken ? 1 : 0;
          chosen[e] = taken ? on[e]! : off[e]!;
        }
      }
    }
  }

  /**
   * Steps that also add the interactions of every edge with the features above it. `cells` are the
   * entries of the matrix with `cols` columns behind the sums.
   */
  withPairs(cols: number): { readonly steps: Steps; readonly cells: Int32Array } {
    if (this.pairwise !== null) return this.pairwise;
    const { features, slot, previous } = this;
    const cells: number[] = features.map((f) => f * cols + f);
    const known = new Map<number, number>();
    const steps = this.steps.steps.slice();
    const pairs: number[] = [];
    const last = new Map<number, number>();
    for (let at = 0; at < steps.length; at += STEP) {
      const e = steps[at + 2]! / NUMBER;
      const s = slot[e]!;
      if (steps[at] === DOWN) {
        last.set(s, e);
        continue;
      }
      steps[at + 4] = pairs.length * NUMBER;
      for (const [other, edge] of last) {
        if (other === s) continue;
        const key = s * features.length + other;
        let cell = known.get(key);
        if (cell === undefined) known.set(key, (cell = cells.push(features[s]! * cols + features[other]!) - 1));
        pairs.push(edge * NUMBER, cell * NUMBER);
      }
      steps[at + 5] = pairs.length * NUMBER;
      if ((steps[at]! & LEAF) !== 0) continue;
      if (previous[e]! < 0) last.delete(s);
      else last.set(s, previous[e]!);
    }
    return (this.pairwise = { steps: { steps, pairs: Int32Array.from(pairs), sums: cells.length }, cells: Int32Array.from(cells) });
  }
}

/** Nodes of the prepared trees to keep, about 300 bytes each. The first call can be the only one and keeps fewer. */
const FIRST_KEPT_NODES = 100_000;
const KEPT_NODES = 1_000_000;

type Visit = (t: PreparedTree, weight: number, begin: number, end: number) => void;

/** Explains predictions. Keeps the prepared trees of small models for the next call. */
export class Explainer {
  private readonly prepared = new Map<RegTree, PreparedTree[]>();
  private nodes = 0;
  private limit = FIRST_KEPT_NODES;

  private prepare(tree: RegTree, target: number): PreparedTree {
    const known = this.prepared.get(tree);
    if (known?.[target] !== undefined) return known[target];
    const t = new PreparedTree(tree, target);
    if (this.nodes + tree.numNodes > this.limit) return t;
    this.nodes += tree.numNodes;
    if (known === undefined) this.prepared.set(tree, []);
    this.prepared.get(tree)![target] = t;
    return t;
  }

  /** Visits blocks of rows with the first `numTrees` trees of an output, and returns its expected margin. */
  private eachTree(data: Dataset, rows: RowReader, forest: Forest, numTrees: number, output: number, visit: Visit): number {
    let mean = 0;
    for (let b = 0; b < data.nRow; b += rows.blockRows) {
      const e = Math.min(b + rows.blockRows, data.nRow);
      rows.load(b, e);
      for (let i = 0; i < numTrees; ++i) {
        const tree = forest.trees[i]!;
        if (!tree.isVector && forest.groups[i] !== output) continue;
        const weight = forest.weights === null ? 1 : forest.weights[i]!;
        const t = this.prepare(tree, tree.isVector ? output : 0);
        if (b === 0) mean += t.mean * weight;
        if (t.features.length > 0) visit(t, weight, b, e);
      }
    }
    return f32(mean);
  }

  /** Rows × outputs × (features + 1), the last column is the expected value. */
  contributions(data: Dataset, rows: RowReader, forest: Forest, numTrees: number, state: ModelState): Float32Array {
    const { outputs, numFeature } = state;
    const cols = numFeature + 1;
    const out = allocate(data.nRow, outputs * cols);
    for (let g = 0; g < outputs; ++g) {
      const mean = this.eachTree(data, rows, forest, numTrees, g, (t, weight, begin, end) => {
        const { features } = t;
        const { chosen, sums, run } = runner(t, t.steps);
        for (let r = begin; r < end; ++r) {
          t.choose(rows.values, rows.base + (r - begin) * rows.width, chosen);
          for (let i = 0; i < sums.length; ++i) sums[i] = 0;
          run(1);
          const p = (r * outputs + g) * cols;
          for (let i = 0; i < features.length; ++i) out[p + features[i]!]! += f32(sums[i]! * weight);
        }
      });
      for (let r = 0, p = g * cols + numFeature; r < data.nRow; ++r, p += outputs * cols) {
        out[p]! += mean;
        out[p]! += intercept(data, state, r, g);
      }
    }
    this.limit = KEPT_NODES;
    return out;
  }

  /** Rows × outputs × (features + 1)², symmetric in the last two axes. */
  interactions(data: Dataset, rows: RowReader, forest: Forest, numTrees: number, state: ModelState): Float32Array {
    const { outputs, numFeature } = state;
    const cols = numFeature + 1;
    const size = cols * cols;
    const out = allocate(data.nRow, outputs * size);
    for (let g = 0; g < outputs; ++g) {
      const mean = this.eachTree(data, rows, forest, numTrees, g, (t, weight, begin, end) => {
        const { steps, cells } = t.withPairs(cols);
        const { chosen, sums, run } = runner(t, steps);
        for (let r = begin; r < end; ++r) {
          t.choose(rows.values, rows.base + (r - begin) * rows.width, chosen);
          const p = (r * outputs + g) * size;
          for (let i = 0; i < cells.length; ++i) sums[i] = out[p + cells[i]!]!;
          run(weight);
          for (let i = 0; i < cells.length; ++i) out[p + cells[i]!] = sums[i]!;
        }
      });
      for (let r = 0; r < data.nRow; ++r) {
        const base = (r * outputs + g) * size;
        out[base + size - 1]! += mean;
        out[base + size - 1]! += intercept(data, state, r, g);
        finishInteractions(out, base, cols);
      }
    }
    this.limit = KEPT_NODES;
    return out;
  }
}

/** Intercept of a row: its base margin when given, else that of the model. */
function intercept(data: Dataset, state: ModelState, row: number, output: number): number {
  const m = data.baseMargin;
  return m === null ? state.baseMargin[output]! : m.values[row * state.outputs + output]!;
}

function eachRow(data: Dataset, rows: RowReader, fn: (row: number, x: Float32Array, at: number) => void): void {
  for (let b = 0; b < data.nRow; b += rows.blockRows) {
    const e = Math.min(b + rows.blockRows, data.nRow);
    rows.load(b, e);
    for (let r = b; r < e; ++r) fn(r, rows.values, rows.base + (r - b) * rows.width);
  }
}

/** Makes a matrix symmetric and takes the interactions off the contributions on its diagonal. */
function finishInteractions(out: Float32Array, base: number, cols: number): void {
  for (let i = 0; i < cols; ++i) {
    for (let j = i + 1; j < cols; ++j) {
      const s = f32(0.5 * f32(out[base + i * cols + j]! + out[base + j * cols + i]!));
      out[base + i * cols + j] = s;
      out[base + j * cols + i] = s;
    }
  }
  for (let i = 0; i < cols; ++i) {
    let v = out[base + i * cols + i]!;
    for (let j = 0; j < cols; ++j) if (j !== i) v = f32(v - out[base + i * cols + j]!);
    out[base + i * cols + i] = v;
  }
}

/** Mean prediction below every node, weighted by cover. */
function nodeMeans(tree: RegTree): Float32Array {
  const out = new Float32Array(tree.numNodes);
  for (const nid of topDown(tree).reverse()) {
    if (tree.isLeaf(nid)) {
      out[nid] = tree.leafValue(nid);
      continue;
    }
    const l = tree.left[nid]!;
    const r = tree.right[nid]!;
    const v = f32(f32(out[l]! * tree.sumHess[l]!) + f32(out[r]! * tree.sumHess[r]!));
    out[nid] = v / tree.sumHess[nid]!;
  }
  return out;
}

/** Fast path attribution: every split passes the change of the mean prediction to its feature. */
export function approximateContributions(
  data: Dataset,
  rows: RowReader,
  forest: Forest,
  numTrees: number,
  state: ModelState,
): Float32Array {
  const { outputs, numFeature } = state;
  const cols = numFeature + 1;
  const out = allocate(data.nRow, outputs * cols);
  const trees = forest.trees.slice(0, numTrees);
  if (trees.some((t) => t.isVector)) throw unsupported('Approximate contributions need trees with a single output.');
  const means = trees.map(nodeMeans);
  const phi = new Float32Array(cols);
  const touched: number[] = [];
  eachRow(data, rows, (r, x, at) => {
    trees.forEach((tree, t) => {
      const p = (r * outputs + forest.groups[t]!) * cols;
      const w = forest.weights === null ? 1 : forest.weights[t]!;
      const m = means[t]!;
      touched.length = 0;
      let nid = 0;
      let value = m[0]!;
      let f = 0;
      phi[numFeature]! += value;
      if (!tree.isLeaf(0)) {
        while (!tree.isLeaf(nid)) {
          f = tree.splitIndex[nid]!;
          touched.push(f);
          nid = tree.next(nid, x[at + f]!);
          phi[f]! += f32(m[nid]! - value);
          value = m[nid]!;
        }
        phi[f]! += f32(tree.leafValue(nid) - value);
      }
      touched.push(numFeature);
      for (const i of touched) {
        out[p + i]! += f32(phi[i]! * w);
        phi[i] = 0;
      }
    });
    for (let g = 0; g < outputs; ++g) out[(r * outputs + g) * cols + numFeature]! += intercept(data, state, r, g);
  });
  return out;
}
