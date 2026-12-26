/** Predictions and explanations of many rows, computed in parts on several threads. */
import { Dataset, ROW_CELLS, type Targets } from '../data/dataset.ts';
import { partOf, type BinnedRows, type FeatureMatrix } from '../data/matrix.ts';
import { isShared, sharedFloat32, toShared } from '../threads/memory.ts';
import { limits, parallel, threads, type Kind } from '../threads/pool.ts';
import { packTrees, unpackTrees, type PackedTrees } from '../tree/packed.ts';
import type { RegTree } from '../tree/regtree.ts';
import type { ModelState } from './booster.ts';
import { addLeaves, addTrees, Layouts, leafIds, type Forest, type LeafValues } from './forest.ts';
import { BLOCK_ROWS, RowReader } from './rows.ts';
import { approximateContributions, Explainer } from './shap.ts';

export interface Question {
  readonly kind: 'margins' | 'leaves' | 'contributions' | 'approximations' | 'interactions';
  readonly forest: Forest;
  /** Range of trees. Only margins can start later than at the first tree. */
  readonly begin: number;
  readonly end: number;
  readonly state: ModelState;
  /** New codes of categories by column. */
  readonly recode: readonly (Float32Array | null)[] | null;
  /** Columns that the trees split, or null when it takes no effort to have all of them. */
  readonly columns: Uint32Array | null;
}

/** Answers for all rows. Margins are added to those in `margins`. */
export function answer(q: Question, data: Dataset, explainer: Explainer, margins: Float32Array | null): Float32Array {
  const { forest, state, end } = q;
  const mostRows = q.kind === 'contributions' || q.kind === 'interactions' ? Infinity : BLOCK_ROWS;
  const rows = new RowReader(data, state.numFeature, q.recode, q.columns, mostRows);
  switch (q.kind) {
    case 'margins':
      addTrees(margins!, state.outputs, forest, q.begin, end, data, rows);
      return margins!;
    case 'leaves':
      return leafIds(forest, end, data, rows);
    case 'contributions':
      return explainer.contributions(data, rows, forest, end, state);
    case 'approximations':
      return approximateContributions(data, rows, forest, end, state);
    case 'interactions':
      return explainer.interactions(data, rows, forest, end, state);
  }
}

interface RawLeaves {
  readonly margins: Float32Array;
  readonly k: number;
  readonly tree: LeafValues;
  readonly group: number;
  readonly leaf: Int32Array;
  /** Rows of a unit. */
  readonly rows: number;
}

export const LEAVES: Kind<RawLeaves, RawLeaves> = {
  id: 5,
  attach: (raw) => raw,
  run({ margins, k, tree, group, leaf, rows }, _op, unit) {
    const own = leaf.subarray(unit * rows, (unit + 1) * rows);
    addLeaves(margins, k, tree, group, 1, own, unit * rows, own.length);
  },
};

/** Adds a tree whose leaves are known to margins. Several threads only do so in shared memory. */
export function addTree(margins: Float32Array, k: number, tree: RegTree, group: number, leaf: Int32Array): void {
  const n = leaf.length;
  const size = isShared(margins) ? threads(n * ROW_CELLS) : 1;
  if (size === 1) return addLeaves(margins, k, tree, group, 1, leaf, 0, n);
  const { isVector, right, leafWeights, splitCond } = tree;
  const raw = { margins, k, tree: { isVector, right, leafWeights, splitCond }, group, leaf: toShared(leaf), rows: limits.rows };
  parallel(LEAVES, raw, 0, Math.ceil(n / raw.rows), size);
}

interface Raw extends Omit<Question, 'forest'> {
  readonly trees: PackedTrees;
  readonly groups: readonly number[];
  readonly weights: ArrayLike<number> | null;
  readonly matrix: FeatureMatrix | BinnedRows;
  readonly baseMargin: Targets | null;
  /** Rows of a unit. */
  readonly rows: number;
  readonly perRow: number;
  readonly out: Float32Array;
}

interface Own {
  readonly raw: Raw;
  readonly question: Question;
  readonly explainer: Explainer;
}

/** The rows from `begin` to `end` as data of their own. */
function part({ matrix: m, baseMargin }: Raw, begin: number, end: number): Dataset {
  const data = new Dataset(partOf(m, begin, end));
  if (baseMargin !== null) {
    const { values, cols } = baseMargin;
    data.baseMargin = { values: values.subarray(begin * cols, end * cols), cols };
  }
  return data;
}

/** The trees as the calling thread has them. */
const originals = new WeakMap<PackedTrees, Pick<Forest, 'trees' | 'layouts'>>();

export const ANSWERS: Kind<Raw, Own> = {
  id: 4,
  attach(raw) {
    const { groups, weights, state } = raw;
    const known = originals.get(raw.trees);
    const trees = known?.trees ?? unpackTrees(raw.trees, state.numFeature);
    return { raw, question: { ...raw, forest: { trees, groups, weights, layouts: known?.layouts ?? new Layouts() } }, explainer: new Explainer() };
  },
  run({ raw, question, explainer }, _op, unit) {
    const { rows, perRow, out, matrix } = raw;
    const begin = unit * rows;
    const end = Math.min(begin + rows, matrix.nRow);
    const own = out.subarray(begin * perRow, end * perRow);
    const result = answer(question, part(raw, begin, end), explainer, own);
    if (result !== own) own.set(result);
  },
};

/** Rough costs in cells, per row and tree and per row and node, and the fewest rows worth preparing the trees on every thread. */
const COSTS = {
  margins: [8, 0, 2048],
  leaves: [8, 0, 4096],
  approximations: [32, 0, 512],
  contributions: [0, 32, 256],
  interactions: [0, 64, 64],
} as const;
/** Fewest rows per thread. */
const FEWEST_ROWS = 16;

/** Same as {@link answer} on several threads, or null when there is no use for them. */
export function answerTogether(q: Question, data: Dataset, perRow: number, margins: Float32Array | null): Float32Array | null {
  const { nRow } = data;
  const [perTree, perNode, fewest] = COSTS[q.kind];
  if (nRow < fewest * limits.prepare) return null;
  let nodes = 0;
  if (perNode > 0) for (let i = q.begin; i < q.end; ++i) nodes += q.forest.trees[i]!.numNodes;
  const size = threads(nRow * (perTree * (q.end - q.begin) + perNode * nodes), true);
  if (size === 1 || nRow < size * FEWEST_ROWS) return null;
  const trees = q.forest.trees.slice(q.begin, q.end);
  const { kind, state, recode, columns, forest } = q;
  const { baseMargin } = data;
  const out = margins === null ? sharedFloat32(nRow * perRow) : toShared(margins);
  const packed = packTrees(trees);
  originals.set(packed, { trees, layouts: forest.layouts });
  const raw: Raw = {
    kind, state, recode, columns, perRow, out,
    trees: packed,
    begin: 0,
    end: trees.length,
    groups: forest.groups.slice(q.begin, q.end),
    weights: forest.weights === null ? null : Array.from(forest.weights).slice(q.begin, q.end),
    matrix: data.forThreads(),
    baseMargin: baseMargin === null ? null : { ...baseMargin, values: toShared(baseMargin.values) },
    rows: Math.max(FEWEST_ROWS, Math.ceil(nRow / (4 * size))),
  };
  parallel(ANSWERS, raw, 0, Math.ceil(nRow / raw.rows), size);
  if (margins === null) return out.slice();
  if (out !== margins) margins.set(out);
  return margins;
}
