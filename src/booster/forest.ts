/** Prediction with an ensemble of trees. */
import type { Dataset } from '../data/dataset.ts';
import type { RegTree } from '../tree/regtree.ts';
import { branchIf, compile, ELSE, END, F32, f32 as F, get, I32, i32, IF, LOOP, reuse, SELECT, set, tee } from '../math/wasm.ts';
import { BLOCK_ROWS, type RowReader } from './rows.ts';

const f32 = Math.fround;

/** Trees with their output group and weight. */
export interface Forest {
  readonly trees: readonly RegTree[];
  /** Output that a tree contributes to. */
  readonly groups: readonly number[];
  /** Weight of every tree, null when all are 1. */
  readonly weights: ArrayLike<number> | null;
  readonly layouts: Layouts;
}

/** Leaf that a row starting at `at` reaches from a node. */
function findLeaf(tree: RegTree, x: Float32Array, at: number, nid = 0): number {
  while (tree.left[nid] !== -1) nid = tree.next(nid, x[at + tree.splitIndex[nid]!]!);
  return nid;
}

/** Levels stored as a complete binary tree. */
const TOP_LEVELS = 8;
/** Fewer rows are faster without preparing the trees. */
const MIN_ROWS = 32;
/** Fewer steps are quick in any case, as are few steps compared to the values to copy. */
const FEWEST_STEPS = 1 << 16;

/**
 * Numbers per position: the feature in bytes with flags, and the threshold. Categorical splits have the
 * position of their bit set in place of the threshold, in bytes from the first record.
 */
const RECORD = 2;
const MISSING_LEFT = 1;
const CATEGORICAL = 2;
/** Words of a bit set that covers all valid categories. */
const MOST_WORDS = 1 << 19;

type Descend = (at: number, end: number, records: number, x: number, stride: number) => void;
type DescentKernels = Record<'root' | 'rootRight' | 'descend' | 'descendRight' | 'descendMixed', Descend>;

/**
 * Moves all rows of a block one level down: `at[r] = 2 * at[r] + 2 - (row r goes left)`. Rows take the
 * same steps, without branches to predict, and no step has to wait for the previous one of its row.
 */
const instantiate = reuse(compile<DescentKernels>(() => {
  const [at, end, records, x, stride, i, record, choice, v, left, table, code] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11] as const;
  const step = [
    LOOP,
    ...[get(records), get(at), i32.load(), tee(i), i32.constant(3), i32.shiftLeft, i32.add, tee(record), i32.load(), set(choice)],
    ...[get(x), get(choice), i32.constant(-4), i32.and, i32.add, F.load(), set(v)],
  ];
  const next = [
    ...[get(x), get(stride), i32.add, set(x)],
    ...[get(at), i32.constant(4), i32.add, tee(at), get(end), i32.less, branchIf(0)],
    END,
  ];
  // Testing the magnitude bits against infinity avoids a branch on unordered
  // comparisons when a numerical split can send missing values left.
  const missing = [i32.constant(0x7f800000), get(v), i32.reinterpretF32, i32.constant(0x7fffffff), i32.and, i32.less];
  // All rows start at the same split. The first pass writes their initial
  // positions directly instead of looking up a block of zeros.
  const first = [
    get(records), tee(record), i32.load(), set(choice),
    get(x), get(choice), i32.constant(-4), i32.and, i32.add, set(x),
    LOOP, get(x), F.load(), set(v),
  ];
  const numbers = (missingLeft: boolean, root = false) => [
    ...(root ? first : step),
    get(at),
    ...(root ? [i32.constant(2)] : [get(i), i32.constant(1), i32.shiftLeft, i32.constant(2), i32.add]),
    ...[get(v), get(record), F.load(4), F.less],
    ...(missingLeft ? [...missing, get(choice), i32.and, i32.or] : []),
    ...[i32.sub, i32.store()],
    ...next,
  ];
  const mixed = [
    ...step,
    ...[get(v), get(v), F.notEqual, IF, get(choice), i32.constant(MISSING_LEFT), i32.and, set(left), ELSE],
    ...[get(choice), i32.constant(CATEGORICAL), i32.and, IF],
    // Categories beyond the bit set, negative ones among them, read the empty word at its end.
    ...[get(records), get(record), i32.load(4), i32.add, set(table)],
    ...[get(v), F.floor, i32.fromF32, tee(code), get(table), i32.load(), get(code), get(table), i32.load(), i32.less, SELECT, set(code)],
    ...[get(table), get(code), i32.constant(5), i32.shiftRight, i32.constant(2), i32.shiftLeft, i32.add, i32.load(4)],
    ...[get(code), i32.shiftRight, i32.constant(1), i32.and, i32.constant(1), i32.xor, set(left)],
    ...[ELSE, get(v), get(record), F.load(4), F.less, set(left), END, END],
    ...[get(at), get(i), i32.constant(1), i32.shiftLeft, i32.constant(2), i32.add, get(left), i32.sub, i32.store()],
    ...next,
  ];
  const params = [I32, I32, I32, I32, I32];
  return [
    { name: 'root', params, locals: [[3, I32], [1, F32]], code: numbers(true, true) },
    { name: 'rootRight', params, locals: [[3, I32], [1, F32]], code: numbers(false, true) },
    { name: 'descend', params, locals: [[3, I32], [1, F32]], code: numbers(true) },
    { name: 'descendRight', params, locals: [[3, I32], [1, F32]], code: numbers(false) },
    { name: 'descendMixed', params, locals: [[3, I32], [1, F32], [3, I32]], code: mixed },
  ];
}));

/**
 * The upper levels of a tree as a complete binary tree: the children of position `i` are `2i + 1` and
 * `2i + 2`.
 */
class TopLevels {
  readonly tree: RegTree;
  readonly depth: number;
  /** Number of positions with a split. */
  readonly inner: number;
  readonly categorical: boolean;
  readonly kernel: 'descend' | 'descendRight' | 'descendMixed';
  /**
   * {@link RECORD} numbers per position, thresholds as the bits of single precision numbers. Bit sets
   * follow: the number of bits, the words, and an empty word.
   */
  readonly records: Int32Array;
  readonly thresholds: Float32Array;
  /** Node of the tree at every position below the last level. */
  readonly nodes: Int32Array;
  /** Scalar leaf value at each final position, when no more steps are needed. */
  readonly leaves: Float32Array | null;
  /** True when some nodes below the last level are no leaves. */
  readonly deeper: boolean;
  /** Position of the next bit set. */
  private free: number;

  constructor(tree: RegTree) {
    const full = tree.maxDepth();
    this.tree = tree;
    this.depth = Math.min(full, TOP_LEVELS);
    this.deeper = full > this.depth;
    this.inner = 2 ** this.depth - 1;
    // Nothing is less than NaN: rows pass positions below a leaf on the right.
    this.categorical = tree.hasCategorical();
    // NaN already compares false when every split sends missing values right.
    if (this.categorical) {
      this.kernel = 'descendMixed';
    } else {
      this.kernel = tree.defaultLeft.includes(1) ? 'descend' : 'descendRight';
    }
    this.free = RECORD * this.inner;
    const words = this.categorical ? tree.catBits.reduce((n, bits) => n + (bits?.length ?? 0) + 2, 0) : 0;
    this.thresholds = new Float32Array(this.free + words).fill(NaN, 0, this.free);
    this.records = new Int32Array(this.thresholds.buffer);
    this.nodes = new Int32Array(this.inner + 1);
    this.leaves = this.deeper || tree.isVector ? null : new Float32Array(this.inner + 1);
    this.place(0, 0);
  }

  private place(nid: number, i: number): void {
    const { tree, inner } = this;
    if (i >= inner) {
      this.nodes[i - inner] = nid;
      if (this.leaves !== null) {
        this.leaves[i - inner] = tree.splitCond[nid]!;
      }
      return;
    }
    if (tree.isLeaf(nid)) {
      this.records[RECORD * i] = 0;
      this.place(nid, 2 * i + 2);
      return;
    }
    const missing = tree.defaultLeft[nid] ? MISSING_LEFT : 0;
    if (tree.isCat[nid]) {
      const bits = tree.catBits[nid]!.subarray(0, MOST_WORDS);
      this.records[RECORD * i] = 4 * tree.splitIndex[nid]! + CATEGORICAL + missing;
      this.records[RECORD * i + 1] = 4 * this.free;
      this.records[this.free] = 32 * bits.length;
      this.records.set(bits, this.free + 1);
      this.free += bits.length + 2;
    } else {
      this.records[RECORD * i] = 4 * tree.splitIndex[nid]! + missing;
      this.thresholds[RECORD * i + 1] = tree.splitCond[nid]!;
    }
    this.place(tree.left[nid]!, 2 * i + 1);
    this.place(tree.right[nid]!, 2 * i + 2);
  }
}

/** Moves a block of rows through the upper levels of trees, in WebAssembly where that is possible. */
class Descent {
  private readonly tops: readonly TopLevels[];
  private readonly wasm: ReturnType<typeof instantiate> = null;
  /** Memory of the kernel: positions of the rows, the block of rows, then the records of the trees. */
  private readonly at: Int32Array = new Int32Array(BLOCK_ROWS);
  private readonly x: Float32Array = new Float32Array(0);
  private readonly records: number[] = [];

  constructor(tops: readonly TopLevels[], width: number, nRow: number) {
    this.tops = tops;
    const levels = tops.reduce((n, t) => n + t.depth, 0);
    if (nRow * levels < FEWEST_STEPS || width > 4 * levels) return;
    const trees = 4 * BLOCK_ROWS * (1 + width);
    let bytes = trees;
    for (const t of tops) {
      this.records.push(bytes);
      bytes += 4 * t.records.length;
    }
    this.wasm = instantiate(bytes);
    if (this.wasm === null) return;
    const { buffer } = this.wasm;
    this.at = new Int32Array(buffer, 0, BLOCK_ROWS);
    this.x = new Float32Array(buffer, 4 * BLOCK_ROWS, BLOCK_ROWS * width);
    const all = new Int32Array(buffer);
    tops.forEach((t, k) => all.set(t.records, this.records[k]! >> 2));
  }

  /** Takes the next `n` rows. */
  load(rows: RowReader, n: number): void {
    if (this.wasm !== null) this.x.set(rows.values.subarray(rows.base, rows.base + n * rows.width));
  }

  /** Positions of the loaded rows below the upper levels of a tree. */
  run(k: number, rows: RowReader, n: number): Int32Array {
    const { at, wasm } = this;
    const { depth, records, thresholds, categorical, kernel } = this.tops[k]!;
    const { values: x, width, base } = rows;
    if (depth === 0) {
      return at.fill(0, 0, n);
    }
    if (categorical) {
      at.fill(0, 0, n);
    }
    if (wasm !== null) {
      const descend = wasm.calls[kernel];
      const first = this.records[k]!;
      if (!categorical) {
        const root = (records[0]! & MISSING_LEFT) !== 0 ? wasm.calls.root : wasm.calls.rootRight;
        root(0, 4 * n, first, this.x.byteOffset, 4 * width);
      }
      for (let d = categorical ? 0 : 1; d < depth; ++d) {
        descend(0, 4 * n, first, this.x.byteOffset, 4 * width);
      }
      return at;
    }
    if (!categorical) {
      const first = records[0]!;
      const cut = thresholds[1]!;
      for (let r = 0, b = base + (first >> 2); r < n; ++r, b += width) {
        const v = x[b]!;
        at[r] = 2 - (Number(v < cut) | (Number(v !== v) & first));
      }
    }
    for (let d = categorical ? 0 : 1; d < depth; ++d) {
      for (let r = 0, b = base; r < n; ++r, b += width) {
        const i = at[r]!;
        const c = records[RECORD * i]!;
        const v = x[b + (c >> 2)]!;
        let left = Number(v < thresholds[RECORD * i + 1]!) | (Number(v !== v) & c);
        if (categorical && (c & CATEGORICAL) !== 0 && v === v) {
          const table = records[RECORD * i + 1]! >> 2;
          const size = records[table]!;
          const code = v >= 0 && v < size ? Math.trunc(v) : size;
          left = 1 - ((records[table + 1 + (code >> 5)]! >> (code & 31)) & 1);
        }
        at[r] = 2 * i + 2 - left;
      }
    }
    return at;
  }
}

/** Remembers how trees are laid out, for as long as they stay the same. */
export class Layouts {
  private readonly known = new WeakMap<RegTree, TopLevels>();

  get(tree: RegTree): TopLevels {
    let top = this.known.get(tree);
    if (top === undefined) this.known.set(tree, (top = new TopLevels(tree)));
    return top;
  }
}

/** Finds leaves for blocks of rows. */
class LeafFinder {
  private readonly tops: TopLevels[] = [];
  private readonly descent: Descent | null = null;
  private readonly trees: readonly RegTree[];
  private readonly begin: number;

  constructor({ trees, layouts }: Forest, begin: number, end: number, nRow: number, width: number) {
    this.trees = trees;
    this.begin = begin;
    if (nRow < MIN_ROWS) return;
    for (let t = begin; t < end; ++t) this.tops.push(layouts.get(trees[t]!));
    this.descent = new Descent(this.tops, width, nRow);
  }

  /** Takes the next `n` loaded rows. */
  load(rows: RowReader, n: number): void {
    this.descent?.load(rows, n);
  }

  /** Adds scalar leaves directly when the upper levels cover the whole tree. */
  addScalar(t: number, rows: RowReader, n: number, out: Float32Array, first: number, stride: number, weight: number): boolean {
    const top = this.tops[t - this.begin];
    if (!top || top.leaves === null) {
      return false;
    }
    const { leaves, inner } = top;
    const at = this.descent!.run(t - this.begin, rows, n);
    if (weight === 1) {
      for (let r = 0, i = first; r < n; ++r, i += stride) {
        out[i]! += leaves[at[r]! - inner]!;
      }
    } else {
      for (let r = 0, i = first; r < n; ++r, i += stride) {
        out[i]! += f32(leaves[at[r]! - inner]! * weight);
      }
    }
    return true;
  }

  /** Writes the leaves of the rows in tree `t` to `out`. */
  find(t: number, rows: RowReader, n: number, out: Int32Array): void {
    const tree = this.trees[t]!;
    const { values: x, base, width } = rows;
    const top = this.tops[t - this.begin];
    if (!top) {
      for (let r = 0, at = base; r < n; ++r, at += width) out[r] = findLeaf(tree, x, at);
      return;
    }
    const { nodes, inner, deeper } = top;
    const at = this.descent!.run(t - this.begin, rows, n);
    for (let r = 0; r < n; ++r) out[r] = nodes[at[r]! - inner]!;
    if (deeper) for (let r = 0, b = base; r < n; ++r, b += width) out[r] = findLeaf(tree, x, b, out[r]!);
  }
}

/** Adds the trees `begin` to `end` to row-major margins with `k` outputs. */
export function addTrees(
  out: Float32Array,
  k: number,
  forest: Forest,
  begin: number,
  end: number,
  data: Dataset,
  rows: RowReader,
): void {
  const { nRow } = data;
  // A single scalar margin needs neither a block of leaves nor a second pass to add them.
  if (nRow === 1 && k === 1) {
    rows.load(0, 1);
    const { trees, weights } = forest;
    let margin = out[0]!;
    for (let t = begin; t < end; ++t) {
      const tree = trees[t]!;
      const value = tree.splitCond[findLeaf(tree, rows.values, rows.base)]!;
      margin = f32(margin + (weights === null ? value : f32(value * weights[t]!)));
    }
    out[0] = margin;
    return;
  }
  const leaf = new Int32Array(BLOCK_ROWS);
  const finder = new LeafFinder(forest, begin, end, nRow, rows.width);
  for (let b = 0; b < nRow; b += rows.blockRows) {
    const n = Math.min(rows.blockRows, nRow - b);
    rows.load(b, b + n);
    finder.load(rows, n);
    for (let t = begin; t < end; ++t) {
      const group = forest.groups[t]!;
      const weight = forest.weights === null ? 1 : forest.weights[t]!;
      if (finder.addScalar(t, rows, n, out, b * k + group, k, weight)) {
        continue;
      }
      const tree = forest.trees[t]!;
      finder.find(t, rows, n, leaf);
      addLeaves(out, k, tree, group, weight, leaf, b, n);
    }
  }
}

/** What a tree tells about its leaves. */
export type LeafValues = Pick<RegTree, 'isVector' | 'right' | 'leafWeights' | 'splitCond'>;

/** Adds the values of the leaves in `leaf[0..n)` to the rows starting at `first`. */
export function addLeaves(
  out: Float32Array,
  k: number,
  tree: LeafValues,
  group: number,
  weight: number,
  leaf: Int32Array,
  first: number,
  n: number,
): void {
  if (tree.isVector) {
    const { right, leafWeights } = tree;
    for (let r = 0, at = first * k; r < n; ++r, at += k) {
      const row = right[leaf[r]!]! * k;
      for (let j = 0; j < k; ++j) out[at + j]! += f32(leafWeights[row + j]! * weight);
    }
    return;
  }
  const value = tree.splitCond;
  if (weight === 1) {
    for (let r = 0, at = first * k + group; r < n; ++r, at += k) out[at]! += value[leaf[r]!]!;
  } else {
    for (let r = 0, at = first * k + group; r < n; ++r, at += k) out[at]! += f32(value[leaf[r]!]! * weight);
  }
}

/** Leaf ids of the first `k` trees, rows × trees. */
export function leafIds(forest: Forest, k: number, data: Dataset, rows: RowReader): Float32Array {
  const { nRow } = data;
  const out = new Float32Array(nRow * k);
  const leaf = new Int32Array(BLOCK_ROWS);
  const finder = new LeafFinder(forest, 0, k, nRow, rows.width);
  for (let b = 0; b < nRow; b += rows.blockRows) {
    const n = Math.min(rows.blockRows, nRow - b);
    rows.load(b, b + n);
    finder.load(rows, n);
    for (let t = 0; t < k; ++t) {
      finder.find(t, rows, n, leaf);
      for (let r = 0; r < n; ++r) out[(b + r) * k + t] = leaf[r]!;
    }
  }
  return out;
}
