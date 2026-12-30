/** What a thread does for a histogram tree: one unit of a loop at a time, with numbers from shared memory. */
import type { WasmMemory } from '../math/wasm.ts';
import type { Kind } from '../threads/pool.ts';
import { addColumns, BLOCK } from './columns.ts';
import { addFeatures, divideRows, histKernels, type HistExports } from './kernel.ts';
import type { TreeParams } from './params.ts';
import { addParts, binOf, clearFeatures, markParts, subtract, type SparseBins, type SparseParts } from './sparse.ts';
import { makeEntry, SplitScanner, type BinInfo } from './split.ts';

/** Numbers that describe a unit, and units per loop. */
export const WIDTH = 8;
export const UNITS = 4096;

export const GATHER = 0;
export const SUM = 1;
export const SPLIT = 2;
export const MOVE = 3;
export const POSITIONS = 4;
export const SEARCH = 5;
/** Loops over gradients carry the target above these bits. */
export const OPS = 3;

/** Places in the memory of the kernel for dense data, in bytes. */
interface Packed {
  readonly wide: boolean;
  /** Gradients in the order of `rows`, for as long as histograms are built. `left` and `right` are the same memory. */
  readonly pairs: number;
  readonly scratch: number;
  /** The gradient itself, or null when it is outside. */
  readonly gradient: number | null;
  readonly grid: number;
}

/** Everything that all threads know about a tree. */
export interface Raw {
  /** Dense data in the memory of the kernel, or else the bins of sparse data. */
  readonly memory: WasmMemory | null;
  readonly packed: Packed | null;
  readonly sparse: SparseBins | null;
  readonly parts: SparseParts | null;
  readonly nRow: number;
  readonly rows: Uint32Array;
  readonly histPtr: Uint32Array;
  readonly features: Uint32Array;
  readonly gradient: Float32Array;
  readonly targets: number;
  /** Histograms of the nodes. */
  readonly slabs: readonly Slab[];
  readonly units: Int32Array;
  readonly table: Uint8Array;
  /** The rows that go left and right, while nodes are split. */
  readonly left: Uint32Array;
  readonly right: Uint32Array;
  readonly positions: Int32Array;
  readonly param: TreeParams;
  readonly info: BinInfo;
  /** By node: gradient sums and gain, bounds, and marks of the features to look at. */
  readonly sums: Float64Array;
  readonly bounds: Float32Array;
  readonly marks: Uint8Array;
  /** Gain of the best split by unit. */
  readonly losses: Float64Array;
}

/** Room for the histograms of some nodes. */
export interface Slab {
  readonly sums: Float64Array;
  /** For sparse data: marks of the features that can have values, by node. */
  readonly used: Uint8Array;
}

interface Dense {
  readonly packed: Packed;
  readonly calls: HistExports;
  readonly pairs: Float32Array;
  readonly grid: Uint8Array | Uint16Array;
  /** Histogram of this thread. */
  readonly scratch: Float64Array;
}

/** The same with what belongs to one thread. */
interface Own extends Raw {
  readonly dense: Dense | null;
  readonly scanner: SplitScanner;
}

function gather(o: Own, target: number, unit: number): void {
  const { units, rows, gradient } = o;
  const { calls, packed, pairs } = o.dense!;
  const beg = units[WIDTH * unit]!;
  const end = units[WIDTH * unit + 1]!;
  if (packed.gradient !== null) {
    calls.gather(rows.byteOffset + 4 * beg, rows.byteOffset + 4 * end, packed.gradient, packed.pairs + 8 * beg);
    return;
  }
  const base = 2 * target * o.nRow;
  for (let i = beg; i < end; ++i) {
    const p = base + 2 * rows[i]!;
    pairs[2 * i] = gradient[p]!;
    pairs[2 * i + 1] = gradient[p + 1]!;
  }
}

function histogram({ slabs, targets, histPtr }: Raw, slab: number, slot: number, target: number): Float64Array {
  const size = 2 * histPtr[histPtr.length - 1]!;
  const from = (slot * targets + target) * size;
  return slabs[slab]!.sums.subarray(from, from + size);
}

/** Marks of the features with values in a histogram, or null when all may have some. */
export function marked({ slabs, sparse, histPtr }: Raw, slab: number, slot: number): Uint8Array | null {
  if (sparse === null) return null;
  const nCol = histPtr.length - 1;
  return slabs[slab]!.used.subarray(slot * nCol, (slot + 1) * nCol);
}

/** Whether a node can do with the gradient as it is. */
export const hasAll = ({ packed, nRow }: Raw, begin: number, end: number): boolean =>
  packed !== null && packed.gradient !== null && end - begin === nRow;

/** Fills the histograms of a node for all targets with some parts of sparse data. */
function sumSparse(o: Own, unit: number): void {
  const { units, gradient, rows, targets, histPtr, nRow } = o;
  const sparse = o.sparse!;
  const parts = o.parts!;
  const [slab, slot, beg, end, first, last] = units.subarray(WIDTH * unit, WIDTH * unit + 6) as unknown as [number, number, number, number, number, number];
  const used = marked(o, slab, slot)!;
  for (let t = 0; t < targets; ++t) {
    const h = histogram(o, slab, slot, t);
    clearFeatures(h, used, histPtr, parts.features[first], parts.features[last]);
    addParts(sparse, parts, first, last, gradient, 2 * t * nRow, rows, beg, end, h);
  }
  markParts(sparse, parts, first, last, rows, beg, end, used);
}

function sum(o: Own, target: number, unit: number): void {
  if (o.dense === null) return sumSparse(o, unit);
  const { units, histPtr, features } = o;
  const { scratch, grid, calls, packed } = o.dense;
  const at = WIDTH * unit;
  const beg = units[at + 2]!;
  const end = units[at + 3]!;
  // A node with all rows has them in their order.
  const pairs = hasAll(o, beg, end) ? o.gradient : o.dense.pairs;
  const own = features.subarray(units[at + 4]!, units[at + 5]!);
  const out = histogram(o, units[at]!, units[at + 1]!, target);
  let slots = 0;
  for (const f of own) slots += histPtr[f + 1]! - histPtr[f]!;
  if ((end - beg) * own.length > 2 * slots) {
    for (const f of own) scratch.fill(0, 2 * histPtr[f]!, 2 * histPtr[f + 1]!);
    for (let b = beg; b < end; b += BLOCK) {
      const e = Math.min(end, b + BLOCK);
      addFeatures(calls, packed.wide, grid.byteOffset, o.nRow, histPtr, scratch.byteOffset, own, o.rows.byteOffset + 4 * b, o.rows.byteOffset + 4 * e, pairs.byteOffset + 8 * b);
    }
    for (const f of own) out.set(scratch.subarray(2 * histPtr[f]!, 2 * histPtr[f + 1]!), 2 * histPtr[f]!);
    return;
  }
  for (const f of own) out.fill(0, 2 * histPtr[f]!, 2 * histPtr[f + 1]!);
  addColumns(grid, o.nRow, histPtr, own, pairs, o.rows, beg, end, out);
}

function split(o: Own, unit: number): void {
  const { units, rows, left, right, sparse, table } = o;
  const at = WIDTH * unit;
  const f = units[at]!;
  const column = f * o.nRow;
  const sides = units[at + 1]!;
  const beg = units[at + 2]!;
  if (o.dense !== null) {
    const { calls, packed, grid } = o.dense;
    const [from, end] = [rows.byteOffset + 4 * beg, rows.byteOffset + 4 * units[at + 3]!];
    const bins = packed.grid + column * grid.BYTES_PER_ELEMENT;
    units[at + 4] = divideRows(calls, packed.wide, from, end, bins, table.byteOffset + sides, left.byteOffset + 4 * beg, right.byteOffset + 4 * beg);
    return;
  }
  let l = beg;
  let r = beg;
  for (let i = beg, e = units[at + 3]!; i < e; ++i) {
    const row = rows[i]!;
    const s = table[sides + binOf(sparse!, row, f)]!;
    left[l] = row;
    right[r] = row;
    l += s;
    r += 1 - s;
  }
  units[at + 4] = l - beg;
}

function move(o: Own, unit: number): void {
  const { units, rows, left, right } = o;
  const at = WIDTH * unit;
  const beg = units[at + 2]!;
  const n = units[at + 4]!;
  const total = units[at + 3]! - beg;
  rows.set(left.subarray(beg, beg + n), units[at + 5]!);
  rows.set(right.subarray(beg, beg + total - n), units[at + 6]!);
}

function position({ units, rows, positions }: Own, unit: number): void {
  const at = WIDTH * unit;
  const nid = units[at]!;
  for (let i = units[at + 1]!, e = units[at + 2]!; i < e; ++i) positions[rows[i]!] = nid;
}

/** Takes the sibling off the histogram of a node, if there is one, and finds the best of some features. */
function search(o: Own, unit: number): void {
  const { units, histPtr, features, targets: k, scanner, marks } = o;
  const at = WIDTH * unit;
  const node = units[at + 4]!;
  const own = features.subarray(units[at + 5]!, units[at + 6]!);
  const all = (slab: number, slot: number): Float64Array[] => Array.from({ length: k }, (_, t) => histogram(o, slab, slot, t));
  const hist = all(units[at]!, units[at + 1]!);
  if (units[at + 2]! >= 0) {
    const used = marked(o, units[at + 2]!, units[at + 3]!);
    all(units[at + 2]!, units[at + 3]!).forEach((sibling, t) => {
      const h = hist[t]!;
      for (const f of own) if (used === null || used[f] === 1) subtract(h, sibling, 2 * histPtr[f]!, 2 * histPtr[f + 1]!);
    });
  }
  const width = 2 * k + 1;
  const start = node * width;
  const sums = o.sums.subarray(start, start + 2 * k);
  const gain = o.sums[start + 2 * k]!;
  const nCol = histPtr.length - 1;
  scanner.bounds.load(0, o.bounds, 2 * k * node);
  const { split } = makeEntry(0, 0, k);
  for (const f of own) {
    if (marks[node * nCol + f] === 1) {
      scanner.scan(hist, o.info, f, 0, sums, gain, split);
    }
  }
  units[at + 7] = split.feature;
  o.losses[unit] = split.lossChg;
}

export const TREES: Kind<Raw, Own> = {
  id: 0,
  attach(raw, thread) {
    const { memory, packed, nRow, histPtr } = raw;
    const nCol = histPtr.length - 1;
    const scanner = new SplitScanner(raw.param, nCol, raw.targets);
    if (memory === null || packed === null) return { ...raw, dense: null, scanner };
    const { buffer } = memory;
    const size = 2 * histPtr[nCol]!;
    const dense = {
      packed,
      calls: histKernels.attach(memory),
      pairs: new Float32Array(buffer, packed.pairs, 2 * nRow),
      grid: new (packed.wide ? Uint16Array : Uint8Array)(buffer, packed.grid, nRow * nCol),
      scratch: new Float64Array(buffer, packed.scratch + 8 * size * thread, size),
    };
    return { ...raw, dense, scanner };
  },
  run(own, op, unit) {
    const target = op >> OPS;
    switch (op & ((1 << OPS) - 1)) {
      case GATHER:
        return gather(own, target, unit);
      case SUM:
        return sum(own, target, unit);
      case SPLIT:
        return split(own, unit);
      case MOVE:
        return move(own, unit);
      case SEARCH:
        return search(own, unit);
      default:
        return position(own, unit);
    }
  },
};
