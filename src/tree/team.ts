/**
 * Growing histogram trees on several threads. Every sum is added up by one thread in the order of the
 * rows, so the trees are those of a single thread, bit by bit.
 */
import type { Cuts } from '../data/cuts.ts';
import { divide } from '../data/matrix.ts';
import { isShared, room, sharedFloat32, sharedFloat64, sharedInt32, shareKernel, sharedUint32, sharedUint8, toShared } from '../threads/memory.ts';
import { limits, parallel, threads } from '../threads/pool.ts';
import type { MonotoneBounds } from './constraints.ts';
import type { Search } from './evaluate.ts';
import { align, histKernels } from './kernel.ts';
import type { TreeParams } from './params.ts';
import type { Gradient } from './sampler.ts';
import { splitRows, type SparseBins } from './sparse.ts';
import type { NodeHist } from './split.ts';
import { GATHER, hasAll, marked, MOVE, OPS, POSITIONS, SEARCH, SPLIT, SUM, TREES, UNITS, WIDTH, type Raw, type Slab } from './units.ts';

/** Work of loops over rows alone, in cells. */
const ROW_CELLS = 4;
/** Room for the sides of the bins of some nodes. Sparse data can need more. */
const TABLE = 1 << 20;
const FIRST_SLAB = 8;
const SLAB_BYTES = 1 << 26;
/** Most nodes to look for splits in at once, and room for their marks of features. */
const NODES = 512;
const MARKS = 1 << 24;
/** Work of a search per bin, in cells. */
export const BIN_CELLS = 8;

/** Rows of a node, in the order of the partition. */
interface Span {
  readonly begin: number;
  readonly end: number;
}
export interface HistRequest extends Span {
  readonly hist: NodeHist;
}
export interface SplitRequest extends Span {
  readonly feature: number;
  /** 1 for the bins whose rows go to the left. */
  readonly goLeft: Uint8Array;
}

const countRows = (spans: readonly Span[]): number => spans.reduce((n, s) => n + s.end - s.begin, 0);

const roomForNodes = (histPtr: Uint32Array): number => Math.max(1, Math.min(NODES, Math.floor(MARKS / (histPtr.length - 1))));

type Base = Omit<Raw, 'features' | 'gradient' | 'targets' | 'slabs' | 'positions' | 'param' | 'sums' | 'bounds'>;

/** Memory of a matrix for all threads, kept from tree to tree. */
export class SharedMatrix {
  private readonly work: number;
  private readonly base: Base;
  private sums: Float64Array = new Float64Array(0);
  private bounds: Float32Array = new Float32Array(0);
  /** Histograms of nodes by number of targets. */
  private slabs: Slab[] = [];
  private targets = 0;
  private gradient: Float32Array | null = null;
  /** Keeps the memory of later trees along with the bins. */
  private readonly room = room();

  private constructor(
    cuts: Cuts,
    isCat: Uint8Array | null,
    work: number,
    data: Pick<Base, 'memory' | 'packed' | 'sparse' | 'parts' | 'nRow' | 'rows' | 'left' | 'right' | 'table' | 'histPtr'>,
  ) {
    const { histPtr } = data;
    this.work = work;
    const nodes = roomForNodes(histPtr);
    this.base = {
      ...data,
      info: { cuts: { ...cuts, ptrs: toShared(cuts.ptrs), values: toShared(cuts.values) }, histPtr, isCat },
      marks: sharedUint8(nodes * (histPtr.length - 1)),
      losses: sharedFloat64(UNITS),
      units: sharedInt32(WIDTH * UNITS),
    };
  }

  /** Memory for dense data, whose bins go to `grid`, all of them. Returns null when one thread does the work. */
  static dense(nRow: number, histPtr: Uint32Array, cuts: Cuts, isCat: Uint8Array | null, slots: number): SharedMatrix | null {
    const cells = nRow * (histPtr.length - 1);
    const size = threads(cells);
    if (size === 1 || slots > 65536) return null;
    const wide = slots > 256;
    const pairs = 16 * histPtr[histPtr.length - 1]! * size;
    const rows = pairs + 8 * nRow;
    const table = rows + 4 * nRow;
    const end = align(table + TABLE + cells * (wide ? 2 : 1));
    // The largest tables leave no room for the gradient.
    const whole = shareKernel(end + 8 * nRow, histKernels.memory);
    const memory = whole ?? shareKernel(end, histKernels.memory);
    if (memory === null) return null;
    const gradient = whole === null ? null : end;
    return new SharedMatrix(cuts, isCat, cells, {
      memory,
      packed: { wide, scratch: 0, pairs, gradient, grid: table + TABLE },
      sparse: null,
      parts: null,
      nRow,
      rows: new Uint32Array(memory.buffer, rows, nRow),
      left: new Uint32Array(memory.buffer, pairs, nRow),
      right: new Uint32Array(memory.buffer, pairs + 4 * nRow, nRow),
      table: new Uint8Array(memory.buffer, table, TABLE),
      histPtr: toShared(histPtr),
    });
  }

  /** Memory for sparse data with `work` cells and so many values per feature. Returns null when one thread does the work. */
  static sparse(nRow: number, cuts: Cuts, isCat: Uint8Array | null, bins: SparseBins, sizes: ArrayLike<number>, work: number): SharedMatrix | null {
    const size = threads(work);
    if (size === 1) return null;
    const ptrs = toShared(bins.ptrs);
    const sparse = { ptrs, rowPtr: toShared(bins.rowPtr), rowBins: toShared(bins.rowBins), featureOfBin: toShared(bins.featureOfBin) };
    const features = toShared(Uint32Array.from(divide(sizes, 2 * size)));
    const parts = { features, before: sharedUint32(nRow * (features.length - 1)) };
    splitRows(sparse, parts);
    // Enough for one node with the most bins, and a side for missing values.
    const widest = ptrs.reduce((most, end, f) => (f === 0 ? 0 : Math.max(most, end - ptrs[f - 1]!)), 0);
    return new SharedMatrix(cuts, isCat, work, {
      memory: null,
      packed: null,
      sparse,
      parts,
      nRow,
      rows: sharedUint32(nRow),
      left: sharedUint32(nRow),
      right: sharedUint32(nRow),
      table: sharedUint8(Math.max(TABLE, widest + 1)),
      histPtr: ptrs,
    });
  }

  get sparse(): SparseBins | null {
    return this.base.sparse;
  }

  /** Bins of dense data. */
  get grid(): Uint8Array | Uint16Array {
    const { memory, packed, nRow, histPtr } = this.base;
    const { wide, grid } = packed!;
    return new (wide ? Uint16Array : Uint8Array)(memory!.buffer, grid, nRow * (histPtr.length - 1));
  }

  /** The gradient next to the bins, if there is room. */
  private packGradient({ k, data, n }: Gradient): Pick<Raw, 'packed' | 'gradient'> {
    const { packed, memory } = this.base;
    if (packed === null || packed.gradient === null || k > 1) {
      return { packed: packed && { ...packed, gradient: null }, gradient: this.shareGradient(data) };
    }
    const gradient = new Float32Array(memory!.buffer, packed.gradient, 2 * n);
    gradient.set(data);
    return { packed, gradient };
  }

  /** The gradient where all threads see it. */
  private shareGradient(data: Float32Array): Float32Array {
    if (isShared(data)) return data;
    if (this.gradient?.length !== data.length) this.gradient = this.room.during(() => sharedFloat32(data.length));
    this.gradient.set(data);
    return this.gradient;
  }

  /** Everything for the next tree, for no more threads than the bins were made for. It also grows here on one. */
  team(features: Uint32Array, grad: Gradient, param: TreeParams): TreeTeam {
    const size = threads(this.work);
    const { nRow, histPtr, sparse } = this.base;
    const nCol = histPtr.length - 1;
    if (this.targets !== grad.k) {
      const nodes = roomForNodes(histPtr);
      this.slabs = [];
      this.sums = this.room.during(() => sharedFloat64(nodes * (2 * grad.k + 1)));
      this.bounds = this.room.during(() => sharedFloat32(nodes * 2 * grad.k));
      this.targets = grad.k;
    }
    const { slabs, sums, bounds } = this;
    const raw: Raw = {
      ...this.base, features, param, sums, bounds,
      ...this.packGradient(grad),
      targets: grad.k,
      slabs: slabs.slice(),
      positions: sharedInt32(nRow),
    };
    const cells = 2 * histPtr[nCol]! * grad.k;
    return new TreeTeam(raw, cells, size, () => {
      const nodes = Math.max(1, Math.min(FIRST_SLAB * 2 ** slabs.length, Math.floor(SLAB_BYTES / (8 * cells))));
      const marks = sparse === null ? 0 : nodes;
      slabs.push(this.room.during(() => ({ sums: sharedFloat64(nodes * cells), used: sharedUint8(marks * nCol).fill(1) })));
      return slabs;
    });
  }
}

/** Grows one tree together with other threads. */
export class TreeTeam {
  private raw: Raw;
  private readonly size: number;
  private readonly addSlab: () => readonly Slab[];
  /** Rows of a unit, which leaves room for units of all rows in the list. */
  private readonly block: number;
  /** Place of the next histogram. */
  private slab = 0;
  private slot = 0;
  private readonly places = new Map<NodeHist, readonly [slab: number, slot: number]>();

  private readonly threads: number;

  constructor(raw: Raw, size: number, threads: number, addSlab: () => readonly Slab[]) {
    this.threads = threads;
    this.raw = raw;
    this.size = size;
    this.block = Math.max(limits.rows, Math.ceil((2 * raw.nRow) / UNITS));
    this.addSlab = addSlab;
  }

  /** Rows by node, in shared memory. */
  get rows(): Uint32Array {
    return this.raw.rows;
  }

  /** A histogram with any content. */
  allocate(): NodeHist {
    const { size, raw } = this;
    if (this.slab < raw.slabs.length && (this.slot + 1) * size > raw.slabs[this.slab]!.sums.length) {
      ++this.slab;
      this.slot = 0;
    }
    if (this.slab === this.raw.slabs.length) this.raw = { ...raw, slabs: this.addSlab().slice() };
    const all = this.raw.slabs[this.slab]!.sums;
    const { targets } = raw;
    const one = size / targets;
    const from = this.slot * size;
    const hist: NodeHist = { sums: Array.from({ length: targets }, (_, t) => all.subarray(from + t * one, from + (t + 1) * one)), used: null };
    this.places.set(hist, [this.slab, this.slot++]);
    return hist;
  }

  /** Runs units, on the calling thread when these cells are too few for more. */
  private run(op: number, units: number, cells: number): void {
    parallel(TREES, this.raw, op, units, cells < limits.loop ? 1 : this.threads);
  }

  /** Runs the units that `add` pushes. */
  private loop(op: number, cells: number, add: (push: (...unit: number[]) => void) => void): void {
    const { units } = this.raw;
    let n = 0;
    const flush = (): void => {
      this.run(op, n, cells);
      n = 0;
    };
    add((...unit) => {
      if (n === UNITS) flush();
      units.set(unit, WIDTH * n++);
    });
    if (n > 0) flush();
  }

  /** Fills the histograms of nodes. */
  build(nodes: readonly HistRequest[]): void {
    const { features, targets, sparse, parts, nRow } = this.raw;
    if (sparse !== null) {
      const total = parts!.features.length - 1;
      const all = countRows(nodes);
      this.loop(SUM, (sparse.rowBins.length * all) / nRow + this.size * nodes.length, (push) => {
        for (const { hist, begin, end } of nodes) {
          // Large nodes keep several threads busy. Those without rows need a unit too, which clears the histogram.
          const units = Math.max(1, Math.min(total, Math.round((3 * this.threads * (end - begin)) / Math.max(1, all))));
          for (let i = 0; i < units; ++i) {
            push(...this.places.get(hist)!, begin, end, Math.floor((i * total) / units), Math.floor(((i + 1) * total) / units));
          }
        }
      });
      for (const { hist } of nodes) hist.used = marked(this.raw, ...this.places.get(hist)!);
      return;
    }
    const quads = Math.ceil(features.length / 4);
    const rows = countRows(nodes);
    /** Rows whose gradients go to one place. Small neighbours share a unit. */
    const spans: Span[] = [];
    for (const { begin, end } of [...nodes].sort((a, b) => a.begin - b.begin)) {
      if (begin === end || hasAll(this.raw, begin, end)) continue;
      const last = spans[spans.length - 1];
      const near = last !== undefined && begin - last.end < this.block / 16 && end - last.begin <= this.block;
      if (near) spans[spans.length - 1] = { begin: last.begin, end };
      else spans.push({ begin, end });
    }
    for (let t = 0; t < targets; ++t) {
      this.loop(GATHER | (t << OPS), rows * ROW_CELLS, (push) => {
        for (const { begin, end } of spans) {
          for (let b = begin; b < end; b += this.block) push(b, Math.min(end, b + this.block));
        }
      });
      this.loop(SUM | (t << OPS), rows * features.length, (push) => {
        for (const { hist, begin, end } of nodes) {
          const [slab, slot] = this.places.get(hist)!;
          const parts = Math.max(1, Math.min(quads, Math.floor(((end - begin) * features.length) / (4 * limits.rows))));
          for (let i = 0; i < parts; ++i) {
            const f0 = 4 * Math.floor((i * quads) / parts);
            const f1 = Math.min(features.length, 4 * Math.floor(((i + 1) * quads) / parts));
            push(slab, slot, begin, end, f0, f1);
          }
        }
      });
    }
  }

  /**
   * Prepares a search for splits. It completes the histograms of nodes in `siblings`, which are still
   * those of their parents.
   */
  search(allowed: MonotoneBounds, hists: (nid: number) => NodeHist, siblings: ReadonlyMap<number, number>): Search {
    const { units, histPtr, features, targets: k, sums, bounds, marks, losses } = this.raw;
    const nCol = histPtr.length - 1;
    const room = roomForNodes(histPtr);
    const nodeCells = histPtr[nCol]! * k * BIN_CELLS;
    return (requests) => {
      const winners: number[] = [];
      const parts = Math.max(1, Math.min(features.length, UNITS, Math.floor((2 * nodeCells) / limits.rows), Math.ceil((8 * this.threads) / requests.length)));
      const step = Math.min(room, Math.floor(UNITS / parts));
      for (let first = 0; first < requests.length; first += step) {
        const own = requests.slice(first, first + step);
        let n = 0;
        own.forEach(({ nid, hist, features: chosen, sum, gain }, node) => {
          sums.set(sum, node * (2 * k + 1));
          sums[node * (2 * k + 1) + 2 * k] = gain;
          allowed.save(nid, bounds, 2 * k * node);
          marks.fill(0, node * nCol, (node + 1) * nCol);
          for (const f of chosen) marks[node * nCol + f] = 1;
          const sibling = siblings.get(nid);
          const minus = sibling === undefined ? [-1, -1] : this.places.get(hists(sibling))!;
          for (let i = 0; i < parts; ++i) {
            const from = Math.floor((i * features.length) / parts);
            units.set([...this.places.get(hist)!, ...minus, node, from, Math.floor(((i + 1) * features.length) / parts)], WIDTH * n++);
          }
        });
        this.run(SEARCH, n, own.length * nodeCells);
        for (let u = 0; u < n; u += parts) {
          let best = 0;
          let winner = -1;
          for (let i = u; i < u + parts; ++i) {
            // Of equal splits the one of the first feature counts.
            if (!(losses[i]! > best)) continue;
            best = losses[i]!;
            winner = units[WIDTH * i + 7]!;
          }
          winners.push(winner);
        }
      }
      return winners;
    };
  }

  /** Moves the rows of every node that go left before those that go right, and returns where the latter begin. */
  split(nodes: readonly SplitRequest[]): number[] {
    const { units, table } = this.raw;
    const out: number[] = [];
    const cells = countRows(nodes) * ROW_CELLS;
    let used = 0;
    let first = 0;
    const flush = (last: number): void => {
      if (last === first) return;
      const own = nodes.slice(first, last);
      let offset = 0;
      const tables = own.map(({ goLeft }) => {
        table.set(goLeft, offset);
        offset += goLeft.length;
        return offset - goLeft.length;
      });
      const counts = own.map(({ begin, end }) => Math.max(1, Math.ceil((end - begin) / this.block)));
      let n = 0;
      own.forEach(({ feature, begin, end }, i) => {
        for (let j = 0; j < counts[i]!; ++j) {
          units.set([feature, tables[i]!, begin + j * this.block, Math.min(end, begin + (j + 1) * this.block)], WIDTH * n++);
        }
      });
      this.run(SPLIT, n, cells);
      n = 0;
      own.forEach(({ begin }, i) => {
        let l = begin;
        for (let j = 0; j < counts[i]!; ++j) l += units[WIDTH * (n + j) + 4]!;
        out.push(l);
        let r = l;
        l = begin;
        for (let j = 0; j < counts[i]!; ++j, ++n) {
          const at = WIDTH * n;
          units[at + 5] = l;
          units[at + 6] = r;
          l += units[at + 4]!;
          r += units[at + 3]! - units[at + 2]! - units[at + 4]!;
        }
      });
      this.run(MOVE, n, cells);
      used = 0;
      first = last;
    };
    // The driver hands over so few nodes at once that their units always fit in the list.
    nodes.forEach(({ goLeft }, i) => {
      if (used + goLeft.length > table.length) flush(i);
      used += goLeft.length;
    });
    flush(nodes.length);
    return out;
  }

  /** Leaf of every row. */
  positions(leaves: readonly (Span & { nid: number })[]): Int32Array {
    this.loop(POSITIONS, this.raw.nRow * ROW_CELLS, (push) => {
      for (const { nid, begin, end } of leaves) {
        for (let b = begin; b < end; b += this.block) push(nid, b, Math.min(end, b + this.block));
      }
    });
    return this.raw.positions;
  }
}
