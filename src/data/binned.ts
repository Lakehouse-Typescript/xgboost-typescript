/** Tables of bins, which the `hist` and `approx` tree methods work with. */
import { sharedUint32 } from '../threads/memory.ts';
import { threads } from '../threads/pool.ts';
import { HistKernel } from '../tree/kernel.ts';
import type { SparseBins } from '../tree/sparse.ts';
import { BIN_CELLS, SharedMatrix } from '../tree/team.ts';
import type { Cuts } from './cuts.ts';
import { toRows, type BinArray, type DenseMatrix, type FeatureMatrix, type Shape, type SparseMatrix } from './matrix.ts';
import { binTogether } from './team.ts';

/**
 * Quantized matrix. Dense-ish input is kept as one bin array per column ("grid"), with an extra bin
 * for missing values when there are any. Very sparse input is kept as compressed rows. The rows come in
 * any number of parts.
 */
export class BinnedMatrix {
  readonly shape: Shape;
  readonly cuts: Cuts;
  readonly isCat: Uint8Array | null;
  /** True when no value is missing. */
  readonly isDense: boolean;
  /** Column-major bins of the grid layout, bins are relative to the feature. */
  readonly grid: BinArray | null;
  /** Fast loops over the grid for one thread, where available. */
  readonly kernel: HistKernel | null;
  /** The bins in the memory of several threads, when they are to share the work. */
  shared: SharedMatrix | null;
  /** The sparse layout. */
  sparse: SparseBins | null;
  /** Offset of each feature inside a histogram, length `nCol + 1`. */
  readonly histPtr: Uint32Array;
  /** Work of a tree level, in cells, and the threads that share it. */
  private readonly work: number;
  private readonly threads: number;
  /** Number of rows and values so far. */
  private rows = 0;
  private values = 0;

  /** Makes room for the bins, for one thread `alone` or for as many as there are, or takes that of a matrix nobody needs any more. */
  constructor(shape: Shape, cuts: Cuts, isCat: Uint8Array | null, alone = false, spare: BinnedMatrix | null = null) {
    const { nRow, nCol, nnz } = shape;
    const { ptrs } = cuts;
    const cells = nRow * nCol;
    const isDense = nnz === cells;
    const isGrid = isDense || nnz * 5 >= cells;
    this.shape = shape;
    this.cuts = cuts;
    this.isCat = isCat;
    this.isDense = isDense;
    const extra = isDense ? 0 : 1;
    let slots = 0;
    this.histPtr = new Uint32Array(nCol + 1);
    for (let f = 0; f < nCol; ++f) {
      slots = Math.max(slots, ptrs[f + 1]! - ptrs[f]! + extra);
      this.histPtr[f + 1] = ptrs[f + 1]! + (isGrid ? (f + 1) * extra : 0);
    }
    this.work = isGrid ? cells : nnz + this.histSize * BIN_CELLS;
    this.threads = alone ? 1 : threads(this.work);
    if (isGrid) {
      this.shared = alone ? null : SharedMatrix.dense(nRow, this.histPtr, cuts, isCat, slots);
      this.kernel = this.shared === null ? HistKernel.create(nRow, nCol, slots, this.histSize, spare?.kernel) : null;
      this.grid =
        this.shared?.grid ??
        this.kernel?.grid ??
        (slots <= 256 ? new Uint8Array(cells) : slots <= 65536 ? new Uint16Array(cells) : new Uint32Array(cells));
      this.sparse = null;
      return;
    }
    this.shared = this.kernel = this.grid = null;
    const featureOfBin = new Uint32Array(this.histSize);
    for (let f = 0; f < nCol; ++f) featureOfBin.fill(f, ptrs[f]!, ptrs[f + 1]!);
    this.sparse = {
      rowPtr: new Float64Array(nRow + 1),
      rowBins: this.threads > 1 ? sharedUint32(nnz) : new Uint32Array(nnz),
      ptrs,
      featureOfBin,
    };
  }

  /** Takes the next rows. */
  push(data: FeatureMatrix): this {
    const { grid, sparse, cuts, isCat, rows, values } = this;
    let o: Binning;
    if (grid !== null) o = { data, cuts, isCat, bins: grid.subarray(rows), stride: this.nRow };
    else {
      const { rowPtr, rowBins } = sparse!;
      const own = data.kind === 'csr' ? data : toRows(data);
      for (let r = 1; r <= own.nRow; ++r) rowPtr[rows + r] = values + own.indptr[r]!;
      o = { data: own, cuts, isCat, bins: rowBins.subarray(values, values + own.nnz), stride: null };
    }
    if (this.threads > 1 && (grid === null || this.shared !== null)) binTogether(this.threads, o);
    else makeBinner(o).assign(0, data.nRow);
    this.advance(data.nRow, data.nnz);
    return this;
  }

  private advance(rows: number, values: number): void {
    this.rows += rows;
    this.values += values;
    if (this.sparse === null || this.rows < this.nRow) return;
    const { nRow, cuts, isCat, shape, work } = this;
    this.shared = this.threads === 1 ? null : SharedMatrix.sparse(nRow, cuts, isCat, this.sparse, shape.sizes, work);
    this.sparse = this.shared?.sparse ?? this.sparse;
  }

  /** The same bins where all threads see them. */
  together(): BinnedMatrix {
    const { shape, cuts, isCat, grid, sparse } = this;
    const out = new BinnedMatrix(shape, cuts, isCat);
    if (grid !== null) out.grid!.set(grid);
    else {
      out.sparse!.rowPtr.set(sparse!.rowPtr);
      out.sparse!.rowBins.set(sparse!.rowBins);
    }
    out.advance(shape.nRow, shape.nnz);
    return out;
  }

  /** The given rows of a grid, or null where they need the other layout. */
  pick(rows: Uint32Array): BinnedMatrix | null {
    const { grid, cuts, isCat, nCol, isDense } = this;
    if (grid === null) return null;
    const nRow = rows.length;
    const column = (f: number): BinArray => grid.subarray(f * this.nRow, (f + 1) * this.nRow);
    const sizes = new Float64Array(nCol).fill(nRow);
    for (let f = 0; f < nCol && !isDense; ++f) {
      const from = column(f);
      const absent = cuts.ptrs[f + 1]! - cuts.ptrs[f]!;
      for (let i = 0; i < nRow; ++i) if (from[rows[i]!]! === absent) --sizes[f]!;
    }
    const nnz = sizes.reduce((a, b) => a + b, 0);
    const out = new BinnedMatrix({ nRow, nCol, nnz, sizes }, cuts, isCat, true);
    if (out.grid === null) return null;
    for (let f = 0; f < nCol; ++f) {
      const from = column(f);
      const to = f * nRow;
      for (let i = 0; i < nRow; ++i) out.grid[to + i] = from[rows[i]!]!;
    }
    return out;
  }

  /** Whether the bins stand in memory for the current number of threads. Fewer threads can use it as well. */
  suits(): boolean {
    return threads(this.work) <= this.threads;
  }

  get nRow(): number {
    return this.shape.nRow;
  }

  get nCol(): number {
    return this.shape.nCol;
  }

  /** Total number of histogram slots. */
  get histSize(): number {
    return this.histPtr[this.nCol]!;
  }
}

/** `upper_bound` clamped to the last bin. */
function upperBin(values: Float32Array, beg: number, end: number, v: number): number {
  let lo = beg;
  let hi = end;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (values[mid]! <= v) lo = mid + 1;
    else hi = mid;
  }
  return lo === end ? end - 1 : lo;
}

const SLOTS = 1024;
/** Rows that make up for the time to build a table. */
const FEW_ROWS = 256;

/** Assigns the bins of a numerical feature. A table over the range of values leaves few boundaries to compare. */
class BinFinder {
  /** Boundaries of all bins but the last one, which takes the rest. */
  private readonly bounds: Float32Array;
  private readonly low: number;
  private readonly scale: number;
  /** Number of boundaries in earlier slots, by slot. */
  private readonly from = new Uint32Array(SLOTS + 1);

  constructor(bounds: Float32Array) {
    const n = bounds.length;
    this.bounds = bounds;
    this.low = bounds[0]!;
    const range = bounds[n - 1]! - this.low;
    this.scale = range > 0 ? SLOTS / range : 0;
    for (const v of bounds) ++this.from[this.slot(v) + 1]!;
    for (let i = 0; i < SLOTS; ++i) this.from[i + 1]! += this.from[i]!;
  }

  /** Never decreases with the value, so that all boundaries in earlier slots are smaller. */
  private slot(v: number): number {
    const s = (v - this.low) * this.scale;
    return s > 0 ? (s < SLOTS ? Math.trunc(s) : SLOTS - 1) : 0;
  }

  assign(src: Float32Array, at: number, stride: number, n: number, out: BinArray, o: number): void {
    const { bounds, from } = this;
    for (let i = 0; i < n; ++i, at += stride) {
      const v = src[at]!;
      if (v !== v) continue;
      const s = this.slot(v);
      let lo = from[s]!;
      let hi = from[s + 1]!;
      while (hi - lo > 1) {
        const mid = (lo + hi) >>> 1;
        if (bounds[mid]! <= v) lo = mid + 1;
        else hi = mid;
      }
      // Most slots have at most one boundary. In an empty slot the next
      // boundary, if any, belongs to a later slot and must be greater than v.
      out[o + i] = lo + Number(lo < bounds.length && bounds[lo]! <= v);
    }
  }
}

/** What the bins of a matrix depend on, and where they go. */
export interface Binning<M = FeatureMatrix> {
  readonly data: M;
  readonly cuts: Cuts;
  readonly isCat: Uint8Array | null;
  /** Bins from the first of these rows on. */
  readonly bins: BinArray;
  /**
   * Distance between the columns of a grid, or null when the bins stand in the places of the values of sparse
   * data, counted across the features.
   */
  readonly stride: number | null;
}

interface Binner {
  /** Bins of the rows from `begin` to `end`. */
  assign(begin: number, end: number): void;
}

export const makeBinner = (o: Binning): Binner =>
  o.data.kind === 'dense' ? new DenseBinner(o as Binning<DenseMatrix>) : new SparseBinner(o as Binning<SparseMatrix>);

class SparseBinner implements Binner {
  private readonly o: Binning<SparseMatrix>;

  constructor(o: Binning<SparseMatrix>) {
    this.o = o;
  }

  assign(begin: number, end: number): void {
    const { data, cuts, isCat, bins, stride } = this.o;
    const { nRow, nCol, nnz, indptr, indices, values } = data;
    const { ptrs } = cuts;
    end = Math.min(end, nRow);
    if (stride !== null && nnz < nRow * nCol) {
      for (let f = 0; f < nCol; ++f) bins.fill(ptrs[f + 1]! - ptrs[f]!, f * stride + begin, f * stride + end);
    }
    for (let r = begin; r < end; ++r) {
      for (let j = indptr[r]!, e = indptr[r + 1]!; j < e; ++j) {
        const f = indices[j]!;
        const first = ptrs[f]!;
        const last = ptrs[f + 1]! - 1;
        const v = values[j]!;
        const bin = isCat !== null && isCat[f] ? Math.min(first + Math.trunc(v), last) : upperBin(cuts.values, first, last + 1, v);
        if (stride !== null) bins[f * stride + r] = bin - first;
        else bins[j] = bin;
      }
    }
  }
}

class DenseBinner implements Binner {
  private readonly data: DenseMatrix;
  private readonly cuts: Cuts;
  private readonly isCat: Uint8Array | null;
  private readonly grid: BinArray;
  private readonly stride: number;
  /** Only numerical columns with more than one boundary need lookup tables. */
  private readonly finders: readonly (BinFinder | null)[] | null;

  constructor({ data, cuts, isCat, bins, stride }: Binning<DenseMatrix>) {
    const { ptrs, values } = cuts;
    this.data = data;
    this.cuts = cuts;
    this.isCat = isCat;
    this.grid = bins;
    this.stride = stride!;
    this.finders = data.nRow < FEW_ROWS
      ? null
      : Array.from({ length: data.nCol }, (_, f) => {
          const first = ptrs[f]!;
          const last = ptrs[f + 1]! - 1;
          return isCat?.[f] || last - first < 2 ? null : new BinFinder(values.subarray(first, last));
        });
  }

  assign(begin: number, end: number): void {
    const { data, isCat, grid, stride, finders } = this;
    const { nRow, nCol, values } = data;
    const { ptrs, values: bounds } = this.cuts;
    const isDense = data.nnz === nRow * nCol;
    end = Math.min(end, nRow);
    const BLOCK = 2048;
    for (let b = begin; b < end; b += BLOCK) {
      const n = Math.min(BLOCK, end - b);
      for (let f = 0; f < nCol; ++f) {
        const out = f * stride + b;
        const bins = ptrs[f + 1]! - ptrs[f]!;
        if (bins <= 2 && !isCat?.[f]) {
          if (bins === 1 && isDense) {
            grid.fill(0, out, out + n);
            continue;
          }
          // A single bin has no boundary. NaN makes the comparison false for every value.
          const cut = bins === 2 ? bounds[ptrs[f]!]! : NaN;
          for (let i = 0, at = b * nCol + f; i < n; ++i, at += nCol) {
            const v = values[at]!;
            grid[out + i] = v === v ? Number(v >= cut) : bins;
          }
          continue;
        }
        if (!isDense) grid.fill(bins, out, out + n);
        if (isCat !== null && isCat[f]) binCategorical(values, b * nCol + f, nCol, n, bins, grid, out);
        else if (finders !== null) finders[f]!.assign(values, b * nCol + f, nCol, n, grid, out);
        else {
          for (let i = 0, at = b * nCol + f; i < n; ++i, at += nCol) {
            if (values[at]! === values[at]!) grid[out + i] = upperBin(bounds, ptrs[f]!, ptrs[f + 1]!, values[at]!) - ptrs[f]!;
          }
        }
      }
    }
  }
}

function binCategorical(
  src: Float32Array,
  at: number,
  stride: number,
  n: number,
  bins: number,
  out: BinArray,
  o: number,
): void {
  for (let i = 0; i < n; ++i, at += stride) {
    const v = src[at]!;
    if (v !== v) continue;
    const c = Math.trunc(v);
    out[o + i] = c < bins ? c : bins - 1;
  }
}
