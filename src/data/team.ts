/** Cuts, bins and sorted columns on several threads. */
import { allShared, scoped, sharedFloat32, sharedInt32, sharedUint32, sharedUint8, toShared } from '../threads/memory.ts';
import { limits, parallel, type Kind } from '../threads/pool.ts';
import { makeBinner, type Binning } from './binned.ts';
import { findNegativeZeros, sketchColumns, type ColumnCuts, type Sketching } from './cuts.ts';
import { divide, sortColumn, type BinnedRows, type ColumnMatrix, type FeatureMatrix } from './matrix.ts';

const ZEROS = 0;
const SKETCH = 1;

interface RawSketch extends Sketching {
  /** Values of a unit that looks for `-0`. */
  readonly block: number;
  /** First column of every unit that sketches, and the number of columns. */
  readonly parts: readonly number[];
  /** Where the cuts of a column begin. */
  readonly at: Float64Array;
  /** Cuts of numerical columns. */
  readonly values: Float32Array;
  /** Number of cuts by column, or the largest category. */
  readonly counts: Int32Array;
}

export const SKETCHES: Kind<RawSketch, RawSketch> = {
  id: 1,
  attach: (raw) => raw,
  run(o, op, unit) {
    if (op === ZEROS) {
      const from = o.from as FeatureMatrix;
      findNegativeZeros(from, unit * o.block, Math.min((unit + 1) * o.block, from.values.length), o.signedZero);
      return;
    }
    const begin = o.parts[unit]!;
    sketchColumns(o, begin, o.parts[unit + 1]!).forEach((column, i) => {
      const f = begin + i;
      if (typeof column !== 'number') o.values.set(column, o.at[f]!);
      o.counts[f] = typeof column === 'number' ? column : column.length;
    });
  },
};

/** Cuts of all columns, in memory that is free again after the work. */
export function sketchTogether(size: number, o: Sketching): ColumnCuts[] {
  const { from, sizes, isCat, weights } = o;
  // A column has one cut more than bins at most.
  const at = new Float64Array(sizes.length + 1);
  sizes.forEach((n, f) => (at[f + 1] = at[f]! + Math.min(o.maxBins, n) + 1));
  const raw: RawSketch = {
    ...o, at,
    // Every unit reads all rows, so there are only a few more units than threads.
    parts: divide(sizes, 2 * size),
    block: Math.ceil(('kind' in from ? from.values.length : 0) / (4 * size)),
    signedZero: sharedUint8(sizes.length).fill(0),
    weights: weights === null ? null : toShared(weights),
    values: sharedFloat32(at[sizes.length]!),
    counts: sharedInt32(sizes.length),
  };
  if (raw.block > 0) parallel(SKETCHES, raw, ZEROS, 4 * size, size);
  parallel(SKETCHES, raw, SKETCH, raw.parts.length - 1, size);
  return Array.from(raw.counts, (n, f) => (isCat?.[f] ? n : raw.values.subarray(at[f]!, at[f]! + n)));
}

interface RawBins extends Binning {
  /** Rows of a unit. */
  readonly rows: number;
}

export const BINS: Kind<RawBins, { binner: ReturnType<typeof makeBinner>; rows: number }> = {
  id: 2,
  attach: (raw) => ({ binner: makeBinner(raw), rows: raw.rows }),
  run: ({ binner, rows }, _op, unit) => binner.assign(unit * rows, (unit + 1) * rows),
};

/** Writes the bins of all rows, which go to shared memory. */
export function binTogether(size: number, o: Binning): void {
  const { rows } = limits;
  scoped(() => parallel(BINS, { ...o, data: sharedRows(o.data), rows }, 0, Math.ceil(o.data.nRow / rows), size));
}

/** The same rows in shared memory. */
export function sharedRows<T extends FeatureMatrix | BinnedRows>(data: T): T;
export function sharedRows(data: FeatureMatrix | BinnedRows): FeatureMatrix | BinnedRows {
  if (data.kind === 'dense') return { ...data, values: toShared(data.values) };
  if (data.kind === 'csr') return { ...data, values: toShared(data.values), indptr: toShared(data.indptr), indices: toShared(data.indices) };
  const { kind, nRow, nCol, nnz, grid, stride, sparse, ptrs, levels } = data;
  return { kind, nRow, nCol, nnz, stride, ptrs, levels, grid: grid && toShared(grid), sparse: sparse && allShared(sparse) };
}

interface RawSort {
  readonly from: ColumnMatrix;
  readonly to: ColumnMatrix;
  /** Columns of a unit. */
  readonly width: number;
}

export const SORTS: Kind<RawSort, RawSort> = {
  id: 7,
  attach: (raw) => raw,
  run({ from, to, width }, _op, unit) {
    for (let f = unit * width, e = Math.min(f + width, from.colPtr.length - 1); f < e; ++f) sortColumn(from, to, f);
  },
};

/** The same columns in shared memory. */
export const sharedColumns = ({ colPtr, row, value }: ColumnMatrix): ColumnMatrix => ({
  colPtr: toShared(colPtr),
  row: toShared(row),
  value: toShared(value),
});

export function sortTogether(size: number, columns: ColumnMatrix): ColumnMatrix {
  const from = sharedColumns(columns);
  const to = { colPtr: from.colPtr, row: sharedUint32(from.row.length), value: sharedFloat32(from.row.length) };
  const nCol = from.colPtr.length - 1;
  const width = Math.ceil(nCol / 512);
  parallel(SORTS, { from, to, width }, 0, Math.ceil(nCol / width), size);
  return { colPtr: columns.colPtr, row: to.row.slice(), value: to.value.slice() };
}
