/** Internal storage of feature values. Both layouts are row oriented and single precision. */
import { invalidData } from '../errors.ts';
import { introsortIndex } from '../math/sort.ts';
import type { SparseBins } from '../tree/sparse.ts';

/** Row-major dense values, missing entries are NaN. */
export interface DenseMatrix {
  readonly kind: 'dense';
  readonly nRow: number;
  readonly nCol: number;
  /** Number of present values. */
  readonly nnz: number;
  readonly values: Float32Array;
}

/** Compressed sparse rows with column indices sorted inside each row. */
export interface SparseMatrix {
  readonly kind: 'csr';
  readonly nRow: number;
  readonly nCol: number;
  readonly nnz: number;
  readonly indptr: Uint32Array | Float64Array;
  readonly indices: Uint32Array;
  readonly values: Float32Array;
}

export type FeatureMatrix = DenseMatrix | SparseMatrix;

export type BinArray = Uint8Array | Uint16Array | Uint32Array;

/** Bins in place of the values, with a level for every bin that stands for the values in it. */
export interface BinnedRows {
  readonly kind: 'bins';
  readonly nRow: number;
  readonly nCol: number;
  /** Number of present values. */
  readonly nnz: number;
  /** Bins column by column, counted inside of the column, or null for sparse data. */
  readonly grid: BinArray | null;
  /** Distance between the columns of the grid. */
  readonly stride: number;
  /** Bins of the present values row by row, counted across the columns, or null for dense data. */
  readonly sparse: Pick<SparseBins, 'rowPtr' | 'rowBins' | 'featureOfBin'> | null;
  /** First bin of every column. */
  readonly ptrs: Uint32Array;
  /** By bin, NaN for a missing value. */
  readonly levels: Float32Array;
}

/** Size of a table and how its values are spread. */
export interface Shape {
  readonly nRow: number;
  readonly nCol: number;
  /** Number of present values, and the same by column. */
  readonly nnz: number;
  readonly sizes: Float64Array;
}

export const shapeOf = (m: FeatureMatrix): Shape => ({ nRow: m.nRow, nCol: m.nCol, nnz: m.nnz, sizes: columnSizes(m) });

/** Compressed sparse columns. */
export interface ColumnMatrix {
  readonly colPtr: Float64Array;
  readonly row: Uint32Array;
  readonly value: Float32Array;
}

/** Number of values other than NaN. Infinity is rejected. */
export function countPresent(values: Float32Array): number {
  // With the sign bit removed, finite floats come before infinity and all NaNs after it.
  // Count four at a time without branching on missing values or scanning the array again.
  const bits = new Uint32Array(values.buffer, values.byteOffset, values.length);
  const inf = 0x7f800000;
  const invalid = () => invalidData('The data contains `Infinity` or a value beyond single precision. Set `missing` when it marks missing values.');
  let n = 0;
  let i = 0;
  for (; i + 3 < bits.length; i += 4) {
    const a = bits[i]! & 0x7fffffff;
    const b = bits[i + 1]! & 0x7fffffff;
    const c = bits[i + 2]! & 0x7fffffff;
    const d = bits[i + 3]! & 0x7fffffff;
    if (a === inf || b === inf || c === inf || d === inf) throw invalid();
    n += Number(a < inf) + Number(b < inf) + Number(c < inf) + Number(d < inf);
  }
  for (; i < bits.length; ++i) {
    const v = bits[i]! & 0x7fffffff;
    if (v === inf) throw invalid();
    n += Number(v < inf);
  }
  return n;
}

/** End of a consecutive run in the requested row order. */
function runEnd(rows: ArrayLike<number>, begin: number): number {
  let end = begin + 1;
  while (end < rows.length && rows[end] === rows[end - 1]! + 1) ++end;
  return end;
}

/** Copy consecutive rows together. Scalar columns only need one indexed read per row. */
export function copyRows(source: Float32Array, rows: ArrayLike<number>, width: number): Float32Array {
  const out = new Float32Array(rows.length * width);
  if (width === 1) {
    for (let i = 0; i < rows.length; ++i) out[i] = source[rows[i]!]!;
  } else {
    for (let i = 0; i < rows.length;) {
      const end = runEnd(rows, i);
      const start = rows[i]! * width;
      const length = (end - i) * width;
      const offset = i * width;
      // For short runs copying directly costs less than allocating a view per row.
      if (length <= 16) {
        for (let k = 0; k < length; ++k) out[offset + k] = source[start + k]!;
      } else out.set(source.subarray(start, start + length), offset);
      i = end;
    }
  }
  return out;
}

export function sliceMatrix(m: FeatureMatrix, rows: ArrayLike<number>): FeatureMatrix {
  const n = rows.length;
  if (m.kind === 'dense') {
    const { nCol } = m;
    const values = copyRows(m.values, rows, nCol);
    return { kind: 'dense', nRow: n, nCol, nnz: m.nnz === m.nRow * nCol ? n * nCol : countPresent(values), values };
  }
  const indptr = new Float64Array(n + 1);
  for (let i = 0; i < n; ++i) indptr[i + 1] = indptr[i]! + (m.indptr[rows[i]! + 1]! - m.indptr[rows[i]!]!);
  const nnz = indptr[n]!;
  const indices = new Uint32Array(nnz);
  const values = new Float32Array(nnz);
  for (let i = 0; i < n;) {
    const end = runEnd(rows, i);
    const b = m.indptr[rows[i]!]!;
    const e = m.indptr[rows[end - 1]! + 1]!;
    indices.set(m.indices.subarray(b, e), indptr[i]!);
    values.set(m.values.subarray(b, e), indptr[i]!);
    i = end;
  }
  return { kind: 'csr', nRow: n, nCol: m.nCol, nnz, indptr, indices, values };
}

/** The rows from `begin` to `end`, which stay where they are. The number of present values is that of all rows. */
export function partOf(m: FeatureMatrix | BinnedRows, begin: number, end: number): FeatureMatrix | BinnedRows {
  const nRow = end - begin;
  if (m.kind === 'dense') return { ...m, nRow, values: m.values.subarray(begin * m.nCol, end * m.nCol) };
  if (m.kind === 'csr') return { ...m, nRow, indptr: m.indptr.subarray(begin, end + 1) };
  if (m.sparse !== null) return { ...m, nRow, sparse: { ...m.sparse, rowPtr: m.sparse.rowPtr.subarray(begin, end + 1) } };
  return { ...m, nRow, grid: m.grid!.subarray(begin) };
}

/** Number of present values in every column. */
export function columnSizes(m: FeatureMatrix): Float64Array {
  const out = new Float64Array(m.nCol);
  if (m.kind === 'dense') {
    const { nRow, nCol, values } = m;
    if (m.nnz === nRow * nCol) return out.fill(nRow);
    for (let r = 0, p = 0; r < nRow; ++r) {
      for (let c = 0; c < nCol; ++c, ++p) if (values[p]! === values[p]!) ++out[c]!;
    }
    return out;
  }
  for (let i = 0; i < m.nnz; ++i) ++out[m.indices[i]!]!;
  return out;
}

/** Divides neighbouring columns into parts with about as many values each, given the number of values of each column. */
export function divide(sizes: ArrayLike<number>, parts: number): number[] {
  const out = [0];
  let total = 0;
  for (let i = 0; i < sizes.length; ++i) total += sizes[i]!;
  let seen = 0;
  for (let f = 0; f < sizes.length; ++f) {
    // The next part begins where the ones so far come closest to their share.
    if (f > 0 && out.length < parts && seen + sizes[f]! / 2 >= (total * out.length) / parts) out.push(f);
    seen += sizes[f]!;
  }
  return [...out, sizes.length];
}

/** Leaves out the missing values. */
export function toRows({ nRow, nCol, nnz, values: from }: DenseMatrix): SparseMatrix {
  const indptr = new Float64Array(nRow + 1);
  const indices = new Uint32Array(nnz);
  const values = new Float32Array(nnz);
  let at = 0;
  for (let r = 0, p = 0; r < nRow; ++r) {
    for (let f = 0; f < nCol; ++f, ++p) {
      const v = from[p]!;
      if (v !== v) continue;
      indices[at] = f;
      values[at++] = v;
    }
    indptr[r + 1] = at;
  }
  return { kind: 'csr', nRow, nCol, nnz, indptr, indices, values };
}

/** Transposes to columns, rows ascending inside each column. */
export function toColumns(m: FeatureMatrix): ColumnMatrix {
  const row = new Uint32Array(m.nnz);
  const value = new Float32Array(m.nnz);
  return { colPtr: fillColumns(m, row, value), row, value };
}

/** Writes rows and values column by column and returns where the columns begin. */
export function fillColumns(m: FeatureMatrix, row: Uint32Array, value: Float32Array): Float64Array {
  const sizes = columnSizes(m);
  const colPtr = new Float64Array(m.nCol + 1);
  for (let c = 0; c < m.nCol; ++c) colPtr[c + 1] = colPtr[c]! + sizes[c]!;
  const next = colPtr.slice(0, m.nCol);
  if (m.kind === 'dense') {
    const { nRow, nCol, values } = m;
    for (let r = 0, p = 0; r < nRow; ++r) {
      for (let c = 0; c < nCol; ++c, ++p) {
        const v = values[p]!;
        if (v !== v) continue;
        const at = next[c]!++;
        row[at] = r;
        value[at] = v;
      }
    }
  } else {
    for (let r = 0; r < m.nRow; ++r) {
      for (let j = m.indptr[r]!; j < m.indptr[r + 1]!; ++j) {
        const at = next[m.indices[j]!]!++;
        row[at] = r;
        value[at] = m.values[j]!;
      }
    }
  }
  return colPtr;
}

/**
 * Copies the rows from `begin` to `end` into `out`, with NaN for absent values. With a list of `columns` the
 * others may stay as they are. When `previous` is given, `out` already holds at least as many rows
 * from that offset in this matrix, with missing values still NaN.
 */
export function fillRows(
  m: FeatureMatrix | BinnedRows,
  begin: number,
  end: number,
  out: Float32Array,
  columns: Uint32Array | null = null,
  previous = -1,
): void {
  const { nCol } = m;
  if (m.kind === 'dense') {
    out.set(m.values.subarray(begin * nCol, end * nCol));
    return;
  }
  if (m.kind === 'bins' && m.grid !== null) {
    const { grid, ptrs, levels, stride } = m;
    const n = columns === null ? nCol : columns.length;
    for (let i = 0; i < n; ++i) {
      const f = columns === null ? i : columns[i]!;
      const first = ptrs[f]!;
      for (let from = f * stride + begin, e = f * stride + end, at = f; from < e; ++from, at += nCol) out[at] = levels[first + grid[from]!]!;
    }
    return;
  }
  const cells = (end - begin) * nCol;
  const ptr = m.kind === 'csr' ? m.indptr : m.sparse!.rowPtr;
  // On very sparse blocks, clear just the slots that the previous block wrote.
  if (previous >= 0 && (ptr[previous + (end - begin)]! - ptr[previous]!) * 32 < cells) {
    for (let r = previous, at = 0; at < cells; ++r, at += nCol) {
      const last = ptr[r + 1]!;
      if (m.kind === 'csr') {
        for (let j = ptr[r]!; j < last; ++j) out[at + m.indices[j]!] = NaN;
      } else {
        const { rowBins, featureOfBin } = m.sparse!;
        for (let j = ptr[r]!; j < last; ++j) out[at + featureOfBin[rowBins[j]!]!] = NaN;
      }
    }
  } else out.fill(NaN, 0, cells);
  for (let r = begin, at = 0; r < end; ++r, at += nCol) {
    if (m.kind === 'csr') for (let j = m.indptr[r]!; j < m.indptr[r + 1]!; ++j) out[at + m.indices[j]!] = m.values[j]!;
    else {
      const { rowPtr, rowBins, featureOfBin } = m.sparse!;
      for (let j = rowPtr[r]!; j < rowPtr[r + 1]!; ++j) out[at + featureOfBin[rowBins[j]!]!] = m.levels[rowBins[j]!]!;
    }
  }
}

/** Writes a column sorted by value to `to`. Equal values keep the order `std::sort` leaves them in. */
export function sortColumn({ colPtr, row, value }: ColumnMatrix, to: ColumnMatrix, f: number): void {
  const b = colPtr[f]!;
  const e = colPtr[f + 1]!;
  const key = value.subarray(b, e);
  const idx = new Uint32Array(e - b);
  for (let i = 0; i < idx.length; ++i) idx[i] = i;
  introsortIndex(idx, key);
  for (let i = 0; i < idx.length; ++i) {
    to.row[b + i] = row[b + idx[i]!]!;
    to.value[b + i] = key[idx[i]!]!;
  }
}
export function sortColumns(from: ColumnMatrix): ColumnMatrix {
  const to = { colPtr: from.colPtr, row: new Uint32Array(from.row.length), value: new Float32Array(from.row.length) };
  for (let f = 0; f + 1 < from.colPtr.length; ++f) sortColumn(from, to, f);
  return to;
}

/** Replaces the codes of categories, by column and code. Only dense data has them. */
export function recodeMatrix(m: FeatureMatrix, maps: readonly (Float32Array | null)[]): FeatureMatrix {
  const values = m.values.map((v, i) => {
    const map = maps[i % m.nCol];
    return map && v === v ? map[v]! : v;
  });
  return { ...m, values, nnz: countPresent(values) };
}
