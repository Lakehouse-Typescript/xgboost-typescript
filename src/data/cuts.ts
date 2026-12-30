/** Boundaries of the bins that the `hist` and `approx` tree methods sort the values into. */
import { invalidData, invalidParam } from '../errors.ts';
import { threads } from '../threads/pool.ts';
import { cutAbove, QuantileSketch } from '../tree/quantile.ts';
import type { ColumnMatrix, DenseMatrix, FeatureMatrix, SparseMatrix } from './matrix.ts';
import { sketchTogether } from './team.ts';

/** First category value that single precision cannot tell apart from its neighbour. */
const OUT_OF_RANGE_CAT = 16777216;

export function invalidCat(v: number): boolean {
  return v < 0 || v >= OUT_OF_RANGE_CAT;
}

export interface Cuts {
  /** Offset of each feature in `values`, length `nCol + 1`. */
  readonly ptrs: Uint32Array;
  /** Right bin boundaries, or category codes for categorical features. */
  readonly values: Float32Array;
  readonly hasCategorical: boolean;
}

export interface SketchInput {
  readonly data: FeatureMatrix;
  readonly sizes: Float64Array;
  readonly isCat: Uint8Array | null;
  readonly weights: Float32Array | null;
  /** Row offsets of query groups, whose weights may take the place of those of rows. */
  readonly groupPtr: Uint32Array | null;
}

type Weights = Pick<SketchInput, 'weights' | 'groupPtr'>;

/** Weight of every row. As many weights as rows are those of the rows, also when there are as many groups. */
export function rowWeights(o: Weights, nRow: number): Float32Array | null {
  return o.weights?.length === nRow ? o.weights : expandWeights(o, nRow);
}

/** Weight of every row, which is that of its group when there are groups. */
export function expandWeights({ weights, groupPtr }: Weights, nRow: number): Float32Array | null {
  if (weights === null || weights.length === 0) return null;
  if (groupPtr === null || groupPtr.length < 2) return weights;
  const out = new Float32Array(nRow);
  for (let g = 0; g + 1 < groupPtr.length; ++g) out.fill(weights[g]!, groupPtr[g]!, groupPtr[g + 1]!);
  return out;
}

/** Cuts of a numerical column, or the largest category. */
export type ColumnCuts = ArrayLike<number> | number;

function columnCuts(sketch: QuantileSketch, maxBins: number): number[] {
  const out: number[] = [];
  const s = sketch.finish(maxBins);
  s.queryCuts(Math.min(s.size, maxBins), out);
  return out;
}

export function joinCuts(columns: readonly ColumnCuts[]): Cuts {
  const ptrs = new Uint32Array(columns.length + 1);
  columns.forEach((c, f) => (ptrs[f + 1] = ptrs[f]! + (typeof c === 'number' ? c + 1 : c.length)));
  const values = new Float32Array(ptrs[columns.length]!);
  columns.forEach((c, f) => {
    if (typeof c !== 'number') values.set(c, ptrs[f]!);
    else for (let i = 0; i <= c; ++i) values[ptrs[f]! + i] = i;
  });
  return { ptrs, values, hasCategorical: columns.some((c) => typeof c === 'number') };
}

/** Raises `highest` to the largest value or category of every column. */
export function findHighest(m: FeatureMatrix, isCat: Uint8Array | null, highest: Float64Array): void {
  m.values.forEach((v, i) => {
    const f = m.kind === 'dense' ? i % m.nCol : m.indices[i]!;
    if (v !== v) return;
    if (isCat?.[f]) checkCategory(v);
    if (v > highest[f]!) highest[f] = v;
  });
}

/**
 * The same cuts with bins for categories and values above all others, up to the `highest`. Then every value has the
 * same side of every cut as its bin.
 */
export function extendCuts({ ptrs, values }: Cuts, isCat: Uint8Array | null, highest: Float64Array): Cuts {
  return joinCuts(
    Array.from(highest, (most, f) => {
      const own = values.subarray(ptrs[f]!, ptrs[f + 1]!);
      if (isCat?.[f]) return Math.max(own.length - 1, Math.trunc(most));
      return most >= own[own.length - 1]! ? [...own, cutAbove(most)] : own;
    }),
  );
}

function checkCategory(v: number): void {
  if (invalidCat(v)) {
    throw invalidData(`Invalid categorical value ${v}. Category codes are integers from 0 to ${OUT_OF_RANGE_CAT - 1}.`);
  }
}

/** What has to be known about the columns before their first value. */
export interface SketchPlan {
  readonly isCat: Uint8Array | null;
  /** Whether rows have weights. */
  readonly weighted: boolean;
  readonly maxBins: number;
  /** Number of values by column. */
  readonly sizes: Float64Array;
  /** Marks columns with `-0`. Which zero becomes the threshold depends on the exact sorting steps. */
  readonly signedZero: Uint8Array;
}

/** What the cuts of columns depend on. */
export interface Sketching extends Omit<SketchPlan, 'weighted'> {
  /** Values by row, or columns sorted by value. */
  readonly from: FeatureMatrix | ColumnMatrix;
  /** By row. */
  readonly weights: Float32Array | null;
}

/** Marks the columns with `-0` among some values. */
export function findNegativeZeros(m: FeatureMatrix, begin: number, end: number, out: Uint8Array): void {
  const { values } = m;
  const bits = new Uint32Array(values.buffer, values.byteOffset, values.length);
  for (let i = begin; i < end; ++i) {
    if (bits[i] === 0x80000000) out[m.kind === 'dense' ? i % m.nCol : m.indices[i]!] = 1;
  }
}

/** Empty numerical columns get the same upper boundary as an empty summary. */
const EMPTY_CUTS = [cutAbove(0)] as const;

/**
 * When every value fits in its own bin, no rank can be pruned. Only the distinct
 * values with nonzero weight matter. Columns with -0 still need the sketch's tie order.
 */
class SmallColumn {
  private readonly values: Float32Array;
  private size = 0;

  constructor(n: number) {
    this.values = new Float32Array(n);
  }

  push(v: number, w: number): void {
    if (w !== 0) {
      this.values[this.size++] = v;
    }
  }

  pushStrided(values: Float32Array, at: number, stride: number, n: number, weights: Float32Array | null, row: number): void {
    for (let i = 0; i < n; ++i, at += stride) {
      const v = values[at]!;
      if (v === v) {
        this.push(v, weights === null ? 1 : weights[row + i]!);
      }
    }
  }

  finish(): ColumnCuts {
    const { size } = this;
    if (size === 0) {
      return EMPTY_CUTS;
    }
    const values = size === this.values.length ? this.values : this.values.subarray(0, size);
    values.sort();
    // The first value has no cut below it. The last bin ends above the maximum.
    let n = 0;
    for (let i = 1; i < size; ++i) {
      if (values[i]! > values[i - 1]!) {
        values[n++] = values[i]!;
      }
    }
    values[n++] = cutAbove(values[size - 1]!);
    return n === values.length ? values : values.subarray(0, n);
  }
}

/** A numerical column, the final cuts for at most one value, or the largest category so far. */
type ColumnState = QuantileSketch | SmallColumn | readonly number[] | number;

/** Sketches the columns from `begin` to `end` on rows that come in any number of parts. */
export class Sketcher {
  private readonly columns: ColumnState[] = [];
  private readonly begin: number;
  private readonly maxBins: number;

  constructor({ isCat, weighted, maxBins, sizes, signedZero }: SketchPlan, begin: number, end: number) {
    this.begin = begin;
    this.maxBins = maxBins;
    for (let f = begin; f < end; ++f) {
      const n = sizes[f]!;
      if (isCat?.[f]) {
        this.columns.push(0);
      } else if (n <= 1) {
        this.columns.push(EMPTY_CUTS);
      } else if (n <= maxBins && !signedZero[f]) {
        this.columns.push(new SmallColumn(n));
      } else {
        this.columns.push(new QuantileSketch(n, maxBins, !weighted && !signedZero[f]));
      }
    }
  }

  /** Takes the next rows with their weights. */
  push(m: FeatureMatrix, weights: Float32Array | null): void {
    if (m.kind === 'dense') this.pushDense(m, weights);
    else this.pushSparse(m, weights);
  }

  finish(): ColumnCuts[] {
    return this.columns.map((s) => {
      if (s instanceof QuantileSketch) {
        return columnCuts(s, this.maxBins);
      }
      return s instanceof SmallColumn ? s.finish() : s;
    });
  }

  private pushSparse({ nRow, indptr, indices, values }: SparseMatrix, weights: Float32Array | null): void {
    const { columns, begin } = this;
    for (let r = 0; r < nRow; ++r) {
      const w = weights === null ? 1 : weights[r]!;
      for (let j = indptr[r]!, e = indptr[r + 1]!; j < e; ++j) {
        const c = indices[j]! - begin;
        if (c < 0) continue;
        if (c >= columns.length) break;
        const v = values[j]!;
        const s = columns[c]!;
        if (s instanceof QuantileSketch || s instanceof SmallColumn) {
          s.push(v, w);
        } else if (typeof s === 'number') {
          checkCategory(v);
          if (v > s) columns[c] = Math.trunc(v);
        } else if (w !== 0) {
          columns[c] = [cutAbove(v)];
        }
      }
    }
  }

  /** The same for dense data, in blocks of rows. */
  private pushDense({ nRow, nCol, values }: DenseMatrix, weights: Float32Array | null): void {
    const { columns, begin } = this;
    const BLOCK = 4096;
    for (let b = 0; b < nRow; b += BLOCK) {
      const n = Math.min(BLOCK, nRow - b);
      for (let c = 0; c < columns.length; ++c) {
        const s = columns[c]!;
        let p = b * nCol + begin + c;
        if (s instanceof QuantileSketch || s instanceof SmallColumn) {
          s.pushStrided(values, p, nCol, n, weights, b);
          continue;
        }
        if (typeof s !== 'number') {
          for (let i = 0; i < n; ++i, p += nCol) {
            const v = values[p]!;
            if (v !== v) continue;
            if (weights?.[b + i] !== 0) columns[c] = [cutAbove(v)];
            break;
          }
          continue;
        }
        let most = s;
        for (let i = 0; i < n; ++i, p += nCol) {
          const v = values[p]!;
          if (v !== v) continue;
          checkCategory(v);
          if (v > most) most = Math.trunc(v);
        }
        columns[c] = most;
      }
    }
  }
}

/** Sketches the columns from `begin` to `end`. */
export function sketchColumns(o: Sketching, begin: number, end: number): ColumnCuts[] {
  const { from, isCat, weights, maxBins } = o;
  if (!('kind' in from)) return Array.from({ length: end - begin }, (_, i) => sketchSorted(from, begin + i, isCat, weights!, maxBins));
  const sketcher = new Sketcher({ ...o, weighted: weights !== null }, begin, end);
  sketcher.push(from, weights);
  return sketcher.finish();
}

function sketch(from: FeatureMatrix | ColumnMatrix, isCat: Uint8Array | null, weights: Float32Array | null, maxBins: number, sizes: Float64Array): Cuts {
  const rows = 'kind' in from ? from : null;
  const o = { from, isCat, weights, maxBins, sizes, signedZero: new Uint8Array(sizes.length) };
  const size = threads(rows === null ? (from as ColumnMatrix).row.length : rows.values.length);
  if (size > 1) return joinCuts(sketchTogether(size, o));
  if (rows !== null) findNegativeZeros(rows, 0, rows.values.length, o.signedZero);
  return joinCuts(sketchColumns(o, 0, sizes.length));
}

export function checkMaxBin(maxBins: number): void {
  if (maxBins < 2) throw invalidParam('`maxBin` must be greater than or equal to 2.');
}

/** Sketches all columns in row order and returns the histogram cuts. */
export function sketchCuts(input: SketchInput, maxBins: number, hessian: Float32Array | null = null): Cuts {
  checkMaxBin(maxBins);
  const weights = rowWeights(input, input.data.nRow);
  return sketch(input.data, input.isCat, hessian === null ? weights : mergeWeights(hessian, weights), maxBins, input.sizes);
}

/** Sketches columns that are sorted by value, weighting each row by its hessian. */
export function sketchCutsSorted(columns: ColumnMatrix, isCat: Uint8Array | null, weights: Float32Array, maxBins: number): Cuts {
  const { colPtr } = columns;
  return sketch(columns, isCat, weights, maxBins, Float64Array.from({ length: colPtr.length - 1 }, (_, f) => colPtr[f + 1]! - colPtr[f]!));
}

function sketchSorted({ colPtr, row, value }: ColumnMatrix, f: number, isCat: Uint8Array | null, weights: Float32Array, maxBins: number): ColumnCuts {
  const b = colPtr[f]!;
  const e = colPtr[f + 1]!;
  if (isCat !== null && isCat[f]) {
    for (let i = b; i < e; ++i) checkCategory(value[i]!);
    return e > b ? Math.trunc(value[e - 1]!) : 0;
  }
  if (e === b) return EMPTY_CUTS;
  // The sorted sketch retains even a zero-weight singleton.
  if (e === b + 1) return [cutAbove(value[b]!)];
  const s = new QuantileSketch(e - b, maxBins, false);
  s.pushSorted(value, row, b, e, weights, maxBins);
  return columnCuts(s, maxBins);
}

/** Product of hessian and sample weight in single precision. */
export function mergeWeights(hessian: Float32Array, weights: Float32Array | null): Float32Array {
  const out = new Float32Array(hessian.length);
  if (weights === null) out.set(hessian);
  else for (let i = 0; i < out.length; ++i) out[i] = hessian[i]! * weights[i]!;
  return out;
}
