/** Data that keeps its bins in place of its values. */
import { BinnedMatrix } from './binned.ts';
import { joinCuts, type Cuts } from './cuts.ts';
import { columnSizes, fillRows, type BinArray, type BinnedRows, type DenseMatrix, type FeatureMatrix, type SparseMatrix } from './matrix.ts';
import type { SparseBins } from '../tree/sparse.ts';

/** New codes of categories by column and code, null for a column that keeps its values. */
type Maps = readonly (Float32Array | null)[];

/** Level of every bin. All thresholds of trees with these cuts tell it apart from the levels of other bins. */
function levelsOf({ cuts, isCat, histPtr, nCol }: BinnedMatrix): Float32Array {
  const { ptrs, values } = cuts;
  const out = new Float32Array(histPtr[nCol]!).fill(NaN);
  for (let f = 0; f < nCol; ++f) {
    const first = ptrs[f]!;
    const at = histPtr[f]!;
    for (let bin = 0; bin < ptrs[f + 1]! - first; ++bin) {
      if (isCat?.[f]) out[at + bin] = values[first + bin]!;
      else out[at + bin] = bin === 0 ? -Infinity : values[first + bin - 1]!;
    }
  }
  return out;
}

export class QuantizedMatrix implements BinnedRows {
  readonly kind = 'bins';
  /** The bins for the work of one thread. */
  readonly bins: BinnedMatrix;
  /** Most bins of a column. */
  readonly maxBin: number;
  readonly levels: Float32Array;

  constructor(bins: BinnedMatrix, maxBin: number) {
    this.bins = bins;
    this.maxBin = maxBin;
    this.levels = levelsOf(bins);
  }

  get nRow(): number {
    return this.bins.nRow;
  }
  get nCol(): number {
    return this.bins.nCol;
  }
  get nnz(): number {
    return this.bins.shape.nnz;
  }
  get grid(): BinArray | null {
    return this.bins.grid;
  }
  get stride(): number {
    return this.bins.nRow;
  }
  get sparse(): BinnedRows['sparse'] {
    return this.bins.sparse;
  }
  get ptrs(): Uint32Array {
    return this.bins.histPtr;
  }

  /**
   * Whether the values of every bin are on one side of this threshold of a numerical column. Training data may
   * have values above the last cut in rows without weight, which stay in the last bin as in the original.
   */
  separates(f: number, threshold: number): boolean {
    const { cuts, shape } = this.bins;
    if (shape.sizes[f] === 0 || !Number.isFinite(threshold)) return true;
    let lo = cuts.ptrs[f]!;
    let hi = cuts.ptrs[f + 1]!;
    while (lo < hi) {
      const mid = (lo + hi) >>> 1;
      if (cuts.values[mid]! < threshold) lo = mid + 1;
      else hi = mid;
    }
    return lo < cuts.ptrs[f + 1]! && cuts.values[lo] === threshold;
  }

  /** The given rows in the given order. */
  slice(rows: Uint32Array): QuantizedMatrix {
    const bins = this.bins.pick(rows);
    return bins === null ? this.remake(rows, this.bins.cuts, null) : new QuantizedMatrix(bins, this.maxBin);
  }

  /** The same data with other codes for categories, by column and code. */
  recode(maps: Maps): QuantizedMatrix {
    const { ptrs, values } = this.bins.cuts;
    const cuts = joinCuts(
      Array.from({ length: this.nCol }, (_, f) => {
        const own = values.subarray(ptrs[f]!, ptrs[f + 1]!);
        const map = maps[f] ?? null;
        if (map !== null) return own.reduce((most, code) => Math.max(most, map[code] || 0), 0);
        return this.bins.isCat?.[f] ? own.length - 1 : own;
      }),
    );
    return this.remake(Uint32Array.from({ length: this.nRow }, (_, r) => r), cuts, maps);
  }

  /** Makes the bins of some rows anew. The levels lead back to the same bins. */
  private remake(rows: Uint32Array, cuts: Cuts, maps: Maps | null): QuantizedMatrix {
    const { nCol, bins } = this;
    const width = Math.max(1, bins.sparse === null ? nCol : Math.ceil(this.nnz / this.nRow));
    const block = Math.max(1, Math.min(4096, Math.floor((1 << 20) / width)));
    const parts = function* (m: QuantizedMatrix): Generator<FeatureMatrix> {
      for (let begin = 0; begin < rows.length; begin += block) {
        const own = rows.subarray(begin, begin + block);
        yield bins.sparse === null ? m.denseRows(own, maps) : m.sparseRows(own, bins.sparse, maps);
      }
    };
    const sizes = new Float64Array(nCol);
    for (const part of parts(this)) columnSizes(part).forEach((n, f) => (sizes[f]! += n));
    const nnz = sizes.reduce((a, b) => a + b, 0);
    const out = new BinnedMatrix({ nRow: rows.length, nCol, nnz, sizes }, cuts, bins.isCat, true);
    for (const part of parts(this)) out.push(part);
    return new QuantizedMatrix(out, this.maxBin);
  }

  /** Levels of the given rows. */
  private denseRows(rows: Uint32Array, maps: Maps | null): DenseMatrix {
    const { nCol } = this;
    const values = new Float32Array(rows.length * nCol);
    rows.forEach((r, i) => fillRows(this, r, r + 1, values.subarray(i * nCol)));
    maps?.forEach((map, f) => {
      if (map !== null) for (let i = f; i < values.length; i += nCol) values[i] = map[values[i]!] ?? NaN;
    });
    return { kind: 'dense', nRow: rows.length, nCol, nnz: values.reduce((n, v) => (v === v ? n + 1 : n), 0), values };
  }

  /** The same for sparse data. */
  private sparseRows(rows: Uint32Array, { rowPtr, rowBins, featureOfBin }: SparseBins, maps: Maps | null): SparseMatrix {
    const indptr = new Uint32Array(rows.length + 1);
    const most = rows.reduce((n, r) => n + rowPtr[r + 1]! - rowPtr[r]!, 0);
    const indices = new Uint32Array(most);
    const values = new Float32Array(most);
    let at = 0;
    rows.forEach((r, i) => {
      for (let j = rowPtr[r]!; j < rowPtr[r + 1]!; ++j) {
        const f = featureOfBin[rowBins[j]!]!;
        const level = this.levels[rowBins[j]!]!;
        const map = maps?.[f] ?? null;
        const v = map === null ? level : map[level]!;
        if (v !== v) continue;
        indices[at] = f;
        values[at++] = v;
      }
      indptr[i + 1] = at;
    });
    return { kind: 'csr', nRow: rows.length, nCol: this.nCol, nnz: at, indptr, indices: indices.subarray(0, at), values: values.subarray(0, at) };
  }
}
