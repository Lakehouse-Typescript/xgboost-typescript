/** Row access for prediction with one slot per model feature. */
import type { Dataset } from '../data/dataset.ts';
import { fillRows } from '../data/matrix.ts';
import { unsupported } from '../errors.ts';

/** Room for the predictions of all rows. */
export function allocate(rows: number, valuesPerRow: number): Float32Array {
  try {
    return new Float32Array(rows * valuesPerRow);
  } catch (e) {
    throw unsupported(`There is no room for ${rows} rows with ${valuesPerRow} values each. Predict fewer rows at a time.`, e);
  }
}

/** Most rows that prediction handles at once. */
export const BLOCK_ROWS = 256;
/** Values of a block, unless a few rows need more. */
const BLOCK_VALUES = 1 << 22;
const FEWEST_ROWS = 16;

/** Reads rows block by block. Absent values are NaN, category codes are those of the model. */
export class RowReader {
  readonly width: number;
  /** Number of rows to load at once. */
  readonly blockRows: number;
  /** Values of the current block. */
  values: Float32Array;
  /** Position of the first row of the block in {@link values}. */
  base = 0;
  private begin = 0;
  private end = 0;
  private readonly data: Dataset;
  private readonly recode: readonly (Float32Array | null)[] | null;
  /** Columns that anybody reads, null for all. */
  private readonly columns: Uint32Array | null;
  private readonly direct: boolean;

  constructor(data: Dataset, width: number, recode: readonly (Float32Array | null)[] | null, columns: Uint32Array | null, mostRows: number) {
    this.data = data;
    this.width = width;
    this.recode = recode;
    this.columns = columns;
    const m = data.data;
    this.direct = m.kind === 'dense' && recode === null;
    const fitting = this.direct ? Infinity : Math.max(FEWEST_ROWS, Math.floor(BLOCK_VALUES / width));
    this.blockRows = Math.max(1, Math.min(data.nRow, mostRows, fitting));
    this.values = m.kind === 'dense' && this.direct ? m.values : new Float32Array(this.blockRows * width);
  }

  /** Loads rows `begin` to `end`, at most {@link blockRows} of them. */
  load(begin: number, end: number): void {
    const { width } = this;
    if (this.direct) {
      this.base = begin * width;
      return;
    }
    if (begin === this.begin && end === this.end) return;
    const out = this.values;
    // Only reuse slots that were initialized by the previous load.
    const previous = this.end - this.begin >= end - begin ? this.begin : -1;
    fillRows(this.data.data, begin, end, out, this.columns, previous);
    this.begin = begin;
    this.end = end;
    const { recode } = this;
    if (recode === null) return;
    for (let f = 0; f < recode.length; ++f) {
      const map = recode[f]!;
      if (map === null) continue;
      for (let r = 0, at = f; r < end - begin; ++r, at += width) {
        const c = Math.trunc(out[at]!);
        if (c >= 0 && c < map.length) out[at] = map[c]!;
      }
    }
  }
}
