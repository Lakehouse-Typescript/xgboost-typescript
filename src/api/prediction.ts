/** Result container of all predictions. */
import { invalidData } from '../errors.ts';

/** Numbers nested to the depth of the shape they came from. */
export type NestedNumbers = number | NestedNumbers[];

/**
 * Predictions of a model: a `Float32Array` in row-major order that also knows its shape.
 *
 * Single output models give one value per row, so `predictions[i]` is the prediction of row `i`.
 * Everything a `Float32Array` offers works as usual, and derived arrays (`map`, `slice`, ...) are
 * plain `Float32Array`s.
 *
 * @example
 * ```ts
 * const p = booster.predict(dtest); // multi class model
 * p.shape; // [rows, classes]
 * p.row(0); // probabilities of the first row
 * p.get(0, 2); // probability of class 2 for the first row
 * p.toArray(2); // number[][]
 * ```
 */
export class Prediction<Row extends NestedNumbers = NestedNumbers> extends Float32Array {
  /** Size of every dimension. The first one is the number of rows. */
  readonly shape: readonly number[];

  constructor(values: Float32Array, shape: readonly number[]) {
    super(values.buffer as ArrayBuffer, values.byteOffset, values.length);
    this.shape = shape;
  }

  static get [Symbol.species](): Float32ArrayConstructor {
    return Float32Array;
  }

  /** Values of row `i` as a view. */
  row(i: number): Float32Array {
    const rows = this.shape[0] ?? 0;
    if (!Number.isInteger(i) || i < 0 || i >= rows) throw invalidData(`Row ${i} lies outside of the ${rows} rows.`);
    const width = this.stride();
    return new Float32Array(this.buffer, this.byteOffset + 4 * i * width, width);
  }

  /** All rows as views. */
  rows(): Float32Array[] {
    const rows = new Array<Float32Array>(this.shape[0] ?? 0);
    const width = this.stride();
    const { buffer, byteOffset } = this;
    for (let i = 0; i < rows.length; ++i) {
      rows[i] = new Float32Array(buffer, byteOffset + 4 * i * width, width);
    }
    return rows;
  }

  /** Value at a position, one index per dimension. `undefined` outside of the shape. */
  get(...index: number[]): number | undefined {
    if (index.length !== this.shape.length) return undefined;
    let at = 0;
    for (let d = 0; d < this.shape.length; ++d) {
      const i = index[d]!;
      if (!Number.isInteger(i) || i < 0 || i >= this.shape[d]!) return undefined;
      at = at * this.shape[d]! + i;
    }
    return this[at];
  }

  /**
   * Copy as plain nested arrays: `number[]` for one dimension, `number[][]` for two and so on. Give the
   * number of dimensions you expect to get exactly that type.
   */
  toArray(): Row[];
  toArray(dimensions: 1): number[];
  toArray(dimensions: 2): number[][];
  toArray(dimensions: 3): number[][][];
  toArray(dimensions: 4): number[][][][];
  toArray(dimensions = this.shape.length): NestedNumbers[] {
    const { shape } = this;
    if (dimensions !== shape.length) {
      throw invalidData(`The predictions have the shape [${shape.join(', ')}] with ${shape.length} dimensions, not ${dimensions}.`);
    }
    const build = (d: number, at: number, step: number): NestedNumbers[] => {
      const size = shape[d]!;
      const result = new Array<NestedNumbers>(size);
      if (d === shape.length - 1) {
        for (let i = 0; i < size; ++i) result[i] = this[at + i]!;
      } else if (size > 0) {
        const inner = step / size;
        for (let i = 0; i < size; ++i) result[i] = build(d + 1, at + i * inner, inner);
      }
      return result;
    };
    return build(0, 0, this.length);
  }

  /** Nested arrays for `JSON.stringify`, see {@link Prediction.toArray}. */
  toJSON(): Row[] {
    return this.toArray();
  }

  private stride(): number {
    let n = 1;
    for (let d = 1; d < this.shape.length; ++d) n *= this.shape[d]!;
    return n;
  }
}
