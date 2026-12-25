import { limits } from '../threads/pool.ts';
import { branchIf, compile, compileShared, END, get, I32, i32, i64, LOOP, set, tee, V128, v128, type WasmFunction } from '../math/wasm.ts';
import type { Gradient } from './sampler.ts';

/**
 * The loops over the rows of a node in WebAssembly, on bins of one and of two bytes.
 *
 * One SIMD instruction adds gradient and hessian to a histogram together, in the order and with the
 * precision of the JavaScript loops in `hist.ts`, so both give the same bits. There is a function for
 * one feature and one for four:
 *
 *     for (; rows < end; rows += 4, pairs += 8) {
 *       const v = f64x2(pairs);
 *       hist0[bins0[*rows]] += v;
 *       hist1[bins1[*rows]] += v; …
 *     }
 */

/** Parameters: address of the bins and of the histogram for every feature, then rows, end of rows and pairs. */
function kernel(name: string, features: number, wide: boolean): WasmFunction {
  const rows = 2 * features;
  const [end, pairs, row, slot, pair] = [rows + 1, rows + 2, rows + 3, rows + 4, rows + 5];
  const bin = wide ? i32.loadU16() : i32.loadU8();
  const code = [LOOP, get(rows), i32.load(), ...(wide ? [i32.constant(1), i32.shiftLeft] : []), set(row)];
  code.push(get(pairs), v128.loadPair(), v128.promote, set(pair));
  for (let f = 0; f < features; ++f) {
    code.push(get(2 * f), get(row), i32.add, bin, i32.constant(4), i32.shiftLeft, get(2 * f + 1), i32.add, tee(slot));
    code.push(get(slot), v128.load(), get(pair), v128.addF64, v128.store());
  }
  code.push(get(pairs), i32.constant(8), i32.add, set(pairs));
  code.push(get(rows), i32.constant(4), i32.add, tee(rows), get(end), i32.less, branchIf(0), END);
  return { name, params: Array.from({ length: rows + 3 }, () => I32), locals: [[2, I32], [1, V128]], code };
}

/**
 * Puts the gradients of some rows side by side:
 *
 *     for (; rows < end; rows += 4, pairs += 8) *pairs = data[*rows];
 */
const gather: WasmFunction = {
  name: 'gather',
  params: [I32, I32, I32, I32],
  locals: [],
  code: [
    LOOP,
    get(3), get(2), get(0), i32.load(), i32.constant(3), i32.shiftLeft, i32.add, i64.load(), i64.store(),
    get(3), i32.constant(8), i32.add, set(3),
    get(0), i32.constant(4), i32.add, tee(0), get(1), i32.less, branchIf(0),
    END,
  ],
};

/**
 * Tells the rows that go left from the others. Both sides get every row, and only one of them moves on:
 *
 *     for (; rows < end; rows += 4) {
 *       *left = *right = *rows;
 *       const step = 4 * goLeft[bins[*rows]];
 *       left += step;
 *       right += 4 - step;
 *     }
 *     return left;
 */
function divider(name: string, wide: boolean): WasmFunction {
  const [rows, end, bins, goLeft, left, right, row, step] = [0, 1, 2, 3, 4, 5, 6, 7];
  const bin = wide ? [get(row), i32.constant(1), i32.shiftLeft, i32.add, i32.loadU16()] : [get(row), i32.add, i32.loadU8()];
  const code = [
    LOOP,
    get(left), get(rows), i32.load(), tee(row), i32.store(), get(right), get(row), i32.store(),
    get(goLeft), get(bins), ...bin, i32.add, i32.loadU8(), i32.constant(2), i32.shiftLeft, tee(step),
    get(left), i32.add, set(left), get(right), i32.constant(4), i32.add, get(step), i32.sub, set(right),
    get(rows), i32.constant(4), i32.add, tee(rows), get(end), i32.less, branchIf(0),
    END,
    get(left),
  ];
  return { name, params: [I32, I32, I32, I32, I32, I32], result: I32, locals: [[2, I32]], code };
}

type AddOne = (bins: number, hist: number, rows: number, end: number, pairs: number) => void;
type AddFour = (
  bins0: number, hist0: number, bins1: number, hist1: number, bins2: number, hist2: number, bins3: number, hist3: number,
  rows: number, end: number, pairs: number,
) => void;

type Divide = (rows: number, end: number, bins: number, goLeft: number, left: number, right: number) => number;

export interface HistExports {
  one1: AddOne;
  four1: AddFour;
  one2: AddOne;
  four2: AddFour;
  gather(rows: number, end: number, data: number, pairs: number): void;
  divide1: Divide;
  divide2: Divide;
}

const kernels = (): WasmFunction[] => [
  kernel('one1', 1, false),
  kernel('four1', 4, false),
  kernel('one2', 1, true),
  kernel('four2', 4, true),
  gather,
  divider('divide1', false),
  divider('divide2', true),
];
const instantiate = compile<HistExports>(kernels);
type Wasm = NonNullable<ReturnType<typeof instantiate>>;
/** The same on memory of several threads. */
export const histKernels = compileShared<HistExports>(kernels);

/** Adds the rows from the address `rows` to `end` to the bins of every feature. All places are addresses. */
export function addFeatures(
  calls: HistExports,
  wide: boolean,
  grid: number,
  nRow: number,
  histPtr: Uint32Array,
  hist: number,
  features: Uint32Array,
  rows: number,
  end: number,
  pairs: number,
): void {
  const one = wide ? calls.one2 : calls.one1;
  const four = wide ? calls.four2 : calls.four1;
  const stride = wide ? 2 * nRow : nRow;
  const nf = features.length;
  let j = 0;
  for (; j + 3 < nf; j += 4) {
    const f0 = features[j]!;
    const f1 = features[j + 1]!;
    const f2 = features[j + 2]!;
    const f3 = features[j + 3]!;
    four(
      grid + f0 * stride, hist + 16 * histPtr[f0]!, grid + f1 * stride, hist + 16 * histPtr[f1]!,
      grid + f2 * stride, hist + 16 * histPtr[f2]!, grid + f3 * stride, hist + 16 * histPtr[f3]!,
      rows, end, pairs,
    );
  }
  for (; j < nf; ++j) one(grid + features[j]! * stride, hist + 16 * histPtr[features[j]!]!, rows, end, pairs);
}

/** Writes the rows from the address `rows` to `end` to the places of those that go left and right. Returns how many go left. */
export function divideRows(
  calls: HistExports,
  wide: boolean,
  rows: number,
  end: number,
  bins: number,
  goLeft: number,
  left: number,
  right: number,
): number {
  // The loop runs at least once.
  if (rows === end) return 0;
  // Addresses come back as signed numbers.
  return (((wide ? calls.divide2 : calls.divide1)(rows, end, bins, goLeft, left, right) - left) >>> 0) / 4;
}

/** The next address where any number can stand. */
export const align = (address: number): number => 8 * Math.ceil(address / 8);

/** Rows per call, small enough to keep the gradients in cache. */
const BLOCK = 4096;

/** Addresses in the memory of a kernel, which starts with a histogram. */
interface Places {
  readonly wide: boolean;
  /** Gradients of a block of rows, or those of its rows that go right. */
  readonly block: number;
  /** The side of every bin. */
  readonly goLeft: number;
  readonly rows: number;
  readonly grid: number;
  /** The gradient itself, where there is room. */
  readonly gradient: number | null;
}

/** Bins of a matrix inside WebAssembly memory, with room for the rows and the gradient of one tree. */
export class HistKernel {
  /** Column-major bins with any content, all of which the caller sets. */
  readonly grid: Uint8Array | Uint16Array;
  /** The rows by node. Every tree starts them anew. */
  readonly rows: Uint32Array;
  private readonly wasm: Wasm;
  private readonly hist: Float64Array;
  private readonly pairs: Float32Array;
  private readonly right: Uint32Array;
  private readonly goLeft: Uint8Array;
  private readonly gradient: Float32Array | null;
  /** Whether the gradient of the tree is in this memory. */
  private loaded = false;

  private constructor(wasm: Wasm, places: Places, nRow: number, nCol: number) {
    const { buffer } = wasm;
    this.wasm = wasm;
    this.hist = new Float64Array(buffer, 0, places.block / 8);
    this.pairs = new Float32Array(buffer, places.block, 2 * BLOCK);
    this.right = new Uint32Array(buffer, places.block, BLOCK);
    this.goLeft = new Uint8Array(buffer, places.goLeft, places.rows - places.goLeft);
    this.rows = new Uint32Array(buffer, places.rows, nRow);
    this.grid = new (places.wide ? Uint16Array : Uint8Array)(buffer, places.grid, nRow * nCol);
    this.gradient = places.gradient === null ? null : new Float32Array(buffer, places.gradient, 2 * nRow);
  }

  /** Returns null when a kernel is unavailable or of no use. The new one takes over the memory of `spare`, if that is enough. */
  static create(nRow: number, nCol: number, slots: number, histSize: number, spare: HistKernel | null = null): HistKernel | null {
    const cells = nRow * nCol;
    if (cells < limits.kernel || slots > 65536) return null;
    const wide = slots > 256;
    const block = 16 * histSize;
    const goLeft = block + 8 * BLOCK;
    // Missing values have a side as well.
    const rows = goLeft + align(slots + 1);
    const grid = rows + 4 * nRow;
    const end = align(grid + cells * (wide ? 2 : 1));
    const find = (bytes: number): Wasm | null => (spare !== null && spare.wasm.buffer.byteLength >= bytes ? spare.wasm : instantiate(bytes));
    const whole = find(end + 8 * nRow);
    const wasm = whole ?? find(end);
    return wasm === null ? null : new HistKernel(wasm, { wide, block, goLeft, rows, grid, gradient: whole === null ? null : end }, nRow, nCol);
  }

  /** Gets ready for a tree with this gradient. */
  load({ k, data }: Gradient): void {
    this.loaded = k === 1 && this.gradient !== null;
    if (this.loaded) this.gradient!.set(data);
  }

  /** Whether the work outweighs moving the histogram. */
  worthwhile(rows: number, features: number): boolean {
    return rows * features > this.hist.length;
  }

  /** Writes the sums over `rows[beg, end)` for one target of the gradient, which was loaded before, to an empty histogram. */
  build(histPtr: Uint32Array, features: Uint32Array, { data }: Gradient, target: number, beg: number, end: number, out: Float64Array): void {
    const { hist, pairs, grid, rows, gradient, loaded } = this;
    const { calls } = this.wasm;
    const nRow = rows.length;
    // A node with all rows has them in their order.
    const all = loaded && end - beg === nRow;
    hist.fill(0);
    for (let b = beg; b < end; b += BLOCK) {
      const e = Math.min(b + BLOCK, end);
      const first = rows.byteOffset + 4 * b;
      const last = rows.byteOffset + 4 * e;
      let from = pairs.byteOffset;
      if (all) from = gradient!.byteOffset + 8 * b;
      else if (loaded) calls.gather(first, last, gradient!.byteOffset, from);
      else {
        for (let i = b, to = 0; i < e; ++i, to += 2) {
          const p = 2 * (target * nRow + rows[i]!);
          pairs[to] = data[p]!;
          pairs[to + 1] = data[p + 1]!;
        }
      }
      addFeatures(calls, grid.BYTES_PER_ELEMENT === 2, grid.byteOffset, nRow, histPtr, hist.byteOffset, features, first, last, from);
    }
    out.set(hist);
  }

  /** Stable partition of `rows[beg, end)` by the bins of a feature. Returns where those that go right begin, which pass through `scratch`. */
  split(f: number, goLeft: Uint8Array, beg: number, end: number, scratch: Uint32Array): number {
    const { grid, rows, right } = this;
    const { calls } = this.wasm;
    const bytes = grid.BYTES_PER_ELEMENT;
    const bins = grid.byteOffset + f * rows.length * bytes;
    this.goLeft.set(goLeft);
    let l = beg;
    let r = 0;
    for (let b = beg; b < end; b += BLOCK) {
      const e = Math.min(b + BLOCK, end);
      const n = divideRows(calls, bytes === 2, rows.byteOffset + 4 * b, rows.byteOffset + 4 * e, bins, this.goLeft.byteOffset, rows.byteOffset + 4 * l, right.byteOffset);
      scratch.set(right.subarray(0, e - b - n), r);
      l += n;
      r += e - b - n;
    }
    rows.set(scratch.subarray(0, r), l);
    return l;
  }
}
