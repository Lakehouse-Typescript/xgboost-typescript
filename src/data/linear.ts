/** Training data as linear models need it: column by column, next to the gradient of one output. */
import { branchIf, compile, END, F32, f32 as single, get, I32, i32, LOOP, set, tee, V128, v128, type WasmFunction } from '../math/wasm.ts';
import { limits } from '../threads/pool.ts';
import { fillColumns, type FeatureMatrix } from './matrix.ts';

const f32 = Math.fround;

/** Entries that the bias and the updater "coord_descent" sum up on their own before they add them to the rest. */
const BLOCK = 2048;
/** Rows that prediction passes through all columns. */
const ROWS_AT_ONCE = 4096;
/** Bytes in front of the columns, for the two sums. */
const HEAD = 16;
/** A grid takes over from this part of present values on, where it still needs little memory. */
const GRID_DENSITY = 0.25;

export interface LinearColumns {
  /** Whether {@link sum} can work in blocks. */
  readonly blocks: boolean;
  /** Gradient times column and hessian times squared column, summed up by {@link sum}. */
  readonly sums: Float64Array;
  /** Takes in the interleaved gradient pairs from `at` on, after a step of the bias. */
  load(pairs: Float32Array, at: number, step: number): void;
  sum(f: number, blocks: boolean): void;
  /** Lets the gradient follow a step of the weight of a column. */
  move(f: number, step: number): void;
  /** Adds the columns times their weights to a number for every row. Uses the place of the gradient. */
  project(weights: Float32Array, sums: Float32Array): void;
}

/** Sums of the gradient pairs from `at` on. */
export function sumPairs(pairs: Float32Array, at: number, n: number): { grad: number; hess: number } {
  let grad = 0;
  let hess = 0;
  for (let b = 0; b < n; b += BLOCK) {
    let bg = 0;
    let bh = 0;
    for (let i = b, e = Math.min(b + BLOCK, n); i < e; ++i) {
      const h = pairs[at + 2 * i + 1]!;
      if (!(h >= 0)) continue;
      bg += pairs[at + 2 * i]!;
      bh += h;
    }
    grad += bg;
    hess += bh;
  }
  return { grad, hess };
}

/** Gradient of a row after a step of the bias. */
function follow(g: number, h: number, step: number): number {
  return step === 0 ? g : f32(g + f32(h * step));
}

/** Moves an address to the next numbers. */
const advance = (address: number, bytes: number): number[] => [...get(address), ...i32.constant(bytes), ...i32.add, ...set(address)];

type Sum = (rows: number, end: number, values: number, pairs: number) => void;
type Move = (rows: number, end: number, values: number, pairs: number, step: number) => void;

/** Functions for the entries of one column. Rows with a negative hessian are left to JavaScript. */
function sparseKernels(): WasmFunction[] {
  const [rows, end, values, pairs] = [0, 1, 2, 3];
  const pair = [get(rows), i32.load(), i32.constant(3), i32.shiftLeft, get(pairs), i32.add];
  const next = [advance(values, 4), advance(rows, 4), get(rows), get(end), i32.less, branchIf(0), END];
  const [value, sums] = [4, 5];
  const [step, at] = [4, 5];
  return [
    {
      // sums += pairs[*rows] * v * [1, v]
      name: 'sum',
      params: [I32, I32, I32, I32],
      locals: [[2, V128]],
      code: [
        LOOP, get(sums), ...pair, v128.loadPair(), get(values), v128.loadSplat(), tee(value), v128.mulF32,
        get(value), single.constant(1), v128.replaceF32(0), v128.mulF32, v128.promote, v128.addF64, set(sums),
        ...next, i32.constant(0), get(sums), v128.store(),
      ],
    },
    {
      // pairs[*rows].grad += pairs[*rows].hess * v * step
      name: 'move',
      params: [I32, I32, I32, I32, F32],
      locals: [[1, I32]],
      code: [
        LOOP, ...pair, tee(at), get(at), single.load(),
        get(at), single.load(4), get(values), single.load(), single.mul, get(step), single.mul, single.add, single.store(), ...next,
      ],
    },
  ];
}
const instantiateSparse = compile<{ sum: Sum; move: Move }>(sparseKernels);

/** The present values with their rows. */
class SparseColumns implements LinearColumns {
  readonly blocks = true;
  readonly sums: Float64Array;
  private readonly pairs: Float32Array;
  private readonly rows: Uint32Array;
  private readonly values: Float32Array;
  private readonly colPtr: Float64Array;
  private readonly kernel: { sum: Sum; move: Move } | null;
  /** Whether some row has a negative hessian and takes no part. */
  private negative = false;

  constructor(m: FeatureMatrix) {
    const { nRow, nnz } = m;
    const bytes = HEAD + 8 * nRow + 8 * nnz;
    const wasm = nnz < limits.kernel ? null : instantiateSparse(bytes);
    const buffer = wasm?.buffer ?? new ArrayBuffer(bytes);
    this.kernel = wasm?.calls ?? null;
    this.sums = new Float64Array(buffer, 0, 2);
    this.pairs = new Float32Array(buffer, HEAD, 2 * nRow);
    this.rows = new Uint32Array(buffer, HEAD + 8 * nRow, nnz);
    this.values = new Float32Array(buffer, HEAD + 8 * nRow + 4 * nnz, nnz);
    this.colPtr = fillColumns(m, this.rows, this.values);
  }

  load(from: Float32Array, at: number, step: number): void {
    const { pairs } = this;
    this.negative = false;
    for (let i = 0; i < pairs.length; i += 2) {
      const h = from[at + i + 1]!;
      if (h < 0) this.negative = true;
      pairs[i] = follow(from[at + i]!, h, step);
      pairs[i + 1] = h;
    }
  }

  sum(f: number, blocks: boolean): void {
    const { sums } = this;
    const end = this.colPtr[f + 1]!;
    const block = blocks ? BLOCK : Infinity;
    let grad = 0;
    let hess = 0;
    for (let b = this.colPtr[f]!; b < end; b += block) {
      this.sumRange(b, Math.min(b + block, end));
      grad += sums[0]!;
      hess += sums[1]!;
    }
    sums[0] = grad;
    sums[1] = hess;
  }

  /** Sums of the entries from `begin` to `end`. */
  private sumRange(begin: number, end: number): void {
    const { sums, pairs, rows, values, kernel } = this;
    if (kernel !== null && !this.negative) {
      kernel.sum(rows.byteOffset + 4 * begin, rows.byteOffset + 4 * end, values.byteOffset + 4 * begin, HEAD);
      return;
    }
    let grad = 0;
    let hess = 0;
    for (let j = begin; j < end; ++j) {
      const at = 2 * rows[j]!;
      const h = pairs[at + 1]!;
      if (h < 0) continue;
      const v = values[j]!;
      grad += f32(pairs[at]! * v);
      hess += f32(f32(h * v) * v);
    }
    sums[0] = grad;
    sums[1] = hess;
  }

  move(f: number, step: number): void {
    const { pairs, rows, values, kernel } = this;
    const begin = this.colPtr[f]!;
    const end = this.colPtr[f + 1]!;
    if (begin === end) return;
    if (kernel !== null && !this.negative) {
      kernel.move(rows.byteOffset + 4 * begin, rows.byteOffset + 4 * end, values.byteOffset + 4 * begin, HEAD, step);
      return;
    }
    for (let j = begin; j < end; ++j) {
      const at = 2 * rows[j]!;
      const h = pairs[at + 1]!;
      if (!(h < 0)) pairs[at]! += f32(f32(h * values[j]!) * step);
    }
  }

  project(weights: Float32Array, out: Float32Array): void {
    const { pairs } = this;
    this.negative = false;
    for (let i = 0; i < out.length; ++i) {
      pairs[2 * i] = out[i]!;
      pairs[2 * i + 1] = 1;
    }
    for (let f = 0; f < weights.length; ++f) this.move(f, weights[f]!);
    for (let i = 0; i < out.length; ++i) out[i] = pairs[2 * i]!;
  }
}

type GridStep = (moving: number, column: number, grad: number, end: number, hess: number, step: number) => void;
type ProjectOne = (column: number, weight: number, sums: number, end: number) => void;
type ProjectFour = (
  column0: number, weight0: number, column1: number, weight1: number, column2: number, weight2: number, column3: number, weight3: number,
  sums: number, end: number,
) => void;
interface GridExports {
  sum: GridStep;
  moveAndSum: GridStep;
  one: ProjectOne;
  four: ProjectFour;
}

/** Four times -0, the number that changes no other when added. */
const NOTHING = v128.constant(Float32Array.of(-0, -0, -0, -0));

/**
 * Four rows at a time: lets the gradient follow the step of the column `moving` and adds up `column`.
 * The sums have to wait for each other, and all the rest is done in that time.
 */
function gridStep(name: string, moves: boolean): WasmFunction {
  const [moving, column, grad, end, hess, step] = [0, 1, 2, 3, 4, 5];
  const [g, h, v, absent, sums, gv, hv, two, steps] = [6, 7, 8, 9, 10, 11, 12, 13, 14];
  /** Replaces the numbers on the stack in rows without a value or with a negative hessian. */
  const present = (values: number): number[][] => [NOTHING, get(values), get(values), v128.equalF32, get(absent), v128.andNot, v128.select];
  const addTwo = (a: number, b: number): number[][] => [
    get(gv), get(hv), v128.words(a, 4 + a, b, 4 + b), tee(two), v128.promote, v128.addF64,
    get(two), get(two), v128.words(2, 3, 2, 3), v128.promote, v128.addF64,
  ];
  const code = [LOOP, get(hess), v128.load(), tee(h), v128.constant(new Float32Array(4)), v128.lessF32, set(absent)];
  code.push(get(grad), v128.load(), set(g));
  if (moves) {
    code.unshift(get(step), v128.splatF32, set(steps));
    code.push(get(moving), v128.load(), set(v), get(grad), get(g));
    code.push(get(h), get(v), v128.mulF32, get(steps), v128.mulF32, ...present(v), v128.addF32, tee(g), v128.store());
  }
  code.push(get(column), v128.load(), set(v), get(g), get(v), v128.mulF32, ...present(v), set(gv));
  code.push(get(h), get(v), v128.mulF32, get(v), v128.mulF32, ...present(v), set(hv));
  code.push(get(sums), ...addTwo(0, 1), ...addTwo(2, 3), set(sums));
  code.push(advance(moving, 16), advance(column, 16), advance(hess, 16), advance(grad, 16));
  code.push(get(grad), get(end), i32.less, branchIf(0), END, i32.constant(0), get(sums), v128.store());
  return { name, params: [I32, I32, I32, I32, I32, F32], locals: [[9, V128]], code };
}

/** Adds columns times weights to the sums of all rows, one column after the other. */
function gridProject(name: string, columns: number): WasmFunction {
  const sums = 2 * columns;
  const [end, v] = [sums + 1, sums + 2];
  const code = [LOOP, get(sums), get(sums), v128.load()];
  for (let c = 0; c < columns; ++c) {
    code.push(get(2 * c), v128.load(), tee(v), get(2 * c + 1), v128.splatF32, v128.mulF32);
    code.push(NOTHING, get(v), get(v), v128.equalF32, v128.select, v128.addF32, advance(2 * c, 16));
  }
  code.push(v128.store(), advance(sums, 16), get(sums), get(end), i32.less, branchIf(0), END);
  const params = [...Array.from({ length: columns }, () => [I32, F32]).flat(), I32, I32];
  return { name, params, locals: [[1, V128]], code };
}
const instantiateGrid = compile<GridExports>(() => [
  gridStep('sum', false),
  gridStep('moveAndSum', true),
  gridProject('one', 1),
  gridProject('four', 4),
]);

/** All cells, with NaN for missing values. */
class GridColumns implements LinearColumns {
  readonly blocks: boolean;
  readonly sums: Float64Array;
  /** Bytes of a column. */
  private readonly size: number;
  private readonly kernel: GridExports;
  private readonly grad: Float32Array;
  private readonly hess: Float32Array;
  /** The step that the gradient takes together with the next sums, with its column. */
  private moving = -1;
  private step = 0;

  private constructor({ nRow, nCol, nnz }: FeatureMatrix, kernel: GridExports, buffer: ArrayBuffer, size: number) {
    // The columns come first, then the gradient and the hessian.
    const after = HEAD + nCol * size;
    this.blocks = nnz === nRow * nCol;
    this.size = size;
    this.kernel = kernel;
    this.sums = new Float64Array(buffer, 0, 2);
    this.grad = new Float32Array(buffer, after, nRow);
    this.hess = new Float32Array(buffer, after + size, nRow);
  }

  /** Returns null when a grid is unavailable or of no use. */
  static create(m: FeatureMatrix): GridColumns | null {
    const { nRow, nCol, nnz } = m;
    if (nRow * nCol < limits.kernel || nnz < GRID_DENSITY * nRow * nCol) return null;
    const rows = Math.ceil(nRow / 4) * 4;
    const wasm = instantiateGrid(HEAD + 4 * rows * (nCol + 2));
    if (wasm === null) return null;
    const cells = new Float32Array(wasm.buffer, HEAD, rows * nCol).fill(NaN);
    if (m.kind === 'dense') {
      for (let b = 0; b < nRow; b += 64) {
        const e = Math.min(b + 64, nRow);
        for (let f = 0; f < nCol; ++f) for (let r = b; r < e; ++r) cells[f * rows + r] = m.values[r * nCol + f]!;
      }
    } else {
      for (let r = 0; r < nRow; ++r) for (let j = m.indptr[r]!; j < m.indptr[r + 1]!; ++j) cells[m.indices[j]! * rows + r] = m.values[j]!;
    }
    return new GridColumns(m, wasm.calls, wasm.buffer, 4 * rows);
  }

  load(from: Float32Array, at: number, step: number): void {
    const { grad, hess } = this;
    this.moving = -1;
    for (let i = 0; i < grad.length; ++i) {
      const h = from[at + 2 * i + 1]!;
      grad[i] = follow(from[at + 2 * i]!, h, step);
      hess[i] = h;
    }
  }

  private address(f: number): number {
    return HEAD + f * this.size;
  }

  sum(f: number, blocks: boolean): void {
    const { sums, moving, kernel } = this;
    const run = moving < 0 ? kernel.sum : kernel.moveAndSum;
    const from = this.address(Math.max(moving, 0));
    const column = this.address(f);
    const grad = this.grad.byteOffset;
    const hess = this.hess.byteOffset;
    const block = blocks ? 4 * BLOCK : this.size;
    let g = 0;
    let h = 0;
    for (let b = 0; b < this.size; b += block) {
      run(from + b, column + b, grad + b, grad + Math.min(b + block, this.size), hess + b, this.step);
      g += sums[0]!;
      h += sums[1]!;
    }
    sums[0] = g;
    sums[1] = h;
    this.moving = -1;
  }

  move(f: number, step: number): void {
    // Every step of a column follows its sums, so there is no other one left.
    this.moving = f;
    this.step = step;
  }

  project(weights: Float32Array, out: Float32Array): void {
    const { grad, kernel, size } = this;
    const n = weights.length;
    const first = grad.byteOffset;
    grad.set(out);
    for (let b = 0; b < size; b += 4 * ROWS_AT_ONCE) {
      const from = first + b;
      const to = first + Math.min(b + 4 * ROWS_AT_ONCE, size);
      let f = 0;
      for (; f + 3 < n; f += 4) {
        const at = this.address(f) + b;
        kernel.four(at, weights[f]!, at + size, weights[f + 1]!, at + 2 * size, weights[f + 2]!, at + 3 * size, weights[f + 3]!, from, to);
      }
      for (; f < n; ++f) kernel.one(this.address(f) + b, weights[f]!, from, to);
    }
    out.set(grad);
  }
}

/** Chooses the better layout. */
export function linearColumns(m: FeatureMatrix, blocks: boolean): LinearColumns {
  // Blocks count present values, and in a grid with missing ones they would end at any row.
  const grid = blocks && m.nnz !== m.nRow * m.nCol ? null : GridColumns.create(m);
  return grid ?? new SparseColumns(m);
}
