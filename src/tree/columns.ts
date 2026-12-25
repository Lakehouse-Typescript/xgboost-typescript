/** Sums of gradients by bin over columns of bins, in JavaScript. */
import type { BinArray } from '../data/matrix.ts';

/** Rows handled per block, small enough to keep gathered gradients in cache. */
export const BLOCK = 4096;

const gathered = new Float64Array(2 * BLOCK);

/** Reads the gradients of `rows[beg, beg + n)`, or of these rows themselves when null. */
export function gather(data: Float32Array, base: number, rows: Uint32Array | null, beg: number, n: number): void {
  const g = gathered;
  if (rows === null) {
    for (let i = 0, p = base + 2 * beg; i < 2 * n; ++i, ++p) g[i] = data[p]!;
    return;
  }
  for (let i = 0; i < n; ++i) {
    const p = base + 2 * rows[beg + i]!;
    g[2 * i] = data[p]!;
    g[2 * i + 1] = data[p + 1]!;
  }
}

function addOne(bins: BinArray, c0: number, rows: Uint32Array, beg: number, n: number, h: Float64Array, o0: number): void {
  const g = gathered;
  for (let i = 0; i < n; ++i) {
    const a = 2 * (o0 + bins[c0 + rows[beg + i]!]!);
    h[a]! += g[2 * i]!;
    h[a + 1]! += g[2 * i + 1]!;
  }
}

function addFour(
  bins: BinArray,
  c0: number,
  c1: number,
  c2: number,
  c3: number,
  rows: Uint32Array,
  beg: number,
  n: number,
  h: Float64Array,
  o0: number,
  o1: number,
  o2: number,
  o3: number,
): void {
  const g = gathered;
  for (let i = 0; i < n; ++i) {
    const r = rows[beg + i]!;
    const x = g[2 * i]!;
    const y = g[2 * i + 1]!;
    const a = 2 * (o0 + bins[c0 + r]!);
    h[a]! += x;
    h[a + 1]! += y;
    const b = 2 * (o1 + bins[c1 + r]!);
    h[b]! += x;
    h[b + 1]! += y;
    const c = 2 * (o2 + bins[c2 + r]!);
    h[c]! += x;
    h[c + 1]! += y;
    const d = 2 * (o3 + bins[c3 + r]!);
    h[d]! += x;
    h[d + 1]! += y;
  }
}

/** Kernels for consecutive rows, used at the root. */
function addOneAll(bins: BinArray, c0: number, n: number, h: Float64Array, o0: number): void {
  const g = gathered;
  for (let i = 0; i < n; ++i) {
    const a = 2 * (o0 + bins[c0 + i]!);
    h[a]! += g[2 * i]!;
    h[a + 1]! += g[2 * i + 1]!;
  }
}

function addFourAll(
  bins: BinArray,
  c0: number,
  c1: number,
  c2: number,
  c3: number,
  n: number,
  h: Float64Array,
  o0: number,
  o1: number,
  o2: number,
  o3: number,
): void {
  const g = gathered;
  for (let i = 0; i < n; ++i) {
    const x = g[2 * i]!;
    const y = g[2 * i + 1]!;
    const a = 2 * (o0 + bins[c0 + i]!);
    h[a]! += x;
    h[a + 1]! += y;
    const b = 2 * (o1 + bins[c1 + i]!);
    h[b]! += x;
    h[b + 1]! += y;
    const c = 2 * (o2 + bins[c2 + i]!);
    h[c]! += x;
    h[c + 1]! += y;
    const d = 2 * (o3 + bins[c3 + i]!);
    h[d]! += x;
    h[d + 1]! += y;
  }
}

/** Adds the gathered gradients of the rows `rows[beg, beg + n)` to the bins of every feature. */
export function addBlock(
  grid: BinArray,
  nRow: number,
  histPtr: Uint32Array,
  features: Uint32Array,
  rows: Uint32Array | null,
  beg: number,
  n: number,
  h: Float64Array,
): void {
  const nf = features.length;
  const quad = nf - (nf % 4);
  let j = 0;
  for (; j < quad; j += 4) {
    const f0 = features[j]!;
    const f1 = features[j + 1]!;
    const f2 = features[j + 2]!;
    const f3 = features[j + 3]!;
    const o0 = histPtr[f0]!;
    const o1 = histPtr[f1]!;
    const o2 = histPtr[f2]!;
    const o3 = histPtr[f3]!;
    if (rows === null) {
      addFourAll(grid, f0 * nRow + beg, f1 * nRow + beg, f2 * nRow + beg, f3 * nRow + beg, n, h, o0, o1, o2, o3);
    } else {
      addFour(grid, f0 * nRow, f1 * nRow, f2 * nRow, f3 * nRow, rows, beg, n, h, o0, o1, o2, o3);
    }
  }
  for (; j < nf; ++j) {
    const f = features[j]!;
    if (rows === null) addOneAll(grid, f * nRow + beg, n, h, histPtr[f]!);
    else addOne(grid, f * nRow, rows, beg, n, h, histPtr[f]!);
  }
}

/** Adds the rows `rows[beg, end)`, whose gradients stand at the same places in `pairs`. */
export function addColumns(
  grid: BinArray,
  nRow: number,
  histPtr: Uint32Array,
  features: Uint32Array,
  pairs: Float32Array,
  rows: Uint32Array,
  beg: number,
  end: number,
  h: Float64Array,
): void {
  for (let b = beg; b < end; b += BLOCK) {
    const n = Math.min(BLOCK, end - b);
    gather(pairs, 0, null, b, n);
    addBlock(grid, nRow, histPtr, features, rows, b, n, h);
  }
}
