/** Splits of rows for cross validation, equal to those of NumPy and scikit-learn for the same seed. */
import { XGBoostError, invalidData, invalidParam, show } from '../errors.ts';
import { Mt19937 } from '../math/random.ts';

/** Row numbers of one fold. */
export interface Fold {
  /** Rows to train on. */
  readonly train: ArrayLike<number>;
  /** Rows to evaluate on. */
  readonly test: ArrayLike<number>;
}

/** Uniform integer from 0 to `max` by masked rejection. */
function interval(rng: Mt19937, max: number): number {
  if (max === 0) return 0;
  const mask = 0xffffffff >>> Math.clz32(max);
  for (;;) {
    const v = (rng.next() & mask) >>> 0;
    if (v <= max) return v;
  }
}

function shuffle(rng: Mt19937, v: number[]): void {
  for (let i = v.length - 1; i > 0; --i) {
    const j = interval(rng, i);
    const t = v[i]!;
    v[i] = v[j]!;
    v[j] = t;
  }
}

/** Cuts a list into `n` parts whose sizes differ by at most one, larger parts first. */
function split(v: readonly number[], n: number): number[][] {
  const size = Math.floor(v.length / n);
  const extra = v.length % n;
  let at = 0;
  return Array.from({ length: n }, (_, k) => v.slice(at, (at += size + (k < extra ? 1 : 0))));
}

function checkFolds(nfold: number, n: number, what: string): void {
  if (!Number.isInteger(nfold) || nfold < 2) throw invalidParam(`\`nfold\` must be an integer of at least 2, received ${show(nfold)}.`);
  if (nfold > n) throw invalidData(`${nfold} folds need at least as many ${what}, the data has ${n}.`);
}

/** Folds over the numbers `0` to `n - 1`. */
export function kFold(n: number, nfold: number, seed: number | null, what = 'rows'): Fold[] {
  checkFolds(nfold, n, what);
  const idx = Array.from({ length: n }, (_, i) => i);
  if (seed !== null) shuffle(new Mt19937(seed), idx);
  const parts = split(idx, nfold);
  return parts.map((test, k) => ({ test, train: parts.flatMap((p, i) => (i === k ? [] : p)) }));
}

/** Folds that keep the share of every class. */
export function stratifiedKFold(labels: ArrayLike<number>, nfold: number, seed: number | null): Fold[] {
  checkFolds(nfold, labels.length, 'rows');
  const code = new Map<number, number>();
  const encoded = Array.from(labels, (v) => {
    if (!Number.isInteger(v)) throw invalidData(`Stratified folds need class numbers as labels, received ${v}.`);
    if (!code.has(v)) code.set(v, code.size);
    return code.get(v)!;
  });
  const nClass = code.size;
  const counts = new Array<number>(nClass).fill(0);
  for (const c of encoded) ++counts[c]!;
  if (counts.every((c) => c < nfold)) {
    throw new XGBoostError('ERR_INVALID_DATA', `${nfold} folds need a class with at least ${nfold} rows.`);
  }
  // Deals the sorted labels out like cards.
  const allocation = Array.from({ length: nfold }, () => new Array<number>(nClass).fill(0));
  let at = 0;
  counts.forEach((n, c) => {
    for (let i = 0; i < n; ++i) ++allocation[at++ % nfold]![c]!;
  });
  const rng = seed === null ? null : new Mt19937(seed);
  const testFold = new Array<number>(encoded.length);
  for (let c = 0; c < nClass; ++c) {
    const folds = allocation.flatMap((a, k) => new Array<number>(a[c]!).fill(k));
    if (rng !== null) shuffle(rng, folds);
    let next = 0;
    encoded.forEach((e, i) => {
      if (e === c) testFold[i] = folds[next++]!;
    });
  }
  return Array.from({ length: nfold }, (_, k) => {
    const train: number[] = [];
    const test: number[] = [];
    testFold.forEach((f, i) => (f === k ? test : train).push(i));
    return { train, test };
  });
}

/** Sum in the order NumPy adds, pairwise with blocks of up to 128 values. */
function pairwiseSum(v: readonly number[], at: number, n: number): number {
  if (n < 8) {
    let s = 0;
    for (let i = 0; i < n; ++i) s += v[at + i]!;
    return s;
  }
  if (n <= 128) {
    const r = v.slice(at, at + 8);
    let i = 8;
    for (; i < n - (n % 8); i += 8) for (let j = 0; j < 8; ++j) r[j]! += v[at + i + j]!;
    let s = r[0]! + r[1]! + (r[2]! + r[3]!) + (r[4]! + r[5]! + (r[6]! + r[7]!));
    for (; i < n; ++i) s += v[at + i]!;
    return s;
  }
  let half = Math.floor(n / 2);
  half -= half % 8;
  return pairwiseSum(v, at, half) + pairwiseSum(v, at + half, n - half);
}

/** Mean and population standard deviation. */
export function meanAndStd(v: readonly number[]): { mean: number; std: number } {
  const mean = pairwiseSum(v, 0, v.length) / v.length;
  const squares = v.map((x) => (x - mean) * (x - mean));
  return { mean, std: Math.sqrt(pairwiseSum(squares, 0, v.length) / v.length) };
}
