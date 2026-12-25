/** Reductions with the summation order of a single threaded XGBoost run. */
import type { Gradient } from '../tree/sampler.ts';
import type { Targets } from '../data/dataset.ts';
import { invalidData } from '../errors.ts';
import { RT_EPS } from './float.ts';

/** Rows that are added up before their sum joins the others. */
export const BLOCK = 2048;

/** Double precision sum of `term(i)`, accumulated block by block. */
function blockSum(n: number, term: (i: number) => number): number {
  let total = 0;
  for (let b = 0; b < n; b += BLOCK) {
    const e = Math.min(b + BLOCK, n);
    let local = 0;
    for (let i = b; i < e; ++i) local += term(i);
    total += local;
  }
  return total;
}

export function sum(v: ArrayLike<number>): number {
  let s = 0;
  for (let i = 0; i < v.length; ++i) s += v[i]!;
  return s;
}

/** Sum of the weights, or the number of rows without weights. */
export function sumWeights(weights: Float32Array | null, n: number): number {
  return weights === null ? n : sum(weights);
}

/** Mean of every label column in single precision, weighted when weights are present. */
export function columnMeans(labels: Targets, weights: Float32Array | null): Float32Array {
  const { values, cols } = labels;
  const n = cols === 0 ? 0 : values.length / cols;
  const out = new Float32Array(Math.max(cols, 1));
  const total = sumWeights(weights, n);
  if (weights !== null && !(total > 0)) throw invalidData('Weights must contain at least one non-zero value.');
  for (let j = 0; j < cols; ++j) {
    out[j] =
      weights === null
        ? blockSum(n, (i) => values[i * cols + j]! / total)
        : blockSum(n, (i) => (values[i * cols + j]! / total) * weights[i]!);
  }
  return out;
}

/** Optimal constant for every target given its gradients. */
export function fitStump(g: Gradient): Float32Array {
  const out = new Float32Array(g.k);
  for (let t = 0; t < g.k; ++t) {
    let sg = 0;
    let sh = 0;
    for (let at = 2 * t * g.n, e = at + 2 * g.n; at < e; at += 2) {
      sg += g.data[at]!;
      sh += g.data[at + 1]!;
    }
    out[t] = -sg / Math.max(sh, RT_EPS);
  }
  return out;
}

/** Single precision sum with the order of additions of NumPy. */
export function pairwiseSum(v: Float32Array): number {
  const f = Math.fround;
  const n = v.length;
  if (n > 128) {
    const half = Math.floor(n / 2);
    const cut = half - (half % 8);
    return f(pairwiseSum(v.subarray(0, cut)) + pairwiseSum(v.subarray(cut)));
  }
  let at = 0;
  let s = 0;
  if (n >= 8) {
    const lanes = v.slice(0, 8);
    for (at = 8; at + 8 <= n; at += 8) for (let k = 0; k < 8; ++k) lanes[k]! += v[at + k]!;
    const pair = (i: number): number => f(lanes[i]! + lanes[i + 1]!);
    s = f(f(pair(0) + pair(2)) + f(pair(4) + pair(6)));
  }
  for (; at < n; ++at) s = f(s + v[at]!);
  return s;
}
