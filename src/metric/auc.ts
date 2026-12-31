/** Area under the ROC and the precision-recall curve for binary, multi-class and ranking tasks. */
import type { Targets, Dataset } from '../data/dataset.ts';
import { invalidData } from '../errors.ts';
import { log } from '../math/double.ts';
import { RT_EPS } from '../math/float.ts';
import { argsortStable } from '../math/sort.ts';
import { BaseMetric, rowWeightsOnly } from './metric.ts';

const f32 = Math.fround;

interface Area {
  fp: number;
  tp: number;
  auc: number;
}
type Weights = Float32Array | null;

function pick(from: Float32Array, order: Uint32Array): Float32Array {
  const out = new Float32Array(order.length);
  for (let i = 0; i < out.length; ++i) out[i] = from[order[i]!]!;
  return out;
}

function curveArea(
  preds: Float32Array,
  labels: Float32Array,
  weights: Weights,
  area: (fpPrev: number, fp: number, tpPrev: number, tp: number) => number,
): Area {
  const order = argsortStable(preds, true);
  const p = pick(preds, order);
  const y = pick(labels, order);
  const ws = weights === null ? p.slice().fill(1) : pick(weights, order);
  let auc = 0;
  let fp = (1 - y[0]!) * ws[0]!;
  let tp = f32(y[0]! * ws[0]!);
  let tpPrev = 0;
  let fpPrev = 0;
  for (let i = 1; i < p.length; ++i) {
    if (p[i] !== p[i - 1]) {
      auc += area(fpPrev, fp, tpPrev, tp);
      tpPrev = tp;
      fpPrev = fp;
    }
    const w = ws[i]!;
    fp += f32(f32(1 - y[i]!) * w);
    tp += f32(y[i]! * w);
  }
  auc += area(fpPrev, fp, tpPrev, tp);
  return fp <= 0 || tp <= 0 ? { fp: 0, tp: 0, auc: 0 } : { fp, tp, auc };
}

function rocArea(preds: Float32Array, labels: Float32Array, weights: Weights): Area {
  return curveArea(preds, labels, weights, (x0, x1, y0, y1) => Math.abs(x0 - x1) * (y0 + y1) * 0.5);
}

function prArea(preds: Float32Array, labels: Float32Array, weights: Weights): Area {
  let pos = 0;
  let neg = 0;
  for (let i = 0; i < labels.length; ++i) {
    const w = weights === null ? 1 : weights[i]!;
    pos += f32(w * labels[i]!);
    neg += f32(w * f32(1 - labels[i]!));
  }
  if (pos <= 0 || neg <= 0) return { fp: 1, tp: 1, auc: NaN };
  const { auc } = curveArea(preds, labels, weights, (fpPrev, fp, tpPrev, tp) => {
    const prPrev = tpPrev / pos;
    const pr = tp / pos;
    let a = 1;
    let b = 0;
    if (tp !== tpPrev) {
      const h = (fp - fpPrev) / (tp - tpPrev);
      a = h + 1;
      b = (fpPrev - h * tpPrev) / pos;
    }
    if (b !== 0) return (pr - prPrev - (b / a) * (log(a * pr + b) - log(a * prPrev + b))) / a;
    return (pr - prPrev) / a;
  });
  return { fp: 1, tp: 1, auc };
}

/** Pair-by-pair summation for short groups and weights that can round during addition. */
function pairArea(scores: Float32Array, n: number, w2: number): number {
  let auc = 0;
  let total = 0;
  const half = f32(0.5 * w2);
  for (let i = 0; i < n; ++i) {
    for (let j = i + 1; j < n; ++j) {
      const d = scores[i]! - scores[j]!;
      if (d > 0) {
        auc += w2;
      } else if (d === 0) {
        auc += half;
      }
      total += w2;
    }
  }
  return auc / total;
}

/** Can a double hold the sum of all the float weights, including half credit for ties? */
function exactPairSums(pairs: number, w2: number): boolean {
  // Up to 24 bits for the weight, 28 for the count and one for half credit.
  if (pairs <= 2 ** 28) {
    return true;
  }
  // Remove powers of two to get the significant bits of the positive, finite weight.
  while (w2 % 2 === 0) {
    w2 /= 2;
  }
  while (!Number.isInteger(w2)) {
    w2 *= 2;
  }
  return Number.isSafeInteger(2 * pairs * w2);
}

/** In descending label order, a win is an inversion of the predictions. */
function groupRoc(scores: Float32Array, scratch: Float32Array, n: number, w: number): number {
  const w2 = f32(w * w);
  if (w2 === 0 || !Number.isFinite(w2)) {
    return w2 === 0 ? 0 : NaN;
  }
  const pairs = n * (n - 1) / 2;
  if (n < 24 || !exactPairSums(pairs, w2)) {
    return pairArea(scores, n, w2);
  }
  // A NaN participates in the denominator but never wins or ties.
  let count = 0;
  for (let i = 0; i < n; ++i) {
    if (!Number.isNaN(scores[i])) {
      scores[count++] = scores[i]!;
    }
  }
  let wins = 0;
  for (let width = 1; width < count; width *= 2) {
    for (let start = 0; start < count; start += 2 * width) {
      const mid = Math.min(start + width, count);
      const end = Math.min(mid + width, count);
      let left = start;
      let right = mid;
      for (let i = start; i < end; ++i) {
        if (right < end && (left === mid || scores[right]! < scores[left]!)) {
          // All remaining scores on the left beat this one.
          wins += mid - left;
          scratch[i] = scores[right++]!;
        } else {
          scratch[i] = scores[left++]!;
        }
      }
    }
    [scores, scratch] = [scratch, scores];
  }
  let ties = 0;
  let first = 0;
  for (let i = 1; i < count; ++i) {
    // Equal infinities subtract to NaN in the pairwise comparison.
    if (scores[i] === scores[i - 1] && Number.isFinite(scores[i])) {
      ties += i - first;
    } else {
      first = i;
    }
  }
  return (wins * w2 + ties * f32(0.5 * w2)) / (pairs * w2);
}

interface LabelOrder {
  readonly rows: Uint32Array;
  readonly longest: number;
}

function orderLabels(labels: Float32Array, ptr: Uint32Array): LabelOrder {
  const rows = new Uint32Array(labels.length);
  let longest = 0;
  for (let g = 0; g + 1 < ptr.length; ++g) {
    const begin = ptr[g]!;
    const end = ptr[g + 1]!;
    if (end - begin < 3) {
      continue;
    }
    const order = argsortStable(labels.subarray(begin, end), true);
    for (let i = 0; i < order.length; ++i) {
      rows[begin + i] = begin + order[i]!;
    }
    longest = Math.max(longest, end - begin);
  }
  return { rows, longest };
}

export class AreaUnderCurve extends BaseMetric {
  readonly name: 'auc' | 'aucpr';
  private readonly binary: typeof rocArea;
  private orders = new WeakMap<Dataset, LabelOrder>();

  constructor(name: 'auc' | 'aucpr') {
    super();
    this.name = name;
    this.binary = name === 'auc' ? rocArea : prArea;
  }

  reset(): void {
    this.orders = new WeakMap();
  }

  evaluate(preds: Float32Array, data: Dataset): number {
    const labels = data.labels;
    const ranking = data.groupPtr !== null && data.groupPtr.length > 0;
    const weights = ranking ? data.weights : rowWeightsOnly(data);
    if (labels === null || labels.values.length === 0) return NaN;
    const nLabels = labels.values.length;
    if (preds.length < nLabels || preds.length % nLabels !== 0) {
      throw invalidData(`\`${this.name}\` received ${preds.length} predictions for ${nLabels} labels.`);
    }
    if (ranking) return this.ranking(preds, labels, data);
    if (labels.cols > 1) {
      if (preds.length !== nLabels) throw invalidData(`\`${this.name}\` supports either multi-label or multi-class data.`);
      return this.perOutput(preds, labels, labels.cols, weights, false);
    }
    if (preds.length !== nLabels) return this.perOutput(preds, labels, preds.length / nLabels, weights, true);
    const { fp, tp, auc } = this.binary(preds, labels.values, weights);
    const scale = fp * tp;
    return scale <= 0 ? NaN : Math.min(auc / scale, 1);
  }

  /** One versus rest for classes, weighted by prevalence; plain average for labels. */
  private perOutput(preds: Float32Array, labels: Targets, k: number, weights: Weights, multiclass: boolean): number {
    const n = preds.length / k;
    let total = 0;
    let totalWeight = 0;
    const p = new Float32Array(n);
    const y = new Float32Array(n);
    for (let c = 0; c < k; ++c) {
      for (let i = 0; i < n; ++i) {
        p[i] = preds[i * k + c]!;
        y[i] = multiclass ? (labels.values[i] === c ? 1 : 0) : labels.values[i * k + c]!;
      }
      const { fp, tp, auc } = this.binary(p, y, weights);
      const area = fp * tp;
      if (!(area > 0) || Number.isNaN(auc)) return NaN;
      const w = multiclass ? tp : 1;
      total += (auc / area) * w;
      totalWeight += w;
    }
    return totalWeight === 0 ? NaN : total / totalWeight;
  }

  private ranking(preds: Float32Array, labels: Targets, data: Dataset): number {
    const ptr = data.groupPtr!;
    const weights = data.weights;
    const groups = ptr.length - 1;
    if (labels.cols > 1) throw invalidData(`\`${this.name}\` supports a single label column for ranking.`);
    if (preds.length !== labels.values.length) throw invalidData(`\`${this.name}\` needs one prediction per label for ranking.`);
    if (ptr[groups] !== labels.values.length) throw invalidData('Query groups must cover all rows.');
    if (weights !== null && weights.length !== groups) throw invalidData('Ranking uses one weight per query group.');
    const roc = this.name === 'auc';
    if (!roc && labels.values.some((y) => y < 0 || y > 1)) {
      throw invalidData('`aucpr` works with binary relevance labels for ranking.');
    }
    // DMatrix.set creates a new Dataset when labels or query boundaries change.
    let order = this.orders.get(data);
    if (roc && order === undefined) {
      order = orderLabels(labels.values, ptr);
      this.orders.set(data, order);
    }
    const scores = new Float32Array(order?.longest ?? 0);
    const scratch = new Float32Array(scores.length);
    let total = 0;
    let valid = 0;
    for (let g = 0; g < groups; ++g) {
      const begin = ptr[g]!;
      const end = ptr[g + 1]!;
      const n = end - begin;
      const w = weights === null ? 1 : weights[g]!;
      if (n === 0 || (roc && n < 3)) continue;
      let auc: number;
      if (order !== undefined) {
        for (let i = 0; i < n; ++i) {
          scores[i] = preds[order.rows[begin + i]!]!;
        }
        auc = groupRoc(scores, scratch, n, w);
      } else {
        auc = prArea(preds.subarray(begin, end), labels.values.subarray(begin, end), new Float32Array(n).fill(w)).auc;
      }
      if (Number.isNaN(auc)) continue;
      total += auc;
      ++valid;
    }
    const auc = valid === 0 ? NaN : total / valid;
    if (auc > 1 + RT_EPS) throw invalidData(`Invalid area under the curve ${auc}.`);
    return auc;
  }
}
