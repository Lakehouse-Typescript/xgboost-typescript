/** Area under the ROC and the precision-recall curve for binary, multi-class and ranking tasks. */
import type { Targets, Dataset } from '../data/dataset.ts';
import { checkClassLabels } from '../data/labels.ts';
import { invalidData } from '../errors.ts';
import { log } from '../math/double.ts';
import { RT_EPS } from '../math/float.ts';
import { argsortStable, sortFloats } from '../math/sort.ts';
import { BaseMetric, rowWeightsOnly } from './metric.ts';

const f32 = Math.fround;

type Curve = 'auc' | 'aucpr';
type Weights = Float32Array | number;

export interface CurveScores {
  auc: number;
  aucpr: number;
}

/** PR uses label totals in input order. Summing in score order can change the last bit. */
function positiveWeight(labels: Float32Array, weights: Weights): number {
  let pos = 0;
  let neg = 0;
  for (let i = 0; i < labels.length; ++i) {
    const w = typeof weights === 'number' ? weights : weights[i]!;
    pos += f32(w * labels[i]!);
    neg += f32(w * f32(1 - labels[i]!));
  }
  return pos <= 0 || neg <= 0 ? NaN : pos;
}

function prSegment(fpPrev: number, fp: number, tpPrev: number, tp: number, pos: number): number {
  if (tp === tpPrev) {
    return 0;
  }
  const prPrev = tpPrev / pos;
  const pr = tp / pos;
  const h = (fp - fpPrev) / (tp - tpPrev);
  const a = h + 1;
  const b = (fpPrev - h * tpPrev) / pos;
  if (b !== 0) {
    return (pr - prPrev - (b / a) * (log(a * pr + b) - log(a * prPrev + b))) / a;
  }
  return (pr - prPrev) / a;
}

interface BinaryAreas extends CurveScores {
  tp: number;
}

/**
 * A binary label fits beside the bits of a probability in a single word.
 * Shifting [0, 1] left once gives at most 0x7f000000, still a finite nonnegative
 * float. This also maps both zeros to zero. Within a tie the order is immaterial
 * because the two counts are exact integers.
 */
function probabilityAreas(preds: Float32Array, labels: Float32Array, curve: Curve | 'both'): BinaryAreas | null {
  const n = preds.length;
  const bits = new Uint32Array(preds.buffer, preds.byteOffset, n);
  const keys = new Uint32Array(n);
  let pos = 0;
  for (let i = 0; i < n; ++i) {
    const y = labels[i]!;
    const p = preds[i]!;
    const bit = y & 1;
    if (!(p >= 0 && p <= 1) || y !== bit) {
      return null;
    }
    keys[i] = (bits[i]! << 1) | bit;
    pos += y;
  }
  if (pos === 0 || pos === n) {
    return { auc: NaN, aucpr: NaN, tp: pos };
  }
  const sorted = sortFloats(new Float32Array(keys.buffer), new Float32Array(n), n);
  const order = new Uint32Array(sorted.buffer, sorted.byteOffset, n);
  let auc = 0;
  let aucpr = 0;
  let tp = 0;
  let fp = 0;
  let i = n;
  while (i > 0) {
    const score = order[i - 1]! >>> 1;
    const fpPrev = fp;
    const tpPrev = tp;
    do {
      tp += order[--i]! & 1;
    } while (i > 0 && (order[i - 1]! >>> 1) === score);
    fp = n - i - tp;
    if (curve !== 'aucpr') {
      auc += (fp - fpPrev) * (tpPrev + tp) * 0.5;
    }
    if (curve !== 'auc') {
      aucpr += prSegment(fpPrev, fp, tpPrev, tp, pos);
    }
  }
  return { auc: auc / (fp * tp), aucpr, tp };
}

/** Both curves use the same cumulative counts at the end of each run of tied scores. */
function binaryAreas(
  preds: Float32Array,
  labels: Float32Array,
  weights: Weights,
  curve: Curve | 'both',
): BinaryAreas {
  // For short inputs the stable sort already has scratch space.
  if (weights === 1 && preds.length >= 128) {
    const scores = probabilityAreas(preds, labels, curve);
    if (scores !== null) {
      return scores;
    }
  }
  const roc = curve !== 'aucpr';
  const pos = curve === 'auc' ? NaN : positiveWeight(labels, weights);
  const pr = !Number.isNaN(pos);
  if (!roc && !pr) {
    return { auc: NaN, aucpr: NaN, tp: 0 };
  }
  const order = argsortStable(preds, true);
  let auc = 0;
  let aucpr = 0;
  let fp = 0;
  let tp = 0;
  let i = 0;
  while (i < order.length) {
    const score = preds[order[i]!]!;
    const fpPrev = fp;
    const tpPrev = tp;
    do {
      const row = order[i]!;
      const w = typeof weights === 'number' ? weights : weights[row]!;
      const y = labels[row]!;
      // XGBoost computes only the first false-positive term in double precision.
      fp += i === 0 ? (1 - y) * w : f32(f32(1 - y) * w);
      tp += f32(y * w);
      ++i;
    } while (i < order.length && preds[order[i]!] === score);
    if (roc) {
      auc += Math.abs(fpPrev - fp) * (tpPrev + tp) * 0.5;
    }
    if (pr) {
      aucpr += prSegment(fpPrev, fp, tpPrev, tp, pos);
    }
  }
  if (fp <= 0 || tp <= 0) {
    return { auc: NaN, aucpr: pr ? 0 : NaN, tp: 0 };
  }
  return { auc: auc / (fp * tp), aucpr: pr ? aucpr : NaN, tp };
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
  readonly name: Curve;
  private orders = new WeakMap<Dataset, LabelOrder>();

  constructor(name: Curve) {
    super();
    this.name = name;
  }

  reset(): void {
    this.orders = new WeakMap();
  }

  private checkedLabels(preds: Float32Array, data: Dataset): Targets | null {
    const labels = data.labels;
    if (labels === null || labels.values.length === 0) {
      return null;
    }
    const nLabels = labels.values.length;
    if (preds.length < nLabels || preds.length % nLabels !== 0) {
      throw invalidData(`\`${this.name}\` received ${preds.length} predictions for ${nLabels} labels.`);
    }
    return labels;
  }

  evaluate(preds: Float32Array, data: Dataset): number {
    if (data.groupPtr?.length) {
      const labels = this.checkedLabels(preds, data);
      return labels === null ? NaN : this.ranking(preds, labels, data);
    }
    return this.classification(preds, data, this.name)[this.name];
  }

  classification(preds: Float32Array, data: Dataset, curve: Curve | 'both'): CurveScores {
    const weights = rowWeightsOnly(data) ?? 1;
    const labels = this.checkedLabels(preds, data);
    if (labels === null) {
      return { auc: NaN, aucpr: NaN };
    }
    const nLabels = labels.values.length;
    if (labels.cols > 1 && preds.length !== nLabels) {
      throw invalidData(`\`${this.name}\` supports either multi-label or multi-class data.`);
    }
    const multiclass = preds.length !== nLabels;
    const k = multiclass ? preds.length / nLabels : labels.cols;
    if (multiclass) {
      checkClassLabels(labels.values, k, this.name);
    }
    if (k === 1) {
      const { auc, aucpr } = binaryAreas(preds, labels.values, weights, curve);
      return { auc: Math.min(auc, 1), aucpr: Math.min(aucpr, 1) };
    }

    // Only multiclass ROC weights each output by class prevalence. PR and multi-label
    // ROC use a plain average. An undefined area propagates to its own average.
    const n = preds.length / k;
    const p = new Float32Array(n);
    const y = new Float32Array(n);
    let auc = 0;
    let aucpr = 0;
    let totalWeight = 0;
    for (let c = 0; c < k; ++c) {
      for (let i = 0; i < n; ++i) {
        p[i] = preds[i * k + c]!;
        y[i] = multiclass ? Number(labels.values[i] === c) : labels.values[i * k + c]!;
      }
      const area = binaryAreas(p, y, weights, curve);
      if (Number.isNaN(area.auc) && Number.isNaN(area.aucpr)) {
        return { auc: NaN, aucpr: NaN };
      }
      const w = multiclass ? area.tp : 1;
      auc += area.auc * w;
      totalWeight += w;
      aucpr += area.aucpr;
    }
    return { auc: auc / totalWeight, aucpr: aucpr / k };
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
        auc = binaryAreas(preds.subarray(begin, end), labels.values.subarray(begin, end), w, 'aucpr').aucpr;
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
