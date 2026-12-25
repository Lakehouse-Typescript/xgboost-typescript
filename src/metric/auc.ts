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

/** Fraction of correctly ordered pairs in one query group. */
function groupRoc(preds: Float32Array, labels: Float32Array, w: number): number {
  const order = argsortStable(labels, true);
  const w2 = f32(w * w);
  let auc = 0;
  let total = 0;
  for (let i = 0; i < order.length; ++i) {
    for (let j = i + 1; j < order.length; ++j) {
      const d = f32(preds[order[i]!]! - preds[order[j]!]!);
      auc += f32((d > 0 ? 1 : d === 0 ? 0.5 : 0) * w2);
      total += w2;
    }
  }
  return total !== 0 ? auc / total : auc;
}

export class AreaUnderCurve extends BaseMetric {
  readonly name: 'auc' | 'aucpr';
  private readonly binary: typeof rocArea;

  constructor(name: 'auc' | 'aucpr') {
    super();
    this.name = name;
    this.binary = name === 'auc' ? rocArea : prArea;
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
    if (ranking) return this.ranking(preds, labels, data.groupPtr!, weights);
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

  private ranking(preds: Float32Array, labels: Targets, ptr: Uint32Array, weights: Float32Array | null): number {
    const groups = ptr.length - 1;
    if (labels.cols > 1) throw invalidData(`\`${this.name}\` supports a single label column for ranking.`);
    if (preds.length !== labels.values.length) throw invalidData(`\`${this.name}\` needs one prediction per label for ranking.`);
    if (ptr[groups] !== labels.values.length) throw invalidData('Query groups must cover all rows.');
    if (weights !== null && weights.length !== groups) throw invalidData('Ranking uses one weight per query group.');
    const roc = this.name === 'auc';
    if (!roc && labels.values.some((y) => y < 0 || y > 1)) {
      throw invalidData('`aucpr` works with binary relevance labels for ranking.');
    }
    let total = 0;
    let valid = 0;
    for (let g = 0; g < groups; ++g) {
      const p = preds.subarray(ptr[g]!, ptr[g + 1]!);
      const y = labels.values.subarray(ptr[g]!, ptr[g + 1]!);
      const w = weights === null ? 1 : weights[g]!;
      if (y.length === 0 || (roc && y.length < 3)) continue;
      const auc = roc ? groupRoc(p, y, w) : prArea(p, y, new Float32Array(y.length).fill(w)).auc;
      if (Number.isNaN(auc)) continue;
      total += auc;
      ++valid;
    }
    const auc = valid === 0 ? NaN : total / valid;
    if (auc > 1 + RT_EPS) throw invalidData(`Invalid area under the curve ${auc}.`);
    return auc;
  }
}
