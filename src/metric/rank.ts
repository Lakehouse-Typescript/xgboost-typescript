/** Metrics over ranked predictions: ndcg, map, precision, ams and the Cox partial likelihood. */
import { ParamGroup, type Args } from '../config/spec.ts';
import type { Dataset } from '../data/dataset.ts';
import { invalidData, invalidParam } from '../errors.ts';
import { optional, type Json, type JsonObject } from '../io/json.ts';
import { log } from '../math/double.ts';
import { RT_EPS, logf } from '../math/float.ts';
import { formatG } from '../math/format.ts';
import { argsortStable, introsortIndex } from '../math/sort.ts';
import {
  LAMBDARANK_PARAMS,
  checkBinaryRelevance,
  checkGroupWeights,
  checkRelevance,
  gain,
  groupOffsets,
  inverseIdealDcg,
  positionDiscounts,
  truncation,
} from '../objective/ranking.ts';
import { absoluteLabelOrder } from '../objective/survival.ts';
import { BaseMetric, rowWeightsOnly } from './metric.ts';

const f32 = Math.fround;

type RankMetricName = 'pre' | 'ndcg' | 'map';

// Bound the cost of insertion. Longer prefixes use the full stable sort.
const SHORT_PREFIX = 32;

interface RankInfo {
  readonly topk: number;
  readonly expGain: boolean;
  readonly ideal: Float64Array | null;
  readonly discounts: Float64Array;
  readonly hits: Uint32Array | null;
}

/** Counts are independent of score order only for strictly binary labels. */
function groupHits(labels: Float32Array, ptr: Uint32Array): Uint32Array | null {
  const hits = new Uint32Array(ptr.length - 1);
  for (let g = 0; g < hits.length; ++g) {
    let count = 0;
    for (let i = ptr[g]!; i < ptr[g + 1]!; ++i) {
      const y = labels[i]!;
      if (y !== 0 && y !== 1) {
        return null;
      }
      count += y;
    }
    hits[g] = count;
  }
  return hits;
}

/** Keep a short descending prefix. Earlier rows win ties, including at the cutoff. */
function topRows(scores: Float32Array, rows: Uint32Array): Uint32Array {
  const k = rows.length;
  for (let i = 0; i < scores.length; ++i) {
    const score = scores[i]!;
    if (Number.isNaN(score)) {
      return argsortStable(scores, true);
    }
    if (i >= k) {
      if (score <= scores[rows[k - 1]!]!) {
        continue;
      }
      if (score > scores[rows[0]!]!) {
        rows.copyWithin(1, 0);
        rows[0] = i;
        continue;
      }
    }
    let pos = Math.min(i, k - 1);
    while (pos > 0 && score > scores[rows[pos - 1]!]!) {
      rows[pos] = rows[pos - 1]!;
      --pos;
    }
    rows[pos] = i;
  }
  return rows;
}

export class RankMetric extends BaseMetric {
  readonly name: string;
  private readonly kind: RankMetricName;
  private readonly minus: boolean;
  private readonly param = new ParamGroup(LAMBDARANK_PARAMS);
  private cache = new WeakMap<Dataset, RankInfo>();

  constructor(kind: RankMetricName, param: string | null) {
    super();
    this.kind = kind;
    this.minus = param?.endsWith('-') ?? false;
    const top = param === null ? null : /^\s*\+?(\d+)/.exec(param);
    if (top === null && param !== null && param !== '' && param !== '-') {
      throw invalidParam(`The metric "${kind}" takes a number of rows, for example "${kind}@10", received "${kind}@${param}".`);
    }
    this.name = top === null ? kind + (param ?? '') : `${kind}@${param}`;
    this.param.update(
      top === null
        ? new Map([['lambdarank_pair_method', 'mean']])
        : new Map([
            ['lambdarank_num_pair_per_sample', top[1]!],
            ['lambdarank_pair_method', 'topk'],
          ]),
    );
  }

  override configure(args: Args): Set<string> {
    if (this.kind !== 'ndcg' || !args.has('ndcg_exp_gain')) return new Set();
    return this.param.update(new Map([['ndcg_exp_gain', args.get('ndcg_exp_gain')!]]));
  }

  reset(): void {
    this.cache = new WeakMap();
  }

  /** DMatrix replaces the dataset when its metadata changes. Only predictions vary each round. */
  private prepare(data: Dataset, labels: Float32Array, ptr: Uint32Array): RankInfo {
    const topk = truncation(this.param.values);
    const expGain = this.param.values.ndcg_exp_gain;
    const saved = this.cache.get(data);
    if (saved?.topk === topk && saved.expGain === expGain) {
      return saved;
    }
    let ideal: Float64Array | null = null;
    let discounts: Float64Array;
    if (this.kind === 'ndcg') {
      checkRelevance(labels, expGain);
      let longest = 0;
      for (let g = 0; g + 1 < ptr.length; ++g) {
        longest = Math.max(longest, ptr[g + 1]! - ptr[g]!);
      }
      discounts = positionDiscounts(Math.min(longest, topk));
      ideal = inverseIdealDcg(labels, ptr, topk, expGain, discounts);
    } else {
      checkBinaryRelevance(labels, this.name);
      discounts = new Float64Array(0);
    }
    const hits = this.kind === 'map' && topk <= SHORT_PREFIX && topk < labels.length ? groupHits(labels, ptr) : null;
    const info = { topk, expGain, ideal, discounts, hits };
    this.cache.set(data, info);
    return info;
  }

  evaluate(preds: Float32Array, data: Dataset): number {
    const labels = data.labels?.values ?? new Float32Array(0);
    if ((data.labels?.cols ?? 1) !== 1) throw invalidData(`\`${this.name}\` supports a single label column.`);
    if (preds.length !== labels.length) {
      throw invalidData(`\`${this.name}\` received ${preds.length} predictions for ${labels.length} labels.`);
    }
    const ptr = groupOffsets(data);
    const groups = ptr.length - 1;
    checkGroupWeights(data, groups);
    const { topk, expGain, ideal, discounts, hits } = this.prepare(data, labels, ptr);
    const prefix = topk <= SHORT_PREFIX && (this.kind !== 'map' || hits !== null) ? new Uint32Array(topk) : null;
    let score = 0;
    let total = 0;
    for (let g = 0; g < groups; ++g) {
      const y = labels.subarray(ptr[g]!, ptr[g + 1]!);
      const p = preds.subarray(ptr[g]!, ptr[g + 1]!);
      const order = prefix !== null && topk < p.length ? topRows(p, prefix) : argsortStable(p, true);
      const w = data.weights === null ? 1 : data.weights[g]!;
      const n = Math.min(topk, y.length);
      if (this.kind === 'pre') score += precision(y, order, n, w);
      else if (this.kind === 'map') score += this.averagePrecision(y, order, n, topk, hits?.[g]) * w;
      else score += this.ndcg(y, order, n, ideal![g]!, expGain, discounts) * w;
      total += w;
    }
    if (total > 0) score /= total;
    if (score > 1 + RT_EPS) throw invalidData('The ranking score exceeds 1. Check the weights of the query groups.');
    return Math.min(1, score);
  }

  private ndcg(y: Float32Array, order: Uint32Array, n: number, invIdcg: number, expGain: boolean, discounts: Float64Array): number {
    if (invIdcg <= 0) return this.minus ? 0 : 1;
    let dcg = 0;
    for (let i = 0; i < n; ++i) {
      const v = y[order[i]!]!;
      dcg += discounts[i]! * (expGain ? gain(v) : v) * invIdcg;
    }
    return dcg;
  }

  private averagePrecision(y: Float32Array, order: Uint32Array, n: number, topk: number, allHits: number | undefined): number {
    let hits = 0;
    let sum = 0;
    for (let i = 0; i < n; ++i) {
      const p = y[order[i]!]!;
      hits += p;
      sum += (hits / (i + 1)) * p;
    }
    if (allHits === undefined) {
      for (let i = n; i < y.length; ++i) {
        hits += y[order[i]!]!;
      }
    } else {
      hits = allHits;
    }
    if (hits > 0) return sum / Math.min(hits, topk);
    return this.minus ? 0 : 1;
  }

  override saveConfig(): JsonObject {
    return { name: this.name, lambdarank_param: this.param.toJson() };
  }
  override loadConfig(json: Json): void {
    this.param.fromJson(optional(json, 'lambdarank_param'));
  }
}

function precision(y: Float32Array, order: Uint32Array, n: number, w: number): number {
  let hits = 0;
  for (let i = 0; i < n; ++i) hits += f32(y[order[i]!]! * w);
  return hits / n;
}

/** Approximate median significance over the best scored fraction of the rows. */
export class MedianSignificance extends BaseMetric {
  readonly name: string;
  private readonly ratio: number;

  constructor(param: string | null) {
    super();
    const v = parseFloat(param ?? '');
    if (Number.isNaN(v)) throw invalidParam('The metric "ams" needs the fraction of rows to keep, for example "ams@0.15".');
    this.ratio = f32(v);
    this.name = `ams@${formatG(this.ratio, 6)}`;
  }

  evaluate(preds: Float32Array, data: Dataset): number {
    const labels = data.labels?.values ?? new Float32Array(0);
    const n = labels.length;
    const weights = rowWeightsOnly(data);
    if (preds.length !== n) throw invalidData(`\`${this.name}\` received ${preds.length} predictions for ${n} labels.`);
    const order = new Uint32Array(n);
    for (let i = 0; i < n; ++i) order[i] = i;
    introsortIndex(order, preds.map((p) => -p));
    const top = Math.trunc(f32(this.ratio * f32(n))) || n;
    const br = 10;
    let s = 0;
    let b = 0;
    let best = 0;
    const significance = (): number => Math.sqrt(2 * ((s + b + br) * log(1 + s / (b + br)) - s));
    for (let i = 0; i < n - 1 && i < top; ++i) {
      const row = order[i]!;
      const w = weights === null ? 1 : weights[row]!;
      if (labels[row]! > 0.5) s += w;
      else b += w;
      if (preds[row] !== preds[order[i + 1]!]) best = Math.max(best, significance());
    }
    return f32(top === n ? best : significance());
  }
}

/** Negative log partial likelihood of proportional hazards. Censored rows have negative labels. */
export class CoxNloglik extends BaseMetric {
  readonly name = 'cox-nloglik';

  evaluate(preds: Float32Array, data: Dataset): number {
    const labels = data.labels?.values ?? new Float32Array(0);
    const n = labels.length;
    if (preds.length !== n) throw invalidData(`\`${this.name}\` received ${preds.length} predictions for ${n} labels.`);
    const order = absoluteLabelOrder(labels);
    let atRisk = 0;
    for (let i = 0; i < n; ++i) atRisk += preds[i]!;
    let out = 0;
    let leaving = 0;
    let events = 0;
    for (let i = 0; i < n; ++i) {
      const row = order[i]!;
      const y = labels[row]!;
      const p = preds[row]!;
      if (y > 0) {
        out -= logf(p) - log(atRisk);
        ++events;
      }
      leaving += p;
      if (i === n - 1 || Math.abs(y) < Math.abs(labels[order[i + 1]!]!)) {
        atRisk -= leaving;
        leaving = 0;
      }
    }
    return out / events;
  }
}
