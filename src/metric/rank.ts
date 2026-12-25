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
  discount,
  gain,
  groupOffsets,
  inverseIdealDcg,
  truncation,
} from '../objective/ranking.ts';
import { absoluteLabelOrder } from '../objective/survival.ts';
import { BaseMetric, rowWeightsOnly } from './metric.ts';

const f32 = Math.fround;

type RankMetricName = 'pre' | 'ndcg' | 'map';

export class RankMetric extends BaseMetric {
  readonly name: string;
  private readonly kind: RankMetricName;
  private readonly minus: boolean;
  private readonly param = new ParamGroup(LAMBDARANK_PARAMS);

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

  evaluate(preds: Float32Array, data: Dataset): number {
    const labels = data.labels?.values ?? new Float32Array(0);
    if ((data.labels?.cols ?? 1) !== 1) throw invalidData(`\`${this.name}\` supports a single label column.`);
    if (preds.length !== labels.length) {
      throw invalidData(`\`${this.name}\` received ${preds.length} predictions for ${labels.length} labels.`);
    }
    const ptr = groupOffsets(data);
    const groups = ptr.length - 1;
    checkGroupWeights(data, groups);
    const topk = truncation(this.param.values);
    const expGain = this.param.values.ndcg_exp_gain;
    let ideal: Float64Array | null = null;
    if (this.kind === 'ndcg') {
      checkRelevance(labels, expGain);
      ideal = inverseIdealDcg(labels, ptr, topk, expGain);
    } else {
      checkBinaryRelevance(labels, this.name);
    }
    let score = 0;
    let total = 0;
    for (let g = 0; g < groups; ++g) {
      const y = labels.subarray(ptr[g]!, ptr[g + 1]!);
      const order = argsortStable(preds.subarray(ptr[g]!, ptr[g + 1]!), true);
      const w = data.weights === null ? 1 : data.weights[g]!;
      const n = Math.min(topk, y.length);
      if (this.kind === 'pre') score += precision(y, order, n, w);
      else if (this.kind === 'map') score += this.averagePrecision(y, order, n, topk) * w;
      else score += this.ndcg(y, order, n, ideal![g]!, expGain) * w;
      total += w;
    }
    if (total > 0) score /= total;
    if (score > 1 + RT_EPS) throw invalidData('The ranking score exceeds 1. Check the weights of the query groups.');
    return Math.min(1, score);
  }

  private ndcg(y: Float32Array, order: Uint32Array, n: number, invIdcg: number, expGain: boolean): number {
    if (invIdcg <= 0) return this.minus ? 0 : 1;
    let dcg = 0;
    for (let i = 0; i < n; ++i) {
      const v = y[order[i]!]!;
      dcg += discount(i) * (expGain ? gain(v) : v) * invIdcg;
    }
    return dcg;
  }

  private averagePrecision(y: Float32Array, order: Uint32Array, n: number, topk: number): number {
    let hits = 0;
    let sum = 0;
    for (let i = 0; i < n; ++i) {
      const p = y[order[i]!]!;
      hits += p;
      sum += (hits / (i + 1)) * p;
    }
    for (let i = n; i < y.length; ++i) hits += y[order[i]!]!;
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
