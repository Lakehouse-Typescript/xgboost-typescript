/** Query group statistics and the LambdaMART objectives. */
import { onRollback, ParamGroup, type Args, type Values } from '../config/spec.ts';
import type { Dataset } from '../data/dataset.ts';
import { XGBoostError, invalidData } from '../errors.ts';
import { numbers, optional, type Json, type JsonObject } from '../io/json.ts';
import { log, log2, pow } from '../math/double.ts';
import { RT_EPS, sigmoidf } from '../math/float.ts';
import { MinStdRand, type Mt19937 } from '../math/random.ts';
import { argsortStable } from '../math/sort.ts';
import type { Gradient } from '../tree/sampler.ts';
import { BaseObjective, checkPredictions, fillAlone, requireLabels, type GradientInput, type PartObjective } from './objective.ts';

const f32 = Math.fround;
const PAIRS_NOT_SET = 4294967295;
const EPS = 1e-16;

export const LAMBDARANK_PARAMS = {
  lambdarank_pair_method: { kind: 'enum', def: 'topk', values: ['mean', 'topk'] },
  lambdarank_num_pair_per_sample: { kind: 'int', def: PAIRS_NOT_SET, lo: 1 },
  lambdarank_unbiased: { kind: 'bool', def: false },
  lambdarank_normalization: { kind: 'bool', def: true },
  lambdarank_score_normalization: { kind: 'bool', def: true },
  lambdarank_bias_norm: { kind: 'f64', def: 1, lo: 0 },
  ndcg_exp_gain: { kind: 'bool', def: true },
} as const;
export type LambdaRankParams = Values<typeof LAMBDARANK_PARAMS>;

function pairsPerSample(p: LambdaRankParams): number {
  if (p.lambdarank_num_pair_per_sample !== PAIRS_NOT_SET) return p.lambdarank_num_pair_per_sample;
  return p.lambdarank_pair_method === 'mean' ? 1 : 32;
}
/** Number of leading positions that count. */
export function truncation(p: LambdaRankParams): number {
  return p.lambdarank_pair_method === 'topk' ? pairsPerSample(p) : PAIRS_NOT_SET;
}

/** Offsets of the query groups. Without groups all rows form one query. */
export function groupOffsets(data: Dataset): Uint32Array {
  const { groupPtr } = data;
  if (groupPtr === null || groupPtr.length === 0) return Uint32Array.of(0, data.nRow);
  if (groupPtr[groupPtr.length - 1] !== data.nRow) {
    throw invalidData(`Query groups cover ${groupPtr[groupPtr.length - 1]} rows, the data has ${data.nRow}.`);
  }
  return groupPtr;
}
export function checkGroupWeights(data: Dataset, groups: number): void {
  if (data.weights !== null && data.weights.length !== groups) {
    throw invalidData(`Ranking uses one weight per query group: expected ${groups}, received ${data.weights.length}.`);
  }
}

/** Exponential gain only accepts relevance levels 0 through 31. */
const GAINS = Float64Array.from({ length: 32 }, (_, i) => 2 ** i - 1);
export function gain(label: number): number {
  return GAINS[Math.trunc(label)]!;
}

export function positionDiscounts(length: number): Float64Array {
  const discounts = new Float64Array(length);
  for (let i = 0; i < length; ++i) {
    discounts[i] = 1 / log2(i + 2);
  }
  return discounts;
}

export function checkRelevance(labels: Float32Array, expGain: boolean): void {
  if (!expGain) return;
  for (const y of labels) {
    if (Math.abs(f32(Math.floor(y) - y)) > RT_EPS || y < 0) {
      throw invalidData(`Relevance labels must be 0 or a positive integer. Found ${y}.`);
    }
    if (y > 31) {
      throw invalidData(`Relevance labels go up to 31 with the exponential gain; use \`ndcgExpGain: false\` for larger values. Found ${y}.`);
    }
  }
}
export function checkBinaryRelevance(labels: Float32Array, metric: string): void {
  for (const y of labels) {
    if (!(Math.abs(f32(y - 1)) < RT_EPS || Math.abs(y) < RT_EPS)) {
      throw invalidData(`\`${metric}\` works with binary relevance labels. Found ${y}.`);
    }
  }
}

/** Inverse of the ideal DCG of every group, 0 for groups without relevant rows. */
export function inverseIdealDcg(labels: Float32Array, ptr: Uint32Array, topk: number, expGain: boolean, discounts: Float64Array): Float64Array {
  const out = new Float64Array(ptr.length - 1);
  const counts = new Uint32Array(GAINS.length);
  for (let g = 0; g < out.length; ++g) {
    const begin = ptr[g]!;
    const end = ptr[g + 1]!;
    const n = Math.min(end - begin, topk);
    let dcg = 0;
    if (expGain) {
      // Emit the same descending gains, in the same addition order, without sorting rows.
      counts.fill(0);
      for (let row = begin; row < end; ++row) {
        ++counts[Math.trunc(labels[row]!)]!;
      }
      let i = 0;
      for (let level = counts.length - 1; level > 0 && i < n; --level) {
        const stop = Math.min(n, i + counts[level]!);
        while (i < stop) {
          dcg += discounts[i++]! * GAINS[level]!;
        }
      }
    } else {
      const y = labels.subarray(begin, end);
      const order = argsortStable(y, true);
      for (let i = 0; i < n; ++i) {
        dcg += discounts[i]! * y[order[i]!]!;
      }
    }
    out[g] = dcg === 0 ? 0 : 1 / dcg;
  }
  return out;
}

/** Work of a pair of documents, in cells. */
const PAIR_CELLS = 16;

/** What stays the same from round to round. */
interface Queries {
  readonly labels: Float32Array;
  readonly weights: Float32Array | null;
  readonly ptr: Uint32Array;
  readonly weightNorm: number;
  readonly maxGroup: number;
  readonly maxPosition: number;
  readonly discounts: Float64Array;
  /** Relevance gain of every row, for `rank:ndcg`. */
  readonly gains: Float32Array | Float64Array;
  readonly invIdcg: Float64Array | null;
}
interface RankingCache {
  readonly data: Dataset;
  readonly param: string;
  readonly queries: Queries;
  /** Pairs of all queries. */
  readonly pairs: number;
}

/** What the gradient of a query depends on, and where it goes. */
interface RankInput extends GradientInput {
  readonly queries: Queries;
  readonly preds: Float32Array;
  readonly seed: number;
  /** Position bias of the higher and the lower ranked document of a pair. */
  readonly tiPlus: Float64Array;
  readonly tjMinus: Float64Array;
  /** The cost by row and position, from which the next bias follows, stands next to the gradient. */
  readonly out: Gradient & { readonly li: Float64Array; readonly lj: Float64Array };
}

/** State of the query whose pairs are compared. */
interface Query {
  readonly begin: number;
  /** Document at every position. */
  readonly rank: Uint32Array;
  readonly normByDiff: boolean;
  readonly invIdcg: number;
  readonly precision: ((high: number, low: number) => number) | null;
  sum: number;
}

/** Change of the average precision when two positions swap. */
function precisionChange(label: Float32Array): (high: number, low: number) => number {
  const cnt = label.length;
  const hits = new Float64Array(cnt);
  const acc = new Float64Array(cnt);
  for (let i = 0; i < cnt; ++i) {
    const v = label[i]!;
    hits[i] = (i > 0 ? hits[i - 1]! : 0) + v;
    acc[i] = (i > 0 ? acc[i - 1]! : 0) + v / (i + 1);
  }
  return (high, low) => {
    const first = Math.min(high, low);
    const second = Math.max(high, low);
    const rh = first + 1;
    const rl = second + 1;
    const b = acc[second - 1]! - acc[first]!;
    const m = hits[second]!;
    const h = hits[first]!;
    return (label[first]! < label[second]! ? m / rl - (h + 1) / rh - b : h / rh - m / rl + b) / hits[cnt - 1]!;
  };
}

/** Pairs are collected and compared together, which keeps the loop over them tight. */
const PAIRS_AT_ONCE = 4096;

type RankName = 'rank:ndcg' | 'rank:map' | 'rank:pairwise';

export class LambdaRank extends BaseObjective implements PartObjective<RankInput> {
  readonly name: RankName;
  readonly task = 'ranking';
  private readonly param = new ParamGroup(LAMBDARANK_PARAMS);
  private cache: RankingCache | null = null;
  private tiPlus = new Float64Array(0);
  private tjMinus = new Float64Array(0);
  private li = new Float64Array(0);
  private lj = new Float64Array(0);
  private readonly first = new Uint32Array(PAIRS_AT_ONCE);
  private readonly second = new Uint32Array(PAIRS_AT_ONCE);
  private waiting = 0;
  // The documents of one query, ordered by the predictions.
  private score = new Float32Array(0);
  private label = new Float32Array(0);
  private gain = new Float64Array(0);
  private grad = new Float32Array(0);

  constructor(name: RankName) {
    super();
    this.name = name;
  }

  get defaultMetric(): string {
    const p = this.param.values;
    const metric = this.name === 'rank:map' ? 'map' : 'ndcg';
    if (p.lambdarank_pair_method !== 'topk') return metric;
    const k = pairsPerSample(p);
    return k === PAIRS_NOT_SET ? metric : `${metric}@${k}`;
  }
  override configure(args: Args): Set<string> {
    return this.param.update(args);
  }
  override initEstimation(data: Dataset): Float32Array {
    return new Float32Array(this.targets(data));
  }

  reset(): void {
    this.cache = null;
    this.li = new Float64Array(0);
    this.lj = new Float64Array(0);
  }

  private prepare(data: Dataset): RankingCache {
    const { values: labels } = requireLabels(data, this.name);
    const key = JSON.stringify(this.param.values);
    const c = this.cache;
    if (c?.data === data && c.queries.labels === labels && c.queries.weights === data.weights && c.param === key) return c;
    const p = this.param.values;
    const ptr = groupOffsets(data);
    const groups = ptr.length - 1;
    checkGroupWeights(data, groups);
    let maxGroup = 0;
    let total = 0;
    let pairs = 0;
    for (let g = 0; g < groups; ++g) {
      const size = ptr[g + 1]! - ptr[g]!;
      maxGroup = Math.max(maxGroup, size);
      pairs += size * (p.lambdarank_pair_method === 'topk' ? Math.min(size, pairsPerSample(p)) : pairsPerSample(p));
      total += data.weights === null ? 1 : data.weights[g]!;
    }
    const discounts = positionDiscounts(this.name === 'rank:ndcg' ? maxGroup : 0);
    let invIdcg: Float64Array | null = null;
    let gains: Float32Array | Float64Array = labels;
    if (this.name === 'rank:ndcg') {
      checkRelevance(labels, p.ndcg_exp_gain);
      invIdcg = inverseIdealDcg(labels, ptr, truncation(p), p.ndcg_exp_gain, discounts);
      if (p.ndcg_exp_gain) gains = Float64Array.from(labels, gain);
    } else if (this.name === 'rank:map') {
      checkBinaryRelevance(labels, this.name);
    }
    const maxPosition = p.lambdarank_pair_method === 'topk' ? pairsPerSample(p) : Math.min(maxGroup, 32);
    const weightNorm = f32(groups / total);
    const queries = { labels, weights: data.weights, ptr, weightNorm, maxGroup, maxPosition, discounts, gains, invIdcg };
    return (this.cache = { data, param: key, queries, pairs });
  }

  gradient(preds: Float32Array, data: Dataset, iteration: number, rng: Mt19937, out: Gradient, fill = fillAlone): void {
    const { queries, pairs } = this.prepare(data);
    checkPredictions(preds, queries.labels.length, this.name);
    const p = this.param.values;
    if (p.lambdarank_unbiased && (this.tiPlus.length === 0 || this.li.length !== data.nRow)) {
      if (iteration !== 0) {
        throw new XGBoostError('ERR_UNSUPPORTED', 'Unbiased ranking keeps position statistics of its training data, so training continues in one run.');
      }
      this.tiPlus = new Float64Array(queries.maxPosition).fill(1);
      this.tjMinus = new Float64Array(queries.maxPosition).fill(1);
      this.li = new Float64Array(data.nRow);
      this.lj = new Float64Array(data.nRow);
    }
    const seed = p.lambdarank_pair_method === 'mean' ? rng.next() : 0;
    out.data.fill(0);
    const { tiPlus, tjMinus, li, lj } = this;
    const groups = queries.ptr.length - 1;
    fill(this, { queries, preds, seed, tiPlus, tjMinus, out: { ...out, li, lj } }, groups, Math.ceil(pairs / groups) * PAIR_CELLS);
    if (p.lambdarank_unbiased) this.updateBias(queries);
  }

  fill(input: RankInput, begin: number, end: number): void {
    const { ptr, maxGroup } = input.queries;
    if (this.score.length < maxGroup) {
      this.score = new Float32Array(maxGroup);
      this.label = new Float32Array(maxGroup);
      this.gain = new Float64Array(maxGroup);
      this.grad = new Float32Array(2 * maxGroup);
    }
    for (let g = begin; g < end; ++g) if (ptr[g + 1]! > ptr[g]!) this.fillGroup(g, input);
  }

  private fillGroup(g: number, input: RankInput): void {
    const p = this.param.values;
    const { queries, preds, seed } = input;
    const d = input.out.data;
    const begin = queries.ptr[g]!;
    const cnt = queries.ptr[g + 1]! - begin;
    const rank = argsortStable(preds.subarray(begin, begin + cnt), true);
    const { score, label, gain: gains } = this;
    const grad = this.grad.fill(0, 0, 2 * cnt);
    for (let i = 0; i < cnt; ++i) {
      const row = begin + rank[i]!;
      score[i] = preds[row]!;
      label[i] = queries.labels[row]!;
      gains[i] = queries.gains[row]!;
    }
    const query: Query = {
      begin,
      rank,
      normByDiff: p.lambdarank_score_normalization && score[0]! !== score[cnt - 1]!,
      invIdcg: queries.invIdcg === null ? 0 : queries.invIdcg[g]!,
      precision: this.name === 'rank:map' ? precisionChange(label.subarray(0, cnt)) : null,
      sum: 0,
    };
    if (p.lambdarank_pair_method === 'topk') {
      const n = Math.min(cnt, pairsPerSample(p));
      for (let i = 0; i < n; ++i) for (let j = i + 1; j < cnt; ++j) this.pair(i, j, query, input);
    } else {
      this.samplePairs(seed + g, label.subarray(0, cnt), query, input);
    }
    this.compare(query, input);

    let norm = 1;
    if (p.lambdarank_normalization) {
      if (p.lambdarank_pair_method === 'mean') norm = f32(1 / pairsPerSample(p));
      else if (query.sum > 0) norm = f32(log2(1 + query.sum) / query.sum);
    }
    const w = queries.weights === null ? 1 : queries.weights[g]!;
    for (let i = 0; i < cnt; ++i) {
      const at = 2 * (begin + rank[i]!);
      d[at] = f32(f32(grad[2 * i]! * norm) * w) * queries.weightNorm;
      d[at + 1] = f32(f32(grad[2 * i + 1]! * norm) * w) * queries.weightNorm;
    }
  }

  /** Adds a pair of positions to the ones that wait for {@link compare}. */
  private pair(i: number, j: number, query: Query, input: RankInput): void {
    this.first[this.waiting] = i;
    this.second[this.waiting] = j;
    if (++this.waiting === PAIRS_AT_ONCE) this.compare(query, input);
  }

  /** Adds the gradient of the waiting pairs. */
  private compare(query: Query, input: RankInput): void {
    const { first, second, waiting, score, label, gain, grad } = this;
    const { tiPlus, tjMinus } = input;
    const { li, lj } = input.out;
    const { begin, rank, normByDiff, invIdcg, precision } = query;
    const { discounts } = input.queries;
    const ndcg = this.name === 'rank:ndcg';
    const unbiased = this.param.values.lambdarank_unbiased;
    const k = tiPlus.length;
    let { sum } = query;
    for (let q = 0; q < waiting; ++q) {
      const i = first[q]!;
      const j = second[q]!;
      const a = label[i]!;
      const b = label[j]!;
      if (a === b) continue;
      const high = a > b ? i : j;
      const low = a > b ? j : i;
      const diff = f32(score[high]! - score[low]!);
      const sigmoid = sigmoidf(diff);
      // Change of the metric when both swap their positions.
      let weight = 1;
      if (ndcg) {
        const gh = gain[high]!;
        const gl = gain[low]!;
        const dh = discounts[high]!;
        const dl = discounts[low]!;
        weight = Math.abs((gh * dh + gl * dl - (gl * dh + gh * dl)) * invIdcg);
      } else if (precision !== null) weight = Math.abs(precision(high, low));
      if (normByDiff) weight /= Math.abs(diff) + 0.01;
      let lambda = (sigmoid - 1) * weight;
      let hess = Math.max(sigmoid * (1 - sigmoid), EPS) * weight * 2;
      if (unbiased) {
        const ih = rank[high]!;
        const il = rank[low]!;
        if (ih < k && il < k) {
          const cost = log(1 / (1 - sigmoid)) * weight;
          const tp = tiPlus[ih]!;
          const tm = tjMinus[il]!;
          if (tm >= EPS && tp >= EPS) {
            lambda /= tp * tm;
            hess /= tp * tm;
          }
          if (tm >= EPS) li[begin + ih]! += cost / tm;
          if (tp >= EPS) lj[begin + il]! += cost / tp;
        }
      }
      lambda = f32(lambda);
      hess = f32(hess);
      grad[2 * high]! += lambda;
      grad[2 * high + 1]! += hess;
      grad[2 * low]! -= lambda;
      grad[2 * low + 1]! += hess;
      sum += -2 * lambda;
    }
    query.sum = sum;
    this.waiting = 0;
  }

  /** Compares every document with random documents of a different relevance. */
  private samplePairs(seed: number, label: Float32Array, query: Query, input: RankInput): void {
    const rng = new MinStdRand(seed >>> 0);
    const cnt = label.length;
    const order = argsortStable(label, true);
    for (let i = 0; i < cnt; ) {
      let j = i + 1;
      while (j < cnt && label[order[i]!]! === label[order[j]!]!) ++j;
      const others = i + cnt - j;
      if (others > 0) {
        for (let r = pairsPerSample(this.param.values); r > 0; --r) {
          for (let q = i; q < j; ++q) {
            let o = rng.uniformInt(others - 1);
            if (o >= i) o = o - i + j;
            this.pair(order[q]!, order[o]!, query, input);
          }
        }
      }
      i = j;
    }
  }

  private updateBias({ ptr, maxPosition }: Queries): void {
    const k = this.tiPlus.length;
    const li = new Float64Array(k);
    const lj = new Float64Array(k);
    for (let g = 0; g + 1 < ptr.length; ++g) {
      const b = ptr[g]!;
      const n = Math.min(ptr[g + 1]! - b, maxPosition);
      for (let i = 0; i < n; ++i) {
        li[i]! += this.li[b + i]!;
        lj[i]! += this.lj[b + i]!;
      }
    }
    const power = 1 / (1 + this.param.values.lambdarank_bias_norm);
    for (let i = 0; i < k; ++i) {
      if (li[0]! >= EPS) this.tiPlus[i] = pow(li[i]! / li[0]!, power);
      if (lj[0]! >= EPS) this.tjMinus[i] = pow(lj[i]! / lj[0]!, power);
    }
    this.li.fill(0);
    this.lj.fill(0);
  }

  override saveConfig(): JsonObject {
    const out: JsonObject = { name: this.name, lambdarank_param: this.param.toJson() };
    if (this.param.values.lambdarank_unbiased) {
      out['ti+'] = Float32Array.from(this.tiPlus);
      out['tj-'] = Float32Array.from(this.tjMinus);
    }
    return out;
  }
  override loadConfig(json: Json): void {
    const { tiPlus, tjMinus } = this;
    onRollback(() => Object.assign(this, { tiPlus, tjMinus }));
    this.param.fromJson(optional(json, 'lambdarank_param'));
    if (this.param.values.lambdarank_unbiased) {
      this.tiPlus = Float64Array.from(numbers(optional(json, 'ti+'), 'ti+'));
      this.tjMinus = Float64Array.from(numbers(optional(json, 'tj-'), 'tj-'));
    }
  }
}
