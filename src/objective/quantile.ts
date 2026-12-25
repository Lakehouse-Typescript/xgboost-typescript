/** Absolute error, quantile and expectile regression. */
import { ParamGroup, toCamel, type Args } from '../config/spec.ts';
import { ROW_CELLS, type Dataset, type Targets } from '../data/dataset.ts';
import { invalidData, invalidParam } from '../errors.ts';
import { optional, type Json, type JsonObject } from '../io/json.ts';
import { RT_EPS, bitsFloat, floatBits, hypotf, sigmoidf, softplusInvf, softplusf, tanhf } from '../math/float.ts';
import type { Mt19937 } from '../math/random.ts';
import { introsort } from '../math/sort.ts';
import { BLOCK, columnMeans, fitStump, sum, sumWeights } from '../math/stats.ts';
import type { Gradient } from '../tree/sampler.ts';
import {
  BaseObjective,
  checkPredictions,
  checkRowWeights,
  fillAlone,
  type Outputs,
  type PartObjective,
  requireLabels,
  type RowInput,
} from './objective.ts';

const f32 = Math.fround;

/** Weighted lower quantiles of every column, exact and independent of the row order. */
function exactQuantiles(labels: Targets, weights: Float32Array | null, alphas: readonly number[]): Float32Array {
  const { values, cols } = labels;
  const n = values.length / cols;
  const out = new Float32Array(cols * alphas.length);
  for (let o = 0; o < out.length; ++o) {
    const col = Math.floor(o / alphas.length);
    const alpha = alphas[o % alphas.length]!;
    let prefix = 0;
    let rank = 0;
    let empty = false;
    for (let shift = 24; shift >= 0; shift -= 8) {
      const hist = new Float64Array(256);
      const mask = shift === 24 ? 0 : (0xffffffff << (shift + 8)) >>> 0;
      for (let i = 0; i < n; ++i) {
        const key = orderedKey(values[i * cols + col]!);
        if ((key & mask) >>> 0 !== prefix) continue;
        hist[(key >>> shift) & 255]! += weights === null ? 1 : weights[i]!;
      }
      if (shift === 24) {
        const total = sum(hist);
        if (total === 0) {
          empty = true;
          break;
        }
        rank = alpha * total;
      }
      const bin = selectBin(hist, rank, alpha);
      const before = sum(hist.subarray(0, bin));
      rank = Math.min(Math.max(rank - before, 0), hist[bin]!);
      prefix = (prefix | (bin << shift)) >>> 0;
    }
    if (!empty) out[o] = bitsFloat(prefix & 0x80000000 ? prefix ^ 0x80000000 : ~prefix);
  }
  return out;
}

/** Maps single precision values to integers with the same order. */
function orderedKey(v: number): number {
  const b = floatBits(v);
  return (b & 0x80000000 ? ~b : b ^ 0x80000000) >>> 0;
}

function selectBin(hist: Float64Array, rank: number, alpha: number): number {
  if (alpha === 0) {
    const b = hist.findIndex((v) => v > 0);
    return Math.max(b, 0);
  }
  if (alpha !== 1) {
    let acc = 0;
    for (let b = 0; b < hist.length; ++b) {
      acc += hist[b]!;
      if (hist[b]! > 0 && acc >= rank) return b;
    }
  }
  return Math.max(hist.findLastIndex((v) => v > 0), 0);
}

/** Input of a loss that is smooth around zero, with the width of that range by output. */
interface SmoothInput extends RowInput {
  readonly scales: Float32Array;
}

/** Squared mean of the weighted root residuals of every output. Without weight there is no scale. */
function residualScales(preds: Float32Array, k: number, labels: Targets, weights: Float32Array | null, least: number): Float32Array {
  const { values: y, cols } = labels;
  const n = y.length / cols;
  const total = sumWeights(weights, n);
  const out = new Float32Array(k);
  if (Math.abs(total) < least) return out;
  for (let t = 0; t < k; ++t) {
    const col = cols === 1 ? 0 : t;
    let roots = 0;
    for (let b = 0; b < n; b += BLOCK) {
      let sum = 0;
      for (let i = b, e = Math.min(b + BLOCK, n); i < e; ++i) {
        const root = f32(Math.sqrt(Math.abs(f32(preds[i * k + t]! - y[i * cols + col]!))));
        sum += weights === null ? root : f32(weights[i]! * root);
      }
      roots += sum;
    }
    const root = roots / total;
    out[t] = root * root;
  }
  return out;
}

export class AbsoluteError extends BaseObjective implements PartObjective<SmoothInput> {
  readonly name = 'reg:absoluteerror';
  readonly task = 'regression';
  readonly defaultMetric = 'mae';

  override targets(data: Dataset): number {
    return Math.max(1, data.labels?.cols ?? 0);
  }

  gradient(preds: Float32Array, data: Dataset, _iteration: number, _rng: Mt19937, out: Gradient, fill = fillAlone): void {
    const labels = requireLabels(data, this.name);
    checkRowWeights(data);
    checkPredictions(preds, labels.values.length, this.name);
    const { weights } = data;
    const scales = residualScales(preds, out.k, labels, weights, 1e-6);
    fill(this, { preds, labels: labels.values, weights, scales, out }, out.n, out.k * ROW_CELLS);
  }

  fill({ preds, labels: y, weights, scales, out }: SmoothInput, begin: number, end: number): void {
    const { n, k, data: d } = out;
    for (let t = 0; t < k; ++t) {
      const scale = scales[t]!;
      for (let i = begin, j = begin * k + t, at = 2 * (t * n + begin); i < end; ++i, j += k, at += 2) {
        const r = f32(preds[j]! - y[j]!);
        const norm = hypotf(scale, r);
        const curvature = norm > 0 ? f32(scale / norm) : 1;
        const w = weights === null ? 1 : weights[i]!;
        d[at] = f32(w * r) * curvature;
        d[at + 1] = w * curvature;
      }
    }
  }

  override initEstimation(data: Dataset): Float32Array {
    const labels = requireLabels(data, this.name);
    checkRowWeights(data);
    return exactQuantiles(labels, data.weights, [0.5]);
  }
}

/** Checks quantile and expectile levels. */
export function checkAlphas(parameter: string, alphas: readonly number[]): void {
  const name = toCamel(parameter);
  if (alphas.length === 0) throw invalidParam(`\`${name}\` needs at least one value.`);
  if (!alphas.every((a) => a >= 0 && a <= 1)) throw invalidParam(`\`${name}\` must be in [0, 1].`);
  if (!alphas.every((a, i) => i === 0 || alphas[i - 1]! <= a)) {
    throw invalidParam(`\`${name}\` must be sorted in ascending order.`);
  }
}

export class QuantileError extends BaseObjective implements PartObjective<SmoothInput> {
  readonly name = 'reg:quantileerror';
  readonly task = 'regression';
  readonly defaultMetric = 'quantile';
  private readonly param = new ParamGroup({ quantile_alpha: { kind: 'f32s', def: [] } });

  override configure(args: Args): Set<string> {
    const used = this.param.update(args);
    checkAlphas('quantile_alpha', this.param.values.quantile_alpha);
    return used;
  }
  override targets(data: Dataset): number {
    if ((data.labels?.cols ?? 1) !== 1 && data.nRow > 0) {
      throw invalidData('Quantile regression supports a single label column.');
    }
    return this.param.values.quantile_alpha.length;
  }

  gradient(preds: Float32Array, data: Dataset, _iteration: number, _rng: Mt19937, out: Gradient, fill = fillAlone): void {
    const labels = requireLabels(data, this.name);
    checkRowWeights(data);
    const { weights } = data;
    checkPredictions(preds, out.n * out.k, this.name);
    const scales = residualScales(preds, out.k, labels, weights, Number.MIN_VALUE);
    fill(this, { preds, labels: labels.values, weights, scales, out }, out.n, out.k * ROW_CELLS);
  }

  fill({ preds, labels: y, weights, scales, out }: SmoothInput, begin: number, end: number): void {
    const alphas = this.param.values.quantile_alpha;
    const { n, k, data: d } = out;
    const smoothing = f32(0.04);
    const minRatio = f32(3e-4);
    const curvature = f32(0.5 / smoothing);
    for (let t = 0; t < k; ++t) {
      const scale = scales[t]!;
      const width = f32(smoothing * scale);
      const twoAlpha = f32(2 * alphas[t]!);
      for (let i = begin, at = 2 * (t * n + begin); i < end; ++i, at += 2) {
        const w = weights === null ? 1 : weights[i]!;
        if (!(scale > 0) || w === 0) {
          d[at] = 0;
          d[at + 1] = 0;
          continue;
        }
        const x = f32(f32(preds[i * k + t]! - y[i]!) / width);
        const th = tanhf(x);
        const slope = x === 0 ? 1 : f32(th / x);
        const ratio = slope > minRatio ? slope : minRatio;
        const g = f32(f32(0.5 * scale) * f32(f32(th + 1) - twoAlpha));
        d[at] = w * g;
        d[at + 1] = w * f32(curvature * ratio);
      }
    }
  }

  override initEstimation(data: Dataset): Float32Array {
    const labels = requireLabels(data, this.name);
    checkRowWeights(data);
    this.targets(data);
    return exactQuantiles(labels, data.weights, this.param.values.quantile_alpha);
  }

  /** Quantiles of one row are returned in ascending order. */
  override predTransform(preds: Outputs): Outputs {
    const k = this.param.values.quantile_alpha.length;
    if (k > 1) for (let b = 0; b < preds.values.length; b += k) introsort(preds.values.subarray(b, b + k));
    return preds;
  }
  override saveConfig(): JsonObject {
    return { name: this.name, quantile_loss_param: this.param.toJson() };
  }
  override loadConfig(json: Json): void {
    this.param.fromJson(optional(json, 'quantile_loss_param'));
    checkAlphas('quantile_alpha', this.param.values.quantile_alpha);
  }
}

/** The first output is an expectile, the others are softplus increments, so expectiles never cross. */
export class ExpectileError extends BaseObjective implements PartObjective<RowInput> {
  readonly name = 'reg:expectileerror';
  readonly task = 'regression';
  readonly defaultMetric = 'expectile';
  private readonly param = new ParamGroup({ expectile_alpha: { kind: 'f32s', def: [] } });

  override configure(args: Args): Set<string> {
    const used = this.param.update(args);
    checkAlphas('expectile_alpha', this.param.values.expectile_alpha);
    return used;
  }
  override targets(data: Dataset): number {
    if ((data.labels?.cols ?? 1) !== 1) throw invalidData('Expectile regression supports a single label column.');
    return this.param.values.expectile_alpha.length;
  }

  gradient(preds: Float32Array, data: Dataset, _iteration: number, _rng: Mt19937, out: Gradient, fill = fillAlone): void {
    const labels = requireLabels(data, this.name);
    checkRowWeights(data);
    checkPredictions(preds, out.n * out.k, this.name);
    fill(this, { preds, labels: labels.values, weights: data.weights, out }, out.n, out.k * ROW_CELLS);
  }

  fill({ preds, labels, weights, out }: RowInput, begin: number, end: number): void {
    const alphas = this.param.values.expectile_alpha;
    const { n, k, data: d } = out;
    const g = new Float32Array(k);
    const h = new Float32Array(k);
    for (let i = begin; i < end; ++i) {
      const y = labels[i]!;
      const w = weights === null ? 1 : weights[i]!;
      let p = preds[i * k]!;
      for (let j = 0; j < k; ++j) {
        if (j > 0) p = f32(p + f32(RT_EPS + softplusf(preds[i * k + j]!)));
        const diff = f32(p - y);
        const s = diff >= 0 ? f32(1 - alphas[j]!) : alphas[j]!;
        g[j] = f32(s * diff) * w;
        h[j] = s * w;
      }
      for (let j = 0; j < k; ++j) {
        let sg = 0;
        let sh = 0;
        for (let q = j; q < k; ++q) {
          sg = f32(sg + g[q]!);
          sh = f32(sh + h[q]!);
        }
        const scale = j === 0 ? 1 : sigmoidf(preds[i * k + j]!);
        const at = 2 * (j * n + i);
        d[at] = scale * sg;
        d[at + 1] = f32(scale * scale) * sh;
      }
    }
  }

  override initEstimation(data: Dataset): Float32Array {
    const labels = requireLabels(data, this.name);
    checkRowWeights(data);
    const k = this.targets(data);
    const n = data.nRow;
    const alphas = this.param.values.expectile_alpha;
    const mean = columnMeans(labels, data.weights)[0]!;
    const g: Gradient = { n, k, data: new Float32Array(2 * n * k) };
    for (let j = 0, at = 0; j < k; ++j) {
      for (let i = 0; i < n; ++i, at += 2) {
        const diff = f32(mean - labels.values[i]!);
        const s = diff >= 0 ? f32(1 - alphas[j]!) : alphas[j]!;
        const w = data.weights === null ? 1 : data.weights[i]!;
        g.data[at] = f32(s * diff) * w;
        g.data[at + 1] = s * w;
      }
    }
    const base = fitStump(g).map((v) => v + mean);
    for (let j = 1; j < k; ++j) if (base[j]! < base[j - 1]!) base[j] = base[j - 1]!;
    return base;
  }

  override predTransform(preds: Outputs): Outputs {
    const k = this.param.values.expectile_alpha.length;
    const v = preds.values;
    for (let b = 0; b < v.length; b += k) {
      let p = v[b]!;
      for (let j = 1; j < k; ++j) {
        p = f32(p + f32(RT_EPS + softplusf(v[b + j]!)));
        v[b + j] = p;
      }
    }
    return preds;
  }
  override probToMargin(base: Float32Array): void {
    if (base.length !== this.param.values.expectile_alpha.length) {
      throw invalidParam('`baseScore` needs one value for every expectile.');
    }
    for (let j = base.length - 1; j > 0; --j) {
      base[j] = softplusInvf(f32(f32(base[j]! - base[j - 1]!) - RT_EPS));
    }
  }
  override saveConfig(): JsonObject {
    return { name: this.name, expectile_loss_param: this.param.toJson() };
  }
  override loadConfig(json: Json): void {
    this.param.fromJson(optional(json, 'expectile_loss_param'));
  }
}
