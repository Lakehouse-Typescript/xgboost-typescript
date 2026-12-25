/** Elementwise regression and binary classification objectives. */
import { ParamGroup, type Args } from '../config/spec.ts';
import type { Dataset, Targets } from '../data/dataset.ts';
import { invalidParam } from '../errors.ts';
import { optional, type Json, type JsonObject } from '../io/json.ts';
import { expm1 } from '../math/double.ts';
import { FLT_MAX, FLT_MIN, RT_EPS, expf, expm1f, hypotf, log1pOfLabels, log1pf, logf, sigmoidf } from '../math/float.ts';
import { formatG } from '../math/format.ts';
import { columnMeans, fitStump } from '../math/stats.ts';
import type { Gradient } from '../tree/sampler.ts';
import { ElementwiseObjective, checkRowWeights, requireLabels, type Outputs, type Task } from './objective.ts';

const f32 = Math.fround;

function mapInPlace(v: Float32Array, fn: (x: number) => number): void {
  for (let i = 0; i < v.length; ++i) v[i] = fn(v[i]!);
}

export class SquaredError extends ElementwiseObjective {
  readonly name = 'reg:squarederror';
  readonly task = 'regression';
  readonly defaultMetric = 'rmse';
  override readonly constHess = true;

  protected pair(p: number, y: number, w: number, d: Float32Array, at: number): void {
    d[at] = f32(p - y) * w;
    d[at + 1] = w;
  }
  override initEstimation(data: Dataset): Float32Array {
    return this.meanIntercept(data);
  }
}

/** Smallest margin of the squared log loss. Takes the place of NaN too. */
const MIN_LOG1P = f32(-1 + RT_EPS);

type LogisticName = 'reg:logistic' | 'binary:logistic' | 'binary:logitraw';

export class Logistic extends ElementwiseObjective {
  readonly name: LogisticName;
  readonly task: Task;
  readonly defaultMetric: string;
  protected override readonly labelError = 'Labels must be in [0, 1] for logistic regression.';
  private readonly param = new ParamGroup({
    scale_pos_weight: { kind: 'f32', def: 1, lo: 0 },
  });

  constructor(name: LogisticName) {
    super();
    this.name = name;
    this.task = name === 'binary:logistic' ? 'binary' : 'regression';
    this.defaultMetric = name === 'reg:logistic' ? 'rmse' : 'logloss';
  }

  override configure(args: Args): Set<string> {
    return this.param.update(args);
  }
  protected override validLabel(y: number): boolean {
    return y >= 0 && y <= 1;
  }
  protected pair(p: number, y: number, w: number, d: Float32Array, at: number): void {
    const prob = sigmoidf(p);
    if (y === 1) w = f32(w * this.param.values.scale_pos_weight);
    const h = f32(prob * f32(1 - prob));
    d[at] = f32(prob - y) * w;
    d[at + 1] = (h > 1e-16 ? h : 1.0000000168623835e-16) * w;
  }
  override initEstimation(data: Dataset): Float32Array {
    const spw = this.param.values.scale_pos_weight;
    let base: Float32Array;
    if (Math.abs(f32(spw - 1)) <= RT_EPS) {
      base = this.meanIntercept(data);
    } else {
      const labels = requireLabels(data, this.name);
      checkRowWeights(data);
      this.checkLabels(labels);
      base = fitStump(this.positiveRate(labels, data.weights, spw));
    }
    if (this.name === 'binary:logitraw') this.toMargin(base);
    return base;
  }
  private positiveRate(labels: Targets, weights: Float32Array | null, spw: number): Gradient {
    const k = labels.cols;
    const n = labels.values.length / k;
    const g: Gradient = { n, k, data: new Float32Array(2 * n * k) };
    for (let t = 0, at = 0; t < k; ++t) {
      for (let i = 0; i < n; ++i, at += 2) {
        const y = labels.values[i * k + t]!;
        let w = weights === null ? 1 : weights[i]!;
        if (y === 1) w = f32(w * spw);
        g.data[at] = -y * w;
        g.data[at + 1] = w;
      }
    }
    return g;
  }
  override predTransform(preds: Outputs): Outputs {
    if (this.name !== 'binary:logitraw') mapInPlace(preds.values, sigmoidf);
    return preds;
  }
  override probToMargin(base: Float32Array): void {
    if (this.name === 'binary:logitraw') return;
    if (!base.every((v) => v >= 0 && v <= 1)) throw invalidParam('`baseScore` must be in [0, 1] for the logistic loss.');
    this.toMargin(base);
  }
  private toMargin(base: Float32Array): void {
    mapInPlace(base, (v) => {
      const x = Math.min(Math.max(v, RT_EPS), f32(1 - RT_EPS));
      return -logf(f32(f32(1 / x) - 1));
    });
  }
  override saveConfig(): JsonObject {
    return { name: this.name, reg_loss_param: this.param.toJson() };
  }
  override loadConfig(json: Json): void {
    this.param.fromJson(optional(json, 'reg_loss_param'));
  }
}

/** Squared error of `log(1 + y)`, fitted on the original or on the log scale. */
export class SquaredLog extends ElementwiseObjective {
  readonly name: 'reg:squaredlogerror' | 'reg:squaredlog1perror';
  readonly task = 'regression';
  readonly defaultMetric = 'rmsle';
  override readonly constHess: boolean;
  protected override readonly labelError = 'Labels must be greater than -1 so that log(label + 1) is defined.';
  private readonly logLink: boolean;

  constructor(name: 'reg:squaredlogerror' | 'reg:squaredlog1perror') {
    super();
    this.name = name;
    this.logLink = this.constHess = name === 'reg:squaredlog1perror';
  }

  protected override validLabel(y: number): boolean {
    return y > -1;
  }
  protected override scaled(labels: Float32Array): Float32Array {
    return log1pOfLabels(labels);
  }
  protected pair(p: number, ly: number, w: number, d: Float32Array, at: number): void {
    if (this.logLink) {
      d[at] = f32(p - ly) * w;
      d[at + 1] = w;
      return;
    }
    if (!(p > MIN_LOG1P)) p = MIN_LOG1P;
    const lp = log1pf(p);
    const p1 = f32(p + 1);
    const g = f32(f32(lp - ly) / p1);
    const raw = f32(f32(f32(-lp + ly) + 1) / f32(p1 * p1));
    const h = raw > RT_EPS ? raw : RT_EPS;
    d[at] = g * w;
    d[at + 1] = h * w;
  }
  override initEstimation(data: Dataset): Float32Array {
    const labels = requireLabels(data, this.name);
    checkRowWeights(data);
    this.checkLabels(labels);
    const base = columnMeans({ values: log1pOfLabels(labels.values), cols: labels.cols }, data.weights);
    return base.map((v) => Math.min(expm1(v), FLT_MAX));
  }
  override predTransform(preds: Outputs): Outputs {
    if (this.logLink) mapInPlace(preds.values, (m) => Math.min(Math.max(expm1f(m), -0.9999999403953552), FLT_MAX));
    return preds;
  }
  override probToMargin(base: Float32Array): void {
    if (!this.logLink) return;
    if (!base.every((v) => v > -1)) throw invalidParam('`baseScore` must be greater than -1 for reg:squaredlog1perror.');
    mapInPlace(base, log1pf);
  }
}

export class PseudoHuber extends ElementwiseObjective {
  readonly name = 'reg:pseudohubererror';
  readonly task = 'regression';
  readonly defaultMetric = 'mphe';
  private readonly param = new ParamGroup({ huber_slope: { kind: 'f32', def: 1 } });

  override configure(args: Args): Set<string> {
    const used = this.param.update(args);
    if (this.param.values.huber_slope === 0) throw invalidParam('`huberSlope` must be different from 0.');
    return used;
  }
  protected pair(p: number, y: number, w: number, d: Float32Array, at: number): void {
    const slope = this.param.values.huber_slope;
    const z = f32(p - y);
    const h = f32(Math.abs(slope) / hypotf(slope, z));
    d[at] = f32(z * h) * w;
    d[at + 1] = h * w;
  }
  override initEstimation(data: Dataset): Float32Array {
    return this.newtonIntercept(data);
  }
  override saveConfig(): JsonObject {
    return { name: this.name, pseudo_huber_param: this.param.toJson() };
  }
  override loadConfig(json: Json): void {
    this.param.fromJson(optional(json, 'pseudo_huber_param'));
  }
}

abstract class LogLink extends ElementwiseObjective {
  readonly task = 'regression';
  override initEstimation(data: Dataset): Float32Array {
    return this.meanIntercept(data);
  }
  override predTransform(preds: Outputs): Outputs {
    mapInPlace(preds.values, expf);
    return preds;
  }
  override probToMargin(base: Float32Array): void {
    mapInPlace(base, (v) => logf(Math.max(v, RT_EPS)));
  }
}

export class Gamma extends LogLink {
  readonly name = 'reg:gamma';
  readonly defaultMetric = 'gamma-deviance';
  protected override readonly labelError = 'Labels must be positive for gamma regression.';

  protected override validLabel(y: number): boolean {
    return y > 0;
  }
  protected pair(p: number, y: number, w: number, d: Float32Array, at: number): void {
    const ratio = f32(y / expf(p));
    d[at] = f32(1 - ratio) * w;
    d[at + 1] = f32(f32(f32(2 * ratio) + 1) / 3) * w;
  }
  override probToMargin(base: Float32Array): void {
    if (!base.every((v) => v > 0)) throw invalidParam('`baseScore` must be greater than 0 for gamma regression.');
    mapInPlace(base, logf);
  }
}

export class Poisson extends LogLink {
  readonly name = 'count:poisson';
  readonly defaultMetric = 'poisson-nloglik';
  protected override readonly labelError = 'Labels must be non-negative for Poisson regression.';

  protected override validLabel(y: number): boolean {
    return y >= 0;
  }
  protected pair(p: number, y: number, w: number, d: Float32Array, at: number): void {
    const mu = expf(p);
    d[at] = f32(mu - y) * w;
    d[at + 1] = f32(f32(f32(2 * mu) + y) * w) / 3;
  }
}

export class Tweedie extends LogLink {
  readonly name = 'reg:tweedie';
  protected override readonly labelError = 'Labels must be non-negative for Tweedie regression.';
  private readonly param = new ParamGroup({ tweedie_variance_power: { kind: 'f32', def: 1.5, lo: 1, hi: 2 } });

  get defaultMetric(): string {
    return `tweedie-nloglik@${formatG(this.param.values.tweedie_variance_power, 6)}`;
  }
  override configure(args: Args): Set<string> {
    return this.param.update(args);
  }
  protected override validLabel(y: number): boolean {
    return y >= 0;
  }
  protected pair(p: number, y: number, w: number, d: Float32Array, at: number): void {
    const rho = this.param.values.tweedie_variance_power;
    const a = f32(y * expf(f32(f32(1 - rho) * p)));
    const b = expf(f32(f32(2 - rho) * p));
    d[at] = f32(b - a) * w;
    d[at + 1] = f32(f32(f32(rho * a) + f32(f32(3 - rho) * b)) * w) / 3;
  }
  override saveConfig(): JsonObject {
    return { name: this.name, tweedie_regression_param: this.param.toJson() };
  }
  override loadConfig(json: Json): void {
    this.param.fromJson(optional(json, 'tweedie_regression_param'));
  }
}

export class Hinge extends ElementwiseObjective {
  readonly name = 'binary:hinge';
  readonly task = 'regression';
  readonly defaultMetric = 'error';
  protected override readonly labelError = 'Labels must be 0 or 1 for hinge loss.';

  protected override validLabel(y: number): boolean {
    return y === 0 || y === 1;
  }
  protected pair(p: number, y: number, w: number, d: Float32Array, at: number): void {
    const s = f32(f32(y * 2) - 1);
    const active = f32(p * s) < 1;
    d[at] = active ? -s * w : 0;
    d[at + 1] = active ? w : FLT_MIN;
  }
  override initEstimation(data: Dataset): Float32Array {
    const base = this.meanIntercept(data);
    this.checkLabels(data.labels!);
    return base.map((v) => (v > 0.5 ? 1 : v < 0.5 ? -1 : 0));
  }
  override predTransform(preds: Outputs): Outputs {
    mapInPlace(preds.values, (m) => (m > 0 ? 1 : 0));
    return preds;
  }
}
