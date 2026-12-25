/** Survival objectives. */
import { ParamGroup, type Args } from '../config/spec.ts';
import { ROW_CELLS, type Dataset } from '../data/dataset.ts';
import { invalidData } from '../errors.ts';
import { optional, type Json, type JsonObject } from '../io/json.ts';
import { exp } from '../math/double.ts';
import { RT_EPS, expf, logf, once } from '../math/float.ts';
import type { Mt19937 } from '../math/random.ts';
import { argsortStable } from '../math/sort.ts';
import { aftGradient, logOfBounds, type LabelBounds } from '../math/survival.ts';
import type { Gradient } from '../tree/sampler.ts';
import {
  BaseObjective,
  checkPredictions,
  checkRowWeights,
  fillAlone,
  type GradientInput,
  type Outputs,
  type PartObjective,
  requireLabels,
} from './objective.ts';

export const AFT_PARAMS = {
  aft_loss_distribution: { kind: 'enum', def: 'normal', values: ['normal', 'logistic', 'extreme'] },
  aft_loss_distribution_scale: { kind: 'f32', def: 1 },
} as const;

/** Label interval of every row. */
export function labelBounds(data: Dataset): LabelBounds {
  const { labelLowerBound: lower, labelUpperBound: upper } = data;
  if (lower === null || upper === null || lower.length !== data.nRow || upper.length !== data.nRow) {
    throw invalidData('Accelerated failure time models need a lower and an upper label bound for every row.');
  }
  return { lower, upper, logLower: logOfBounds(lower), logUpper: logOfBounds(upper) };
}

interface AftInput extends GradientInput, LabelBounds {
  readonly preds: Float32Array;
  readonly weights: Float32Array | null;
}

export class AcceleratedFailureTime extends BaseObjective implements PartObjective<AftInput> {
  readonly name = 'survival:aft';
  readonly task = 'survival';
  readonly defaultMetric = 'aft-nloglik';
  private readonly param = new ParamGroup(AFT_PARAMS);

  override configure(args: Args): Set<string> {
    return this.param.update(args);
  }

  gradient(preds: Float32Array, data: Dataset, _iteration: number, _rng: Mt19937, out: Gradient, fill = fillAlone): void {
    const bounds = labelBounds(data);
    checkRowWeights(data);
    checkPredictions(preds, out.n, this.name);
    fill(this, { ...bounds, preds, weights: data.weights, out }, out.n, 4 * ROW_CELLS);
  }

  fill(input: AftInput, begin: number, end: number): void {
    const { preds, weights, out } = input;
    const { aft_loss_distribution: dist, aft_loss_distribution_scale: sigma } = this.param.values;
    const pair = new Float64Array(2);
    for (let i = begin; i < end; ++i) {
      aftGradient(dist, input, i, preds[i]!, sigma, pair);
      const w = weights === null ? 1 : weights[i]!;
      out.data[2 * i] = Math.fround(pair[0]!) * w;
      out.data[2 * i + 1] = Math.fround(pair[1]!) * w;
    }
  }
  override predTransform(preds: Outputs): Outputs {
    const v = preds.values;
    for (let i = 0; i < v.length; ++i) v[i] = expf(v[i]!);
    return preds;
  }
  /** Metrics work on the predicted log time. */
  override evalTransform(): void {}
  override probToMargin(base: Float32Array): void {
    for (let i = 0; i < base.length; ++i) base[i] = logf(base[i]!);
  }
  override saveConfig(): JsonObject {
    return { name: this.name, aft_loss_param: this.param.toJson() };
  }
  override loadConfig(json: Json): void {
    this.param.fromJson(optional(json, 'aft_loss_param'));
  }
}

/** Rows ordered by the absolute value of the label. */
export const absoluteLabelOrder: (labels: Float32Array) => Uint32Array = once((labels) => argsortStable(labels.map(Math.abs)));

/** Cox proportional hazards. Negative labels are right censored. */
export class Cox extends BaseObjective {
  readonly name = 'survival:cox';
  readonly task = 'regression';
  readonly defaultMetric = 'cox-nloglik';

  gradient(preds: Float32Array, data: Dataset, _iteration: number, _rng: Mt19937, out: Gradient): void {
    const { values: y } = requireLabels(data, this.name);
    checkRowWeights(data);
    checkPredictions(preds, y.length, this.name);
    const order = absoluteLabelOrder(y);
    let risk = 0;
    for (let i = 0; i < order.length; ++i) risk += expf(preds[order[i]!]!);
    let r = 0;
    let s = 0;
    let lastExp = 0;
    let lastAbs = 0;
    let pending = 0;
    for (let i = 0; i < order.length; ++i) {
      const row = order[i]!;
      const e = exp(preds[row]!);
      const w = data.weights === null ? 1 : data.weights[row]!;
      const abs = Math.abs(y[row]!);
      pending += lastExp;
      if (lastAbs < abs) {
        risk -= pending;
        pending = 0;
      }
      if (y[row]! > 0) {
        r += 1 / risk;
        s += 1 / (risk * risk);
      }
      out.data[2 * row] = (e * r - (y[row]! > 0 ? 1 : 0)) * w;
      out.data[2 * row + 1] = (e * r - e * e * s) * w;
      lastAbs = abs;
      lastExp = e;
    }
  }
  override initEstimation(data: Dataset): Float32Array {
    return new Float32Array(this.targets(data)).fill(1);
  }
  override predTransform(preds: Outputs): Outputs {
    const v = preds.values;
    for (let i = 0; i < v.length; ++i) v[i] = expf(v[i]!);
    return preds;
  }
  override probToMargin(base: Float32Array): void {
    for (let i = 0; i < base.length; ++i) base[i] = logf(Math.max(base[i]!, RT_EPS));
  }
}
