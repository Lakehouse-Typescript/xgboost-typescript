/** Softmax classification. */
import { ParamGroup, type Args } from '../config/spec.ts';
import { ROW_CELLS, type Dataset, type Targets } from '../data/dataset.ts';
import { checkClassLabels } from '../data/labels.ts';
import { invalidData, invalidParam } from '../errors.ts';
import { optional, type Json, type JsonObject } from '../io/json.ts';
import { log } from '../math/double.ts';
import { RT_EPS, expf } from '../math/float.ts';
import type { Mt19937 } from '../math/random.ts';
import { sumWeights } from '../math/stats.ts';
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

export class Softmax extends BaseObjective implements PartObjective<RowInput> {
  readonly name: 'multi:softmax' | 'multi:softprob';
  readonly task = 'classification';
  readonly defaultMetric = 'mlogloss';
  private readonly param = new ParamGroup({ num_class: { kind: 'int', def: 1, lo: 1 } });

  constructor(name: 'multi:softmax' | 'multi:softprob') {
    super();
    this.name = name;
  }

  get numClass(): number {
    return this.param.values.num_class;
  }
  override configure(args: Args): Set<string> {
    if (args.get('num_class') === 0) throw invalidParam(`Set \`numClass\` to the number of classes for \`${this.name}\`.`);
    return this.param.update(args);
  }

  checkLabels(labels: Targets): void {
    checkClassLabels(labels.values, this.numClass, this.name);
  }

  gradient(preds: Float32Array, data: Dataset, _iteration: number, _rng: Mt19937, out: Gradient, fill = fillAlone): void {
    const labels = requireLabels(data, this.name);
    checkRowWeights(data);
    checkPredictions(preds, out.n * out.k, this.name);
    fill(this, { preds, labels: labels.values, weights: data.weights, out }, out.n, out.k * ROW_CELLS);
  }

  fill({ preds, labels: y, weights, out }: RowInput, begin: number, end: number): void {
    const { n, k, data: d } = out;
    const e = new Float32Array(k);
    const minHess = f32(1e-16);
    for (let i = begin, b = begin * k; i < end; ++i, b += k) {
      let max = preds[b]!;
      for (let c = 1; c < k; ++c) if (preds[b + c]! > max) max = preds[b + c]!;
      let total = 0;
      for (let c = 0; c < k; ++c) total += e[c] = expf(f32(preds[b + c]! - max));
      total = f32(total);
      const w = weights === null ? 1 : weights[i]!;
      const label = y[i]!;
      for (let c = 0; c < k; ++c) {
        let g = f32(e[c]! / total);
        if (c === label) g = f32(g - 1);
        const at = 2 * (c * n + i);
        d[at] = g * w;
        const h = f32(Math.abs(g) * w);
        d[at + 1] = h > minHess ? h : minHess;
      }
    }
  }

  override initEstimation(data: Dataset): Float32Array {
    const labels = requireLabels(data, this.name);
    if (labels.cols > 1) throw invalidData(`\`${this.name}\` supports a single label column.`);
    checkRowWeights(data);
    this.checkLabels(labels);
    const k = this.numClass;
    const base = new Float32Array(k);
    // Keep the reference accumulation order until a positive weight disappears entirely.
    for (let i = 0; i < labels.values.length; ++i) {
      const c = labels.values[i]!;
      const weight = data.weights === null ? 1 : data.weights[i]!;
      const previous = base[c]!;
      base[c] = previous + weight;
      if (weight > 0 && base[c] === previous) {
        const counts = new Float64Array(k);
        for (let row = 0; row < labels.values.length; ++row) {
          counts[labels.values[row]!]! += data.weights === null ? 1 : data.weights[row]!;
        }
        base.set(counts);
        break;
      }
    }
    const total = sumWeights(data.weights, labels.values.length);
    if (!(total >= RT_EPS)) throw invalidData('Weights must contain at least one non-zero value.');
    const scale = 1 / total;
    let mean = 0;
    for (let c = 0; c < k; ++c) base[c] = log(f32(f32(base[c]! * scale) + RT_EPS));
    for (let c = 0; c < k; ++c) mean = f32(mean + f32(base[c]! / k));
    for (let c = 0; c < k; ++c) base[c] = base[c]! - mean;
    return base;
  }

  override predTransform(preds: Outputs): Outputs {
    if (this.name === 'multi:softprob') {
      this.evalTransform(preds);
      return preds;
    }
    const k = this.numClass;
    const { values } = preds;
    const out = new Float32Array(values.length / k);
    for (let i = 0; i < out.length; ++i) {
      let best = 0;
      for (let c = 1; c < k; ++c) if (values[i * k + c]! > values[i * k + best]!) best = c;
      out[i] = best;
    }
    return { values: out, cols: 1 };
  }

  override evalTransform({ values }: Outputs): void {
    softmaxInPlace(values, this.numClass);
  }
  override saveConfig(): JsonObject {
    return { name: this.name, softmax_multiclass_param: this.param.toJson() };
  }
  override loadConfig(json: Json): void {
    this.param.fromJson(optional(json, 'softmax_multiclass_param'));
  }
}

function softmaxInPlace(v: Float32Array, k: number): void {
  for (let b = 0; b < v.length; b += k) {
    let max = v[b]!;
    for (let c = 1; c < k; ++c) if (v[b + c]! > max) max = v[b + c]!;
    let total = 0;
    for (let c = 0; c < k; ++c) total += v[b + c] = expf(f32(v[b + c]! - max));
    total = f32(total);
    for (let c = 0; c < k; ++c) v[b + c] = v[b + c]! / total;
  }
}
