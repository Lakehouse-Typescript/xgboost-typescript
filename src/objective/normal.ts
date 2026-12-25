/** Normal likelihood with a mean and a log variance output. */
import { ROW_CELLS, type Dataset } from '../data/dataset.ts';
import { invalidData } from '../errors.ts';
import { exp, log } from '../math/double.ts';
import { FLT_EPSILON, FLT_MAX } from '../math/float.ts';
import type { Mt19937 } from '../math/random.ts';
import { columnMeans } from '../math/stats.ts';
import type { Gradient } from '../tree/sampler.ts';
import {
  BaseObjective,
  checkPredictions,
  checkRowWeights,
  fillAlone,
  type PartObjective,
  requireLabels,
  type RowInput,
} from './objective.ts';

const LIMIT = Math.sqrt(FLT_MAX) / 2;
const LOG_LIMIT = log(FLT_MAX);

function putFinite(g: number, h: number, d: Float32Array, at: number): void {
  const size = Math.max(Math.abs(g), h);
  const scale = size > LIMIT ? LIMIT / size : 1;
  d[at] = g * scale;
  d[at + 1] = h * scale;
}

export class NormalLikelihood extends BaseObjective implements PartObjective<RowInput> {
  readonly name = 'reg:normal';
  readonly task = 'regression';
  readonly defaultMetric = 'normal-nloglik';

  override targets(data: Dataset): number {
    if ((data.labels?.cols ?? 1) > 1) throw invalidData('`reg:normal` supports a single label column.');
    return 2;
  }

  gradient(preds: Float32Array, data: Dataset, _iteration: number, _rng: Mt19937, out: Gradient, fill = fillAlone): void {
    const { values: labels } = requireLabels(data, this.name);
    checkRowWeights(data);
    checkPredictions(preds, out.n * 2, this.name);
    fill(this, { preds, labels, weights: data.weights, out }, out.n, 2 * ROW_CELLS);
  }

  fill({ preds, labels: y, weights, out }: RowInput, begin: number, end: number): void {
    const { n, data: d } = out;
    for (let i = begin; i < end; ++i) {
      const w = weights === null ? 1 : weights[i]!;
      const r = preds[2 * i]! - y[i]!;
      const precision = exp(Math.min(Math.max(-preds[2 * i + 1]!, -LOG_LIMIT), LOG_LIMIT));
      const z = (r * r + FLT_EPSILON) * precision;
      putFinite(w * r * precision, w * precision, d, 2 * i);
      putFinite(w * (0.5 * (1 - z)), w * ((1 + 2 * z) / 6), d, 2 * (n + i));
    }
  }

  override initEstimation(data: Dataset): Float32Array {
    const labels = requireLabels(data, this.name);
    checkRowWeights(data);
    const mean = columnMeans(labels, data.weights)[0]!;
    let sq = 0;
    let sw = 0;
    for (let b = 0; b < data.nRow; b += 2048) {
      let s = 0;
      let c = 0;
      for (let i = b, e = Math.min(b + 2048, data.nRow); i < e; ++i) {
        const w = data.weights === null ? 1 : data.weights[i]!;
        const diff = labels.values[i]! - mean;
        s += w * diff * diff;
        c += w;
      }
      sq += s;
      sw += c;
    }
    if (!(sw > 0)) throw invalidData('Weights must contain at least one non-zero value.');
    return Float32Array.of(mean, log(sq / sw + FLT_EPSILON));
  }
}
