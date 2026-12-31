/** Contract of an evaluation metric and the elementwise implementations. */
import type { Args } from '../config/spec.ts';
import type { Dataset } from '../data/dataset.ts';
import { invalidData, invalidParam } from '../errors.ts';
import type { Json, JsonObject } from '../io/json.ts';
import { log } from '../math/double.ts';
import { RT_EPS, expf, log1pOfLabels, log1pf, logf } from '../math/float.ts';
import { formatG } from '../math/format.ts';
import { lgamma } from '../math/special.ts';

const f32 = Math.fround;

export interface Metric {
  readonly name: string;
  configure(args: Args): Set<string>;
  /** `preds` holds transformed predictions, row-major. */
  evaluate(preds: Float32Array, data: Dataset, sum?: Sum): number;
  reset?(): void;
  saveConfig(): JsonObject;
  loadConfig(json: Json): void;
}

export abstract class BaseMetric implements Metric {
  abstract readonly name: string;
  configure(_args: Args): Set<string> {
    return new Set();
  }
  abstract evaluate(preds: Float32Array, data: Dataset, sum?: Sum): number;
  saveConfig(): JsonObject {
    return { name: this.name };
  }
  loadConfig(_json: Json): void {}
}

/** Checks that weights, if any, are given per row. */
export function rowWeightsOnly(data: Dataset): Float32Array | null {
  if (data.weights === null) return null;
  if (data.groupPtr !== null && data.groupPtr.length > 0) {
    throw invalidData('This metric is computed per row and does not accept query group weights.');
  }
  if (data.weights.length !== data.nRow) {
    throw invalidData(`Expected ${data.nRow} weights, one per row, received ${data.weights.length}.`);
  }
  return data.weights;
}

export interface Totals {
  residue: number;
  weight: number;
}

/** What losses depend on. */
export interface LossInput {
  readonly preds: Float32Array;
  readonly labels: Float32Array;
  /** Labels per row. */
  readonly cols: number;
  readonly weights: Float32Array | null;
}

/** Items whose losses are added up before they become part of the total. */
export const BLOCK = 2048;

/** Metric made from the losses of many items, which do not depend on each other. */
export abstract class LossMetric<Input extends object = LossInput> extends BaseMetric {
  /** What `createMetric` made it from. The name can have fewer digits. */
  source = '';

  /** Writes the weighted loss and the weight of an item to `out`. */
  protected abstract item(input: Input, i: number, out: Totals): void;

  /** Adds up a block of `n` items. */
  block(input: Input, block: number, n: number): Totals {
    const one = { residue: 0, weight: 0 };
    let residue = 0;
    let weight = 0;
    for (let i = block * BLOCK, end = Math.min(i + BLOCK, n); i < end; ++i) {
      this.item(input, i, one);
      residue += one.residue;
      weight += one.weight;
    }
    return { residue, weight };
  }
}

/** Adds up the losses of `n` items, here or on several threads. */
export type Sum = <Input extends object>(metric: LossMetric<Input>, input: Input, n: number) => Totals;
export const sumAlone: Sum = (metric, input, n) => {
  const total = { residue: 0, weight: 0 };
  for (let b = 0; b * BLOCK < n; ++b) {
    const { residue, weight } = metric.block(input, b, n);
    total.residue += residue;
    total.weight += weight;
  }
  return total;
};

export function ratio(t: Totals): number {
  return t.weight === 0 ? t.residue : t.residue / t.weight;
}

/** Metric that averages a loss computed for every label. */
export class ElementwiseMetric extends LossMetric {
  readonly name: string;
  private readonly loss: (label: number, pred: number) => number;
  private readonly final: (t: Totals) => number;
  private readonly scaled: (labels: Float32Array) => Float32Array;

  /** The loss gets the labels as `scaled` returns them. */
  constructor(name: string, loss: (label: number, pred: number) => number, final: (t: Totals) => number = ratio, scaled = (labels: Float32Array): Float32Array => labels) {
    super();
    this.name = name;
    this.loss = loss;
    this.final = final;
    this.scaled = scaled;
  }

  evaluate(preds: Float32Array, data: Dataset, sum = sumAlone): number {
    const labels = data.labels?.values ?? new Float32Array(0);
    if (preds.length !== labels.length) {
      throw invalidData(
        `\`${this.name}\` needs one prediction per label: received ${preds.length} predictions for ${labels.length} labels. ` +
          'Use `merror` or `mlogloss` for multi-class models.',
      );
    }
    return this.final(sum(this, { preds, labels: this.scaled(labels), cols: data.labels?.cols ?? 1, weights: rowWeightsOnly(data) }, labels.length));
  }
  protected item({ preds, labels, cols, weights }: LossInput, i: number, out: Totals): void {
    const w = weights === null ? 1 : weights[cols === 1 ? i : Math.floor(i / cols)]!;
    out.residue = w === 0 ? 0 : f32(f32(this.loss(labels[i]!, preds[i]!)) * w);
    out.weight = w;
  }
}

const root = (t: Totals): number => Math.sqrt(ratio(t));

/** Smallest probability that enters a logarithm. */
const MIN_PROB = f32(1e-16);
const LOG_MIN_PROB = logf(MIN_PROB);

function xlogy(x: number, y: number): number {
  return x === 0 ? 0 : f32(x * logf(y < MIN_PROB ? MIN_PROB : y));
}

function poissonNll(y: number, p: number): number {
  return y === 0 || Math.abs(p) === Infinity ? p : p - y * log(p);
}

export const rmse = (): Metric =>
  new ElementwiseMetric(
    'rmse',
    (y, p) => {
      const d = f32(y - p);
      return d * d;
    },
    root,
  );
export const rmsle = (): Metric =>
  new ElementwiseMetric(
    'rmsle',
    (ly, p) => {
      const d = f32(ly - log1pf(p));
      return d * d;
    },
    root,
    log1pOfLabels,
  );
export const mae = (): Metric => new ElementwiseMetric('mae', (y, p) => Math.abs(f32(y - p)));
export const mape = (): Metric => new ElementwiseMetric('mape', (y, p) => Math.abs(f32(y - p) / y));
export const logloss = (): Metric =>
  new ElementwiseMetric('logloss', (y, p) => xlogy(-y, p) + xlogy(-f32(1 - y), f32(1 - p)));

export function error(param: string | null): Metric {
  let threshold = 0.5;
  if (param !== null) {
    threshold = f32(parseFloat(param));
    if (Number.isNaN(threshold)) throw invalidParam(`Cannot read the threshold of the metric "error@${param}".`);
  }
  const name = threshold === 0.5 ? 'error' : `error@${formatG(threshold, 6)}`;
  return new ElementwiseMetric(name, (y, p) => (p > threshold ? 1 - y : y));
}

export const poissonNloglik = (): Metric =>
  new ElementwiseMetric('poisson-nloglik', (y, p) => {
    const q = p < 1e-16 ? 1e-16 : p;
    return lgamma(y + 1) + poissonNll(y, q);
  });

export const gammaDeviance = (): Metric =>
  new ElementwiseMetric(
    'gamma-deviance',
    (y, p) => {
      const q = f32(p + RT_EPS);
      const z = f32(y + RT_EPS);
      return f32(logf(f32(q / z)) + f32(z / q)) - 1;
    },
    (t) => (2 * t.residue) / (t.weight <= 0 ? RT_EPS : t.weight),
  );

export const gammaNloglik = (): Metric =>
  new ElementwiseMetric('gamma-nloglik', (y, p) => {
    const q = Math.max(p, RT_EPS);
    const theta = f32(-1 / q);
    return -f32(f32(y * theta) + logf(-theta));
  });

export function tweedieNloglik(param: string | null): Metric {
  const rho = f32(parseFloat(param ?? ''));
  if (!(rho >= 1 && rho < 2)) {
    throw invalidParam(`The metric "tweedie-nloglik" needs a variance power in [1, 2), for example "tweedie-nloglik@1.5".`);
  }
  const one = f32(1 - rho);
  const two = f32(2 - rho);
  return new ElementwiseMetric(`tweedie-nloglik@${formatG(rho, 6)}`, (y, p) => {
    if (rho === 1) return poissonNll(y, p);
    const lp = logf(p);
    const a = f32(f32(y * expf(f32(one * lp))) / one);
    const b = f32(expf(f32(two * lp)) / two);
    return -a + b;
  });
}

const LOG_TWO_PI = f32(1.8378770664093453);

/** Mean and log variance predictions scored with the normal likelihood. */
export class NormalNloglik extends LossMetric {
  readonly name = 'normal-nloglik';

  evaluate(preds: Float32Array, data: Dataset, sum = sumAlone): number {
    const labels = data.labels?.values ?? new Float32Array(0);
    if ((data.labels?.cols ?? 1) !== 1 || preds.length !== 2 * labels.length) {
      throw invalidData('`normal-nloglik` needs a mean and a log variance prediction for every label.');
    }
    return ratio(sum(this, { preds, labels, cols: 1, weights: rowWeightsOnly(data) }, labels.length));
  }
  protected item({ preds, labels, weights }: LossInput, i: number, out: Totals): void {
    const w = weights === null ? 1 : weights[i]!;
    const lv = preds[2 * i + 1]!;
    const r = f32(labels[i]! - preds[2 * i]!);
    const z = r === 0 ? 0 : expf(f32(f32(2 * logf(Math.abs(r))) - lv));
    out.residue = f32(f32(0.5 * f32(f32(LOG_TWO_PI + lv) + z)) * w);
    out.weight = w;
  }
}

/** Multi-class error and log loss. */
export class MulticlassMetric extends LossMetric {
  readonly name: 'merror' | 'mlogloss';

  constructor(name: 'merror' | 'mlogloss') {
    super();
    this.name = name;
  }

  evaluate(preds: Float32Array, data: Dataset, sum = sumAlone): number {
    const labels = data.labels?.values ?? new Float32Array(0);
    const weights = rowWeightsOnly(data);
    if ((data.labels?.cols ?? 1) !== 1) throw invalidData(`\`${this.name}\` supports a single label column.`);
    if (labels.length === 0) return NaN;
    if (preds.length % labels.length !== 0 || preds.length === 0) {
      throw invalidData(`\`${this.name}\` received ${preds.length} predictions for ${labels.length} labels.`);
    }
    const { residue, weight } = sum(this, { preds, labels, cols: 1, weights }, labels.length);
    return residue / weight;
  }
  protected item({ preds, labels, weights }: LossInput, i: number, out: Totals): void {
    const k = preds.length / labels.length;
    const label = Math.trunc(labels[i]!);
    if (!(label >= 0 && label < k)) {
      throw invalidData(`Labels must be integers from 0 to ${k - 1} for \`${this.name}\`. Found ${label}.`);
    }
    const w = weights === null ? 1 : weights[i]!;
    let loss: number;
    if (this.name === 'merror') {
      let best = 0;
      for (let c = 1; c < k; ++c) if (preds[i * k + c]! > preds[i * k + best]!) best = c;
      loss = best === label ? 0 : 1;
    } else {
      const p = preds[i * k + label]!;
      loss = p > MIN_PROB ? -logf(p) : -LOG_MIN_PROB;
    }
    out.residue = f32(loss * w);
    out.weight = w;
  }
}
