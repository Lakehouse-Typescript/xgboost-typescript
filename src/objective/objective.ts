/** Contract of a learning objective and helpers shared by the implementations. */
import { ROW_CELLS, type Dataset, type Targets } from '../data/dataset.ts';
import { invalidData } from '../errors.ts';
import type { Args } from '../config/spec.ts';
import type { Json, JsonObject } from '../io/json.ts';
import type { Mt19937 } from '../math/random.ts';
import { columnMeans, fitStump } from '../math/stats.ts';
import type { Gradient } from '../tree/sampler.ts';

export type Task = 'regression' | 'binary' | 'classification' | 'survival' | 'ranking';

/** Initial estimate used when an objective does not compute one from the data. */
export const DEFAULT_BASE_SCORE = 0.5;

/** Row-major predictions, one column per output. */
export interface Outputs {
  values: Float32Array;
  cols: number;
}

/** What gradients depend on. Results only go to arrays in `out`. */
export interface GradientInput {
  readonly out: Gradient;
}
export interface RowInput extends GradientInput {
  readonly preds: Float32Array;
  readonly labels: Float32Array;
  readonly weights: Float32Array | null;
}

/** Objective whose gradient falls into parts that do not depend on each other: rows or query groups. */
export interface PartObjective<Input extends GradientInput> extends Objective {
  fill(input: Input, begin: number, end: number): void;
}

/** Computes the gradient of all parts, here or on several threads. A part is about as much work as `cells`. */
export type Fill = <Input extends GradientInput>(objective: PartObjective<Input>, input: Input, parts: number, cells: number) => void;
export const fillAlone: Fill = (objective, input, parts) => objective.fill(input, 0, parts);

export interface Objective {
  readonly name: string;
  readonly task: Task;
  /** True when the hessian equals the sample weight. */
  readonly constHess: boolean;
  /** Metric evaluated when the user selects none. */
  readonly defaultMetric: string;
  /** Applies the parameters this objective understands and returns their names. */
  configure(args: Args): Set<string>;
  /** Number of outputs for the given data. */
  targets(data: Dataset): number;
  /** Check the targets of a training round before drawing a dropout sample. */
  checkLabels?(labels: Targets): void;
  gradient(preds: Float32Array, data: Dataset, iteration: number, rng: Mt19937, out: Gradient, fill?: Fill): void;
  /** Intercept on the scale of the transformed prediction. */
  initEstimation(data: Dataset): Float32Array;
  /** Maps raw margins to predictions. May work in place. */
  predTransform(preds: Outputs): Outputs;
  /** Maps raw margins to the values metrics are computed on, each row on its own and in place. */
  evalTransform(margins: Outputs): void;
  /** Converts an intercept to the margin scale in place. */
  probToMargin(base: Float32Array): void;
  saveConfig(): JsonObject;
  loadConfig(json: Json): void;
  /** Forgets what was learned about the rows of one data set. */
  reset?(): void;
}

export abstract class BaseObjective implements Objective {
  abstract readonly name: string;
  abstract readonly task: Task;
  abstract readonly defaultMetric: string;
  readonly constHess: boolean = false;

  configure(_args: Args): Set<string> {
    return new Set();
  }

  targets(data: Dataset): number {
    if ((data.labels?.cols ?? 0) > 1) {
      throw invalidData(`\`${this.name}\` supports a single label column, received ${data.labels!.cols}.`);
    }
    return 1;
  }

  abstract gradient(preds: Float32Array, data: Dataset, iteration: number, rng: Mt19937, out: Gradient, fill?: Fill): void;

  initEstimation(data: Dataset): Float32Array {
    return new Float32Array(this.targets(data)).fill(DEFAULT_BASE_SCORE);
  }
  predTransform(preds: Outputs): Outputs {
    return preds;
  }
  evalTransform(margins: Outputs): void {
    this.predTransform(margins);
  }
  probToMargin(_base: Float32Array): void {}
  saveConfig(): JsonObject {
    return { name: this.name };
  }
  loadConfig(_json: Json): void {}
}

/** Labels of a data set, which training objectives need. */
export function requireLabels(data: Dataset, name: string): Targets {
  const { labels } = data;
  if (labels === null || labels.cols === 0 || labels.values.length / labels.cols !== data.nRow) {
    throw invalidData(`\`${name}\` needs one label per row.`);
  }
  return labels;
}

export function checkRowWeights(data: Dataset): void {
  if (data.weights !== null && data.weights.length !== data.nRow) {
    throw invalidData(`Expected ${data.nRow} weights, one per row, received ${data.weights.length}.`);
  }
}

export function checkPredictions(preds: Float32Array, expected: number, name: string): void {
  if (preds.length !== expected) {
    throw invalidData(`\`${name}\` expected ${expected} predictions, received ${preds.length}.`);
  }
}

/**
 * Objective whose gradient depends only on the prediction, label and weight of one output.
 */
export abstract class ElementwiseObjective extends BaseObjective implements PartObjective<RowInput> {
  /** Label rules belong to the objective. A later round can use new targets. */
  private readonly checked = new WeakSet<Targets>();

  /** Message for labels rejected by {@link validLabel}. */
  protected readonly labelError: string = '';

  protected validLabel(_y: number): boolean {
    return true;
  }
  /** Writes the gradient pair of one output to `d[at]` and `d[at + 1]`. */
  protected abstract pair(p: number, y: number, w: number, d: Float32Array, at: number): void;

  override targets(data: Dataset): number {
    return Math.max(1, data.labels?.cols ?? 0);
  }

  /** What {@link pair} gets in place of the labels. */
  protected scaled(labels: Float32Array): Float32Array {
    return labels;
  }

  checkLabels(labels: Targets): void {
    if (this.checked.has(labels)) {
      return;
    }
    const { values } = labels;
    for (let i = 0; i < values.length; ++i) {
      if (!this.validLabel(values[i]!)) {
        throw invalidData(`${this.labelError} Found ${values[i]}.`);
      }
    }
    this.checked.add(labels);
  }

  gradient(preds: Float32Array, data: Dataset, _iteration: number, _rng: Mt19937, out: Gradient, fill = fillAlone): void {
    const labels = requireLabels(data, this.name);
    checkRowWeights(data);
    checkPredictions(preds, labels.values.length, this.name);
    fill(this, { preds, labels: this.scaled(labels.values), weights: data.weights, out }, out.n, out.k * ROW_CELLS);
  }

  fill({ preds, labels: y, weights, out }: RowInput, begin: number, end: number): void {
    const { n, k, data: d } = out;
    for (let t = 0; t < k; ++t) {
      for (let i = begin, j = begin * k + t, at = 2 * (t * n + begin); i < end; ++i, j += k, at += 2) {
        this.pair(preds[j]!, y[j]!, weights === null ? 1 : weights[i]!, d, at);
      }
    }
  }

  /** One Newton step from zero margins. */
  protected newtonIntercept(data: Dataset): Float32Array {
    const labels = requireLabels(data, this.name);
    checkRowWeights(data);
    this.checkLabels(labels);
    const k = this.targets(data);
    const g: Gradient = { n: data.nRow, k, data: new Float32Array(2 * data.nRow * k) };
    this.fill({ preds: new Float32Array(data.nRow * k), labels: labels.values, weights: data.weights, out: g }, 0, data.nRow);
    return this.predTransform({ values: fitStump(g), cols: k }).values;
  }

  /** Mean label, the exact intercept of models with a canonical link. */
  protected meanIntercept(data: Dataset): Float32Array {
    const labels = requireLabels(data, this.name);
    checkRowWeights(data);
    this.checkLabels(labels);
    return columnMeans(labels, data.weights);
  }
}
