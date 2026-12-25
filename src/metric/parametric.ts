/** Metrics configured by the parameters of an objective: quantile, expectile, pseudo-Huber and AFT. */
import { ParamGroup, type Args } from '../config/spec.ts';
import type { Dataset } from '../data/dataset.ts';
import { invalidData, invalidParam } from '../errors.ts';
import { optional, type Json, type JsonObject } from '../io/json.ts';
import { exp } from '../math/double.ts';
import { aftLoss, type LabelBounds } from '../math/survival.ts';
import { checkAlphas } from '../objective/quantile.ts';
import { AFT_PARAMS, labelBounds } from '../objective/survival.ts';
import { LossMetric, ratio, rowWeightsOnly, sumAlone, type LossInput, type Sum, type Totals } from './metric.ts';

const f32 = Math.fround;

type AlphaKind = 'quantile' | 'expectile';

/** Loss averaged over the configured quantile or expectile levels. */
export class AlphaMetric extends LossMetric {
  readonly name: AlphaKind;
  private readonly param: ParamGroup<Record<string, { kind: 'f32s'; def: readonly number[] }>>;
  private readonly key: string;

  constructor(name: AlphaKind) {
    super();
    this.name = name;
    this.key = `${name}_alpha`;
    this.param = new ParamGroup({ [this.key]: { kind: 'f32s', def: [] } });
  }

  private get alphas(): readonly number[] {
    return this.param.values[this.key]!;
  }
  override configure(args: Args): Set<string> {
    const used = this.param.update(args);
    checkAlphas(this.key, this.alphas);
    return used;
  }

  evaluate(preds: Float32Array, data: Dataset, sum = sumAlone): number {
    const labels = data.labels?.values ?? new Float32Array(0);
    const a = this.alphas.length;
    if (preds.length !== labels.length * a || labels.length === 0) {
      throw invalidData(`\`${this.name}\` needs ${a} predictions per label: received ${preds.length} for ${labels.length} labels.`);
    }
    const input = { preds, labels, cols: data.labels!.cols, weights: rowWeightsOnly(data) };
    const { residue, weight } = sum(this, input, preds.length);
    if (!(weight > 0)) throw invalidData('Weights must contain at least one non-zero value.');
    return residue / weight;
  }
  protected item({ preds, labels, cols, weights }: LossInput, i: number, out: Totals): void {
    const { alphas } = this;
    const perRow = alphas.length * cols;
    const row = Math.floor(i / perRow);
    const rest = i - row * perRow;
    const alpha = alphas[Math.floor(rest / cols)]!;
    const label = labels[row * cols + (rest % cols)]!;
    const w = weights === null ? 1 : weights[row]!;
    let loss: number;
    if (this.name === 'quantile') {
      const d = f32(label - preds[i]!);
      loss = Math.abs(d) === Infinity ? NaN : d >= 0 ? f32(alpha * d) : -f32(f32(1 - alpha) * d);
    } else {
      const d = f32(preds[i]! - label);
      loss = f32(f32((d >= 0 ? f32(1 - alpha) : alpha) * d) * d);
    }
    out.residue = f32(loss * w);
    out.weight = w;
  }
  override saveConfig(): JsonObject {
    return { name: this.name, [`${this.name}_loss_param`]: this.param.toJson() };
  }
  override loadConfig(json: Json): void {
    const saved = optional(json, `${this.name}_loss_param`);
    if (saved === undefined) return;
    this.param.fromJson(saved);
    checkAlphas(this.key, this.alphas);
  }
}

export class PseudoHuberMetric extends LossMetric {
  readonly name = 'mphe';
  private readonly param = new ParamGroup({ huber_slope: { kind: 'f32', def: 1 } });

  override configure(args: Args): Set<string> {
    return this.param.update(args);
  }
  evaluate(preds: Float32Array, data: Dataset, sum = sumAlone): number {
    const labels = data.labels?.values ?? new Float32Array(0);
    if (preds.length !== labels.length) {
      throw invalidData(`\`mphe\` needs one prediction per label: received ${preds.length} for ${labels.length} labels.`);
    }
    const weights = rowWeightsOnly(data);
    if (this.param.values.huber_slope === 0) throw invalidParam('`huberSlope` must be different from 0.');
    return ratio(sum(this, { preds, labels, cols: data.labels?.cols ?? 1, weights }, labels.length));
  }
  protected item({ preds, labels, cols, weights }: LossInput, i: number, out: Totals): void {
    const slope = this.param.values.huber_slope;
    const w = weights === null ? 1 : weights[Math.floor(i / cols)]!;
    const a = labels[i]! - preds[i]!;
    const q = a / slope;
    const r = Math.sqrt(1 + q * q);
    const loss = Number.isFinite(r) ? (a * a) / (r + 1) : slope * slope * (r - 1);
    out.residue = w === 0 ? 0 : f32(f32(loss) * w);
    out.weight = w;
  }
  override saveConfig(): JsonObject {
    return { name: this.name, pseudo_huber_param: this.param.toJson() };
  }
  override loadConfig(json: Json): void {
    this.param.fromJson(optional(json, 'pseudo_huber_param'));
  }
}

interface IntervalInput extends LabelBounds {
  readonly preds: Float32Array;
  readonly weights: Float32Array | null;
}

/** Metric over labels that are intervals. */
abstract class IntervalMetric extends LossMetric<IntervalInput> {
  protected abstract loss(bounds: LabelBounds, i: number, pred: number): number;

  evaluate(preds: Float32Array, data: Dataset, sum: Sum = sumAlone): number {
    const weights = rowWeightsOnly(data);
    const bounds = labelBounds(data);
    if (preds.length !== data.nRow) {
      throw invalidData(`Expected one prediction per row: received ${preds.length} for ${data.nRow} rows.`);
    }
    return ratio(sum(this, { ...bounds, preds, weights }, data.nRow));
  }
  protected item(input: IntervalInput, i: number, out: Totals): void {
    const { preds, weights } = input;
    const w = weights === null ? 1 : weights[i]!;
    out.residue = this.loss(input, i, preds[i]!) * w;
    out.weight = w;
  }
}

export class AftNloglik extends IntervalMetric {
  readonly name = 'aft-nloglik';
  private readonly param = new ParamGroup(AFT_PARAMS);

  override configure(args: Args): Set<string> {
    return this.param.update(args);
  }
  protected loss(bounds: LabelBounds, i: number, pred: number): number {
    const { aft_loss_distribution: dist, aft_loss_distribution_scale: sigma } = this.param.values;
    return aftLoss(dist, bounds, i, pred, sigma);
  }
  override saveConfig(): JsonObject {
    return { name: this.name, aft_loss_param: this.param.toJson() };
  }
  override loadConfig(json: Json): void {
    this.param.fromJson(optional(json, 'aft_loss_param'));
  }
}

/** Fraction of predictions inside their label interval. */
export class IntervalAccuracy extends IntervalMetric {
  readonly name = 'interval-regression-accuracy';

  protected loss({ lower, upper }: LabelBounds, i: number, pred: number): number {
    const p = exp(pred);
    return p >= lower[i]! && p <= upper[i]! ? 1 : 0;
  }
}
