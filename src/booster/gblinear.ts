/** Linear model trained by coordinate descent. */
import { ParamGroup, type Args } from '../config/spec.ts';
import type { Dataset } from '../data/dataset.ts';
import { sumPairs, type LinearColumns } from '../data/linear.ts';
import type { DenseMatrix } from '../data/matrix.ts';
import { invalidData, invalidModel, invalidParam, unsupported } from '../errors.ts';
import { integer, member, numbers, optional, type Json, type JsonObject } from '../io/json.ts';
import { formatG } from '../math/format.ts';
import { shuffle, type Mt19937 } from '../math/random.ts';
import { introsortIndex } from '../math/sort.ts';
import { reliably } from '../threads/pool.ts';
import type { FeatureMap } from '../tree/dump.ts';
import type { Gradient } from '../tree/sampler.ts';
import { allocate } from './rows.ts';
import type {
  DumpFormat,
  FeatureScores,
  GradientBooster,
  ImportanceType,
  LeafPrediction,
  ModelState,
  RoundRange,
  TrainContext,
} from './booster.ts';

const f32 = Math.fround;
const MIN_HESS = f32(1e-5);

const LINEAR_PARAMS = {
  updater: { kind: 'enum', def: 'shotgun', values: ['shotgun', 'coord_descent'] },
  tolerance: { kind: 'f32', def: 0, lo: 0 },
  max_row_perbatch: { kind: 'int', def: 18446744073709551615, lo: 0 },
} as const;

const STEP_PARAMS = {
  learning_rate: { kind: 'f32', def: 0.5, lo: 0, alias: ['eta'] },
  reg_lambda: { kind: 'f32', def: 0, lo: 0, alias: ['lambda'] },
  reg_alpha: { kind: 'f32', def: 0, lo: 0, alias: ['alpha'] },
  feature_selector: { kind: 'enum', def: 'cyclic', values: ['cyclic', 'shuffle', 'thrifty', 'greedy', 'random'] },
} as const;

const COORDINATE_PARAMS = { top_k: { kind: 'int', def: 0, lo: 0 } } as const;

/** Newton step of one weight with elastic net penalties. */
function coordinateDelta(g: number, h: number, w: number, alpha: number, lambda: number): number {
  if (h < MIN_HESS) return 0;
  const gl = g + lambda * w;
  const hl = h + lambda;
  return w - gl / hl >= 0 ? Math.max(-(gl + alpha) / hl, -w) : Math.min(-(gl - alpha) / hl, -w);
}

/** Sum of the weights of all rows. Rows of a query group share the weight of the group. */
function sumRowWeights({ nRow, weights, groupPtr }: Dataset): number {
  if (weights === null) return nRow;
  let sum = 0;
  if (groupPtr === null || weights.length === nRow) for (const w of weights) sum += w;
  else for (let g = 0; g < weights.length; ++g) sum += weights[g]! * (groupPtr[g + 1]! - groupPtr[g]!);
  return sum;
}

/** Everything one round needs. */
interface Step {
  readonly columns: LinearColumns;
  readonly gradient: Gradient;
  readonly alpha: number;
  readonly lambda: number;
  readonly rng: Mt19937;
  /** Room for a step and a place of every feature. */
  readonly sizes: Float32Array;
  readonly ranks: Uint32Array;
}

export class GBLinear implements GradientBooster {
  readonly name = 'gblinear';
  private readonly state: ModelState;
  private readonly param = new ParamGroup(LINEAR_PARAMS);
  private readonly step = new ParamGroup(STEP_PARAMS);
  private readonly coordinate = new ParamGroup(COORDINATE_PARAMS);

  rounds = 0;
  /** Weights by feature and output, followed by the biases. */
  private weights = new Float32Array(0);
  private previous: Float32Array | null = null;
  private converged = false;
  private sumWeight: number | null = null;
  /** Feature order of the `shuffle` selector. */
  private order: Uint32Array | null = null;

  constructor(state: ModelState) {
    this.state = state;
  }

  configure(args: Args): Set<string> {
    const used = this.param.update(args);
    this.step.update(args).forEach((n) => used.add(n));
    if (this.param.values.updater === 'coord_descent') {
      this.coordinate.update(args).forEach((n) => used.add(n));
    } else {
      const { feature_selector: selector } = this.step.values;
      if (selector !== 'cyclic' && selector !== 'shuffle') {
        throw invalidParam(`The "shotgun" updater supports the feature selectors "cyclic" and "shuffle", received "${selector}".`);
      }
    }
    this.order = null;
    return used;
  }

  private init(): void {
    if (this.weights.length === 0) this.weights = new Float32Array((this.state.numFeature + 1) * this.state.outputs);
  }

  boost(data: Dataset, gradient: Gradient, ctx: TrainContext): void {
    if (data.isCat?.some((c) => c !== 0)) throw unsupported('`gblinear` works on numerical features.');
    this.init();
    this.sumWeight ??= sumRowWeights(data);
    const { numFeature } = this.state;
    // Nothing of the model changes before all the memory is there.
    const room = reliably(() => ({
      columns: data.forLinear(this.param.values.updater === 'coord_descent'),
      sizes: new Float32Array(numFeature),
      ranks: new Uint32Array(numFeature),
    }));
    if (this.step.values.feature_selector === 'shuffle') this.order ??= Uint32Array.from({ length: numFeature }, (_, i) => i);
    if (!this.checkConvergence()) {
      const { reg_alpha, reg_lambda } = this.step.values;
      this.update({
        ...room,
        gradient,
        alpha: f32(reg_alpha * this.sumWeight),
        lambda: f32(reg_lambda * this.sumWeight),
        rng: ctx.rng,
      });
    }
    ++this.rounds;
  }

  private checkConvergence(): boolean {
    const { tolerance } = this.param.values;
    if (tolerance === 0) return false;
    if (this.converged) return true;
    const { previous, weights } = this;
    this.previous = weights.slice();
    if (previous === null || previous.length !== weights.length) return false;
    let largest = 0;
    for (let i = 0; i < weights.length; ++i) {
      const change = Math.abs(f32(weights[i]! - previous[i]!));
      // NaN does not count.
      if (change > largest) largest = change;
    }
    return (this.converged = largest <= tolerance);
  }

  private update(s: Step): void {
    const { outputs, numFeature } = this.state;
    const { feature_selector: selector } = this.step.values;
    if (selector === 'shuffle') shuffle(this.order!, s.rng);
    // The outputs do not depend on each other.
    for (let g = 0; g < outputs; ++g) {
      this.updateBias(s, g);
      if (this.param.values.updater === 'shotgun') {
        for (let i = 0; i < numFeature; ++i) this.updateWeight(s, this.order?.[i] ?? i, g, false);
        continue;
      }
      const topK = this.coordinate.values.top_k || Infinity;
      const ranked = selector === 'thrifty' ? this.rankFeatures(s, g) : null;
      for (let i = 0; i < numFeature; ++i) {
        let f = i;
        if (selector === 'greedy' || selector === 'thrifty') {
          if (i >= topK || i + 1 === numFeature) break;
          f = ranked === null ? this.bestFeature(s, g) : ranked[i]!;
        } else if (selector === 'shuffle') f = this.order![i]!;
        else if (selector === 'random') f = s.rng.next() % numFeature;
        this.updateWeight(s, f, g, true);
      }
    }
  }

  private updateBias({ columns, gradient: { n, data } }: Step, g: number): void {
    const from = 2 * g * n;
    const { grad, hess } = sumPairs(data, from, n);
    let delta = -grad / hess;
    if (!Number.isFinite(delta)) delta = 0;
    const step = f32(this.step.values.learning_rate * delta);
    this.weights[this.state.numFeature * this.state.outputs + g]! += step;
    columns.load(data, from, step);
  }

  /** Unscaled step of a weight. */
  private delta({ columns, alpha, lambda }: Step, f: number, g: number, blocks: boolean): number {
    columns.sum(f, blocks);
    return coordinateDelta(columns.sums[0]!, columns.sums[1]!, this.weights[f * this.state.outputs + g]!, alpha, lambda);
  }

  private updateWeight(s: Step, f: number, g: number, blocks: boolean): void {
    const step = f32(this.step.values.learning_rate * this.delta(s, f, g, blocks));
    if (step === 0) return;
    this.weights[f * this.state.outputs + g]! += step;
    s.columns.move(f, step);
  }

  /** Notes the size of the unscaled step of every feature. */
  private measure(s: Step, g: number): void {
    for (let f = 0; f < s.sizes.length; ++f) s.sizes[f] = Math.abs(f32(this.delta(s, f, g, false)));
  }

  private bestFeature(s: Step, g: number): number {
    this.measure(s, g);
    let best = 0;
    let size = 0;
    for (let f = 0; f < s.sizes.length; ++f) {
      if (s.sizes[f]! > size) {
        size = s.sizes[f]!;
        best = f;
      }
    }
    return best;
  }

  private rankFeatures(s: Step, g: number): Uint32Array {
    const { sizes, ranks } = s;
    this.measure(s, g);
    // The largest first.
    for (let f = 0; f < ranks.length; ++f) {
      sizes[f] = -sizes[f]!;
      ranks[f] = f;
    }
    introsortIndex(ranks, sizes);
    return ranks;
  }

  /** Every round changes the same weights, which leaves only one range. Old files do not tell the number of rounds. */
  private allRounds({ begin, end }: RoundRange): void {
    const { rounds } = this;
    if (begin === 0 && (end === 0 || end === rounds)) return;
    if (rounds > 0 && end > rounds) throw invalidParam(`Rounds ${begin} to ${end} are out of range, the model has ${rounds}.`);
    const other = begin === 0 ? `, or train a model of ${end} ${end === 1 ? 'round' : 'rounds'}` : '';
    throw unsupported(`\`gblinear\` only has the weights of its last round. Leave out \`iterationRange\`${other}.`);
  }

  /** Weights by feature and output, and one bias per output. */
  coefficients(): { weights: Float32Array; bias: Float32Array } {
    this.init();
    const split = this.state.numFeature * this.state.outputs;
    return { weights: this.weights.slice(0, split), bias: this.weights.slice(split) };
  }

  /** Intercept of a row. Without a base margin all outputs share the first one. */
  private margin(data: Dataset, row: number, g: number): number {
    const m = data.baseMargin;
    return m === null ? this.state.baseMargin[0]! : m.values[row * this.state.outputs + g]!;
  }

  private checkMargin(data: Dataset): void {
    const m = data.baseMargin;
    if (m !== null && m.values.length !== data.nRow * this.state.outputs) {
      throw invalidData(`\`baseMargin\` must have ${data.nRow} rows and ${this.state.outputs} columns.`);
    }
  }

  /** Four independent sums keep the feature order and single precision rounding of each row. */
  private denseMargins(data: Dataset, { nRow, values, nnz }: DenseMatrix, out: Float32Array): Float32Array {
    const { numFeature: width, outputs } = this.state;
    const w = this.weights;
    const complete = nnz === values.length ? nRow : 0;
    let r = 0;
    let i = 0;
    for (; r + 3 < complete; r += 4, i += 4 * width) {
      for (let g = 0; g < outputs; ++g) {
        const bias = w[width * outputs + g]!;
        let a = f32(bias + this.margin(data, r, g));
        let b = f32(bias + this.margin(data, r + 1, g));
        let c = f32(bias + this.margin(data, r + 2, g));
        let d = f32(bias + this.margin(data, r + 3, g));
        for (let f = 0, j = g; f < width; ++f, j += outputs) {
          const weight = w[j]!;
          a = f32(a + f32(values[i + f]! * weight));
          b = f32(b + f32(values[i + f + width]! * weight));
          c = f32(c + f32(values[i + f + 2 * width]! * weight));
          d = f32(d + f32(values[i + f + 3 * width]! * weight));
        }
        out[r * outputs + g] = a;
        out[(r + 1) * outputs + g] = b;
        out[(r + 2) * outputs + g] = c;
        out[(r + 3) * outputs + g] = d;
      }
    }
    // Process the tail and inputs with missing values a row at a time.
    for (; r < nRow; ++r, i += width) {
      for (let g = 0; g < outputs; ++g) {
        let sum = f32(w[width * outputs + g]! + this.margin(data, r, g));
        for (let f = 0; f < width; ++f) {
          const v = values[i + f]!;
          if (v === v) {
            sum = f32(sum + f32(v * w[f * outputs + g]!));
          }
        }
        out[r * outputs + g] = sum;
      }
    }
    return out;
  }

  predictMargin(data: Dataset, range: RoundRange): Float32Array {
    this.allRounds(range);
    this.init();
    this.checkMargin(data);
    const { outputs, numFeature } = this.state;
    const w = this.weights;
    const out = new Float32Array(data.nRow * outputs);
    if (data.linear !== null) {
      const sums = new Float32Array(data.nRow);
      const weights = new Float32Array(numFeature);
      for (let g = 0; g < outputs; ++g) {
        for (let f = 0; f < numFeature; ++f) weights[f] = w[f * outputs + g]!;
        for (let r = 0; r < sums.length; ++r) sums[r] = w[numFeature * outputs + g]! + this.margin(data, r, g);
        data.linear.project(weights, sums);
        for (let r = 0; r < sums.length; ++r) out[r * outputs + g] = sums[r]!;
      }
      return out;
    }
    const m = data.table;
    if (m.kind === 'csr') {
      for (let r = 0; r < data.nRow; ++r) {
        for (let g = 0; g < outputs; ++g) {
          let sum = f32(w[numFeature * outputs + g]! + this.margin(data, r, g));
          for (let j = m.indptr[r]!; j < m.indptr[r + 1]!; ++j) sum = f32(sum + f32(m.values[j]! * w[m.indices[j]! * outputs + g]!));
          out[r * outputs + g] = sum;
        }
      }
      return out;
    }
    return this.denseMargins(data, m, out);
  }

  predictLeaf(): LeafPrediction {
    throw unsupported('`gblinear` has no leaves to predict.');
  }

  predictContributions(data: Dataset, range: RoundRange): Float32Array {
    this.allRounds(range);
    this.init();
    this.checkMargin(data);
    const { outputs, numFeature } = this.state;
    const cols = numFeature + 1;
    const w = this.weights;
    const out = allocate(data.nRow, outputs * cols);
    const m = data.table;
    if (m.kind === 'csr') {
      for (let r = 0; r < data.nRow; ++r) {
        for (let g = 0; g < outputs; ++g) {
          const at = (r * outputs + g) * cols;
          for (let j = m.indptr[r]!; j < m.indptr[r + 1]!; ++j) {
            const f = m.indices[j]!;
            out[at + f] = m.values[j]! * w[f * outputs + g]!;
          }
          out[at + numFeature] = w[numFeature * outputs + g]! + this.margin(data, r, g);
        }
      }
      return out;
    }
    const { values } = m;
    if (outputs === 1 && m.nnz === values.length) {
      for (let r = 0, i = 0, at = 0; r < data.nRow; ++r) {
        for (let f = 0; f < numFeature; ++f) {
          out[at++] = values[i++]! * w[f]!;
        }
        out[at++] = w[numFeature]! + this.margin(data, r, 0);
      }
      return out;
    }
    for (let r = 0, i = 0; r < data.nRow; ++r, i += numFeature) {
      for (let g = 0; g < outputs; ++g) {
        const at = (r * outputs + g) * cols;
        for (let f = 0; f < numFeature; ++f) {
          const v = values[i + f]!;
          if (v === v) out[at + f] = v * w[f * outputs + g]!;
        }
        out[at + numFeature] = w[numFeature * outputs + g]! + this.margin(data, r, g);
      }
    }
    return out;
  }

  /** Linear models have no interactions, every value is 0. */
  predictInteractions(data: Dataset, range: RoundRange): Float32Array {
    this.allRounds(range);
    const cols = this.state.numFeature + 1;
    return allocate(data.nRow, this.state.outputs * cols * cols);
  }

  featureScores(type: ImportanceType, trees: readonly number[] | null): FeatureScores {
    if (type !== 'weight' || trees !== null) throw unsupported('`gblinear` offers the importance type "weight" over all rounds.');
    return { features: Array.from({ length: this.state.numFeature }, (_, f) => f), scores: this.coefficients().weights };
  }

  dump(_fmap: FeatureMap, _withStats: boolean, format: DumpFormat): string[] {
    this.init();
    const all = Array.from(this.weights, (v) => formatG(v, 6));
    const split = this.state.numFeature * this.state.outputs;
    const bias = all.slice(split);
    const weight = all.slice(0, split);
    if (format === 'text') return [`bias:\n${bias.map((v) => `${v}\n`).join('')}weight:\n${weight.map((v) => `${v}\n`).join('')}`];
    if (format !== 'json') throw unsupported('`gblinear` models can be dumped as "text" and "json".');
    const list = (v: readonly string[]): string => v.map((x) => `      ${x}`).join(',\n');
    return [`  { "bias": [\n${list(bias)}\n    ],\n    "weight": [\n${list(weight)}\n    ]\n  }`];
  }

  slice(): GBLinear {
    throw unsupported('`gblinear` models cannot be sliced.');
  }

  forget(): void {}
  clearCache(): void {
    this.order = null;
    this.previous = null;
    this.converged = false;
    this.sumWeight = null;
  }

  saveModel(): JsonObject {
    return { name: this.name, model: { weights: this.weights.slice(), boosted_rounds: this.rounds } };
  }

  loadModel(json: Json): void {
    const model = member(json, 'model');
    const w = numbers(member(model, 'weights'), 'weights');
    const expected = (this.state.numFeature + 1) * this.state.outputs;
    if (w.length !== 0 && w.length !== expected) throw invalidModel(`Expected ${expected} weights, found ${w.length}.`);
    this.weights = Float32Array.from(w);
    this.rounds = integer(optional(model, 'boosted_rounds') ?? 0, 'boosted_rounds');
  }

  saveConfig(): JsonObject {
    const updater: JsonObject = { linear_train_param: this.step.toJson() };
    if (this.param.values.updater === 'coord_descent') updater['coordinate_param'] = this.coordinate.toJson();
    return { name: this.name, gblinear_train_param: this.param.toJson(), updater };
  }

  loadConfig(json: Json): void {
    this.param.fromJson(optional(json, 'gblinear_train_param'));
    const updater = optional(json, 'updater');
    this.step.fromJson(optional(updater, 'linear_train_param'));
    this.coordinate.fromJson(optional(updater, 'coordinate_param'));
  }
}
