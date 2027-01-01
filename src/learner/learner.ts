/** Ties objective, booster and metrics together and owns the state of a model. */
import { allOrNothing, onRollback, ParamGroup, parseFloats, printFloats, type Args } from '../config/spec.ts';
import { ROW_CELLS, type Dataset } from '../data/dataset.ts';
import { XGBoostError, invalidData, invalidModel, invalidParam, unsupported } from '../errors.ts';
import type { DumpFormat, FeatureScores, GradientBooster, ImportanceType, ModelState, RoundRange } from '../booster/booster.ts';
import { GBLinear } from '../booster/gblinear.ts';
import { GBTree } from '../booster/gbtree.ts';
import { integer, isObject, member, numbers, optional, strings, text, type Json, type JsonObject } from '../io/json.ts';
import { Mt19937 } from '../math/random.ts';
import type { Metric } from '../metric/metric.ts';
import { createMetric, evaluateMetrics, type MetricResult } from '../metric/registry.ts';
import { sumTogether } from '../metric/team.ts';
import { DEFAULT_BASE_SCORE, requireLabels, type Objective } from '../objective/objective.ts';
import { createObjective } from '../objective/registry.ts';
import type { FeatureMap, GraphvizStyle } from '../tree/dump.ts';
import type { Gradient } from '../tree/sampler.ts';
import { fillTogether, transformTogether } from '../objective/team.ts';
import { sharedFloat32 } from '../threads/memory.ts';
import { reliably, threads, withThreads } from '../threads/pool.ts';
import { warn } from '../warnings.ts';

const VERSION = [3, 5, 0] as const;
/** Version of XGBoost whose results and model files this package reproduces. */
export const XGBOOST_VERSION = VERSION.join('.');

const LEARNER_PARAMS = {
  base_score: { kind: 'f32s', def: [] },
  num_class: { kind: 'int', def: 0, lo: 0 },
  num_target: { kind: 'int', def: 1, lo: 1 },
  boost_from_average: { kind: 'bool', def: true },
  disable_default_eval_metric: { kind: 'bool', def: false },
  booster: { kind: 'enum', def: 'gbtree', values: ['gbtree', 'gblinear', 'dart'] },
  objective: { kind: 'text', def: 'reg:squarederror' },
  multi_strategy: { kind: 'enum', def: 'one_output_per_tree', values: ['one_output_per_tree', 'multi_output_tree'] },
} as const;

const GENERIC_PARAMS = {
  seed: { kind: 'int', def: 0, alias: ['random_state'] },
  seed_per_iteration: { kind: 'bool', def: false },
  device: { kind: 'text', def: 'cpu' },
  nthread: { kind: 'int', def: 0, alias: ['n_jobs'] },
  fail_on_invalid_gpu_id: { kind: 'bool', def: false },
  validate_parameters: { kind: 'bool', def: true },
} as const;

const LOG_PARAMS = { verbosity: { kind: 'int', def: 1, lo: 0, hi: 3 } } as const;

const DEVICE = /^(gpu(:\d+)?|cuda(:\d+)?|cpu|sycl(:cpu|:gpu)?(:-1|:\d+)?)$/;
const SEED_MAGIC = 127;

/** Values in row-major order with their dimensions. */
export interface Tensor {
  values: Float32Array;
  shape: number[];
}

export interface PredictSpec {
  readonly range: RoundRange;
  readonly kind: 'value' | 'margin' | 'leaf' | 'contributions' | 'interactions';
  readonly approximate: boolean;
  /** Applies dropout as during training. */
  readonly training: boolean;
  /** Keeps the output axis even when there is a single output. */
  readonly strictShape: boolean;
}

const notFitted = (): XGBoostError =>
  new XGBoostError('ERR_NOT_FITTED', 'The model has no parameters yet. Train it or load a model first.');

export class Learner {
  private readonly param = new ParamGroup(LEARNER_PARAMS);
  private readonly generic = new ParamGroup(GENERIC_PARAMS);
  private readonly log = new ParamGroup(LOG_PARAMS);
  private readonly rng = new Mt19937(0);
  private gradients: Float32Array = new Float32Array(0);
  private seed = 0;

  private objective: Objective = createObjective('reg:squarederror');
  private readonly state: ModelState = { numFeature: 0, outputs: 0, vectorLeaf: false, baseMargin: new Float32Array(0) };
  /** Intercept on the scale of the prediction. */
  private baseScore: readonly number[] = [];
  private numClass = 0;
  private numTarget = 1;
  private boostFromAverage = true;
  private booster: GradientBooster = new GBTree(this.state);
  private metricNames: readonly string[] = [];
  private metrics: Metric[] = [];

  readonly attributes = new Map<string, string>();
  featureNames: string[] = [];
  featureTypes: string[] = [];

  get initialized(): boolean {
    return this.state.numFeature > 0;
  }
  get rounds(): number {
    return this.booster.rounds;
  }
  get numFeature(): number {
    return this.state.numFeature;
  }
  get numOutputs(): number {
    this.requireFitted();
    return this.state.outputs;
  }
  get intercept(): readonly number[] {
    this.requireFitted();
    return this.baseScore;
  }
  get objectiveName(): string {
    return this.objective.name;
  }
  get boosterName(): string {
    return this.booster.name;
  }
  get numClasses(): number {
    return this.initialized ? this.numClass : this.param.values.num_class;
  }
  get trees(): GBTree | null {
    return this.booster instanceof GBTree ? this.booster : null;
  }
  get linear(): GBLinear | null {
    return this.booster instanceof GBLinear ? this.booster : null;
  }

  private requireFitted(): void {
    if (!this.initialized) throw notFitted();
  }

  /** Applies parameters and returns the names nothing made use of. An error leaves everything as it was. */
  configure(args: Args): string[] {
    return allOrNothing(() => {
      this.remember();
      return this.apply(args);
    });
  }

  private remember(): void {
    const { objective, booster, metrics, metricNames, baseScore, numClass, numTarget, boostFromAverage, seed } = this;
    const state = { ...this.state };
    onRollback(() => {
      Object.assign(this, { objective, booster, metrics, metricNames, baseScore, numClass, numTarget, boostFromAverage, seed });
      Object.assign(this.state, state);
    });
  }

  private apply(args: Args): string[] {
    const p = this.param.values;
    const oldObjective = p.objective;
    const oldStrategy = p.multi_strategy;
    const oldSeed = this.generic.values.seed;
    const used = this.param.update(args);
    const collect = (names: Set<string>): void => names.forEach((n) => used.add(n));
    if (args.has('base_score') && !args.has('boost_from_average')) p.boost_from_average = false;

    const names = args.get('eval_metric');
    if (names !== undefined) {
      used.add('eval_metric');
      const all = [...this.metricNames, ...(Array.isArray(names) ? names : [names])];
      const bad = all.find((name) => typeof name !== 'string');
      if (bad !== undefined) throw invalidParam(`Metrics are given by name, received ${String(bad)}.`);
      this.metricNames = [...new Set(all)];
    }
    collect(this.generic.update(args));
    collect(this.log.update(args));
    const g = this.generic.values;
    if (!DEVICE.test(g.device)) throw invalidParam(`Unknown \`device\` "${g.device}".`);
    if (g.device !== 'cpu') {
      warn(`The device "${g.device}" is replaced by "cpu".`);
      g.device = 'cpu';
    }

    if (args.has('num_class') && p.num_class > 1 && !args.has('objective') && p.objective !== 'multi:softprob') {
      p.objective = 'multi:softmax';
    }
    if (p.objective !== this.objective.name) this.objective = createObjective(p.objective);
    collect(this.objective.configure(new Map([...args, ['num_class', p.num_class]])));

    if (p.booster === 'dart') p.booster = 'gbtree';
    if (p.booster !== this.booster.name) this.booster = this.createBooster(this.state);
    collect(this.booster.configure(args));

    const inputs = ['base_score', 'num_class', 'num_target', 'boost_from_average'].filter((k) => args.has(k));
    if (this.initialized && (inputs.length > 0 || oldObjective !== p.objective || oldStrategy !== p.multi_strategy)) {
      this.setState(
        this.state.numFeature,
        args.has('num_class') ? p.num_class : this.numClass,
        args.has('num_target') ? p.num_target : this.numTarget,
        args.has('boost_from_average') || args.has('base_score') ? p.boost_from_average : this.boostFromAverage,
        args.has('base_score') ? p.base_score : this.baseScore,
      );
    }
    const added = this.metricNames.filter((name) => this.metrics.every((m) => m.name !== name));
    this.metrics = [...this.metrics, ...added.map(createMetric)];
    for (const m of this.metrics) collect(m.configure(args));
    if (g.seed !== oldSeed) this.rng.seed(g.seed);
    this.seed = g.seed;
    return [...args.keys()].filter((n) => !used.has(n));
  }

  private createBooster(state: ModelState): GradientBooster {
    return this.param.values.booster === 'gblinear' ? new GBLinear(state) : new GBTree(state);
  }

  private setState(
    numFeature: number,
    numClass: number,
    numTarget: number,
    boostFromAverage: boolean,
    baseScore: readonly number[],
  ): void {
    if (numClass > 1 && numTarget > 1) {
      throw unsupported(`Models have several classes or several targets, received ${numClass} classes and ${numTarget} targets.`);
    }
    const outputs = Math.max(numTarget, numClass, 1);
    const values = baseScore.length === 1 && outputs > 1 ? new Array<number>(outputs).fill(baseScore[0]!) : baseScore;
    if (values.length !== numClass && values.length !== numTarget) {
      throw invalidParam(`\`baseScore\` must hold one value or one per output (${outputs}), received ${values.length}.`);
    }
    if (values.some((v) => !Number.isFinite(v))) throw invalidParam('`baseScore` must be finite.');
    const margin = Float32Array.from(values);
    this.objective.probToMargin(margin);
    if (margin.some((v, i) => v !== this.state.baseMargin[i])) this.booster.forget();
    this.state.numFeature = numFeature;
    this.state.outputs = outputs;
    this.state.vectorLeaf = this.param.values.multi_strategy === 'multi_output_tree';
    this.state.baseMargin = margin;
    this.baseScore = values;
    this.numClass = numClass;
    this.numTarget = numTarget;
    this.boostFromAverage = boostFromAverage;
  }

  /** Decides the number of outputs and the intercept from the training data. */
  initialize(data: Dataset, estimate = true): void {
    if (data.nCol === 0) throw invalidData('The training data has no features.');
    const p = this.param.values;
    let targets = this.objective.targets(data);
    if (this.initialized) {
      if (targets !== 1 && targets !== this.numTarget) {
        throw invalidData(`The data has ${targets} targets, the model ${this.numTarget}.`);
      }
      return;
    }
    if (p.num_target > 1) {
      if (targets !== 1 && targets !== p.num_target) {
        throw invalidData(`The data has ${targets} targets, \`numTarget\` is ${p.num_target}.`);
      }
      targets = p.num_target;
    }
    const outputs = Math.max(targets, p.num_class, 1);
    let base: readonly number[];
    if (!p.boost_from_average) {
      if (p.base_score.length === 0) throw invalidParam('`boostFromAverage: false` needs a `baseScore` to start from.');
      base = p.base_score;
    } else if (estimate) base = Array.from(this.objective.initEstimation(data));
    else base = new Array<number>(outputs).fill(DEFAULT_BASE_SCORE);
    this.setState(data.nCol, p.num_class, targets, p.boost_from_average, base);
  }

  private checkData(data: Dataset, training: boolean): void {
    const { numFeature, outputs } = this.state;
    if (data.nCol !== numFeature && (training || data.nRow > 0)) {
      throw new XGBoostError('ERR_FEATURE_MISMATCH', `The model expects ${numFeature} features, the data has ${data.nCol}.`);
    }
    if (data.baseMargin !== null && data.baseMargin.cols !== outputs) {
      throw invalidData(`\`baseMargin\` must have ${outputs} columns, received ${data.baseMargin.cols}.`);
    }
    const groups = data.groupPtr === null || data.groupPtr.length === 0 ? null : data.groupPtr.length - 1;
    if (data.weights !== null && data.weights.length !== (groups ?? data.nRow)) {
      const expected = groups === null ? `${data.nRow} rows` : `${groups} query groups`;
      throw invalidData(`The data has ${data.weights.length} weights for ${expected}.`);
    }
    if (data.nRow === 0) warn('The data set has no rows.');
  }

  private startRound(data: Dataset): void {
    if (this.generic.values.seed_per_iteration) this.rng.seed(this.seed * SEED_MAGIC + this.rounds);
    this.checkData(data, true);
  }

  /** Runs one boosting round with the configured objective. */
  update(data: Dataset, iteration: number): void {
    withThreads(this.generic.values.nthread, () => this.updateNow(data, iteration));
  }

  private updateNow(data: Dataset, iteration: number): void {
    this.initialize(data);
    this.startRound(data);
    const { outputs } = this.state;
    const { name } = this.objective;
    if (this.numClass > 1 && !name.startsWith('multi:')) {
      throw invalidParam(`\`numClass\` belongs to the \`multi:*\` objectives, the objective \`${name}\` does not use it.`);
    }
    this.objective.checkLabels?.(requireLabels(data, name));
    const margins = this.booster.predictMargin(data, { begin: 0, end: 0 }, this.rng);
    const gradient: Gradient = { n: data.nRow, k: outputs, data: reliably(() => this.gradientRoom(data)) };
    this.objective.gradient(margins, data, iteration, this.rng, gradient, fillTogether);
    this.grow(data, gradient);
  }

  /** Room for the gradients of this round, with any content. */
  private gradientRoom({ nRow, nCol }: Dataset): Float32Array {
    const { outputs } = this.state;
    const size = 2 * nRow * outputs;
    if (threads(nRow * Math.max(nCol, outputs * ROW_CELLS)) > 1) return sharedFloat32(size);
    if (this.gradients.length !== size) this.gradients = new Float32Array(size);
    return this.gradients;
  }

  private grow(data: Dataset, gradient: Gradient): void {
    this.booster.boost(data, gradient, { rng: this.rng, constHess: this.objective.constHess });
  }

  /** Runs one boosting round with gradients computed by the caller. */
  boost(data: Dataset, gradient: Gradient): void {
    withThreads(this.generic.values.nthread, () => {
      this.initialize(data, false);
      this.startRound(data);
      this.grow(data, gradient);
    });
  }

  /** Margins of the current model, including dropout. The caller must not modify them. */
  trainingMargins(data: Dataset): Float32Array {
    return withThreads(this.generic.values.nthread, () => {
      this.initialize(data, false);
      this.checkData(data, false);
      return this.booster.predictMargin(data, { begin: 0, end: 0 }, this.rng);
    });
  }

  evaluate(data: Dataset): MetricResult[] {
    return withThreads(this.generic.values.nthread, () => this.evaluateNow(data));
  }

  /** Adds the metric that belongs to the objective when there is no other. */
  chooseMetrics(): void {
    if (this.metrics.length === 0 && !this.param.values.disable_default_eval_metric) {
      const metric = createMetric(this.objective.defaultMetric);
      if (this.objective.name !== 'rank:map') metric.loadConfig(this.objective.saveConfig());
      metric.configure(new Map());
      this.metrics.push(metric);
    }
  }

  private evaluateNow(data: Dataset): MetricResult[] {
    this.requireFitted();
    this.chooseMetrics();
    if (this.metrics.length === 0) return [];
    if (data.nRow > 0 && data.labels === null && data.labelLowerBound === null) throw invalidData('Metrics need data with labels.');
    this.checkData(data, false);
    const margins = this.booster.predictMargin(data, { begin: 0, end: 0 }, null);
    const preds = transformTogether(this.objective, { values: margins, cols: this.state.outputs });
    return evaluateMetrics(this.metrics, preds, data, sumTogether);
  }

  predict(data: Dataset, spec: PredictSpec): Tensor {
    return withThreads(this.generic.values.nthread, () => this.predictNow(data, spec));
  }

  private predictNow(data: Dataset, spec: PredictSpec): Tensor {
    if (spec.training) this.initialize(data, false);
    this.requireFitted();
    this.checkData(data, false);
    const { nRow } = data;
    const { outputs, numFeature } = this.state;
    const cols = numFeature + 1;
    switch (spec.kind) {
      case 'leaf': {
        const leaf = this.booster.predictLeaf(data, spec.range);
        if (!spec.strictShape) return { values: leaf.values, shape: leaf.trees === 1 ? [nRow] : [nRow, leaf.trees] };
        if (leaf.vector) throw unsupported('`strictShape` needs trees with a single output when predicting leaves.');
        return { values: leaf.values, shape: [nRow, leaf.rounds, outputs, leaf.forest] };
      }
      case 'contributions':
        return squeeze(this.booster.predictContributions(data, spec.range, spec.approximate), [nRow, outputs, cols], spec);
      case 'interactions':
        if (spec.approximate) throw unsupported('Interactions are always exact, leave out `approximate`.');
        return squeeze(this.booster.predictInteractions(data, spec.range), [nRow, outputs, cols, cols], spec);
      case 'margin':
      case 'value': {
        const margins = this.booster.predictMargin(data, spec.range, spec.training ? this.rng : null).slice();
        const out = { values: margins, cols: outputs };
        const { values, cols: k } = spec.kind === 'margin' ? out : this.objective.predTransform(out);
        return squeeze(values, [nRow, k], spec);
      }
    }
  }

  featureScores(type: ImportanceType, trees: readonly number[] | null): FeatureScores {
    this.requireFitted();
    return this.booster.featureScores(type, trees);
  }

  dump(fmap: FeatureMap, withStats: boolean, format: DumpFormat, style?: GraphvizStyle): string[] {
    this.requireFitted();
    return this.booster.dump(fmap, withStats, format, style);
  }

  /** Copies the rounds `begin, begin + step, ...` below `end` into a new model. */
  slice(begin: number, end: number, step: number): Learner {
    this.requireFitted();
    const out = new Learner();
    const state: ModelState = { ...this.state };
    const booster = this.booster.slice(begin, end, step, out.state);
    out.loadConfig(this.saveConfig());
    Object.assign(out.state, state);
    out.booster = booster;
    out.baseScore = this.baseScore;
    out.numClass = this.numClass;
    out.numTarget = this.numTarget;
    out.boostFromAverage = this.boostFromAverage;
    this.attributes.forEach((v, k) => out.attributes.set(k, v));
    out.attributes.delete('best_iteration');
    out.attributes.delete('best_score');
    out.featureNames = this.featureNames.slice();
    out.featureTypes = this.featureTypes.slice();
    out.configure(new Map());
    return out;
  }

  /** Independent copy, including the state of the random generator. */
  copy(): Learner {
    const out = new Learner();
    out.deserialize(this.serialize());
    return out;
  }

  /** Forgets everything only needed for further rounds on the same data. */
  reset(): void {
    this.booster.clearCache();
    this.gradients = new Float32Array(0);
    this.objective.reset?.();
    for (const metric of this.metrics) {
      metric.reset?.();
    }
  }

  private saveState(): JsonObject {
    const p = this.param.values;
    const ready = this.initialized;
    return {
      base_score: printFloats(ready ? this.baseScore : p.base_score),
      num_feature: String(this.state.numFeature),
      num_class: String(ready ? this.numClass : p.num_class),
      num_target: String(ready ? this.numTarget : p.num_target),
      boost_from_average: (ready ? this.boostFromAverage : p.boost_from_average) ? '1' : '0',
    };
  }

  private loadState(json: Json, mostOutputs: number): void {
    const p = this.param.values;
    p.base_score = parseFloats('base_score', member(json, 'base_score'));
    p.num_class = integer(member(json, 'num_class'), 'num_class');
    p.num_target = Math.max(1, integer(optional(json, 'num_target') ?? 1, 'num_target'));
    const outputs = Math.max(p.num_class, p.num_target);
    if (outputs > mostOutputs) throw invalidModel(`The model holds too few values for ${outputs} outputs.`);
    p.boost_from_average = integer(optional(json, 'boost_from_average') ?? 1, 'boost_from_average') !== 0;
    const numFeature = integer(member(json, 'num_feature'), 'num_feature');
    if (numFeature === 0) {
      this.state.numFeature = 0;
      return;
    }
    this.setState(numFeature, p.num_class, p.num_target, p.boost_from_average, p.base_score);
  }

  saveModel(): JsonObject {
    for (const [name, value] of this.attributes as Map<unknown, unknown>) {
      if (typeof name !== 'string') throw invalidParam(`Names of attributes are text, received ${typeof name}.`);
      if (typeof value !== 'string') throw invalidParam(`The attribute \`${name}\` has to be text to be saved, received ${typeof value}.`);
    }
    return {
      version: [...VERSION],
      learner: {
        learner_model_param: this.saveState(),
        gradient_booster: this.booster.saveModel(),
        objective: this.objective.saveConfig(),
        attributes: Object.fromEntries(this.attributes),
        feature_names: this.featureNames.slice(),
        feature_types: this.featureTypes.slice(),
      },
    };
  }

  loadModel(json: Json): void {
    this.readModel(json);
    this.configure(new Map());
  }

  private readModel(json: Json): void {
    const learner = member(json, 'learner');
    const objective = member(learner, 'objective');
    const p = this.param.values;
    this.objective = createObjective(text(member(objective, 'name'), 'objective name'));
    p.objective = this.objective.name;
    this.objective.loadConfig(objective);
    const booster = member(learner, 'gradient_booster');
    this.loadState(member(learner, 'learner_model_param'), storedOutputs(booster));
    const name = text(member(booster, 'name'), 'booster name');
    if (name !== 'gbtree' && name !== 'dart' && name !== 'gblinear') throw invalidModel(`Unknown booster "${name}".`);
    p.booster = name === 'gblinear' ? 'gblinear' : 'gbtree';
    this.booster = this.createBooster(this.state);
    this.booster.loadModel(booster);
    this.attributes.clear();
    const attributes = optional(learner, 'attributes');
    if (isObject(attributes)) {
      for (const [k, v] of Object.entries(attributes)) this.attributes.set(k, text(v, `attribute ${k}`));
    }
    this.featureNames = strings(optional(learner, 'feature_names') ?? [], 'feature_names');
    this.featureTypes = strings(optional(learner, 'feature_types') ?? [], 'feature_types');
  }

  saveConfig(): JsonObject {
    return {
      version: [...VERSION],
      learner: {
        learner_train_param: this.param.toJson(),
        learner_model_param: this.saveState(),
        gradient_booster: this.booster.saveConfig(),
        objective: this.objective.saveConfig(),
        metrics: this.metrics.map((m) => m.saveConfig()),
        generic_param: { ...this.generic.toJson(), rng_state: this.rng.serialize() },
      },
    };
  }

  loadConfig(json: Json): void {
    allOrNothing(() => {
      this.remember();
      const previous = this.objective;
      this.readConfig(json);
      this.apply(new Map());
      if (this.initialized && previous !== this.objective) {
        this.setState(this.state.numFeature, this.numClass, this.numTarget, this.boostFromAverage, this.baseScore);
      }
    });
  }

  private readConfig(json: Json): void {
    const version = optional(json, 'version');
    if (!Array.isArray(version) || VERSION.some((v, i) => version[i] !== v)) {
      warn(`The training configuration belongs to another version of XGBoost and is skipped, ${XGBOOST_VERSION} is expected.`);
      return;
    }
    const learner = member(json, 'learner');
    const previous = this.param.values.objective;
    this.param.fromJson(member(learner, 'learner_train_param'));
    const p = this.param.values;
    if (p.objective !== previous || p.objective !== this.objective.name) this.objective = createObjective(p.objective);
    this.objective.loadConfig(member(learner, 'objective'));
    this.state.vectorLeaf = p.multi_strategy === 'multi_output_tree';
    const booster = member(learner, 'gradient_booster');
    p.booster = text(member(booster, 'name'), 'booster name') === 'gblinear' ? 'gblinear' : 'gbtree';
    if (p.booster !== this.booster.name) this.booster = this.createBooster(this.state);
    this.booster.loadConfig(booster);
    const metrics = member(learner, 'metrics');
    if (!Array.isArray(metrics)) throw invalidModel('Expected `metrics` to be an array.');
    this.metrics = metrics.map((m) => {
      const metric = createMetric(typeof m === 'string' ? m : text(member(m, 'name'), 'metric name'));
      if (typeof m !== 'string') metric.loadConfig(m);
      return metric;
    });
    this.metricNames = this.metrics.map((m) => m.name);
    const generic = member(learner, 'generic_param');
    this.generic.fromJson(generic);
    this.seed = this.generic.values.seed;
    const rng = optional(generic, 'rng_state');
    if (typeof rng === 'string' && rng !== '') this.rng.deserialize(rng);
    else this.rng.seed(this.seed);
  }

  /** Model together with its training configuration. */
  serialize(): JsonObject {
    return { Model: this.saveModel(), Config: this.saveConfig() };
  }

  deserialize(json: Json): void {
    this.readModel(member(json, 'Model'));
    this.readConfig(member(json, 'Config'));
    this.configure(new Map());
  }
}

/** Drops the output axis of single output models. */
function squeeze(values: Float32Array, shape: number[], spec: PredictSpec): Tensor {
  if (!spec.strictShape && shape[1] === 1) shape.splice(1, 1);
  return { values, shape };
}

/** Largest number of outputs that a saved booster can serve, checked before memory is reserved. */
function storedOutputs(booster: Json): number {
  const model = optional(optional(booster, 'gbtree') ?? booster, 'model');
  const trees = optional(model, 'trees');
  const size = (v: Json | undefined): number => (v === undefined ? 0 : numbers(v, 'weights').length);
  if (Array.isArray(trees) && trees.length > 0) {
    return Math.max(trees.length, size(optional(trees[0], 'leaf_weights') ?? optional(trees[0], 'base_weights')));
  }
  return size(optional(model, 'weights')) || 2 ** 24;
}
