/** Public model class. */
import { IMPORTANCE_TYPES, type DumpFormat, type ImportanceType } from '../booster/booster.ts';
import type { Dataset } from '../data/dataset.ts';
import { XGBoostError, invalidData, invalidModel, invalidParam, show, unsupported } from '../errors.ts';
import { isObject, optional, parseJson, parseUbjson, writeJson, writeUbjson, type Bytes, type Json } from '../io/json.ts';
import { Learner, type PredictSpec } from '../learner/learner.ts';
import { reprF64 } from '../math/format.ts';
import type { ObjectiveName } from '../objective/registry.ts';
import type { FeatureType, GraphvizStyle } from '../tree/dump.ts';
import { bitsToCategories, type RegTree } from '../tree/regtree.ts';
import type { Gradient } from '../tree/sampler.ts';
import { warn } from '../warnings.ts';
import { DMatrix, alignCategories, datasetOf, forgetCopies, isLenient, matrixForModel, type UnknownCategories } from './dmatrix.ts';
import type { LabelInput } from './info.ts';
import { checkFeatureNames, checkList, checkType, columnNames, countColumns, isNamed, type MatrixInput } from './input.ts';
import { checkCount, checkFunction, checkKind, checkOptions, checkOrdered, notNamed, put, withoutNulls, type Kind } from './objects.ts';
import { checkNames, toArgs, unusedNotice, type Params } from './params.ts';
import { Prediction } from './prediction.ts';

/**
 * First and second derivative of a loss with respect to the margin, one entry per row or per row and
 * output in row-major order.
 */
export interface GradientPair {
  /** First derivatives. */
  readonly grad: ArrayLike<number>;
  /** Second derivatives. */
  readonly hess: ArrayLike<number>;
}

/**
 * Loss function written in TypeScript.
 *
 * @example
 * ```ts
 * const squaredError: CustomObjective = (margins, data) => {
 *   const label = data.label!;
 *   return { grad: margins.map((m, i) => m - label[i]!), hess: margins.map(() => 1) };
 * };
 * ```
 */
export type CustomObjective = (margins: Prediction, data: DMatrix) => GradientPair;

/** Metric written in TypeScript. Receives margins when training with a custom objective. */
export type CustomMetric = (predictions: Prediction, data: DMatrix) => number;

/** First and last boosting round, the end is exclusive and `0` stands for all rounds. */
export type IterationRange = readonly [begin: number, end: number];

/** Options shared by all predictions. */
export interface PredictOptions {
  /**
   * Rounds to predict with. `best` stops at the round early stopping found best. Default all, which is the only
   * choice for the weights of a `gblinear` model.
   */
  iterationRange?: IterationRange | 'best' | undefined;
  /** Keeps every dimension of the shape, also those of size one. Default `false`. */
  strictShape?: boolean | undefined;
  /** Margins to start from. A {@link DMatrix} has its own. */
  baseMargin?: LabelInput | undefined;
  /** Value that marks missing entries. Default `NaN`. A {@link DMatrix} has its own. */
  missing?: number | undefined;
  /**
   * What categories mean that were absent from the training data: an `error` (default) or a `missing`
   * value. A {@link DMatrix} has its own.
   */
  unknownCategories?: UnknownCategories | undefined;
}

/** Options of {@link Booster.predict}. */
export interface PredictValueOptions extends PredictOptions {
  /** Returns raw margins instead of transformed predictions. Default `false`. */
  outputMargin?: boolean | undefined;
  /** Applies dropout as during training. Default `false`. */
  training?: boolean | undefined;
}

/** Options of {@link Booster.predictContributions}. */
export interface ContributionOptions extends PredictOptions {
  /** Uses the faster approximation that follows the path of every row. Default `false`. */
  approximate?: boolean | undefined;
}

const PREDICT_OPTIONS: Readonly<Record<keyof PredictOptions, Kind>> = {
  iterationRange: true,
  strictShape: 'boolean',
  baseMargin: true,
  missing: true,
  unknownCategories: true,
};
/** Options for reading rows. */
const READING = ['baseMargin', 'missing', 'unknownCategories'] as const;
const VALUE_OPTIONS: Readonly<Record<keyof PredictValueOptions, Kind>> = { ...PREDICT_OPTIONS, outputMargin: 'boolean', training: 'boolean' };
const CONTRIBUTION_OPTIONS: Readonly<Record<keyof ContributionOptions, Kind>> = { ...PREDICT_OPTIONS, approximate: 'boolean' };

/** Options of {@link Booster.dump}. */
export interface DumpOptions {
  /** `text` (default), `json` or `dot` for Graphviz. */
  format?: DumpFormat | undefined;
  /** Adds gain and cover. Default `false`. */
  withStats?: boolean | undefined;
  /** Colors and layout of the `dot` format. */
  style?: GraphvizStyle | undefined;
}

const DUMP_OPTIONS: Readonly<Record<keyof DumpOptions, Kind>> = { format: true, withStats: 'boolean', style: true };
const STYLE_OPTIONS: Readonly<Record<keyof GraphvizStyle, Kind>> = {
  yesColor: 'string',
  noColor: 'string',
  rankdir: 'string',
  conditionNode: 'object',
  leafNode: 'object',
  graph: 'object',
};

/** One node of a tree, see {@link Booster.treeTable}. */
export interface TreeRow {
  /** Index of the tree. */
  tree: number;
  /** Output the tree or leaf value belongs to, `null` for splits shared by all outputs. */
  target: number | null;
  /** Index of the node within the tree. */
  node: number;
  /** Tree and node as `tree-node`. */
  id: string;
  /** Feature of a split, `null` for leaves. */
  feature: string | null;
  /** Threshold of a numerical split. */
  split: number | null;
  /** Categories that go to the `yes` child. */
  categories: number[] | null;
  /** Child for rows that satisfy the condition. */
  yes: string | null;
  /** Child for all other rows. */
  no: string | null;
  /** Child for rows with a missing value. */
  missing: string | null;
  /** Loss reduction of a split, value of a leaf. */
  gain: number;
  /** Sum of hessians. */
  cover: number;
}

/** Weights of a linear model. */
export interface LinearCoefficients {
  /** One weight per feature and output. */
  weights: Prediction;
  /** One bias per output. */
  bias: Float32Array;
}

/** Model in XGBoost's JSON form after parsing, with or without its training configuration. */
export type ModelJson = { readonly learner: object } | { readonly Model: object; readonly Config: object };

/** Serialized model: XGBoost's JSON as text or parsed object, or UBJSON bytes. */
export type ModelInput = string | ArrayBuffer | ArrayBufferView | ModelJson;

function readModel(model: ModelInput): Json {
  if (typeof model === 'string') {
    if (!/^\ufeff?\s*\{/.test(model)) {
      throw invalidModel('The text is no JSON model. Pass the contents of a model file, for example `Booster.load(readFileSync(path))`.');
    }
    return parseJson(model.replace(/^\ufeff/, ''));
  }
  if (model instanceof ArrayBuffer || ArrayBuffer.isView(model)) {
    const bytes =
      model instanceof ArrayBuffer ? new Uint8Array(model) : new Uint8Array(model.buffer, model.byteOffset, model.byteLength);
    // Text may start with a byte order mark or white space.
    if ([0xef, 0x20, 0x0a, 0x0d, 0x09].includes(bytes[0]!)) return readModel(new TextDecoder().decode(bytes));
    if (bytes[0] !== 0x7b) {
      throw invalidModel('The bytes hold neither a JSON nor a UBJSON model. Models of XGBoost 1.x open after saving them as JSON.');
    }
    // JSON continues with a quote or white space, UBJSON with the type of a length.
    return bytes[1] === 0x22 || bytes[1]! <= 0x20 ? parseJson(new TextDecoder().decode(bytes)) : parseUbjson(bytes);
  }
  if (typeof (model as { then?: unknown } | null)?.then === 'function') throw invalidModel('The model is a promise. Put `await` in front of it.');
  if (isObject(model as Json)) return model as Json;
  throw invalidModel('Pass a model as JSON text, a parsed object or UBJSON bytes.');
}

/** Constraints, which may refer to features by name. */
const CONSTRAINTS = ['monotoneConstraints', 'interactionConstraints'] as const;

function usesNames(constraint: unknown): boolean {
  if (!Array.isArray(constraint)) return notNamed(constraint) === null;
  return constraint.some((group) => Array.isArray(group) && group.some((f) => typeof f === 'string'));
}

/**
 * A gradient boosting model.
 *
 * Most programs get one from {@link train} or {@link Booster.load}. The constructor creates an empty
 * model for a training loop of your own.
 *
 * @example
 * ```ts
 * import { readFileSync, writeFileSync } from 'node:fs';
 *
 * const booster = Booster.load(readFileSync('model.ubj')); // from Python, for example
 * const probabilities = booster.predict([[5.1, 3.5, 1.4, 0.2]]);
 * writeFileSync('copy.json', booster.save('json'));
 * ```
 *
 * @example
 * ```ts
 * const booster = new Booster({ maxDepth: 3, objective: 'binary:logistic' });
 * for (let i = 0; i < 20; ++i) booster.update(dtrain);
 * ```
 */
export class Booster {
  #learner = new Learner();
  /** Constraints by feature name that wait for the names. */
  readonly #pending: Pick<Params, (typeof CONSTRAINTS)[number]> = {};
  /** Data with the category codes of the model. */
  #recoded = new WeakMap<Dataset, DMatrix>();

  constructor(params: Params = {}) {
    this.setParams(params);
  }

  /**
   * Reads a model in JSON or UBJSON form, as saved by this package or by XGBoost 1.3 and later in
   * any language. The format is detected. Options for reading data, like `missing`, are no part of a
   * model: pass them to {@link Booster.predict}.
   */
  static load(model: ModelInput, params: Params = {}): Booster {
    const out = new Booster();
    try {
      const json = readModel(model);
      if (optional(json, 'Model') !== undefined && optional(json, 'Config') !== undefined) out.#learner.deserialize(json);
      else out.#learner.loadModel(json);
      out.setParams({});
    } catch (e) {
      if (e instanceof XGBoostError && e.code === 'ERR_INVALID_MODEL') throw e;
      throw invalidModel(`The model can not be read: ${(e as Error).message}`, e);
    }
    return out.setParams(params);
  }

  // ---------------------------------------------------------------- configuration

  /** Changes parameters. They apply from the next round on. */
  setParams(params: Params): this {
    params = checkNames(params);
    const names = this.featureNames ?? [];
    const now = { ...params };
    const later = names.length > 0 ? [] : CONSTRAINTS.filter((c) => usesNames(params[c]));
    for (const c of later) delete now[c];
    const unused = this.#learner.configure(toArgs(now, names));
    for (const c of CONSTRAINTS) if (params[c] !== undefined) delete this.#pending[c];
    for (const c of later) Object.assign(this.#pending, { [c]: params[c] });
    const { validateParameters = true, verbosity = 1 } = withoutNulls(params);
    if (unused.length > 0 && validateParameters && verbosity > 0) warn(unusedNotice(unused));
    return this;
  }

  /** Complete training configuration as JSON text, in XGBoost's own form. */
  saveConfig(): string {
    return writeJson(this.#learner.saveConfig());
  }

  /** Restores a configuration written by {@link Booster.saveConfig}. */
  loadConfig(config: string): this {
    if (typeof config !== 'string') throw invalidParam('`loadConfig` takes the text that `saveConfig` returned.');
    this.#learner.loadConfig(parseJson(config));
    return this;
  }

  // ---------------------------------------------------------------- properties

  /** Notes stored inside the model, such as `best_iteration`. Add text of your own with `attributes.set(name, text)`. */
  get attributes(): Map<string, string> {
    return this.#learner.attributes;
  }

  /** Number of features the model expects, `0` before training. */
  get numFeatures(): number {
    return this.#learner.numFeature;
  }

  /** Number of completed boosting rounds. */
  get numBoostedRounds(): number {
    return this.#learner.rounds;
  }

  /** Values per row that {@link Booster.predict} returns as margin: classes, targets or quantiles. */
  get numOutputs(): number {
    return this.#learner.numOutputs;
  }

  /** Number of classes of the `multi:*` objectives, `0` for all others. */
  get numClasses(): number {
    return this.#learner.numClasses;
  }

  /** Name of the objective. */
  get objective(): ObjectiveName {
    return this.#learner.objectiveName as ObjectiveName;
  }

  /** Kind of model: trees or linear. */
  get type(): 'gbtree' | 'gblinear' {
    return this.#learner.boosterName as 'gbtree' | 'gblinear';
  }

  /** Intercept of every output, on the scale of the predictions. */
  get intercept(): number[] {
    return [...this.#learner.intercept];
  }

  /** Feature names or `null`. */
  get featureNames(): string[] | null {
    const names = this.#learner.featureNames;
    return names.length === 0 ? null : names.slice();
  }
  set featureNames(names: readonly string[] | null) {
    names ??= null;
    this.#checkCount('names', names);
    if (names !== null) checkFeatureNames(names);
    this.#learner.featureNames = names === null ? [] : names.slice();
  }

  /** Feature types or `null`. */
  get featureTypes(): FeatureType[] | null {
    const types = this.#learner.featureTypes;
    return types.length === 0 ? null : (types.slice() as FeatureType[]);
  }
  set featureTypes(types: readonly FeatureType[] | null) {
    types ??= null;
    this.#checkCount('types', types);
    types?.forEach(checkType);
    this.#learner.featureTypes = types === null ? [] : types.slice();
  }

  /**
   * Categories the model knows, by column in the order of their codes, `null` for all other columns.
   *
   * @example
   * ```ts
   * const cities = booster.categories![booster.featureNames!.indexOf('city')]!;
   * ```
   */
  get categories(): readonly (readonly (string | number)[] | null)[] | null {
    return this.#learner.trees?.categories.list() ?? null;
  }

  #checkCount(what: string, list: readonly string[] | null): void {
    const { numFeatures } = this;
    if (list !== null) checkList(what, list);
    if (list !== null && numFeatures > 0 && list.length !== numFeatures) {
      throw invalidData(`Expected ${numFeatures} feature ${what}, received ${list.length}.`);
    }
  }

  /** Round with the best score, defined after early stopping. */
  get bestIteration(): number | undefined {
    const v = this.attributes.get('best_iteration');
    return v === undefined ? undefined : Number(v);
  }
  set bestIteration(round: number | undefined) {
    checkCount('bestIteration', round);
    this.#setNote('best_iteration', round);
  }

  /** Best score, defined after early stopping. */
  get bestScore(): number | undefined {
    const v = this.attributes.get('best_score');
    return v === undefined ? undefined : Number(v === 'inf' ? Infinity : v === '-inf' ? -Infinity : v);
  }
  set bestScore(score: number | undefined) {
    checkKind('bestScore', score, 'number');
    this.#setNote('best_score', typeof score === 'number' ? reprF64(score) : undefined);
  }

  #setNote(name: string, value: string | number | undefined): void {
    if (value === undefined || value === null) this.attributes.delete(name);
    else this.attributes.set(name, String(value));
  }

  // ---------------------------------------------------------------- training

  /**
   * Runs one boosting round, with a loss function of your own if there is one. `iteration` is the number
   * of the round, by default counted from the model.
   */
  update(data: DMatrix, iteration: number = this.numBoostedRounds, objective?: CustomObjective | null): this {
    if (!Number.isInteger(iteration)) throw invalidParam('The second argument of `update` is the number of the round. A loss function comes third.');
    if ((objective ?? null) !== null) checkFunction('The loss function', objective);
    this.#adopt(data);
    data = this.#align(data);
    if (!objective) {
      this.#learner.update(datasetOf(data), iteration);
      return this;
    }
    const margins = this.#learner.trainingMargins(datasetOf(data)).slice();
    const { numOutputs } = this;
    const shape = numOutputs === 1 ? [data.numRows] : [data.numRows, numOutputs];
    forgetCopies(data);
    return this.boost(data, objective(new Prediction(margins, shape), data));
  }

  /** @internal Learns the features and the intercept, which is all that a model without rounds needs. */
  prepare(data: DMatrix): void {
    this.#adopt(data);
    this.#learner.initialize(datasetOf(this.#align(data)));
  }

  /** @internal Decides on the metric that belongs to the objective when there is no other. */
  chooseMetrics(): void {
    this.#learner.chooseMetrics();
  }

  /**
   * Runs one boosting round with gradients computed elsewhere, usually from
   * `predict(data, { outputMargin: true })`.
   */
  boost(data: DMatrix, gradient: GradientPair): this {
    this.#adopt(data);
    data = this.#align(data);
    this.#learner.initialize(datasetOf(data), false);
    const n = data.numRows;
    const k = this.numOutputs;
    const { grad, hess } = gradient ?? {};
    if (typeof grad?.length !== 'number' || typeof hess?.length !== 'number') {
      throw invalidData('Gradients have the form `{ grad, hess }` with an array each.');
    }
    if (grad.length !== n * k || hess.length !== n * k) {
      throw invalidData(`\`grad\` and \`hess\` need ${n * k} entries (${n} rows, ${k} outputs), received ${grad.length} and ${hess.length}.`);
    }
    const out: Gradient = { n, k, data: new Float32Array(2 * n * k) };
    for (let i = 0; i < n; ++i) {
      for (let t = 0; t < k; ++t) {
        out.data[2 * (t * n + i)] = grad[i * k + t]!;
        out.data[2 * (t * n + i) + 1] = hess[i * k + t]!;
      }
    }
    this.#learner.boost(datasetOf(data), out);
    return this;
  }

  /**
   * Computes the configured metrics, plus metrics of your own, on a data set.
   *
   * @example
   * ```ts
   * booster.evaluate(dtest); // { logloss: 0.21 }
   * ```
   */
  evaluate(data: DMatrix, customMetrics: Readonly<Record<string, CustomMetric>> = {}, outputMargin = false): Record<string, number> {
    this.#adopt(data);
    checkKind('customMetrics', customMetrics, 'object');
    checkKind('outputMargin', outputMargin, 'boolean');
    customMetrics ??= {};
    checkOrdered('Custom metrics', Object.keys(customMetrics));
    const out: Record<string, number> = {};
    for (const { metric, value } of this.#learner.evaluate(datasetOf(data))) out[metric] = value;
    for (const [name, metric] of Object.entries(customMetrics)) {
      if (Object.hasOwn(out, name)) throw invalidParam(`The metric "${name}" exists already. Choose another name for the custom metric.`);
      checkFunction(`The metric "${name}"`, metric);
      forgetCopies(data);
      const score = metric(this.predict(data, { outputMargin }), data);
      if (typeof score !== 'number') throw invalidData(`The custom metric "${name}" returned a value of type ${typeof score} in place of a number.`);
      put(out, name, score);
    }
    return out;
  }

  #align(data: DMatrix): DMatrix {
    const categories = this.#learner.trees?.categories;
    if (categories === undefined || categories.columns.length === 0) return data;
    const key = datasetOf(data);
    let out = this.#recoded.get(key);
    if (out === undefined) this.#recoded.set(key, (out = alignCategories(data, categories)));
    return out;
  }

  /** Takes over names and types of the first data set and compares those of later ones. */
  #adopt(data: DMatrix): void {
    if (!(data instanceof DMatrix)) throw invalidData('Training and evaluation need a `DMatrix`.');
    if (data.numRows === 0) return;
    const learner = this.#learner;
    if (learner.featureNames.length === 0 && data.featureNames !== null) learner.featureNames = data.featureNames.slice();
    if (learner.featureTypes.length === 0 && data.featureTypes !== null) learner.featureTypes = data.featureTypes.slice();
    this.#checkNames(data);
    if (Object.keys(this.#pending).length === 0) return;
    if (learner.featureNames.length === 0) throw invalidParam('Constraints by feature name need data with feature names.');
    this.setParams({ ...this.#pending });
  }

  #checkNames(data: DMatrix): void {
    const own = this.#learner.featureNames;
    const theirs = data.featureNames;
    if (own.length === 0 || (theirs !== null && own.length === theirs.length && own.every((n, i) => n === theirs[i]))) {
      this.#checkTypes(data.featureTypes);
      return;
    }
    if (theirs === null) {
      throw new XGBoostError('ERR_FEATURE_MISMATCH', `The model expects the features ${list(own)}, the data has no names.`);
    }
    const modelNames = new Set(own);
    const inputNames = new Set(theirs);
    const lacking = own.filter((n) => !inputNames.has(n));
    const extra = theirs.filter((n) => !modelNames.has(n));
    const parts = [
      lacking.length > 0 ? `The data lacks ${list(lacking)}.` : '',
      extra.length > 0 ? `The model does not know ${list(extra)}.` : '',
      lacking.length + extra.length === 0 ? `The model expects the order ${list(own)}.` : '',
    ];
    throw new XGBoostError('ERR_FEATURE_MISMATCH', parts.filter((p) => p !== '').join(' '));
  }

  /** Categories and numbers are not interchangeable. Data without types may hold either. */
  #checkTypes(theirs: readonly FeatureType[] | null): void {
    const own = this.#learner.featureTypes;
    if (theirs === null || own.length !== theirs.length) return;
    const f = own.findIndex((t, i) => (t === 'c') !== (theirs[i] === 'c'));
    if (f < 0) return;
    const kind = (t: string | undefined): string => (t === 'c' ? 'categories' : 'numbers');
    throw new XGBoostError(
      'ERR_FEATURE_MISMATCH',
      `The feature "${this.#nameOf(f)}" holds ${kind(own[f])} in the model and ${kind(theirs[f])} in the data. Set \`featureTypes\` alike for both.`,
    );
  }

  // ---------------------------------------------------------------- prediction

  /**
   * Predicts every row: values for regression, probabilities for `binary:logistic` and
   * `multi:softprob`, class numbers for `multi:softmax`, scores for ranking.
   *
   * Besides a {@link DMatrix} this takes the same inputs as its constructor. Columns are then picked
   * by the feature names of the model, so their order and additional columns do not matter. A model
   * without names calls them `f0`, `f1` and so on.
   *
   * @example
   * ```ts
   * const [first] = booster.predict([{ age: 31, city: 'Hue' }]);
   * ```
   */
  predict(data: DMatrix | MatrixInput, options: PredictValueOptions = {}): Prediction {
    const o = checkOptions('predict', options, VALUE_OPTIONS);
    return this.#run(data, o.outputMargin ? 'margin' : 'value', o, { training: o.training ?? false });
  }

  /** Index of the leaf every row reaches in every tree. */
  predictLeaf(data: DMatrix | MatrixInput, options: PredictOptions = {}): Prediction {
    return this.#run(data, 'leaf', checkOptions('predictLeaf', options, PREDICT_OPTIONS));
  }

  /**
   * SHAP values: how much every feature adds to the margin of a row. The last column is the
   * expectation, and every row sums to its margin. That is the prediction itself for the squared error
   * and the log-odds for `binary:logistic`. Like {@link Booster.predict} this uses all rounds, or those
   * of `iterationRange`.
   */
  predictContributions(data: DMatrix | MatrixInput, options: ContributionOptions = {}): Prediction {
    const o = checkOptions('predictContributions', options, CONTRIBUTION_OPTIONS);
    return this.#run(data, 'contributions', o, { approximate: o.approximate ?? false });
  }

  /** SHAP interaction values, one matrix of features by features per row. */
  predictInteractions(data: DMatrix | MatrixInput, options: PredictOptions = {}): Prediction {
    return this.#run(data, 'interactions', checkOptions('predictInteractions', options, PREDICT_OPTIONS));
  }

  #run(
    data: DMatrix | MatrixInput,
    kind: PredictSpec['kind'],
    o: PredictOptions,
    extra: { training?: boolean; approximate?: boolean } = {},
  ): Prediction {
    let matrix: DMatrix;
    if (data instanceof DMatrix) {
      const late = READING.find((name) => (o[name] ?? null) !== null);
      if (late !== undefined) throw invalidParam(`\`${late}\` tells how to read rows, a \`DMatrix\` has read them. Give it to the constructor of the \`DMatrix\`.`);
      if (data.numRows > 0) this.#checkNames(data);
      matrix = data;
    } else matrix = this.read(data, o);
    const [begin, end] = this.#range(o.iterationRange);
    const { values, shape } = this.#learner.predict(datasetOf(matrix), {
      kind,
      range: { begin, end },
      strictShape: o.strictShape ?? false,
      training: extra.training ?? false,
      approximate: extra.approximate ?? false,
    });
    return new Prediction(values, shape);
  }

  #range(r: IterationRange | 'best' | undefined): IterationRange {
    if (r === undefined) return [0, 0];
    if (r !== 'best') {
      if (!Array.isArray(r) || r.length !== 2 || !r.every((v) => Number.isInteger(v) && v >= 0)) {
        const received = Array.isArray(r) ? `[${r.map(show).join(', ')}]` : show(r);
        throw invalidParam(`\`iterationRange\` is "best", or the first round and the end as whole numbers, received ${received}.`);
      }
      return r;
    }
    const best = this.bestIteration;
    return [0, best === undefined ? 0 : best + 1];
  }

  /** @internal Reads rows with the names, types and categories of the model. */
  read(input: MatrixInput, o: PredictOptions): DMatrix {
    const { featureNames, featureTypes } = this;
    const learner = this.#learner;
    const { numFeatures } = this;
    const data = Array.isArray(input) && input.length === 0 ? { data: [], shape: [0, numFeatures] as const } : input;
    const named = isNamed(data);
    const columns = named ? undefined : countColumns(data);
    if (columns !== undefined && numFeatures > 0 && columns !== numFeatures) {
      throw new XGBoostError('ERR_FEATURE_MISMATCH', `The model expects ${numFeatures} features, the data has ${columns}.`);
    }
    const m = matrixForModel(data, {
      missing: o.missing ?? NaN,
      names: featureNames ?? (named ? this.#numberedNames(columnNames(data)) : null),
      types: featureTypes,
      complete: true,
      lenient: isLenient(o.unknownCategories),
      rawCodes: (learner.trees?.categories.columns.length ?? 0) === 0,
      borrow: true,
    });
    if (!named && m.numRows > 0) this.#checkCodes();
    if (o.baseMargin !== undefined) m.set({ baseMargin: o.baseMargin });
    return m;
  }

  /** The names `f0`, `f1` and so on, which stand for the columns of a model without names. */
  #numberedNames(present: readonly string[]): string[] {
    const names = Array.from({ length: this.numFeatures }, (_, i) => `f${i}`);
    const known = new Set(present);
    if (names.every((n) => known.has(n))) return names;
    throw new XGBoostError(
      'ERR_FEATURE_MISMATCH',
      'The model was trained without feature names and cannot tell which column is which. Pass rows of numbers in the order of the training data, or set `featureNames` of the model once.',
    );
  }

  /** Numbers without column names could be category codes or the categories themselves. */
  #checkCodes(): void {
    const columns = this.#learner.trees?.categories.columns ?? [];
    const f = columns.findIndex((c) => c?.kind === 'integer');
    if (f < 0) return;
    const shown = columns[f]!.values.slice(0, 3).join(', ');
    throw invalidData(
      `The feature "${this.#nameOf(f)}" has whole numbers as categories (${shown}, …). Pass records or named columns to predict with them, or a \`DMatrix\` with \`featureNames\` and \`featureTypes\` that holds their codes.`,
    );
  }

  // ---------------------------------------------------------------- inspection

  /**
   * Importance of the features that are part of the model.
   *
   * `weight` counts splits, `gain` and `cover` average over the splits of a feature, and the
   * `total_` variants sum them up. The default is `gain`, for linear models `weight`.
   */
  featureImportance(type: ImportanceType = this.type === 'gblinear' ? 'weight' : 'gain'): Record<string, number> {
    if (!IMPORTANCE_TYPES.includes(type)) {
      throw invalidParam(`Unknown importance type ${show(type)}. Available: ${IMPORTANCE_TYPES.join(', ')}.`);
    }
    const { features, scores } = this.#learner.featureScores(type, null);
    if (scores.length !== features.length) {
      throw unsupported('Linear models with several outputs have a weight per feature and output, see `coefficients`.');
    }
    return Object.fromEntries(features.map((f, i) => [this.#nameOf(f), scores[i]!]));
  }

  #nameOf(f: number): string {
    return this.#learner.featureNames[f] ?? `f${f}`;
  }

  /**
   * Weights and bias of a `gblinear` model. The margin of an output is the sum of the values of a row times its
   * weights, plus its bias and the margin of the first {@link Booster.intercept}.
   */
  get coefficients(): LinearCoefficients {
    const { linear } = this.#learner;
    if (linear === null) throw unsupported('Coefficients belong to models with the booster `gblinear`.');
    const { numFeatures, numOutputs } = this;
    const { weights, bias } = linear.coefficients();
    return { weights: new Prediction(weights, numOutputs === 1 ? [numFeatures] : [numFeatures, numOutputs]), bias };
  }

  /** Readable form of every tree, or of the linear model. */
  dump(options: DumpOptions = {}): string[] {
    const { format = 'text', withStats = false, style } = checkOptions('dump', options, DUMP_OPTIONS);
    if (format !== 'text' && format !== 'json' && format !== 'dot') {
      throw invalidParam(`Models are dumped as "text", "json" or "dot", received ${show(format)}.`);
    }
    const names = this.#learner.featureNames;
    const types = this.#learner.featureTypes as FeatureType[];
    return this.#learner.dump({ names, types }, withStats, format, style === undefined ? undefined : checkOptions('style', style, STYLE_OPTIONS));
  }

  #treesOrThrow(): { trees: readonly RegTree[]; groups: readonly number[] } {
    const t = this.#learner.trees;
    if (t === null) throw unsupported('The booster `gblinear` has no trees.');
    return { trees: t.trees, groups: t.outputGroups };
  }

  /** All nodes of all trees as rows of a table. Leaves with several values give one row per output. */
  treeTable(): TreeRow[] {
    const { trees, groups } = this.#treesOrThrow();
    const types = this.#learner.featureTypes;
    const rows: TreeRow[] = [];
    trees.forEach((t, tree) => {
      const id = (n: number): string => `${tree}-${n}`;
      const visit: number[] = [0];
      const nodes: number[] = [];
      while (visit.length > 0) {
        const n = visit.pop()!;
        nodes.push(n);
        if (t.left[n]! !== -1) visit.push(t.left[n]!, t.right[n]!);
      }
      for (const node of nodes.sort((a, b) => a - b)) {
        const cover = t.sumHess[node]!;
        const vector = t.numTargets > 1;
        if (t.left[node]! === -1) {
          const values = vector ? t.leafWeights.subarray(t.right[node]! * t.numTargets, (t.right[node]! + 1) * t.numTargets) : [t.splitCond[node]!];
          values.forEach((gain, i) => {
            const target = vector ? i : groups[tree]!;
            const none = { feature: null, split: null, categories: null, yes: null, no: null, missing: null };
            rows.push({ tree, target, node, id: id(node), ...none, gain, cover });
          });
          continue;
        }
        const f = t.splitIndex[node]!;
        const left = t.left[node]!;
        const right = t.right[node]!;
        const missing = t.defaultLeft[node] === 1 ? left : right;
        const categorical = t.isCat[node] === 1;
        const indicator = !categorical && types[f] === 'i';
        const yes = categorical ? right : indicator ? (missing === left ? right : left) : left;
        const no = categorical ? left : indicator ? missing : right;
        const cond = t.splitCond[node]!;
        rows.push({
          tree,
          target: vector ? null : groups[tree]!,
          node,
          id: id(node),
          feature: this.#nameOf(f),
          split: categorical || indicator ? null : types[f] === 'int' ? Math.ceil(cond) : cond,
          categories: categorical ? bitsToCategories(t.catBits[node]!) : null,
          yes: id(yes),
          no: id(no),
          missing: id(missing),
          gain: t.lossChg[node]!,
          cover,
        });
      }
    });
    return rows;
  }

  /** @internal Shown by `console.log` in Node. */
  [Symbol.for('nodejs.util.inspect.custom')](): object {
    const { type, objective, numBoostedRounds, numFeatures, featureNames } = this;
    return Object.assign(Object.create({ constructor: Booster }) as object, { type, objective, numBoostedRounds, numFeatures, featureNames });
  }

  // ---------------------------------------------------------------- copies and files

  /**
   * New model with the rounds from `begin` up to `end`, which is exclusive. The end `0` stands for all
   * rounds to the last one, and `step` keeps every n-th round.
   */
  slice(begin = 0, end = 0, step = 1): Booster {
    if (![begin, end, step].every(Number.isInteger)) throw invalidParam('`slice` takes whole numbers: the first round, the end and the step.');
    const out = new Booster();
    out.#learner = this.#learner.slice(begin, end, step);
    Object.assign(out.#pending, this.#pending);
    return out;
  }

  /** Independent copy including parameters and the state of the random generator. */
  copy(): Booster {
    const out = new Booster();
    out.#learner = this.#learner.copy();
    Object.assign(out.#pending, this.#pending);
    return out;
  }

  /** Frees memory that only helps to train further on the same data. */
  reset(): this {
    this.#learner.reset();
    return this;
  }

  /**
   * Saves the model for {@link Booster.load} and for XGBoost 3.1 and later in every other language:
   * UBJSON bytes by default, or JSON text.
   */
  save(format?: 'ubj'): Bytes;
  save(format: 'json'): string;
  save(format: 'ubj' | 'json'): Bytes | string;
  save(format: 'ubj' | 'json' = 'ubj'): Bytes | string {
    const json = this.#learner.saveModel();
    if (format === 'json') return writeJson(json);
    if (format !== 'ubj') throw invalidParam(`Models are saved as "ubj" or "json", received ${show(format)}.`);
    return writeUbjson(json);
  }

  /** Saves the model together with its training configuration, to resume training later with {@link Booster.load}. */
  serialize(): Bytes {
    return writeUbjson(this.#learner.serialize());
  }
}

function list(names: readonly string[]): string {
  const shown = names.slice(0, 20).map((n) => JSON.stringify(n)).join(', ');
  return names.length > 20 ? `${shown} and ${names.length - 20} more` : shown;
}
