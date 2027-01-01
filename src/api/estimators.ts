/** Estimators with `fit` and `predict`, in the style of scikit-learn. */
import type { ImportanceType } from '../booster/booster.ts';
import { XGBoostError, invalidData, invalidModel, invalidParam, show } from '../errors.ts';
import type { Bytes } from '../io/json.ts';
import { exp } from '../math/double.ts';
import { pairwiseSum } from '../math/stats.ts';
import type { ObjectiveName } from '../objective/registry.ts';
import type { FeatureType } from '../tree/dump.ts';
import {
  Booster,
  type CustomMetric,
  type CustomObjective,
  type ContributionOptions,
  type IterationRange,
  type LinearCoefficients,
  type ModelInput,
  type PredictOptions,
} from './booster.ts';
import { checkCallbacks, type Callback, type EvalHistory } from './callbacks.ts';
import { DMatrix, type UnknownCategories } from './dmatrix.ts';
import type { LabelInput, MetaInfo } from './info.ts';
import { byCodePoint, isNamed, requireList, type MatrixInput } from './input.ts';
import { checkCount, checkKind, checkOptions, checkPeriod, NOT_NEEDED, own, withoutNulls, type Kind } from './objects.ts';
import { checkNames, checkObject, mergeParams, PARAMETER_NAMES, type Params } from './params.ts';
import { Prediction } from './prediction.ts';
import { runAll, runCooperatively, trainRounds, type AsyncOptions } from './training.ts';

/**
 * Parameters of the estimators: everything in {@link Params} plus the options of `train`.
 *
 * @example
 * ```ts
 * const shared = { nEstimators: 200, maxDepth: 4 } satisfies EstimatorParams;
 * const models = [new XGBClassifier(shared), new XGBRanker(shared)];
 * ```
 */
export interface EstimatorParams extends Params {
  /** Number of boosting rounds. Default `100`. */
  nEstimators?: number | undefined;
  /** Stops once the last metric of the last evaluation set has not improved for this many rounds. */
  earlyStoppingRounds?: number | undefined;
  /** Whether larger scores are better, for early stopping. XGBoost's own metrics know this, a metric of your own needs it. */
  maximize?: boolean | undefined;
  /** Value that marks missing entries besides `NaN`, `null` and `undefined`. */
  missing?: number | undefined;
  /**
   * What categories mean that were absent from the training data, in evaluation sets and in predictions:
   * an `error` (default) or a `missing` value.
   */
  unknownCategories?: UnknownCategories | undefined;
  /** Names of the columns. Records, named columns and Arrow tables bring their own, here you pick some of them. */
  featureNames?: readonly string[] | undefined;
  /** Types of the columns, by position or by name. */
  featureTypes?: readonly FeatureType[] | Readonly<Record<string, FeatureType>> | undefined;
  /** Weight of every column in column sampling. */
  featureWeights?: ArrayLike<number> | undefined;
  /** Kind of importance that `featureImportances` reports. Default `gain`, for linear models `weight`. */
  importanceType?: ImportanceType | undefined;
  /** Loss function to use in place of `objective`. */
  customObjective?: CustomObjective | undefined;
  /** Additional metrics by name. */
  customMetrics?: Readonly<Record<string, CustomMetric>> | undefined;
  /** Hooks into the training loop. */
  callbacks?: readonly Callback[] | undefined;
}

/** One evaluation set. Its scores appear as `validation_0`, `validation_1` and so on. */
export interface EvalSet<Y> {
  /** Rows. */
  readonly x: MatrixInput;
  /** Labels. */
  readonly y: Y;
  /** Weight of every row. */
  readonly sampleWeight?: ArrayLike<number> | undefined;
  /** Margin to start from. */
  readonly baseMargin?: LabelInput | undefined;
}

/** Options of `fit`. */
export interface FitOptions<Y> {
  /** Weight of every row. */
  sampleWeight?: ArrayLike<number> | undefined;
  /** Margin to start from. */
  baseMargin?: LabelInput | undefined;
  /** Data sets to evaluate after every round. Named columns are matched with those of the training data. */
  evalSet?: readonly EvalSet<Y>[] | undefined;
  /** Prints the scores of every round, or of every n-th round. Default `false`. */
  verbose?: boolean | number | undefined;
  /** Model to continue from. */
  xgbModel?: Booster | XGBModel<any> | ModelInput | undefined;
}

/** Options of `predict`. */
export interface EstimatorPredictOptions {
  /** Margins to start from. A {@link DMatrix} has its own. */
  baseMargin?: LabelInput | undefined;
  /**
   * Rounds to predict with. Default `best`: up to the best round after early stopping, else all. Models with the
   * booster `gblinear` always predict with the weights of their last round.
   */
  iterationRange?: IterationRange | 'best' | undefined;
}

/** Options of the SHAP values of an estimator. */
export interface EstimatorContributionOptions extends EstimatorPredictOptions, Pick<ContributionOptions, 'approximate'> {}

/** Options for predicting class labels. */
export interface ClassifierPredictOptions extends EstimatorPredictOptions {
  /**
   * For two classes, choose the second when its probability is strictly above this value in [0, 1].
   * Omit to follow XGBoost, which compares the raw margin to 0.5 for `binary:logitraw`.
   */
  threshold?: number | undefined;
}

type Shared = Pick<EvalSet<unknown>, 'x' | 'sampleWeight' | 'baseMargin'> & Pick<MetaInfo, 'group' | 'qid'>;
/** Options of `fit` for all estimators. */
type AnyFitOptions<Y> = Omit<FitOptions<Y>, 'evalSet'> &
  Pick<MetaInfo, 'group' | 'qid'> & { evalSet?: readonly (EvalSet<Y> & Pick<MetaInfo, 'group' | 'qid'>)[] | undefined };

const OWN_KINDS: Readonly<Record<Exclude<keyof EstimatorParams, keyof Params>, Kind>> = {
  nEstimators: true,
  earlyStoppingRounds: true,
  maximize: 'boolean',
  missing: 'number',
  unknownCategories: true,
  featureNames: true,
  featureTypes: true,
  featureWeights: true,
  importanceType: true,
  customObjective: 'function',
  customMetrics: 'object',
  callbacks: true,
};
export const ESTIMATOR_ONLY = Object.keys(OWN_KINDS) as readonly (keyof typeof OWN_KINDS)[];

const FIT_OPTION = 'It is an option of `fit`.';
/** Where to find what others expect among the parameters. */
const ELSEWHERE: Readonly<Record<string, string>> = {
  numBoostRound: 'Estimators call it `nEstimators`.',
  evals: 'Estimators take an `evalSet` in the options of `fit`.',
  verboseEval: 'Estimators have the option `verbose` of `fit`.',
  evalSet: FIT_OPTION,
  verbose: FIT_OPTION,
  xgbModel: FIT_OPTION,
  sampleWeight: FIT_OPTION,
  baseMargin: FIT_OPTION,
  group: FIT_OPTION,
  qid: FIT_OPTION,
  enableCategorical: NOT_NEEDED,
};

const FIT_OPTIONS: Readonly<Record<keyof FitOptions<unknown> | 'group' | 'qid', Kind>> = {
  sampleWeight: true,
  baseMargin: true,
  evalSet: true,
  verbose: true,
  xgbModel: true,
  group: true,
  qid: true,
};

const EVAL_OPTIONS: Readonly<Record<keyof EvalSet<unknown> | 'group' | 'qid', Kind>> = {
  x: true,
  y: true,
  sampleWeight: true,
  baseMargin: true,
  group: true,
  qid: true,
};

const PREDICT_OPTIONS: Readonly<Record<keyof EstimatorPredictOptions, Kind>> = { baseMargin: true, iterationRange: true };
const CLASS_PREDICT_OPTIONS: Readonly<Record<keyof ClassifierPredictOptions, Kind>> = { ...PREDICT_OPTIONS, threshold: 'number' };
const CONTRIBUTION_OPTIONS: Readonly<Record<keyof EstimatorContributionOptions, Kind>> = { ...PREDICT_OPTIONS, approximate: 'boolean' };
/** Everything that the constructor takes. */
const CONSTRUCTOR: readonly string[] = [...ESTIMATOR_ONLY, ...PARAMETER_NAMES];

const TYPE_ATTRIBUTE = 'scikit_learn';
const CLASSES_ATTRIBUTE = 'classes';

/** Common part of all estimators. `Y` is the type of the labels. */
export abstract class XGBModel<Y> {
  /** Parameters of the estimator. {@link XGBModel.setParams} changes them. */
  readonly params: Readonly<EstimatorParams>;
  /** Kind of estimator, stored in saved models. */
  protected abstract readonly kind: 'regressor' | 'classifier' | 'ranker';
  #model: Booster | null = null;
  #scores: EvalHistory | null = null;

  protected constructor(params: EstimatorParams) {
    const complete = this.complete(checkObject(params, ESTIMATOR_ONLY));
    this.checkParams(complete);
    this.params = Object.freeze(complete);
  }

  /** @internal Objective without another one. */
  protected abstract get usualObjective(): ObjectiveName;

  /** Parameters without `null`, which stands for the default. */
  private complete(params: EstimatorParams): EstimatorParams {
    const out = withoutNulls(params);
    out.objective ??= this.usualObjective;
    return out;
  }

  /** @internal */
  protected replaceParams(params: EstimatorParams): void {
    (this as { params: Readonly<EstimatorParams> }).params = Object.freeze(params);
  }

  /** @internal Finds mistakes before the training starts. */
  protected checkParams(params: EstimatorParams): void {
    checkNames(params, ESTIMATOR_ONLY, ELSEWHERE);
    for (const name of ESTIMATOR_ONLY) checkKind(name, params[name], OWN_KINDS[name]);
    checkCallbacks(params.callbacks ?? []);
    checkCount('nEstimators', params.nEstimators);
    checkCount('earlyStoppingRounds', params.earlyStoppingRounds);
    const { objective, numClass, ...rest } = modelParams(params);
    const task = typeof objective === 'string' && objective.startsWith('multi:') ? { objective, numClass: numClass ?? 2 } : { objective, numClass };
    new Booster({ ...rest, ...task, validateParameters: false });
  }

  /** The trained model. */
  get booster(): Booster {
    if (this.#model === null) throw notFitted();
    return this.#model;
  }

  /** True after `fit` or loading a model. */
  get isFitted(): boolean {
    return this.#model !== null;
  }

  /** Changes parameters. A trained model takes new values over too. `undefined` is the default for the next training. */
  setParams(params: EstimatorParams): this {
    params = checkNames(params, ESTIMATOR_ONLY, ELSEWHERE);
    const merged = this.complete(mergeParams(this.params, params));
    this.checkParams(merged);
    if (this.#model !== null) takeOver(this.#model, params, merged);
    this.replaceParams(merged);
    return this;
  }

  /** @internal Reads a data set. Named columns are those of `like`, the training data or the model. */
  protected matrix(d: Shared, label: LabelInput, like: Pick<DMatrix, 'featureNames' | 'featureTypes'> | null): DMatrix {
    if ((d.x as unknown) instanceof DMatrix) throw invalidData('`fit` and `evalSet` take the rows themselves. A `DMatrix` goes to `train`.');
    const { missing, unknownCategories, featureWeights, featureNames, featureTypes } = this.params;
    const names = like !== null && isNamed(d.x) ? like.featureNames : null;
    return new DMatrix(d.x, {
      label,
      weight: d.sampleWeight,
      baseMargin: d.baseMargin,
      group: d.group,
      qid: d.qid,
      missing,
      unknownCategories,
      featureWeights,
      featureNames: names ?? featureNames,
      featureTypes: names === null ? featureTypes : like!.featureTypes,
    });
  }

  /** @internal Plain copy of the options of `fit`. */
  protected fitOptions(method: 'fit' | 'fitAsync', options: AnyFitOptions<Y>): AnyFitOptions<Y> {
    const out: AnyFitOptions<Y> = checkOptions<object>(method, options, method === 'fit' ? FIT_OPTIONS : { ...FIT_OPTIONS, signal: true }, CONSTRUCTOR);
    checkPeriod('verbose', out.verbose);
    if (out.evalSet === undefined) return out;
    if (!Array.isArray(out.evalSet)) throw invalidParam('`evalSet` is an array of data sets of the form `{ x, y }`.');
    out.evalSet = out.evalSet.map((e, i) => {
      if ((e?.x ?? null) === null || (e.y ?? null) === null) throw invalidData(`Entry ${i} of \`evalSet\` needs the form \`{ x, y }\`.`);
      return checkOptions<object>('evalSet', e, EVAL_OPTIONS) as typeof e;
    });
    return out;
  }

  /** @internal Trains with one step per round. The estimator changes after the last one. */
  protected *rounds(
    params: Params,
    x: MatrixInput,
    y: Y,
    encode: (y: Y) => LabelInput,
    options: AnyFitOptions<Y>,
    notes: Readonly<Record<string, string>> = this.notes(),
  ): Generator<void, void> {
    const data: Shared = { ...options, x };
    const { params: settings } = this;
    if (settings.earlyStoppingRounds && !options.evalSet?.length) {
      throw invalidParam('`earlyStoppingRounds` needs an `evalSet` in the options of `fit` to watch.');
    }
    const dtrain = this.matrix(data, encode(y), null);
    const evals: Record<string, DMatrix> = {};
    options.evalSet?.forEach((e, i) => {
      const same =
        e.x === data.x && e.y === y && e.sampleWeight === data.sampleWeight && e.baseMargin === data.baseMargin && e.group === data.group && e.qid === data.qid;
      evals[`validation_${i}`] = same ? dtrain : this.matrix(e, encode(e.y), dtrain);
    });
    const start = options.xgbModel;
    const { booster, history } = yield* trainRounds(params, dtrain, {
      numBoostRound: settings.nEstimators ?? 100,
      evals,
      earlyStoppingRounds: settings.earlyStoppingRounds,
      maximize: settings.maximize,
      customObjective: settings.customObjective,
      customMetrics: settings.customMetrics,
      // Models saved in the middle of the training have the notes too.
      callbacks: [{ beforeTraining: ({ booster: b }) => addNotes(b, notes) }, ...(settings.callbacks ?? [])],
      verboseEval: options.verbose,
      xgbModel: start instanceof XGBModel ? start.booster : start,
    });
    booster.attributes.delete(TYPE_ATTRIBUTE);
    // Those of a model to continue from.
    if (notes[CLASSES_ATTRIBUTE] === undefined) booster.attributes.delete(CLASSES_ATTRIBUTE);
    this.#model = booster;
    this.#scores = Object.keys(history).length === 0 ? null : history;
  }

  /** @internal */
  protected predictOptions(x: MatrixInput | DMatrix, o: EstimatorPredictOptions, method = 'predict'): PredictOptions {
    const { baseMargin, iterationRange } = checkOptions(method, o, PREDICT_OPTIONS, CONSTRUCTOR);
    const { missing, unknownCategories } = this.params;
    // Linear models only have the weights of their last round.
    const range = iterationRange ?? (this.booster.type === 'gblinear' ? undefined : 'best');
    return { iterationRange: range, baseMargin, ...(x instanceof DMatrix ? {} : { missing, unknownCategories }) };
  }

  /**
   * SHAP values: how much every feature adds to the margin of a row. The last column is the
   * expectation, and every row sums to {@link XGBModel.predictMargin}. After early stopping both use the
   * best round.
   */
  predictContributions(x: MatrixInput | DMatrix, options: EstimatorContributionOptions = {}): Prediction {
    const { approximate, ...others } = checkOptions('predictContributions', options, CONTRIBUTION_OPTIONS, CONSTRUCTOR);
    return this.booster.predictContributions(x, { ...this.predictOptions(x, others), approximate });
  }

  /** SHAP interaction values, one matrix of features by features per row. */
  predictInteractions(x: MatrixInput | DMatrix, options: EstimatorPredictOptions = {}): Prediction {
    return this.booster.predictInteractions(x, this.predictOptions(x, options, 'predictInteractions'));
  }

  /** Raw margins before the transformation of the objective. */
  predictMargin(x: MatrixInput | DMatrix, options: EstimatorPredictOptions = {}): Prediction {
    return this.booster.predict(x, { ...this.predictOptions(x, options, 'predictMargin'), outputMargin: true });
  }

  /** Index of the leaf every row reaches in every tree. */
  apply(x: MatrixInput | DMatrix, options: EstimatorPredictOptions = {}): Prediction {
    return this.booster.predictLeaf(x, this.predictOptions(x, options, 'apply'));
  }

  /** Scores of the evaluation sets by data set and metric. */
  get evalsResult(): EvalHistory {
    if (this.#scores === null) throw new XGBoostError('ERR_NOT_FITTED', 'Scores need an `evalSet` in the options of `fit`.');
    return this.#scores;
  }

  /** Number of features. */
  get numFeatures(): number {
    return this.booster.numFeatures;
  }

  /** Feature names or `null`. */
  get featureNames(): string[] | null {
    return this.booster.featureNames;
  }

  /** Categories the model knows, see {@link Booster.categories}. */
  get categories(): Booster['categories'] {
    return this.booster.categories;
  }

  /** Round with the best score, defined after early stopping. */
  get bestIteration(): number | undefined {
    return this.booster.bestIteration;
  }

  /** Best score, defined after early stopping. */
  get bestScore(): number | undefined {
    return this.booster.bestScore;
  }

  /** Share of every feature in the total importance, one entry per column. */
  get featureImportances(): Float32Array {
    const { booster } = this;
    const scores = booster.featureImportance(this.params.importanceType);
    const names = booster.featureNames ?? Array.from({ length: booster.numFeatures }, (_, i) => `f${i}`);
    const all = Float32Array.from(names, (n) => own(scores, n) ?? 0);
    const total = pairwiseSum(all);
    return total === 0 ? all : all.map((v) => v / total);
  }

  /** Weights and bias of a `gblinear` model, see {@link Booster.coefficients}. */
  get coefficients(): LinearCoefficients {
    return this.booster.coefficients;
  }

  /** Intercept of every output, for `gblinear` models the bias of {@link XGBModel.coefficients}. */
  get intercept(): number[] {
    const { booster } = this;
    return booster.type === 'gblinear' ? Array.from(booster.coefficients.bias) : booster.intercept;
  }

  /** @internal Notes that estimators add to saved models. */
  protected notes(): Record<string, string> {
    return { [TYPE_ATTRIBUTE]: `{"_estimator_type": "${this.kind}"}` };
  }

  /** Saves the model: UBJSON bytes by default, or JSON text. The estimators of Python read it too, since XGBoost 3.1. */
  save(format?: 'ubj'): Bytes;
  save(format: 'json'): string;
  save(format: 'ubj' | 'json'): Bytes | string;
  save(format: 'ubj' | 'json' = 'ubj'): Bytes | string {
    const { booster } = this;
    addNotes(booster, this.notes());
    try {
      return booster.save(format);
    } finally {
      booster.attributes.delete(TYPE_ATTRIBUTE);
    }
  }

  /** @internal Takes over a saved model. `params` is a plain copy. */
  protected restore(model: ModelInput, params: EstimatorParams): void {
    const booster = Booster.load(model, modelParams(withoutNulls(params)));
    const { attributes } = booster;
    const type = attributes.get(TYPE_ATTRIBUTE);
    if (type !== undefined) {
      const kind = (readNote(TYPE_ATTRIBUTE, type) as { _estimator_type?: string } | null)?._estimator_type;
      if (kind !== undefined && kind !== this.kind) throw new XGBoostError('ERR_INVALID_MODEL', `The model belongs to a ${kind}, not to a ${this.kind}.`);
    }
    attributes.delete(TYPE_ATTRIBUTE);
    this.#model = booster;
    this.#scores = null;
    this.replaceParams({ ...this.params, objective: booster.objective });
  }
}

function addNotes(booster: Booster, notes: Readonly<Record<string, string>>): void {
  for (const [k, v] of Object.entries(notes)) booster.attributes.set(k, v);
}

function readNote(name: string, text: string): unknown {
  try {
    return JSON.parse(text);
  } catch {
    throw invalidModel(`The attribute "${name}" of the model is no valid JSON.`);
  }
}

function notFitted(): XGBoostError {
  return new XGBoostError('ERR_NOT_FITTED', 'The estimator has no model yet. Call `fit` or load a model first.');
}

function needLabels(y: unknown): void {
  if (typeof y !== 'object' || y === null) throw invalidData('`score` compares the predictions with labels, its second argument.');
}

/** Checks the sizes and returns the weight of every row. */
function scoreWeights(rows: number, labels: number, weights: ArrayLike<number> | null | undefined): Float64Array {
  if (rows === 0) throw invalidData('`score` needs at least one row.');
  if (labels !== rows) throw invalidData(`\`score\` needs one label for each of the ${rows} rows, received ${labels}.`);
  if (weights === undefined || weights === null) return new Float64Array(rows).fill(1);
  requireList('`sampleWeight`', weights);
  if (weights.length !== rows) throw invalidData(`\`sampleWeight\` needs one entry for each of the ${rows} rows, received ${weights.length}.`);
  const out = Float64Array.from(weights, (w: unknown) => {
    const v = typeof w === 'bigint' || typeof w === 'boolean' ? Number(w) : w;
    if (typeof v !== 'number' || !Number.isFinite(v) || v < 0) throw invalidData(`\`sampleWeight\` holds numbers of at least 0, received ${show(w)}.`);
    return v;
  });
  const largest = out.reduce((a, b) => Math.max(a, b), 0);
  if (largest === 0) throw invalidData('`sampleWeight` needs a weight above 0.');
  // Only ratios matter. A power of two keeps every digit and brings the largest weight close to 1, so no sum overflows.
  let scale = 1;
  while (largest * scale > 1) scale /= 2;
  while (largest * scale < 0.5 && scale < 1e300) scale *= 2;
  return out.map((w) => w * scale);
}

/** Gives a trained model the new ones among all parameters. */
function takeOver(model: Booster, params: EstimatorParams, all: EstimatorParams): void {
  // Another objective may use parameters that were without effect so far. The number of classes is that of the training.
  const changes = (params.objective ?? null) !== null;
  try {
    model.setParams(modelParams(changes ? { ...all, numClass: params.numClass } : params));
  } catch (e) {
    if (!changes || !(e instanceof XGBoostError)) throw e;
    throw new XGBoostError(e.code, `${e.message} The trained model cannot change its objective this way, a new estimator may.`, { cause: e });
  }
}

/** Leaves out what only the estimator understands. */
function modelParams(params: EstimatorParams): Params {
  const out: EstimatorParams = { ...params };
  for (const name of ESTIMATOR_ONLY) delete out[name];
  return out;
}

/** Labels of regression: one value per row, or rows of values for several targets. */
export type RegressionLabels = Exclude<LabelInput, ArrayLike<number | bigint | boolean>> | ArrayLike<number | bigint>;

/**
 * Regression.
 *
 * @example
 * ```ts
 * const model = new XGBRegressor({ nEstimators: 200, maxDepth: 4 });
 * model.fit(x, y, { evalSet: [{ x: xTest, y: yTest }] });
 * model.predict(xTest);
 * ```
 */
export class XGBRegressor extends XGBModel<RegressionLabels> {
  protected readonly kind = 'regressor';

  constructor(params: EstimatorParams = {}) {
    super(params);
  }

  /** @internal */
  protected get usualObjective(): ObjectiveName {
    return 'reg:squarederror';
  }

  /**
   * Reads a model in JSON or UBJSON form, from Python as well. Model files hold no options for reading data,
   * so give `missing` again when the training had it.
   */
  static load(model: ModelInput, params: EstimatorParams = {}): XGBRegressor {
    const given = checkObject(params, ESTIMATOR_ONLY);
    const out = new XGBRegressor(given);
    out.restore(model, given);
    return out;
  }

  /** Trains on rows `x` with targets `y`. */
  fit(x: MatrixInput, y: RegressionLabels, options: FitOptions<RegressionLabels> = {}): this {
    runAll(this.#fit('fit', x, y, options));
    return this;
  }

  /**
   * Trains like {@link XGBRegressor.fit} and lets the event loop run between rounds. Until it is done, or when
   * an `AbortSignal` stops it, the estimator keeps the model it had.
   */
  async fitAsync(x: MatrixInput, y: RegressionLabels, options: FitOptions<RegressionLabels> & AsyncOptions = {}): Promise<this> {
    await runCooperatively(this.#fit('fitAsync', x, y, options), options?.signal);
    return this;
  }

  #fit(method: 'fit' | 'fitAsync', x: MatrixInput, y: RegressionLabels, options: FitOptions<RegressionLabels>): Generator<void, void> {
    return this.rounds(modelParams(this.params), x, y, (v) => v, this.fitOptions(method, options));
  }

  /** Predicts every row. */
  predict(x: MatrixInput | DMatrix, options: EstimatorPredictOptions = {}): Prediction {
    return this.booster.predict(x, this.predictOptions(x, options));
  }

  /** Coefficient of determination R², averaged over the targets. */
  score(x: MatrixInput | DMatrix, y: RegressionLabels, sampleWeight?: ArrayLike<number>): number {
    needLabels(y);
    const p = this.predict(x);
    const n = p.shape[0]!;
    const label = new DMatrix({ data: [], shape: [n, 0] }, { label: y });
    const values = label.label!;
    const k = label.numTargets;
    const weights = scoreWeights(n, n, sampleWeight);
    if (p.length !== values.length) {
      throw invalidData(`\`score\` compares one prediction with every label. The model predicts ${p.length / n} values per row, the labels have ${k}.`);
    }
    // Center on a row with positive weight. For constant targets every deviation
    // is then exactly zero, even when decimal weights do not sum exactly.
    const anchor = weights.reduce((best, w, i) => w > weights[best]! ? i : best, 0);
    const w = weights.reduce((sum, v) => sum + v, 0);
    let total = 0;
    for (let t = 0; t < k; ++t) {
      const origin = values[anchor * k + t]!;
      let mean = 0;
      for (let i = 0; i < n; ++i) mean += weights[i]! * (values[i * k + t]! - origin);
      mean = origin + mean / w;
      let residual = 0;
      let spread = 0;
      for (let i = 0; i < n; ++i) {
        residual += weights[i]! * (values[i * k + t]! - p[i * k + t]!) ** 2;
        spread += weights[i]! * (values[i * k + t]! - mean) ** 2;
      }
      total += spread === 0 ? (residual === 0 ? 1 : 0) : 1 - residual / spread;
    }
    return total / k;
  }
}

/** Parameters of {@link XGBClassifier}. */
export interface ClassifierParams extends Omit<EstimatorParams, 'objective'> {
  /** Objective for classes. Default `binary:logistic`, or `multi:softprob` for more than two classes. */
  objective?: Extract<ObjectiveName, `binary:${string}` | `multi:${string}` | 'reg:logistic'> | undefined;
}

/** Parameters of {@link XGBClassifier.load}. */
export interface ClassifierLoadParams<L extends ClassLabel> extends ClassifierParams {
  /** Names of the classes in the order of the outputs, for models that only number them. */
  classes?: readonly L[] | undefined;
}

const forClasses = (objective: string): boolean => /^(binary:|multi:|reg:logistic$)/.test(objective);

/** Label of a class. */
export type ClassLabel = number | string | boolean;

/**
 * Classification with two or more classes. Labels can be numbers, strings or booleans, and
 * `predict` returns them in the same form.
 *
 * @example
 * ```ts
 * const model = new XGBClassifier<string>({ nEstimators: 50 });
 * model.fit(x, ['setosa', 'virginica', ...]);
 * model.predict(xNew); // ['setosa', ...]
 * model.predictProba(xNew).row(0); // one probability per entry of model.classes
 * ```
 */
export class XGBClassifier<L extends ClassLabel = number> extends XGBModel<ArrayLike<L>> {
  protected readonly kind = 'classifier';
  #labels: readonly L[] = [];
  /** Objective asked for, and the one the latest `fit` used for its number of classes. */
  #asked: ObjectiveName | undefined;
  #used: ObjectiveName | undefined;

  constructor(params: ClassifierParams = {}) {
    super(params);
  }

  /** @internal */
  protected get usualObjective(): ObjectiveName {
    return 'binary:logistic';
  }

  /** @internal */
  protected override checkParams(params: EstimatorParams): void {
    const { objective } = params;
    checkKind('objective', objective, 'string');
    if (objective !== undefined && !forClasses(objective)) {
      throw invalidParam(`\`${objective}\` is no objective for classes. \`XGBClassifier\` works with \`binary:*\` and \`multi:*\`.`);
    }
    super.checkParams(params);
    if ((params.numTarget ?? 1) > 1) {
      throw invalidParam('`XGBClassifier` takes one label per row. Use `train` for a `numTarget` above 1.');
    }
  }

  /** Changes parameters. A trained model takes new values over too. `undefined` is the default for the next training. */
  override setParams(params: ClassifierParams): this {
    if (this.isFitted) {
      checkClassCount(this.booster, params?.numClass);
      const objective = params?.objective;
      if (typeof objective === 'string' && objective.startsWith('multi:') !== this.booster.objective.startsWith('multi:')) {
        throw invalidParam('The trained model cannot change its objective this way, a new estimator may. Binary and multiclass models have different output shapes.');
      }
    }
    super.setParams(params);
    if (params.objective !== undefined) this.#used = undefined;
    return this;
  }

  /**
   * Reads a model in JSON or UBJSON form, from Python as well. Models of this package know the labels of their
   * classes, all others number them. Give such classes their names with `classes`. Model files hold no options
   * for reading data, so give `missing` again when the training had it.
   *
   * @example
   * ```ts
   * const model = XGBClassifier.load(readFileSync('from_python.ubj'), { classes: ['no', 'yes'] });
   * model.predict(rows); // ['yes', …]
   * ```
   */
  static load<L extends ClassLabel = number>(model: ModelInput, params: ClassifierLoadParams<L> = {}): XGBClassifier<L> {
    const { classes, ...settings } = withoutNulls(checkObject(params, [...ESTIMATOR_ONLY, 'classes']));
    const out = new XGBClassifier<L>(settings);
    // The file defines its output dimensions. Applying overrides here could
    // turn independent binary targets into a single classification problem.
    const { numClass, numTarget: _numTarget, ...rest } = settings;
    out.restore(model, rest);
    const { booster } = out;
    checkClassCount(booster, numClass);
    out.#labels = Object.freeze(classes === undefined ? savedClasses<L>(booster) : givenClasses(booster, classes));
    booster.attributes.delete(CLASSES_ATTRIBUTE);
    addNotes(booster, classNote(out.#labels));
    return out;
  }

  /** Labels of the classes, in the order of the columns of {@link XGBClassifier.predictProba}. */
  get classes(): readonly L[] {
    if (this.#labels.length === 0) throw notFitted();
    return this.#labels;
  }

  /** Trains on rows `x` with one class label each. A model to continue from keeps its classes. */
  fit(x: MatrixInput, y: ArrayLike<L>, options: FitOptions<ArrayLike<L>> = {}): this {
    runAll(this.#fit('fit', x, y, options));
    return this;
  }

  /**
   * Trains like {@link XGBClassifier.fit} and lets the event loop run between rounds. Until it is done, or when
   * an `AbortSignal` stops it, the estimator keeps the model it had.
   *
   * @example
   * ```ts
   * await model.fitAsync(x, y, { signal: AbortSignal.timeout(60_000) });
   * ```
   */
  async fitAsync(x: MatrixInput, y: ArrayLike<L>, options: FitOptions<ArrayLike<L>> & AsyncOptions = {}): Promise<this> {
    await runCooperatively(this.#fit('fitAsync', x, y, options), options?.signal);
    return this;
  }

  *#fit(method: 'fit' | 'fitAsync', x: MatrixInput, y: ArrayLike<L>, options: FitOptions<ArrayLike<L>>): Generator<void, void> {
    const o = this.fitOptions(method, options);
    const start = o.xgbModel === undefined ? null : startingPoint(o.xgbModel);
    const found = distinctLabels(y);
    if (start === null && found.length === 1) {
      throw invalidData(`Classification needs at least two classes, every label is ${show(found[0])}.`);
    }
    const labels = start === null ? found : (start.labels as readonly L[]);
    const code = new Map(labels.map((l, i) => [l, i]));
    const encode = (v: ArrayLike<L>): number[] =>
      Array.from(v, (l) => {
        const c = code.get(l);
        if (c !== undefined) return c;
        const label = show(l);
        if (start === null) throw invalidData(`The class ${label} is absent from the training labels.`);
        const known = labels.map(show).join(', ');
        throw invalidData(`The model to continue from has the classes ${known}, the label ${label} is none of them.`);
      });
    const params = modelParams(this.params);
    const initialObjective = this.params.objective;
    const asked = params.objective === this.#used ? this.#asked : params.objective;
    params.objective = asked;
    if (asked !== 'multi:softmax' && (labels.length > 2 || (start !== null && start.booster.numClasses > 1))) params.objective = 'multi:softprob';
    // The fitted vocabulary fixes the output width, including a two-class softmax.
    if (params.objective?.startsWith('multi:')) params.numClass = labels.length;
    else delete params.numClass;
    if (start !== null) o.xgbModel = start.booster;
    yield* this.rounds(params, x, y, encode, o, this.notes(labels));
    this.#labels = Object.freeze(labels);
    if (this.params.customObjective === undefined && this.params.objective === initialObjective) {
      const fitted = { ...this.params, objective: params.objective };
      if (fitted.numClass !== undefined) fitted.numClass = this.booster.numClasses;
      this.replaceParams(fitted);
      this.#asked = asked;
      this.#used = params.objective;
    }
  }

  /** Class of every row, optionally with a probability threshold for two classes. */
  predict(x: MatrixInput | DMatrix, options: ClassifierPredictOptions = {}): L[] {
    if (options && typeof options === 'object' && 'threshold' in options) {
      const { threshold, ...rest } = checkOptions('predict', options, CLASS_PREDICT_OPTIONS, CONSTRUCTOR);
      if (threshold !== undefined) {
        if (!(threshold >= 0 && threshold <= 1)) throw invalidParam(`\`threshold\` is a probability in [0, 1], received ${show(threshold)}.`);
        const labels = this.classes;
        if (labels.length !== 2) throw invalidParam('`threshold` requires a classifier with two classes.');
        const p = this.predictProba(x, rest);
        return Array.from({ length: p.shape[0]! }, (_, i) => labels[p[2 * i + 1]! > threshold ? 1 : 0]!);
      }
      options = rest;
    }
    const p = this.booster.predict(x, this.predictOptions(x, options));
    const labels = this.#labels;
    if (p.shape.length > 1) {
      const k = p.shape[1]!;
      const out = new Array<L>(p.shape[0]!);
      for (let i = 0, at = 0; i < out.length; ++i, at += k) {
        let best = 0;
        for (let c = 1; c < k; ++c) if (p[at + c]! > p[at + best]!) best = c;
        out[i] = labels[best]!;
      }
      return out;
    }
    if (this.booster.objective === 'multi:softmax') return Array.from(p, (v) => labels[v]!);
    return Array.from(p, (v) => labels[v > 0.5 ? 1 : 0]!);
  }

  /** Probability of every class, one row per input row and one column per entry of `classes`. */
  predictProba(x: MatrixInput | DMatrix, options: EstimatorPredictOptions = {}): Prediction<number[]> {
    const { booster } = this;
    const o = this.predictOptions(x, options);
    if (booster.objective === 'multi:softmax') return softmax(booster.predict(x, { ...o, outputMargin: true }));
    const p = booster.predict(x, o);
    if (p.shape.length > 1) return p as Prediction<number[]>;
    const out = new Float32Array(2 * p.length);
    const raw = booster.objective === 'binary:logitraw';
    p.forEach((v, i) => {
      const one = raw ? Math.fround(1 / (1 + exp(-v))) : v;
      out[2 * i] = 1 - one;
      out[2 * i + 1] = one;
    });
    return new Prediction(out, [p.length, 2]);
  }

  /** Share of rows whose predicted class is right. */
  score(x: MatrixInput | DMatrix, y: ArrayLike<L>, sampleWeight?: ArrayLike<number>, options: ClassifierPredictOptions = {}): number {
    needLabels(y);
    const predicted = this.predict(x, options);
    const weights = scoreWeights(predicted.length, y.length, sampleWeight);
    const kind = typeof this.classes[0];
    let right = 0;
    let total = 0;
    predicted.forEach((l, i) => {
      const actual = y[i];
      if (typeof actual !== kind) throw invalidData(`The classes of the model are of type ${kind}, received the label ${show(actual)}.`);
      if (typeof actual === 'number' && !Number.isInteger(actual)) throw invalidData(`Class labels must be whole numbers, received ${show(actual)}.`);
      const w = weights[i]!;
      total += w;
      if (l === actual) right += w;
    });
    return right / total;
  }

  /** @internal */
  protected override notes(labels: readonly L[] = this.#labels): Record<string, string> {
    return { ...super.notes(), ...classNote(labels) };
  }
}

/** Note about the labels of the classes, unless they are plain numbers. It stays with the model. */
const classNote = (labels: readonly ClassLabel[]): Record<string, string> =>
  labels.every((l, i) => l === i) ? {} : { [CLASSES_ATTRIBUTE]: JSON.stringify(labels) };

function checkClassCount(booster: Booster, numClass: number | undefined): void {
  if (numClass != null && numClass !== booster.numClasses) {
    throw invalidParam(`A fitted classifier cannot change \`numClass\` from ${booster.numClasses} to ${show(numClass)}.`);
  }
}

function countClasses(booster: Booster): number {
  const { objective, numClasses, numOutputs } = booster;
  if (!forClasses(objective)) throw invalidModel(`The model has the objective \`${objective}\`, which knows no classes.`);
  if (objective.startsWith('multi:')) {
    if (numClasses < 2 || numClasses !== numOutputs) throw invalidModel('A multiclass classifier needs one output per class and at least two classes.');
    return numClasses;
  }
  if (numOutputs !== 1) {
    throw invalidModel('`XGBClassifier` expects one label per row. Use `Booster.load` to predict several independent targets.');
  }
  return 2;
}

function givenClasses<L extends ClassLabel>(booster: Booster, classes: readonly L[]): L[] {
  const n = countClasses(booster);
  if (!Array.isArray(classes) || classes.length !== n || new Set(classes).size !== n) {
    throw invalidParam(`\`classes\` lists the ${n} different classes of the model, received ${show(classes)}.`);
  }
  checkLabels(classes);
  return classes.slice();
}

/** Classes of a saved model in the order of its outputs. Models of other origin number them. */
function savedClasses<L extends ClassLabel>(booster: Booster): L[] {
  const n = countClasses(booster);
  const note = booster.attributes.get(CLASSES_ATTRIBUTE);
  if (note === undefined) return Array.from({ length: n }, (_, i) => i as L);
  const labels = readNote(CLASSES_ATTRIBUTE, note);
  if (!Array.isArray(labels) || labels.length !== n || new Set(labels).size !== n) {
    throw invalidModel(`The attribute "${CLASSES_ATTRIBUTE}" must list ${n} distinct classes.`);
  }
  try {
    checkLabels(labels);
  } catch (e) {
    throw invalidModel(`Invalid attribute "${CLASSES_ATTRIBUTE}": ${(e as Error).message}`, e);
  }
  return labels as L[];
}

/** Model to continue from with its classes. */
function startingPoint(model: NonNullable<FitOptions<unknown>['xgbModel']>): { booster: Booster; labels: readonly ClassLabel[] } {
  if (model instanceof XGBClassifier) return { booster: model.booster, labels: model.classes };
  const booster = model instanceof XGBModel ? model.booster : model instanceof Booster ? model : Booster.load(model);
  return { booster, labels: savedClasses(booster) };
}

const SINGLE_LABEL = 'The classifier takes one label per row. For several labels per row use `train` with `binary:logistic`.';

function checkLabels(labels: readonly unknown[]): void {
  const kinds = [...new Set(Array.from(labels, (l) => typeof l))];
  if (kinds.length > 1) throw invalidData(`Class labels are all numbers, all strings or all booleans, received ${kinds.join(' and ')}.`);
  const kind = typeof labels[0];
  if (kind === 'object') throw invalidData(SINGLE_LABEL);
  if (kind !== 'string' && kind !== 'number' && kind !== 'boolean') {
    throw invalidData(`Class labels are numbers, strings or booleans, received ${kind}.`);
  }
  const broken = labels.find((l) => typeof l === 'number' && !Number.isInteger(l));
  if (broken !== undefined) {
    throw invalidData(`Numbers that stand for classes are whole, received ${broken}. \`XGBRegressor\` predicts continuous values.`);
  }
}

function distinctLabels<L extends ClassLabel>(y: ArrayLike<L>): L[] {
  if (typeof y !== 'object' || y === null || typeof y.length !== 'number') throw invalidData(SINGLE_LABEL);
  const labels = [...new Set(Array.from(y))];
  if (labels.length === 0) throw invalidData('`y` is empty.');
  checkLabels(labels);
  return labels.sort((a, b) => (typeof a === 'string' ? byCodePoint(a, b as string) : Number(a) - Number(b)));
}

function softmax(margins: Prediction): Prediction<number[]> {
  const out = Float32Array.from(margins);
  const k = margins.shape[1]!;
  for (let at = 0; at < out.length; at += k) {
    const row = out.subarray(at, at + k);
    const top = row.reduce((a, b) => Math.max(a, b), -Infinity);
    let sum = 0;
    for (let i = 0; i < k; ++i) sum += row[i] = exp(row[i]! - top);
    for (let i = 0; i < k; ++i) row[i]! /= sum;
  }
  return new Prediction(out, margins.shape);
}

/** Query groups of a ranking data set, as the query of every row or the number of rows in every group. */
export type QueryInfo =
  | {
      /** Query of every row in ascending order. */
      qid: ArrayLike<number | bigint>;
      group?: undefined;
    }
  | {
      /** Number of rows in every query group. */
      group: ArrayLike<number | bigint>;
      qid?: undefined;
    };

/** Options of {@link XGBRanker.fit}. Sample weights belong to query groups. */
export type RankFitOptions = Omit<FitOptions<ArrayLike<number>>, 'evalSet'> &
  QueryInfo & {
    /** Data sets to evaluate after every round, with their query groups. */
    evalSet?: readonly (EvalSet<ArrayLike<number>> & QueryInfo)[] | undefined;
  };

/** Parameters of {@link XGBRanker}. */
export interface RankerParams extends Omit<EstimatorParams, 'objective' | 'customObjective'> {
  /** Ranking objective. Default `rank:ndcg`. */
  objective?: Extract<ObjectiveName, `rank:${string}`> | undefined;
}

/**
 * Learning to rank.
 *
 * @example
 * ```ts
 * const model = new XGBRanker({ objective: 'rank:ndcg', nEstimators: 100 });
 * model.fit(x, relevance, { qid });
 * model.predict(x); // sort the documents of a query by descending score
 * ```
 */
export class XGBRanker extends XGBModel<ArrayLike<number>> {
  protected readonly kind = 'ranker';

  constructor(params: RankerParams = {}) {
    super(params);
  }

  /** @internal */
  protected get usualObjective(): ObjectiveName {
    return 'rank:ndcg';
  }

  /** @internal */
  protected override checkParams(params: EstimatorParams): void {
    if (params.customObjective !== undefined || !String(params.objective).startsWith('rank:')) {
      throw invalidParam('`XGBRanker` works with the objectives `rank:ndcg`, `rank:map` and `rank:pairwise`.');
    }
    super.checkParams(params);
  }

  /** Changes parameters. A trained model takes new values over too. `undefined` is the default for the next training. */
  override setParams(params: RankerParams): this {
    return super.setParams(params);
  }

  /**
   * Reads a model in JSON or UBJSON form, from Python as well. Model files hold no options for reading data,
   * so give `missing` again when the training had it.
   */
  static load(model: ModelInput, params: RankerParams = {}): XGBRanker {
    const given = checkObject(params, ESTIMATOR_ONLY);
    const out = new XGBRanker(given);
    out.restore(model, given);
    return out;
  }

  /** Trains on rows `x` with relevance degrees `y`, grouped by query. */
  fit(x: MatrixInput, y: ArrayLike<number>, options: RankFitOptions): this {
    runAll(this.#fit('fit', x, y, options));
    return this;
  }

  /**
   * Trains like {@link XGBRanker.fit} and lets the event loop run between rounds. Until it is done, or when an
   * `AbortSignal` stops it, the estimator keeps the model it had.
   */
  async fitAsync(x: MatrixInput, y: ArrayLike<number>, options: RankFitOptions & AsyncOptions): Promise<this> {
    await runCooperatively(this.#fit('fitAsync', x, y, options), options?.signal);
    return this;
  }

  #fit(method: 'fit' | 'fitAsync', x: MatrixInput, y: ArrayLike<number>, options: RankFitOptions): Generator<void, void> {
    if (options === undefined) requireQueries(options);
    return this.rounds(modelParams(this.params), x, y, (v) => v, this.fitOptions(method, options));
  }

  /** @internal */
  protected override matrix(d: Shared, label: LabelInput, like: Pick<DMatrix, 'featureNames' | 'featureTypes'> | null): DMatrix {
    requireQueries(d);
    return super.matrix(d, label, like);
  }

  /** Relevance score of every row. Higher scores rank first within their query. */
  predict(x: MatrixInput | DMatrix, options: EstimatorPredictOptions = {}): Prediction<number> {
    return this.booster.predict(x, this.predictOptions(x, options)) as Prediction<number>;
  }

  /** Value of the last metric, by default the one that belongs to the objective. */
  score(x: MatrixInput, y: ArrayLike<number>, queries: QueryInfo): number {
    needLabels(y);
    requireQueries(queries);
    const { group, qid } = queries;
    const data = this.booster.read(x, this.predictOptions(x, {})).set({ label: y, group, qid });
    const best = this.bestIteration;
    const { booster } = this;
    const model = booster.type !== 'gblinear' && best !== undefined && best + 1 < booster.numBoostedRounds ? booster.slice(0, best + 1) : booster;
    return Object.values(model.evaluate(data, this.params.customMetrics)).at(-1)!;
  }
}

function requireQueries(q: Pick<MetaInfo, 'group' | 'qid'> | undefined): void {
  if ((q?.group ?? q?.qid ?? null) === null) {
    throw invalidData('Ranking needs the query of every row. Pass `qid` or `group` for every data set.');
  }
}
