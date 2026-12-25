/** Training loops: `train`, `cv` and their asynchronous variants. */
import { invalidData, invalidParam, show } from '../errors.ts';
import type { MetricName } from '../metric/registry.ts';
import { warn } from '../warnings.ts';
import { Booster, type CustomMetric, type CustomObjective, type ModelInput } from './booster.ts';
import { checkCallbacks, earlyStopping, logEvaluation, type Callback, type EvalHistory, type TrainingContext } from './callbacks.ts';
import { DMatrix } from './dmatrix.ts';
import { kFold, meanAndStd, stratifiedKFold, type Fold } from './folds.ts';
import { checkCount, checkOptions, checkOrdered, checkPeriod, notNamed, own, put, type Kind } from './objects.ts';
import { checkNames, type Params } from './params.ts';

interface LoopOptions {
  /** Number of boosting rounds. Default `10`. */
  numBoostRound?: number | undefined;
  /**
   * Stops once the last metric of the last data set has not improved for this many rounds.
   * {@link earlyStopping} offers more control.
   */
  earlyStoppingRounds?: number | undefined;
  /** Whether larger scores are better, for early stopping. XGBoost's own metrics know this, a metric of your own needs it. */
  maximize?: boolean | undefined;
  /** Loss function to use in place of `objective`. */
  customObjective?: CustomObjective | undefined;
  /** Additional metrics by name, the entries of the object itself. */
  customMetrics?: Readonly<Record<string, CustomMetric>> | undefined;
  /** Hooks into the training loop. */
  callbacks?: readonly Callback[] | undefined;
  /** Prints the scores of every round, or of every n-th round. Default `false`. */
  verboseEval?: boolean | number | undefined;
}

/** Options of {@link train}. */
export interface TrainOptions<Name extends string = string> extends LoopOptions {
  /** Data sets to evaluate after every round, by name. The entries of the object itself count. */
  evals?: Readonly<Record<Name, DMatrix>> | undefined;
  /** Model to continue from. It stays unchanged. */
  xgbModel?: Booster | ModelInput | undefined;
}

/** The part of an `AbortSignal` that training reads. */
export interface StopSignal {
  /** True once the signal was given. */
  readonly aborted: boolean;
  /** What the promise rejects with. */
  readonly reason: unknown;
}

/** Adds cooperative scheduling and cancellation. */
export interface AsyncOptions {
  /** Stops training with the reason of the signal. */
  signal?: StopSignal | undefined;
}

/** Result of {@link train}. */
export interface TrainResult<Name extends string = string> {
  /** The trained model. */
  booster: Booster;
  /** Scores by data set and metric, one entry per round. */
  history: EvalHistory<Name>;
  /** Round with the best score, defined with early stopping. */
  bestIteration: number | undefined;
  /** Best score, defined with early stopping. */
  bestScore: number | undefined;
}

/** Mean and standard deviation over the folds, one entry per round. */
export interface CvScores {
  /** Mean by round. */
  mean: number[];
  /** Population standard deviation by round. */
  std: number[];
}

/** Options of {@link cv}. */
export interface CvOptions extends LoopOptions {
  /** Number of folds. Default `3`. */
  nfold?: number | undefined;
  /** Keeps the share of every class in all folds. Default `false`. */
  stratified?: boolean | undefined;
  /** Folds of your own as row numbers. */
  folds?: readonly Fold[] | undefined;
  /** Metrics to compute, in place of `evalMetric` from the parameters. */
  metrics?: MetricName | readonly MetricName[] | undefined;
  /** Seed of the shuffle. Default `0`. */
  seed?: number | undefined;
  /** Shuffles rows, or query groups, before splitting. Default `true`. */
  shuffle?: boolean | undefined;
  /** Adjusts data and parameters of every fold before training. */
  preprocess?: ((dtrain: DMatrix, dtest: DMatrix, params: Params) => { dtrain: DMatrix; dtest: DMatrix; params: Params }) | undefined;
  /** Prints standard deviations along with `verboseEval`. Default `true`. */
  showStdv?: boolean | undefined;
}

/** Result of {@link cv}. */
export interface CvResult {
  /** Scores on the training part by metric. */
  train: Record<string, CvScores>;
  /** Scores on the held-out part by metric. */
  test: Record<string, CvScores>;
  /** Number of rounds in the result. With early stopping it ends at the best round. */
  numRounds: number;
  /** Round with the best mean score, defined with early stopping. */
  bestIteration: number | undefined;
  /** Best mean score, defined with early stopping. */
  bestScore: number | undefined;
  /** Model of every fold. */
  boosters: Booster[];
}

const LOOP_OPTIONS: Readonly<Record<keyof LoopOptions, Kind>> = {
  numBoostRound: true,
  earlyStoppingRounds: true,
  maximize: 'boolean',
  customObjective: 'function',
  customMetrics: 'object',
  callbacks: true,
  verboseEval: true,
};
const TRAIN_OPTIONS: Readonly<Record<keyof TrainOptions, Kind>> = { ...LOOP_OPTIONS, evals: true, xgbModel: true };
const CV_OPTIONS: Readonly<Record<keyof CvOptions, Kind>> = {
  ...LOOP_OPTIONS,
  nfold: true,
  stratified: 'boolean',
  folds: true,
  metrics: true,
  seed: true,
  shuffle: 'boolean',
  preprocess: 'function',
  showStdv: 'boolean',
};

function setupCallbacks(o: LoopOptions, showStdv: boolean): Callback[] {
  const own = o.callbacks ?? [];
  checkCallbacks(own);
  const out = [...new Set(own)];
  if (o.verboseEval) out.push(logEvaluation({ period: o.verboseEval === true ? 1 : o.verboseEval, showStdv }));
  if (o.earlyStoppingRounds) out.push(earlyStopping({ rounds: o.earlyStoppingRounds, maximize: o.maximize }));
  return out;
}

/** Asks every callback, since each one may keep its own books. */
function anyStops(callbacks: readonly Callback[], hook: 'beforeRound' | 'afterRound', ctx: TrainingContext): boolean {
  let stop = false;
  for (const c of callbacks) if (c[hook]?.(ctx) === true) stop = true;
  return stop;
}

function record(target: Record<string, Record<string, number[]>>, data: string, metric: string, v: number): void {
  const metrics = own(target, data) ?? put(target, data, {});
  (own(metrics, metric) ?? put(metrics, metric, [])).push(v);
}

type MutableContext = { -readonly [K in keyof TrainingContext]: TrainingContext[K] };

function makeContext(boosters: readonly Booster[], isCv: boolean): MutableContext {
  return {
    booster: boosters[0]!,
    boosters,
    isCv,
    round: 0,
    startingRound: boosters[0]!.numBoostedRounds,
    history: {},
    deviations: isCv ? {} : null,
    setParams: (p) => boosters.forEach((b) => b.setParams(p)),
  };
}

function checkLoop(o: LoopOptions): void {
  checkCount('numBoostRound', o.numBoostRound);
  checkCount('earlyStoppingRounds', o.earlyStoppingRounds);
  checkPeriod('verboseEval', o.verboseEval);
  checkOrdered('Custom metrics', Object.keys(o.customMetrics ?? {}));
}

/** @internal Yields after every round. */
export function* trainRounds<Name extends string>(params: Params, dtrain: DMatrix, o: TrainOptions<Name>): Generator<void, TrainResult<Name>> {
  if (!(dtrain instanceof DMatrix)) throw invalidData('`train` needs a `DMatrix`: `train(params, new DMatrix(rows, { label }))`.');
  checkLoop(o);
  const { numBoostRound = 10 } = o;
  const wrong = notNamed(o.evals ?? {});
  if (wrong !== null) throw invalidParam(`\`evals\` is an object with a name for every data set, such as \`{ valid: dvalid }\`, received ${wrong}.`);
  checkOrdered('Data sets in `evals`', Object.keys(o.evals ?? {}));
  const evals = Object.entries<DMatrix>(o.evals ?? ({} as Record<Name, DMatrix>));
  for (const [name, d] of evals) if (!(d instanceof DMatrix)) throw invalidData(`The data set "${name}" in \`evals\` is no \`DMatrix\`.`);
  const callbacks = setupCallbacks(o, false);
  const custom = o.customObjective !== undefined;
  let booster: Booster;
  if (o.xgbModel === undefined) booster = new Booster(params);
  else {
    booster = (o.xgbModel instanceof Booster ? o.xgbModel.copy() : Booster.load(o.xgbModel)).setParams(params);
    // The best round of an earlier training says nothing about the rounds to come.
    booster.bestIteration = undefined;
    booster.bestScore = undefined;
  }

  const history: Record<string, Record<string, number[]>> = {};
  const ctx = makeContext([booster], false);
  ctx.history = history;
  for (const c of callbacks) c.beforeTraining?.(ctx);
  for (let i = 0; i < numBoostRound; ++i) {
    ctx.round = i;
    if (anyStops(callbacks, 'beforeRound', ctx)) break;
    booster.update(dtrain, i, o.customObjective);
    if (evals.length === 0) booster.chooseMetrics();
    for (const [name, d] of evals) {
      for (const [metric, v] of Object.entries(booster.evaluate(d, o.customMetrics, custom))) record(history, name, metric, v);
    }
    if (anyStops(callbacks, 'afterRound', ctx)) break;
    yield;
  }
  if (booster.numBoostedRounds === 0) booster.prepare(dtrain);
  for (const c of callbacks) {
    booster = c.afterTraining?.(ctx) ?? booster;
    ctx.booster = booster;
    ctx.boosters = [booster];
  }
  booster.reset();
  const { bestIteration, bestScore, numBoostedRounds } = booster;
  const best = bestIteration === undefined ? numBoostedRounds : bestIteration + 1;
  if (booster.type === 'gblinear' && best < numBoostedRounds && (params.verbosity ?? 1) > 0) {
    warn(`The best linear model is the one after ${best} of the ${numBoostedRounds} rounds. Models keep the weights of their last round, so train that many for it.`);
  }
  return { booster, history: history as EvalHistory<Name>, bestIteration, bestScore };
}

function makeFolds(data: DMatrix, o: CvOptions): { dtrain: DMatrix; dtest: DMatrix }[] {
  const { nfold = 3, seed = 0, shuffle = true, stratified = false } = o;
  if (!Number.isInteger(seed) || seed < 0 || seed > 4294967295) throw invalidParam(`The \`seed\` of \`cv\` is a whole number from 0 to 4294967295, received ${show(seed)}.`);
  const start = shuffle ? seed : null;
  const { group } = data;
  if (group !== null && stratified && o.folds === undefined) {
    throw invalidData('Stratified folds would take query groups apart. Leave out `stratified`, folds then consist of whole groups.');
  }
  if (o.folds === undefined && group !== null) {
    const { weight } = data;
    const offset = new Uint32Array(group.length + 1);
    group.forEach((n, i) => (offset[i + 1] = offset[i]! + n));
    const pick = (queries: ArrayLike<number>): DMatrix => {
      const q = Array.from(queries);
      const rows = q.flatMap((g) => Array.from({ length: group[g]! }, (_, i) => offset[g]! + i));
      const part = data.slice(rows).set({ group: q.map((g) => group[g]!) });
      return weight === null ? part : part.set({ weight: q.map((g) => weight[g]!) });
    };
    return kFold(group.length, nfold, start, 'query groups').map((f) => ({ dtrain: pick(f.train), dtest: pick(f.test) }));
  }
  let folds = o.folds;
  if (folds === undefined) {
    if (stratified) {
      if (data.label === null || data.numTargets !== 1) throw invalidData('Stratified folds need one label per row.');
      folds = stratifiedKFold(data.label, nfold, start);
    } else folds = kFold(data.numRows, nfold, start);
  }
  if (!Array.isArray(folds) || folds.length === 0 || !folds.every((f) => f?.train?.length > 0 && f.test?.length > 0)) {
    throw invalidData('`folds` is a list of `{ train, test }` with row numbers in each.');
  }
  return folds.map((f) => ({ dtrain: data.slice(f.train), dtest: data.slice(f.test) }));
}

function* cvRounds(params: Params, data: DMatrix, o: CvOptions): Generator<void, CvResult> {
  if (!(data instanceof DMatrix)) throw invalidData('`cv` needs a `DMatrix`: `cv(params, new DMatrix(rows, { label }))`.');
  checkLoop(o);
  const { numBoostRound = 10 } = o;
  const base: Params = checkNames(params);
  const evalMetric = o.metrics ?? base.evalMetric;
  if (evalMetric === undefined) delete base.evalMetric;
  else base.evalMetric = evalMetric;
  const folds = makeFolds(data, o).map((f) => {
    const { dtrain, dtest, params: p } = o.preprocess?.(f.dtrain, f.dtest, { ...base }) ?? { ...f, params: base };
    return { dtrain, dtest, booster: new Booster(p) };
  });
  const callbacks = setupCallbacks(o, o.showStdv ?? true);
  const boosters = folds.map((f) => f.booster);
  const custom = o.customObjective !== undefined;
  const mean: Record<string, Record<string, number[]>> = {};
  const std: Record<string, Record<string, number[]>> = {};
  const ctx = makeContext(boosters, true);
  ctx.history = mean;
  ctx.deviations = std;
  let numRounds = 0;
  for (const c of callbacks) c.beforeTraining?.(ctx);
  for (let i = 0; i < numBoostRound; ++i) {
    ctx.round = i;
    if (anyStops(callbacks, 'beforeRound', ctx)) break;
    for (const f of folds) f.booster.update(f.dtrain, i, o.customObjective);
    for (const part of ['train', 'test'] as const) {
      const scores = folds.map((f) => f.booster.evaluate(part === 'train' ? f.dtrain : f.dtest, o.customMetrics, custom));
      for (const metric of Object.keys(scores[0]!)) {
        const s = meanAndStd(scores.map((r) => r[metric]!));
        record(mean, part, metric, s.mean);
        record(std, part, metric, s.std);
      }
    }
    ++numRounds;
    if (anyStops(callbacks, 'afterRound', ctx)) {
      numRounds = Math.min(numRounds, (ctx.booster.bestIteration ?? Infinity) + 1);
      break;
    }
    yield;
  }
  for (const f of folds) if (f.booster.numBoostedRounds === 0) f.booster.prepare(f.dtrain);
  for (const c of callbacks) c.afterTraining?.(ctx);
  for (const b of boosters) b.reset();
  const collect = (part: string): Record<string, CvScores> =>
    Object.fromEntries(
      Object.entries(mean[part] ?? {}).map(([metric, v]) => [metric, { mean: v.slice(0, numRounds), std: std[part]![metric]!.slice(0, numRounds) }]),
    );
  const { bestIteration, bestScore } = ctx.booster;
  return { train: collect('train'), test: collect('test'), numRounds, bestIteration, bestScore, boosters };
}

/** @internal */
export function runAll<T>(steps: Generator<void, T>): T {
  for (;;) {
    const s = steps.next();
    if (s.done === true) return s.value;
  }
}

/** Longest time the event loop waits, unless a single round takes longer. */
const SLICE_MS = 12;

/** @internal Lets the event loop run between steps. */
export async function runCooperatively<T>(steps: Generator<void, T>, signal: StopSignal | undefined): Promise<T> {
  if (signal !== undefined && signal !== null && typeof signal.aborted !== 'boolean') {
    throw invalidParam('`signal` is an `AbortSignal`, such as the `signal` of an `AbortController`.');
  }
  const check = (): void => {
    if (signal?.aborted) throw signal.reason;
  };
  check();
  let start = performance.now();
  for (;;) {
    const s = steps.next();
    if (s.done === true) return s.value;
    check();
    if (performance.now() - start < SLICE_MS) continue;
    await new Promise<void>((resolve) => setTimeout(resolve, 0));
    check();
    start = performance.now();
  }
}

/**
 * Trains a model.
 *
 * @example
 * ```ts
 * const { booster, history } = train(
 *   { objective: 'binary:logistic', maxDepth: 4, learningRate: 0.1 },
 *   dtrain,
 *   { numBoostRound: 200, evals: { valid: dvalid }, earlyStoppingRounds: 10 },
 * );
 * history.valid.logloss; // one score per round
 * booster.predict(dtest, { iterationRange: 'best' });
 * ```
 */
export function train<Name extends string = never>(params: Params, dtrain: DMatrix, options: TrainOptions<Name> = {}): TrainResult<Name> {
  return runAll(trainRounds(params, dtrain, checkOptions('train', options, TRAIN_OPTIONS)));
}

/**
 * Trains like {@link train} and lets the event loop run between rounds, so that servers and pages
 * stay responsive. An `AbortSignal` cancels the training.
 */
export async function trainAsync<Name extends string = never>(
  params: Params,
  dtrain: DMatrix,
  options: TrainOptions<Name> & AsyncOptions = {},
): Promise<TrainResult<Name>> {
  const { signal, ...o } = checkOptions<TrainOptions<Name> & AsyncOptions>('trainAsync', options, { ...TRAIN_OPTIONS, signal: true });
  return runCooperatively(trainRounds(params, dtrain, o), signal);
}

/**
 * Cross validation: trains one model per fold and reports mean and standard deviation of the scores
 * after every round. Folds are the same as in Python for the same seed.
 *
 * @example
 * ```ts
 * const result = cv({ objective: 'binary:logistic' }, data, {
 *   numBoostRound: 300,
 *   nfold: 5,
 *   stratified: true,
 *   earlyStoppingRounds: 10,
 * });
 * result.test.logloss!.mean; // one mean score per round
 * ```
 */
export function cv(params: Params, data: DMatrix, options: CvOptions = {}): CvResult {
  return runAll(cvRounds(params, data, checkOptions('cv', options, CV_OPTIONS)));
}

/** Cross validates like {@link cv} and lets the event loop run between rounds. */
export async function cvAsync(params: Params, data: DMatrix, options: CvOptions & AsyncOptions = {}): Promise<CvResult> {
  const { signal, ...o } = checkOptions<CvOptions & AsyncOptions>('cvAsync', options, { ...CV_OPTIONS, signal: true });
  return runCooperatively(cvRounds(params, data, o), signal);
}
