/** Hooks into the training loop and the ready-made callbacks. */
import { XGBoostError, invalidParam, show } from '../errors.ts';
import { fixed } from '../math/format.ts';
import { largerIsBetter } from '../metric/registry.ts';
import type { Booster } from './booster.ts';
import { checkCount, checkOptions, own, type Kind } from './objects.ts';
import type { Params } from './params.ts';

/** Scores per data set and metric, one entry per round. */
export type EvalHistory<Name extends string = string> = Record<Name, Record<string, number[]>>;

/** What callbacks see of a running training. */
export interface TrainingContext {
  /** The model in training. For {@link cv} the model of the first fold. */
  readonly booster: Booster;
  /** All models in training: one, or one per fold. */
  readonly boosters: readonly Booster[];
  /** True while cross validating. */
  readonly isCv: boolean;
  /** Current round, counted from 0. */
  readonly round: number;
  /** Number of rounds the model had before this training. */
  readonly startingRound: number;
  /** Scores so far. For {@link cv} the mean over the folds. */
  readonly history: Readonly<Record<string, Readonly<Record<string, readonly number[]>>>>;
  /** Standard deviation over the folds, only while cross validating. */
  readonly deviations: Readonly<Record<string, Readonly<Record<string, readonly number[]>>>> | null;
  /** Changes parameters of all models in training. */
  setParams(params: Params): void;
}

/**
 * Hooks into the training loop. Return `true` from a round hook to stop training.
 *
 * @example
 * ```ts
 * const timeLimit = (ms: number): Callback => {
 *   const end = Date.now() + ms;
 *   return { afterRound: () => Date.now() > end };
 * };
 * ```
 */
export interface Callback {
  /** Runs once before the first round. */
  beforeTraining?(context: TrainingContext): void;
  /** Runs before every round. `true` stops training. */
  beforeRound?(context: TrainingContext): boolean | void;
  /** Runs after every round, once its scores are part of the history. `true` stops training. */
  afterRound?(context: TrainingContext): boolean | void;
  /** Runs once after the last round. May return another model to hand out in place of the trained one. */
  afterTraining?(context: TrainingContext): Booster | void;
}

const HOOKS = ['beforeTraining', 'beforeRound', 'afterRound', 'afterTraining'] as const satisfies readonly (keyof Callback)[];

/** Rejects lists with entries that would never run. */
export function checkCallbacks(callbacks: readonly Callback[]): void {
  if (!Array.isArray(callbacks)) throw invalidParam('`callbacks` is an array of objects with hooks such as `afterRound`.');
  const i = callbacks.findIndex((c) => !HOOKS.some((hook) => typeof (c as Callback | null)?.[hook] === 'function'));
  if (i >= 0) throw invalidParam(`Entry ${i} of \`callbacks\` has none of the hooks ${HOOKS.map((h) => `\`${h}\``).join(', ')}.`);
}

/** Options of {@link earlyStopping}. */
export interface EarlyStoppingOptions {
  /** Rounds without improvement after which training stops. */
  rounds: number;
  /** Metric to watch. Default the last one. */
  metric?: string | undefined;
  /** Data set to watch. Default the last one. */
  data?: string | undefined;
  /** Whether larger scores are better. XGBoost's own metrics know this, a metric of your own needs it. */
  maximize?: boolean | undefined;
  /** Returns the model up to its best round. Default `false`, which keeps all rounds. */
  saveBest?: boolean | undefined;
  /** Smallest change that counts as an improvement. Default `0`. */
  minDelta?: number | undefined;
}

const EARLY_STOPPING_OPTIONS: Readonly<Record<keyof EarlyStoppingOptions, Kind>> = {
  rounds: true,
  metric: 'string',
  data: 'string',
  maximize: 'boolean',
  saveBest: 'boolean',
  minDelta: 'number',
};

function direction(metric: string): boolean {
  const known = largerIsBetter(metric);
  if (known === null) {
    throw invalidParam(`Early stopping watches the metric "${metric}" of your own. Set \`maximize\` to tell whether larger scores are better.`);
  }
  return known;
}

function last(names: readonly string[]): string {
  return names[names.length - 1]!;
}

/**
 * Stops training once a score no longer improves, and records the best round in
 * `booster.bestIteration`.
 *
 * @example
 * ```ts
 * train(params, dtrain, {
 *   numBoostRound: 1000,
 *   evals: { train: dtrain, valid: dvalid },
 *   callbacks: [earlyStopping({ rounds: 10, data: 'valid', saveBest: true })],
 * });
 * ```
 */
export function earlyStopping(options: EarlyStoppingOptions): Callback {
  options = checkOptions('earlyStopping', options, EARLY_STOPPING_OPTIONS);
  const { rounds, minDelta = 0, saveBest = false } = options;
  if (rounds === undefined) throw invalidParam('`earlyStopping` needs the option `rounds`.');
  checkCount('rounds', rounds);
  if (!(minDelta >= 0)) throw invalidParam(`\`minDelta\` must be at least 0, received ${minDelta}.`);
  let maximize = options.maximize;
  let best: number | null = null;
  let waiting = 0;
  return {
    beforeTraining(ctx) {
      if (ctx.isCv && saveBest) throw invalidParam('`saveBest` belongs to `train`. For `cv` read `bestIteration` from the result.');
      maximize = options.maximize;
      best = null;
      waiting = 0;
    },
    afterRound(ctx) {
      const sets = Object.keys(ctx.history);
      if (sets.length === 0) throw invalidParam('Early stopping needs at least one data set in `evals`, or in `evalSet` for estimators.');
      const data = options.data ?? last(sets);
      const log = own(ctx.history, data);
      if (log === undefined) throw invalidParam(`Early stopping watches the data set "${data}", but \`evals\` has ${quote(sets)}.`);
      const names = Object.keys(log);
      if (names.length === 0) throw invalidParam('Early stopping needs a metric. Set `evalMetric` or a custom metric.');
      const metric = options.metric ?? last(names);
      const scores = own(log, metric);
      if (scores === undefined) throw invalidParam(`Early stopping watches the metric "${metric}", but "${data}" has ${quote(names)}.`);
      const score = scores[scores.length - 1]!;
      maximize ??= direction(metric);
      if (best === null || (maximize ? score - minDelta > best : best - minDelta > score)) {
        best = score;
        waiting = 0;
        for (const b of ctx.boosters) {
          b.bestScore = score;
          b.bestIteration = ctx.startingRound + ctx.round;
        }
      } else ++waiting;
      return waiting >= rounds;
    },
    afterTraining(ctx) {
      const { booster } = ctx;
      const { bestIteration, bestScore } = booster;
      if (!saveBest || bestIteration === undefined) return undefined;
      if (booster.type === 'gblinear') {
        throw new XGBoostError('ERR_UNSUPPORTED', '`saveBest` needs a tree booster, a linear model holds only its latest state.');
      }
      const out = booster.slice(0, bestIteration + 1);
      out.bestIteration = bestIteration;
      out.bestScore = bestScore;
      return out;
    },
  };
}

function quote(names: readonly string[]): string {
  return names.map((n) => `"${n}"`).join(', ');
}

/**
 * Sets the learning rate of every round, from a function of the round or a list.
 *
 * @example
 * ```ts
 * learningRateSchedule((round) => 0.3 * 0.99 ** round);
 * ```
 */
export function learningRateSchedule(rates: readonly number[] | ((round: number) => number)): Callback {
  if (typeof rates !== 'function' && (typeof rates !== 'object' || typeof rates?.length !== 'number')) {
    throw invalidParam('`learningRateSchedule` takes a function of the round or a list with one rate per round.');
  }
  return {
    beforeRound(ctx) {
      const learningRate = typeof rates === 'function' ? rates(ctx.round) : rates[ctx.round];
      if (typeof learningRate !== 'number') {
        const { round } = ctx;
        throw invalidParam(
          typeof rates !== 'function' && round >= rates.length
            ? `The learning rate schedule has ${rates.length} entries, round ${round} needs one more.`
            : `The learning rate schedule gives ${show(learningRate)} in place of a number for round ${round}.`,
        );
      }
      ctx.setParams({ learningRate });
    },
  };
}

/** Options of {@link logEvaluation}. */
export interface LogEvaluationOptions {
  /** Prints every n-th round and the last one. Default `1`. */
  period?: number | undefined;
  /** Adds the standard deviation while cross validating. Default `true`. */
  showStdv?: boolean | undefined;
  /** Receives the lines. Default `console.log`. */
  logger?: ((line: string) => void) | undefined;
}

const LOG_OPTIONS: Readonly<Record<keyof LogEvaluationOptions, Kind>> = { period: true, showStdv: 'boolean', logger: 'function' };

/** Prints the scores while training, for example `[3]	valid-rmse:0.41234`. */
export function logEvaluation(options: LogEvaluationOptions = {}): Callback {
  options = checkOptions('logEvaluation', options, LOG_OPTIONS);
  const { period = 1, showStdv = true, logger = (line: string) => console.log(line) } = options;
  checkCount('period', period, 1);
  let skipped: number | null = null;
  function log(ctx: TrainingContext, round: number): void {
    const parts: string[] = [];
    for (const [data, metrics] of Object.entries(ctx.history)) {
      for (const [metric, scores] of Object.entries(metrics)) {
        const at = scores.length - 1;
        const std = showStdv ? ctx.deviations?.[data]?.[metric]?.[at] : undefined;
        parts.push(`${data}-${metric}:${fixed(scores[at]!, 5)}${std === undefined ? '' : `+${fixed(std, 5)}`}`);
      }
    }
    if (parts.length === 0) return;
    logger(`[${round}]\t${parts.join('\t')}`);
  }
  return {
    beforeTraining() {
      skipped = null;
    },
    afterRound(ctx) {
      // History retains the scores. Only format rounds that actually get printed.
      skipped = ctx.round % period === 0 ? null : ctx.round;
      if (skipped === null) log(ctx, ctx.round);
    },
    afterTraining(ctx) {
      // A beforeRound stop can advance ctx.round past the last completed round.
      const last = skipped;
      skipped = null;
      if (last !== null) log(ctx, last);
    },
  };
}

/**
 * Hands the model to a function every `interval` rounds, for example to save it.
 *
 * @example
 * ```ts
 * checkpoint(50, (booster, round) => writeFileSync(`model_${round}.ubj`, booster.save()));
 * ```
 */
export function checkpoint(interval: number, save: (booster: Booster, round: number) => void): Callback {
  if (!Number.isInteger(interval) || interval < 1) throw invalidParam(`\`checkpoint\` takes the number of rounds between two calls first, received ${show(interval)}.`);
  if (typeof save !== 'function') throw invalidParam('`checkpoint` takes a function that saves the model as its second argument.');
  return {
    afterRound(ctx) {
      if ((ctx.round + 1) % interval === 0) save(ctx.booster, ctx.startingRound + ctx.round);
    },
  };
}
