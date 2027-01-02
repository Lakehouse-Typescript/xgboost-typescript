/** Training parameters and their translation to XGBoost's names. */
import { toCamel } from '../config/spec.ts';
import { invalidParam, show, type XGBoostError } from '../errors.ts';
import type { MetricName } from '../metric/registry.ts';
import type { ObjectiveName } from '../objective/registry.ts';
import { isArray, NOT_NEEDED, notNamed, own, readAll, suggestion } from './objects.ts';

/** Direction of a monotone constraint: 1 increasing, -1 decreasing, 0 free. */
export type MonotoneDirection = -1 | 0 | 1;

/**
 * Parameters of a model. The names are XGBoost's own in camel case, with the same defaults, so
 * `max_depth` is `maxDepth` and `colsample_bytree` is `colsampleBytree`.
 */
export interface Params {
  // ---- general

  /**
   * Learning task. Default `reg:squarederror`.
   *
   * - Regression: `reg:squarederror`, `reg:squaredlogerror`, `reg:squaredlog1perror`, `reg:logistic`,
   *   `reg:pseudohubererror`, `reg:absoluteerror`, `reg:quantileerror`, `reg:expectileerror`,
   *   `reg:normal`, `reg:gamma`, `reg:tweedie`, `count:poisson`
   * - Classification: `binary:logistic`, `binary:logitraw`, `binary:hinge`, `multi:softmax`,
   *   `multi:softprob`
   * - Ranking: `rank:ndcg`, `rank:map`, `rank:pairwise`
   * - Survival: `survival:aft`, `survival:cox`
   */
  objective?: ObjectiveName | undefined;
  /** Metrics computed on the evaluation sets. By default the metric that belongs to the objective. */
  evalMetric?: MetricName | readonly MetricName[] | undefined;
  /** Skips the default metric when `evalMetric` is not given. Default `false`. */
  disableDefaultEvalMetric?: boolean | undefined;
  /**
   * `gbtree` for trees (default) or `gblinear` for a linear model, which XGBoost is going to retire. `dart` equals
   * `gbtree` with dropout parameters.
   */
  booster?: 'gbtree' | 'gblinear' | 'dart' | undefined;
  /** Number of classes of the `multi:*` objectives. */
  numClass?: number | undefined;
  /** Number of outputs for regression with several targets. By default taken from the labels. */
  numTarget?: number | undefined;
  /** One tree per output (default) or trees whose leaves hold a value for every output. */
  multiStrategy?: 'one_output_per_tree' | 'multi_output_tree' | undefined;
  /** Intercept, one value or one per output. By default estimated from the labels. */
  baseScore?: number | readonly number[] | undefined;
  /** Estimates the intercept from the training labels. Default `true` unless `baseScore` is given. */
  boostFromAverage?: boolean | undefined;
  /** Seed of the random generator. Default `0`. */
  seed?: number | undefined;
  /** Alias of {@link Params.seed}. */
  randomState?: number | undefined;
  /** Derives a new seed from `seed` in every round. Default `false`. */
  seedPerIteration?: boolean | undefined;
  /**
   * Number of threads for large data in Node and Bun, up to one per core. Every number gives the
   * same model, bit by bit. `-1` stands for all cores. By default up to 8 cores share work that is
   * worth it. One thread needs the least memory.
   */
  nthread?: number | undefined;
  /** Alias of {@link Params.nthread}. */
  nJobs?: number | undefined;
  /** Accepted for compatibility. Training runs on the `cpu`. */
  device?: string | undefined;
  /** `0` silences notices about parameters without effect. Default `1`. */
  verbosity?: 0 | 1 | 2 | 3 | undefined;
  /** Reports parameters the chosen booster and objective have no use for. Default `true`. */
  validateParameters?: boolean | undefined;

  // ---- trees

  /** Step size shrinkage per round, 0 to 1. Default `0.3`, for `gblinear` `0.5`. */
  learningRate?: number | undefined;
  /** Alias of {@link Params.learningRate}. */
  eta?: number | undefined;
  /** Largest depth of a tree, `0` for no limit. Default `6`. */
  maxDepth?: number | undefined;
  /** Largest number of leaves with the tree methods `hist` and `approx`, `0` for no limit. Default `0`. */
  maxLeaves?: number | undefined;
  /** Loss reduction a split has to reach. Default `0`. */
  minSplitLoss?: number | undefined;
  /** Alias of {@link Params.minSplitLoss}. */
  gamma?: number | undefined;
  /** Smallest sum of hessians in a child. Default `1`. */
  minChildWeight?: number | undefined;
  /** L2 penalty on leaf values. Default `1`, for `gblinear` `0`. */
  regLambda?: number | undefined;
  /** Alias of {@link Params.regLambda}. */
  lambda?: number | undefined;
  /** L1 penalty on leaf values. Default `0`. */
  regAlpha?: number | undefined;
  /** Alias of {@link Params.regAlpha}. */
  alpha?: number | undefined;
  /** Largest step of a leaf value, `0` for no limit. Default `0`, for `count:poisson` `0.7`. */
  maxDeltaStep?: number | undefined;
  /** Fraction of rows drawn for every round. Default `1`. */
  subsample?: number | undefined;
  /** Draws rows uniformly (default) or by the size of their gradient. */
  samplingMethod?: 'uniform' | 'gradient_based' | undefined;
  /** Fraction of columns drawn for every tree. Default `1`. */
  colsampleBytree?: number | undefined;
  /** Fraction of columns drawn for every level. Default `1`. */
  colsampleBylevel?: number | undefined;
  /** Fraction of columns drawn for every split. Default `1`. */
  colsampleBynode?: number | undefined;
  /** Histogram based (`hist`, the default behind `auto`), `approx` or `exact` split finding. */
  treeMethod?: 'auto' | 'hist' | 'approx' | 'exact' | undefined;
  /** Number of histogram bins per feature. Default `256`. */
  maxBin?: number | undefined;
  /** Splits nodes level by level (default) or where the loss drops most. */
  growPolicy?: 'depthwise' | 'lossguide' | undefined;
  /** Trees grown per round and output, for boosted random forests. Default `1`. */
  numParallelTree?: number | undefined;
  /** Direction per feature, by position or by feature name. By name the entries of the object itself count. */
  monotoneConstraints?: readonly MonotoneDirection[] | Readonly<Record<string, MonotoneDirection>> | undefined;
  /** Groups of features that may appear together on a path, by position or by feature name. */
  interactionConstraints?: readonly (readonly (number | string)[])[] | undefined;
  /**
   * Categorical features with fewer categories than this split one category off, all others divide their
   * categories into two sets. By default every feature splits one category off.
   */
  maxCatToOnehot?: number | undefined;
  /** Largest number of categories sent to one side of a split. Default `64`. */
  maxCatThreshold?: number | undefined;
  /** Fraction of outputs kept by the random projection that speeds up `multi_output_tree`. Default `1`. */
  multiProjectionRatio?: number | undefined;
  /** `update` revisits the trees of an existing model instead of adding new ones. */
  processType?: 'default' | 'update' | undefined;
  /** Comma separated tree updaters, or the updater of `gblinear`: `shotgun` or `coord_descent`. */
  updater?: string | undefined;
  /** Lets the `refresh` updater change leaf values besides statistics. Default `true`. */
  refreshLeaf?: boolean | undefined;

  // ---- dropout

  /** Fraction of earlier trees dropped in every round. Default `0`. */
  rateDrop?: number | undefined;
  /** Drops at least one tree in every round with dropout. Default `false`. */
  oneDrop?: boolean | undefined;
  /** Chance to skip the dropout of a round. Default `0`. */
  skipDrop?: number | undefined;
  /** Picks dropped trees uniformly (default) or by weight. */
  sampleType?: 'uniform' | 'weighted' | undefined;
  /** Weighs new trees like each dropped tree (default) or like their sum. */
  normalizeType?: 'tree' | 'forest' | undefined;

  // ---- linear booster

  /** Order in which `gblinear` updates features. Default `cyclic`. */
  featureSelector?: 'cyclic' | 'shuffle' | 'random' | 'greedy' | 'thrifty' | undefined;
  /** Number of features the `greedy` and `thrifty` selectors update, `0` for all. Default `0`. */
  topK?: number | undefined;
  /** Stops `gblinear` once no weight changes by more than this. Default `0`. */
  tolerance?: number | undefined;

  // ---- objectives

  /** Weight of positive labels for the logistic objectives. Default `1`. */
  scalePosWeight?: number | undefined;
  /** Quantiles of `reg:quantileerror`, one output each. */
  quantileAlpha?: number | readonly number[] | undefined;
  /** Expectiles of `reg:expectileerror`, one output each. */
  expectileAlpha?: number | readonly number[] | undefined;
  /** Residual at which `reg:pseudohubererror` turns linear. Default `1`. */
  huberSlope?: number | undefined;
  /** Variance power of `reg:tweedie`, between 1 and 2. Default `1.5`. */
  tweedieVariancePower?: number | undefined;
  /** Noise distribution of `survival:aft`. Default `normal`. */
  aftLossDistribution?: 'normal' | 'logistic' | 'extreme' | undefined;
  /** Scale of the `survival:aft` noise. Default `1`. */
  aftLossDistributionScale?: number | undefined;
  /** Builds ranking pairs from the top of the list (default) or by sampling. */
  lambdarankPairMethod?: 'topk' | 'mean' | undefined;
  /** Pairs per document for `mean`, by default `1`, or truncation level for `topk`, by default `32`. */
  lambdarankNumPairPerSample?: number | undefined;
  /** Normalizes ranking gradients. Default `true`. */
  lambdarankNormalization?: boolean | undefined;
  /** Normalizes ranking gradients by the difference in scores. Default `true`. */
  lambdarankScoreNormalization?: boolean | undefined;
  /** Corrects position bias in click data. Default `false`. */
  lambdarankUnbiased?: boolean | undefined;
  /** Lp regularization of the position bias. Default `1`. */
  lambdarankBiasNorm?: number | undefined;
  /** Uses `2^relevance - 1` as gain for `rank:ndcg` and the `ndcg` metric. Default `true`. */
  ndcgExpGain?: boolean | undefined;

  // ---- fine tuning

  /** Density below which `hist` treats a column as sparse. Default `0.2`. */
  sparseThreshold?: number | undefined;
  /** Number of node histograms kept in memory. Default `65536`. */
  maxCachedHistNode?: number | undefined;
  /** Side that missing values take with the `exact` tree method. Default `learn`. */
  defaultDirection?: 'learn' | 'left' | 'right' | undefined;
  /** Share of present values from which the `exact` tree method searches a column in one direction. Default `1`. */
  optDenseCol?: number | undefined;
}

/** Second names of parameters. */
const SECOND_NAMES = {
  eta: 'learningRate',
  gamma: 'minSplitLoss',
  lambda: 'regLambda',
  alpha: 'regAlpha',
  randomState: 'seed',
  nJobs: 'nthread',
} as const satisfies Partial<Record<keyof Params, keyof Params>>;

/** Adds later parameters to earlier ones. Each replaces an earlier one under the other name too. */
export function mergeParams<P extends Params>(earlier: P, later: P): P {
  const out = { ...earlier };
  for (const [second, first] of Object.entries(SECOND_NAMES) as [keyof Params, keyof Params][]) {
    if (Object.hasOwn(later, second)) delete out[first];
    if (Object.hasOwn(later, first)) delete out[second];
  }
  return Object.assign(out, later);
}

export const toSnake = (name: string): string => name.replace(/[A-Z]/g, (c) => `_${c.toLowerCase()}`);

/** Every parameter. The type makes the compiler complain when an entry is missing. */
const NAMES: Readonly<Record<keyof Params, true>> = {
  objective: true,
  evalMetric: true,
  disableDefaultEvalMetric: true,
  booster: true,
  numClass: true,
  numTarget: true,
  multiStrategy: true,
  baseScore: true,
  boostFromAverage: true,
  seed: true,
  randomState: true,
  seedPerIteration: true,
  nthread: true,
  nJobs: true,
  device: true,
  verbosity: true,
  validateParameters: true,
  learningRate: true,
  eta: true,
  maxDepth: true,
  maxLeaves: true,
  minSplitLoss: true,
  gamma: true,
  minChildWeight: true,
  regLambda: true,
  lambda: true,
  regAlpha: true,
  alpha: true,
  maxDeltaStep: true,
  subsample: true,
  samplingMethod: true,
  colsampleBytree: true,
  colsampleBylevel: true,
  colsampleBynode: true,
  treeMethod: true,
  maxBin: true,
  growPolicy: true,
  numParallelTree: true,
  monotoneConstraints: true,
  interactionConstraints: true,
  maxCatToOnehot: true,
  maxCatThreshold: true,
  multiProjectionRatio: true,
  processType: true,
  updater: true,
  refreshLeaf: true,
  rateDrop: true,
  oneDrop: true,
  skipDrop: true,
  sampleType: true,
  normalizeType: true,
  featureSelector: true,
  topK: true,
  tolerance: true,
  scalePosWeight: true,
  quantileAlpha: true,
  expectileAlpha: true,
  huberSlope: true,
  tweedieVariancePower: true,
  aftLossDistribution: true,
  aftLossDistributionScale: true,
  lambdarankPairMethod: true,
  lambdarankNumPairPerSample: true,
  lambdarankNormalization: true,
  lambdarankScoreNormalization: true,
  lambdarankUnbiased: true,
  lambdarankBiasNorm: true,
  ndcgExpGain: true,
  sparseThreshold: true,
  maxCachedHistNode: true,
  defaultDirection: true,
  optDenseCol: true,
};

/** Names of all parameters. */
export const PARAMETER_NAMES = Object.keys(NAMES) as readonly (keyof Params)[];

type FeatureIndex = (name: string) => number;

function monotoneByName(value: Readonly<Record<string, number>>, names: readonly string[], lookup: FeatureIndex): number[] {
  const wrong = notNamed(value);
  if (wrong !== null) throw invalidParam(`\`monotoneConstraints\` is a list or an object with names of features such as \`{ age: 1 }\`, received ${wrong}.`);
  const unknown = Object.keys(value).find((n) => lookup(n) < 0);
  if (unknown !== undefined) throw invalidParam(`\`monotoneConstraints\` names the unknown feature "${unknown}".`);
  return names.map((n) => own(value, n) ?? 0);
}

function interactionsByName(value: unknown, lookup: FeatureIndex): string {
  const wrong = (): XGBoostError =>
    invalidParam(`\`interactionConstraints\` is a list of groups of features such as \`[['a', 'b'], ['c', 'd']]\`, received ${show(value)}.`);
  const index = (f: unknown): number => {
    if (typeof f === 'number') return f;
    if (typeof f !== 'string') throw wrong();
    const i = lookup(f);
    if (i < 0) throw invalidParam(`\`interactionConstraints\` names the unknown feature "${f}".`);
    return i;
  };
  if (!Array.isArray(value)) throw wrong();
  // Visit holes too. A single missing group would otherwise serialize as [].
  const groups = Array.from(value, (group: unknown) => {
    if (!isArray(group)) throw wrong();
    return `[${Array.from(group, index).join(', ')}]`;
  });
  return `[${groups.join(', ')}]`;
}

const TRAIN_OPTION = 'It is an option of `train`, the third argument.';
/** Where to find what others expect among the parameters. */
const ELSEWHERE: Readonly<Record<string, string>> = {
  nEstimators: 'The number of rounds is the option `numBoostRound` of `train`.',
  numBoostRound: 'It is an option of `train`, the third argument. Estimators call it `nEstimators`.',
  earlyStoppingRounds: TRAIN_OPTION,
  evals: TRAIN_OPTION,
  verboseEval: TRAIN_OPTION,
  xgbModel: TRAIN_OPTION,
  callbacks: TRAIN_OPTION,
  customObjective: TRAIN_OPTION,
  customMetrics: TRAIN_OPTION,
  missing: 'It is an option of `DMatrix` and `predict`.',
  unknownCategories: 'It is an option of `DMatrix` and `predict`.',
  featureNames: 'It is an option of `DMatrix`.',
  featureTypes: 'It is an option of `DMatrix`.',
  featureWeights: 'It is an option of `DMatrix`.',
  enableCategorical: NOT_NEEDED,
};

/** Plain copy of the parameters, which are an object with names. */
export function checkObject<P extends object>(params: P, more: readonly string[] = []): P {
  const wrong = notNamed(params);
  if (wrong !== null) throw invalidParam(`Parameters are an object such as \`{ maxDepth: 4 }\`, received ${wrong}.`);
  if (Object.hasOwn(params, 'params')) throw invalidParam('Pass the object with the parameters itself. For an estimator these are its `params`.');
  return readAll(params, [...PARAMETER_NAMES, ...more]);
}

/**
 * Rejects unknown names and values under two names. `more` lists names that somebody else understands,
 * `elsewhere` tells where others belong. Returns a plain copy.
 */
export function checkNames<P extends Params>(given: P, more: readonly string[] = [], elsewhere: Readonly<Record<string, string>> = ELSEWHERE): P {
  const params = checkObject(given, more);
  for (const name of Object.keys(params)) {
    if (Object.hasOwn(NAMES, name) || more.includes(name)) continue;
    const place = own(elsewhere, toCamel(name));
    if (place !== undefined) throw invalidParam(`\`${name}\` is no parameter of the model. ${place}`);
    throw invalidParam(`Unknown parameter \`${name}\`.${suggestion(name, [...PARAMETER_NAMES, ...more])}`);
  }
  for (const [second, first] of Object.entries(SECOND_NAMES) as [keyof Params, keyof Params][]) {
    if ((params[second] ?? null) !== null && (params[first] ?? null) !== null) {
      throw invalidParam(`\`${second}\` is another name of \`${first}\`. Give one of the two.`);
    }
  }
  return params;
}

/** Translates parameters for the learner. Constraints by name need the feature names of the data. */
export function toArgs(params: Params, featureNames: readonly string[] = []): Map<string, unknown> {
  // Keep a single name lookup cheap. Share the index across repeated constraints.
  let searched = false;
  let indices: Map<string, number> | undefined;
  const lookup = (name: string): number => {
    if (!searched) {
      searched = true;
      return featureNames.indexOf(name);
    }
    if (!indices) {
      indices = new Map();
      for (let i = featureNames.length - 1; i >= 0; --i) indices.set(featureNames[i]!, i);
    }
    return indices.get(name) ?? -1;
  };
  const args = new Map<string, unknown>();
  for (const [name, value] of Object.entries(checkNames(params))) {
    if (value === undefined || value === null) continue;
    let v: unknown = value;
    if (name === 'monotoneConstraints' && typeof v === 'object') {
      v = isArray(v) ? Array.from(v) : monotoneByName(v as Record<string, number>, featureNames, lookup);
    } else if (name === 'interactionConstraints' && typeof v !== 'string') {
      v = interactionsByName(v, lookup);
    }
    args.set(toSnake(name), v);
  }
  return args;
}

/** Text of the notice about parameters without effect. */
export function unusedNotice(names: readonly string[]): string {
  const list = names.map((n) => `\`${toCamel(n)}\``).join(', ');
  return `The parameters ${list} have no effect on the chosen booster and objective.`;
}

