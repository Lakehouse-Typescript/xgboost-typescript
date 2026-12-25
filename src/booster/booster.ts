/** Contract between the learner and the tree and linear boosters. */
import type { Args } from '../config/spec.ts';
import type { Dataset } from '../data/dataset.ts';
import type { Json, JsonObject } from '../io/json.ts';
import type { Mt19937 } from '../math/random.ts';
import type { FeatureMap, GraphvizStyle } from '../tree/dump.ts';
import type { Gradient } from '../tree/sampler.ts';

/** Facts about the model that the learner decides and the booster reads. */
export interface ModelState {
  numFeature: number;
  /** Number of outputs per row. */
  outputs: number;
  /** Trees hold one value per output in every leaf. */
  vectorLeaf: boolean;
  /** Intercept of every output on the margin scale. */
  baseMargin: Float32Array;
}

export interface TrainContext {
  readonly rng: Mt19937;
  /** The objective has a hessian equal to the sample weight. */
  readonly constHess: boolean;
}

/** Range of boosting rounds. An `end` of 0 stands for the last round. */
export interface RoundRange {
  readonly begin: number;
  readonly end: number;
}

export interface LeafPrediction {
  values: Float32Array;
  rounds: number;
  /** Trees per round. */
  trees: number;
  /** Parallel trees per output. */
  forest: number;
  vector: boolean;
}

/** Kind of feature importance: number of splits, average gain or cover per split, or their totals. */
export type ImportanceType = 'weight' | 'gain' | 'cover' | 'total_gain' | 'total_cover';
export const IMPORTANCE_TYPES: readonly ImportanceType[] = ['weight', 'gain', 'cover', 'total_gain', 'total_cover'];

export interface FeatureScores {
  features: number[];
  /** One score per feature, or one per feature and output for linear models. */
  scores: Float32Array;
}

export interface GradientBooster {
  readonly name: 'gbtree' | 'gblinear';
  /** Number of completed boosting rounds. */
  readonly rounds: number;
  configure(args: Args): Set<string>;
  /** Adds one round. The gradient may be overwritten. */
  boost(data: Dataset, gradient: Gradient, ctx: TrainContext): void;
  /**
   * Margins of all rows, row-major. The array belongs to the booster and stays valid until the next
   * call for the same data.
   */
  predictMargin(data: Dataset, range: RoundRange, training: Mt19937 | null): Float32Array;
  predictLeaf(data: Dataset, range: RoundRange): LeafPrediction;
  /** Rows × outputs × (features + 1). */
  predictContributions(data: Dataset, range: RoundRange, approximate: boolean): Float32Array;
  /** Rows × outputs × (features + 1) × (features + 1). */
  predictInteractions(data: Dataset, range: RoundRange): Float32Array;
  featureScores(type: ImportanceType, trees: readonly number[] | null): FeatureScores;
  dump(fmap: FeatureMap, withStats: boolean, format: DumpFormat, style?: GraphvizStyle): string[];
  slice(begin: number, end: number, step: number, state: ModelState): GradientBooster;
  /** Forgets cached predictions. */
  forget(): void;
  /** Forgets cached predictions and unused updates. */
  clearCache(): void;
  saveModel(): JsonObject;
  loadModel(json: Json): void;
  saveConfig(): JsonObject;
  loadConfig(json: Json): void;
}

/** Format of a model dump: indented text, JSON or a Graphviz graph. */
export type DumpFormat = 'text' | 'json' | 'dot';
