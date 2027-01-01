/** Boosted trees with optional dropout (DART), random forests per round and vector leaves. */
import { onRollback, ParamGroup, parseSets, type Args } from '../config/spec.ts';
import { Categories } from '../data/categories.ts';
import { ROW_CELLS, type Dataset } from '../data/dataset.ts';
import { QuantizedMatrix } from '../data/quantized.ts';
import { invalidData, invalidModel, invalidParam, unsupported } from '../errors.ts';
import { FloatList, integer, member, numbers, optional, text, type Json, type JsonObject } from '../io/json.ts';
import { drawDiscrete, type Mt19937 } from '../math/random.ts';
import { toShared } from '../threads/memory.ts';
import { reliably, threads } from '../threads/pool.ts';
import { dumpDot, dumpJson, dumpText, type FeatureMap, type GraphvizStyle } from '../tree/dump.ts';
import { HistPool } from '../tree/hist.ts';
import { loadTree, saveTree } from '../tree/io.ts';
import { hasMonotone, type TreeParams } from '../tree/params.ts';
import { RegTree } from '../tree/regtree.ts';
import type { Gradient } from '../tree/sampler.ts';
import { parseUpdaters, runUpdater, type Positions, type UpdaterName } from '../tree/updaters.ts';
import { warn } from '../warnings.ts';
import {
  IMPORTANCE_TYPES,
  type DumpFormat,
  type FeatureScores,
  type GradientBooster,
  type ImportanceType,
  type LeafPrediction,
  type ModelState,
  type RoundRange,
  type TrainContext,
} from './booster.ts';
import { Layouts, type Forest } from './forest.ts';
import { projectGradient } from './projection.ts';
import { Explainer } from './shap.ts';
import { addTree, answer, answerTogether, type Question } from './team.ts';

const f32 = Math.fround;
const NOT_SET = 18446744073709551615;
/** Data with a notice about its bins. */
const coarse = new WeakSet<QuantizedMatrix>();

const TRAIN_PARAMS = {
  updater_seq: { kind: 'text', def: 'grow_quantile_histmaker', alias: ['updater'] },
  process_type: { kind: 'enum', def: 'default', values: ['default', 'update'] },
  tree_method: { kind: 'enum', def: 'auto', values: ['auto', 'approx', 'exact', 'hist'] },
} as const;

const MODEL_PARAMS = {
  num_trees: { kind: 'int', def: 0, lo: 0 },
  num_parallel_tree: { kind: 'int', def: 1, lo: 1 },
} as const;

const DART_PARAMS = {
  sample_type: { kind: 'enum', def: 'uniform', values: ['uniform', 'weighted'] },
  normalize_type: { kind: 'enum', def: 'tree', values: ['tree', 'forest'] },
  rate_drop: { kind: 'f32', def: 0, lo: 0, hi: 1 },
  one_drop: { kind: 'bool', def: false },
  skip_drop: { kind: 'f32', def: 0, lo: 0, hi: 1 },
} as const;

const TREE_PARAMS = {
  learning_rate: { kind: 'f32', def: f32(0.3), lo: 0, alias: ['eta'] },
  min_split_loss: { kind: 'f32', def: 0, lo: 0, alias: ['gamma'] },
  max_depth: { kind: 'int', def: 6, lo: 0 },
  max_leaves: { kind: 'int', def: 0, lo: 0 },
  max_bin: { kind: 'int', def: 256, lo: 2 },
  grow_policy: { kind: 'enum', def: 'depthwise', values: ['depthwise', 'lossguide'] },
  max_cat_to_onehot: { kind: 'int', def: 4294967295, lo: 1 },
  max_cat_threshold: { kind: 'int', def: 64, lo: 1 },
  min_child_weight: { kind: 'f32', def: 1, lo: 0 },
  reg_lambda: { kind: 'f32', def: 1, lo: 0, alias: ['lambda'] },
  reg_alpha: { kind: 'f32', def: 0, lo: 0, alias: ['alpha'] },
  max_delta_step: { kind: 'f32', def: 0, lo: 0 },
  subsample: { kind: 'f32', def: 1, lo: 0, hi: 1 },
  sampling_method: { kind: 'enum', def: 'uniform', values: ['uniform', 'gradient_based'] },
  colsample_bynode: { kind: 'f32', def: 1, lo: 0, hi: 1 },
  colsample_bylevel: { kind: 'f32', def: 1, lo: 0, hi: 1 },
  colsample_bytree: { kind: 'f32', def: 1, lo: 0, hi: 1 },
  multi_projection_ratio: { kind: 'f32', def: 1, lo: 0, hi: 1 },
  refresh_leaf: { kind: 'bool', def: true },
  monotone_constraints: { kind: 'ints', def: [] },
  interaction_constraints: { kind: 'sets', def: '' },
  sparse_threshold: { kind: 'f64', def: 0.2, lo: 0, hi: 1 },
} as const;

const HIST_PARAMS = {
  debug_synchronize: { kind: 'bool', def: false },
  max_cached_hist_node: { kind: 'int', def: NOT_SET, lo: 1 },
} as const;

const EXACT_PARAMS = {
  opt_dense_col: { kind: 'f32', def: 1, lo: 0, hi: 1 },
  default_direction: { kind: 'enum', def: 'learn', values: ['learn', 'left', 'right'] },
} as const;

/** Histograms kept per tree when the limit is not configured. */
const DEFAULT_CACHED_NODES = 65536;

const METHOD_UPDATERS = {
  auto: 'grow_quantile_histmaker',
  hist: 'grow_quantile_histmaker',
  approx: 'grow_histmaker',
  exact: 'grow_colmaker,prune',
} as const;

interface PredictionCache {
  /** Number of rounds contained in the margins. */
  readonly version: number;
  readonly margins: Float32Array;
}

function modifiesTrees(name: UpdaterName): boolean {
  return name === 'prune' || name === 'refresh';
}

export class GBTree implements GradientBooster {
  readonly name = 'gbtree';
  private readonly state: ModelState;
  private readonly train = new ParamGroup(TRAIN_PARAMS);
  private readonly model = new ParamGroup(MODEL_PARAMS);
  private readonly dart = new ParamGroup(DART_PARAMS);
  private readonly tree = new ParamGroup(TREE_PARAMS);
  private readonly hist = new ParamGroup(HIST_PARAMS);
  private readonly exact = new ParamGroup(EXACT_PARAMS);
  private specifiedUpdater = false;
  private updaters: UpdaterName[] = ['grow_quantile_histmaker'];

  trees: RegTree[] = [];
  /** Output group of every tree. */
  private groups: number[] = [];
  /** Offsets of the trees of each round. */
  private indptr: number[] = [0];
  /** Weight of every tree, empty while all are 1. */
  private weightDrop: number[] = [];
  private dropped: number[] = [];
  private toUpdate: RegTree[] = [];
  /** Weights of the trees in {@link toUpdate}, empty while all are 1. */
  private keptWeights: number[] = [];
  categories: Categories = Categories.none;
  private cache = new WeakMap<Dataset, PredictionCache>();
  private pool = new HistPool();
  private explainer = new Explainer();
  private layouts = new Layouts();
  private readonly recoded = new WeakMap<Categories, readonly (Float32Array | null)[] | 'same'>();

  constructor(state: ModelState) {
    this.state = state;
  }

  get rounds(): number {
    return this.indptr.length - 1;
  }
  /** Output group of every tree. */
  get outputGroups(): readonly number[] {
    return this.groups;
  }

  configure(args: Args): Set<string> {
    const { specifiedUpdater, updaters, trees, groups, indptr, toUpdate, keptWeights, weightDrop } = this;
    onRollback(() => Object.assign(this, { specifiedUpdater, updaters, trees, groups, indptr, toUpdate, keptWeights, weightDrop }));
    const used = this.train.update(args);
    const collect = (names: Set<string>): void => names.forEach((n) => used.add(n));
    collect(this.dart.update(args));
    collect(this.tree.update(args));
    if (this.trees.length === 0 && this.toUpdate.length === 0) collect(this.model.update(args));
    if (this.updating) this.startUpdate();
    this.specifiedUpdater = args.has('updater') || args.has('updater_seq');
    if (!this.specifiedUpdater) this.train.values.updater_seq = METHOD_UPDATERS[this.train.values.tree_method];
    this.updaters = parseUpdaters(this.train.values.updater_seq);
    if (this.updaters.length === 0) throw invalidParam('`updater` lists no tree updater.');
    // Updaters own their settings, new ones start with the defaults.
    if (this.updaters.join() !== updaters.join()) this.resetUpdaters();
    if (this.updaters.includes('grow_colmaker')) collect(this.exact.update(args));
    if (this.updaters.some((u) => u !== 'grow_colmaker' && !modifiesTrees(u))) collect(this.hist.update(args));
    return used;
  }

  private resetUpdaters(): void {
    this.hist.reset();
    this.exact.reset();
  }

  /** Moves the trees aside so that later rounds modify them one after another. */
  private startUpdate(): void {
    if (this.toUpdate.length > 0) return;
    this.toUpdate = this.trees;
    this.keptWeights = this.weightDrop;
    this.weightDrop = [];
    this.trees = [];
    const count = this.model.values.num_trees;
    onRollback(() => { this.model.values.num_trees = count; });
    this.model.values.num_trees = 0;
    this.groups = [];
    this.indptr = [0];
    this.forget();
  }

  /** Drops everything derived from the trees and the intercept. */
  forget(): void {
    this.cache = new WeakMap();
    this.pool = new HistPool();
    this.explainer = new Explainer();
    this.layouts = new Layouts();
  }

  private treeParams(parallel: number): TreeParams {
    const v = this.tree.values;
    const sets = parseSets('interaction_constraints', v.interaction_constraints);
    const cached = this.hist.values.max_cached_hist_node;
    return {
      learningRate: f32(v.learning_rate / parallel),
      minSplitLoss: v.min_split_loss,
      maxDepth: v.max_depth,
      maxLeaves: v.max_leaves,
      maxBin: v.max_bin,
      growPolicy: v.grow_policy,
      maxCatToOnehot: v.max_cat_to_onehot,
      maxCatThreshold: v.max_cat_threshold,
      minChildWeight: v.min_child_weight,
      regLambda: v.reg_lambda,
      regAlpha: v.reg_alpha,
      maxDeltaStep: v.max_delta_step,
      subsample: v.subsample,
      samplingMethod: v.sampling_method,
      colsampleBynode: v.colsample_bynode,
      colsampleBylevel: v.colsample_bylevel,
      colsampleBytree: v.colsample_bytree,
      multiProjectionRatio: v.multi_projection_ratio,
      refreshLeaf: v.refresh_leaf,
      monotoneConstraints: v.monotone_constraints.slice(),
      interactionConstraints: sets.length === 0 ? null : sets,
      sparseThreshold: v.sparse_threshold,
      maxCachedHistNode: cached >= NOT_SET ? DEFAULT_CACHED_NODES : cached,
      optDenseCol: this.exact.values.opt_dense_col,
      defaultDirection: this.exact.values.default_direction,
    };
  }

  /** Takes the trees over when they are all complete, so for another try only the random numbers have to be drawn again. */
  boost(data: Dataset, gradient: Gradient, ctx: TrainContext): void {
    reliably(() => this.addRound(data, gradient, ctx), ctx.rng.remember());
  }

  private addRound(data: Dataset, gradient: Gradient, ctx: TrainContext): void {
    const { state } = this;
    const method = this.train.values.tree_method;
    if (state.vectorLeaf && method !== 'hist' && method !== 'auto') {
      throw unsupported('`multi_output_tree` needs the `hist` tree method.');
    }
    const param = this.treeParams(this.model.values.num_parallel_tree);
    if (param.multiProjectionRatio < 1) {
      if (!state.vectorLeaf) throw invalidParam('`multiProjectionRatio` needs `multiStrategy: multi_output_tree`.');
      if (this.train.values.updater_seq !== METHOD_UPDATERS.hist) {
        throw invalidParam('`multiProjectionRatio` needs the `hist` tree method.');
      }
      if (hasMonotone(param)) throw unsupported('Monotone constraints and `multiProjectionRatio` exclude each other.');
    }
    if (this.categories.columns.length === 0) this.categories = data.categories;
    else if (this.categories.total !== data.categories.total || this.categories.mappingFrom(data.categories) !== null) {
      throw invalidData('Training continues only on data whose categories are those of the model, in the same order.');
    }

    const { outputs } = state;
    if (gradient.n !== data.nRow || gradient.k !== outputs) {
      throw invalidData(
        `Expected gradients for ${data.nRow} rows and ${outputs} outputs, received ${gradient.n} rows and ${gradient.k} outputs.`,
      );
    }
    // Margins grow with the model, but only from the current state.
    const cache = this.cache.get(data);
    const known = this.rounds === 0 ? this.initialMargins(data) : cache?.version === this.rounds ? cache.margins : null;
    // They grow in a copy. A round that fails leaves them alone, since those of new predictions can differ: rows
    // that were not sampled can lie behind the last cut.
    const margins = known === null ? null : threads(data.nRow * ROW_CELLS) > 1 ? toShared(known) : known.slice();
    const added: RegTree[][] = [];
    const groups = state.vectorLeaf || outputs === 1 ? 1 : outputs;
    for (let g = 0; g < groups; ++g) {
      const own: Gradient =
        groups === 1 ? gradient : { n: gradient.n, k: 1, data: gradient.data.subarray(2 * g * gradient.n, 2 * (g + 1) * gradient.n) };
      const positions: Positions = [];
      const trees = this.growTrees(data, own, g, param, ctx, positions);
      for (let i = 0; margins !== null && i < trees.length; ++i) addTree(margins, outputs, trees[i]!, g, positions[i]!);
      added.push(trees);
    }
    this.commit(added);
    if (known === null || margins === null) return;
    known.set(margins);
    this.cache.set(data, { version: this.rounds, margins: known });
  }

  private growTrees(
    data: Dataset,
    gradient: Gradient,
    group: number,
    param: TreeParams,
    ctx: TrainContext,
    positions: Positions,
  ): RegTree[] {
    const { state } = this;
    const parallel = this.model.values.num_parallel_tree;
    const trees: RegTree[] = [];
    if (!this.updating) {
      const first = this.updaters[0]!;
      if (modifiesTrees(first)) {
        throw invalidParam(`The updater "${first}" modifies existing trees. Set \`processType\` to "update" to use it.`);
      }
      const second = this.updaters.find((u, i) => i > 0 && !modifiesTrees(u));
      if (second !== undefined) {
        throw invalidParam(`The updater "${second}" creates new trees, only the first updater of a sequence can do so.`);
      }
      for (let i = 0; i < parallel; ++i) trees.push(new RegTree(state.vectorLeaf ? state.outputs : 1, state.numFeature));
    } else {
      const grower = this.updaters.find((u) => !modifiesTrees(u));
      if (grower !== undefined) {
        throw invalidParam(`The updater "${grower}" creates new trees. Set \`processType\` to "default" to use it.`);
      }
      const start = this.trees.length + group * parallel;
      if (this.trees.length >= this.toUpdate.length) {
        throw invalidParam('All trees are updated: the number of rounds exceeds that of the original model.');
      }
      for (let i = 0; i < parallel; ++i) trees.push(this.toUpdate[start + i]!);
    }
    const components = Math.trunc(f32(param.multiProjectionRatio * gradient.k));
    if (components < 1) throw invalidParam('`multiProjectionRatio` must keep at least one target.');
    const pair =
      components < gradient.k
        ? { split: projectGradient(gradient, components, ctx.rng), value: gradient }
        : { split: gradient, value: null };
    for (const name of this.updaters) {
      runUpdater(name, { param, rng: ctx.rng, constHess: ctx.constHess, pool: this.pool }, pair, data, trees, positions);
    }
    return trees;
  }

  private commit(added: readonly RegTree[][]): void {
    const before = this.trees.length;
    const track = !this.updating && (this.weightDrop.length > 0 || this.hasDropout());
    if (track) while (this.weightDrop.length < before) this.weightDrop.push(1);
    added.forEach((trees, g) => {
      for (const tree of trees) {
        this.trees.push(tree);
        this.groups.push(g);
      }
    });
    this.indptr.push(this.trees.length);
    this.model.values.num_trees = this.trees.length;
    if (track) this.normalize(this.trees.length - before);
    else this.weightDrop.push(...this.keptWeights.slice(before, this.trees.length));
  }

  /** True while rounds modify the trees of a finished model, which keep their weights. */
  private get updating(): boolean {
    return this.train.values.process_type === 'update';
  }

  private hasDropout(): boolean {
    const d = this.dart.values;
    return d.rate_drop !== 0 || d.one_drop || d.skip_drop !== 0;
  }

  /** Rescales dropped and new trees after a DART round. */
  private normalize(added: number): void {
    const lr = this.tree.values.learning_rate;
    const n = this.dropped.length;
    const w = this.weightDrop;
    let weight = 1;
    if (n > 0) {
      const forest = this.dart.values.normalize_type === 'forest';
      const factor = forest ? f32(1 / (1 + lr)) : f32(n / f32(n + lr));
      for (const i of this.dropped) w[i] = f32(w[i]! * factor);
      weight = forest ? factor : f32(1 / f32(n + lr));
    }
    for (let i = 0; i < added; ++i) w.push(weight);
    this.dropped = [];
  }

  /** Selects the trees to leave out of a training prediction and returns the weights to use. */
  private dropTrees(rng: Mt19937): number[] | null {
    if (this.updating) return null;
    const d = this.dart.values;
    if (this.weightDrop.length === 0) {
      if (!this.hasDropout() || this.trees.length === 0) return null;
      this.weightDrop = this.trees.map(() => 1);
    }
    const w = this.weightDrop;
    this.dropped = [];
    if (d.skip_drop > 0 && rng.uniformF64() < d.skip_drop) return null;
    if (d.sample_type === 'weighted') {
      let sum = 0;
      for (const v of w) sum = f32(sum + v);
      w.forEach((v, i) => {
        if (rng.uniformF64() < f32(f32(f32(d.rate_drop * w.length) * v) / sum)) this.dropped.push(i);
      });
      if (d.one_drop && this.dropped.length === 0 && w.length > 0) this.dropped.push(drawDiscrete(w, rng));
    } else {
      for (let i = 0; i < w.length; ++i) if (rng.uniformF64() < d.rate_drop) this.dropped.push(i);
      if (d.one_drop && this.dropped.length === 0 && w.length > 0) this.dropped.push(rng.uniformInt(w.length - 1));
    }
    if (this.dropped.length === 0) return null;
    const out = w.slice();
    for (const i of this.dropped) out[i] = 0;
    return out;
  }

  private initialMargins(data: Dataset): Float32Array {
    const { outputs, baseMargin } = this.state;
    const given = data.baseMargin;
    if (given !== null) {
      if (given.cols !== outputs || given.values.length !== data.nRow * outputs) {
        throw invalidData(`\`baseMargin\` must have ${data.nRow} rows and ${outputs} columns.`);
      }
      return given.values.slice();
    }
    const out = new Float32Array(data.nRow * outputs);
    if (outputs === 1) return out.fill(baseMargin[0]!);
    for (let i = 0; i < out.length; ++i) out[i] = baseMargin[i % outputs]!;
    return out;
  }

  private layers(range: RoundRange): { begin: number; end: number; rounds: number } {
    const rounds = range.end === 0 ? this.rounds : range.end;
    if (range.begin < 0 || range.begin > rounds || rounds > this.rounds) {
      throw invalidParam(`Rounds ${range.begin} to ${rounds} are out of range, the model has ${this.rounds}.`);
    }
    return { begin: this.indptr[range.begin]!, end: this.indptr[rounds]!, rounds };
  }

  private forest(weights: readonly number[] | null = this.weightDrop.length > 0 ? this.weightDrop : null): Forest {
    return { trees: this.trees, groups: this.groups, weights, layouts: this.layouts };
  }

  /** Codes the model was trained on by code of the data, null when they are the same. */
  private recode(data: Dataset): readonly (Float32Array | null)[] | null {
    if (this.categories.total === 0 || data.categories.total === 0 || this.categories === data.categories) return null;
    const known = this.recoded.get(data.categories);
    if (known !== undefined) return known === 'same' ? null : known;
    const map = this.categories.mappingFrom(data.categories);
    this.recoded.set(data.categories, map ?? 'same');
    return map;
  }

  /** Columns that the trees split when the data has bins. Tells once if these do not show the side of a split. */
  private splitColumns({ data }: Dataset, begin: number, end: number): Uint32Array | null {
    if (!(data instanceof QuantizedMatrix)) return null;
    const used = new Uint8Array(this.state.numFeature);
    let exact = true;
    for (const tree of this.trees.slice(begin, end)) {
      const { splitIndex, splitCond, isCat, numNodes } = tree;
      for (let n = 0; n < numNodes; ++n) {
        if (tree.isLeaf(n)) continue;
        const f = splitIndex[n]!;
        used[f] = 1;
        exact &&= isCat[n] === 1 || data.separates(f, splitCond[n]!);
      }
    }
    if (!exact && !coarse.has(data)) {
      coarse.add(data);
      warn(`The bins of a \`QuantileDMatrix\` with \`maxBin: ${data.maxBin}\` differ from those that the model was trained with, so its predictions are approximate. Pass the training data as \`ref\` together with the \`maxBin\` of the model, or predict from a \`DMatrix\`.`);
    }
    return Uint32Array.from(used.keys()).filter((f) => used[f]);
  }

  /** Answers for all rows from the first trees, with `perRow` values each. */
  private answer(kind: Question['kind'], data: Dataset, end: number, perRow: number): Float32Array {
    const q: Question = {
      kind, begin: 0, end, forest: this.forest(), state: this.state, recode: this.recode(data), columns: this.splitColumns(data, 0, end),
    };
    return reliably(() => answerTogether(q, data, perRow, null) ?? answer(q, data, this.explainer, null));
  }

  predictMargin(data: Dataset, range: RoundRange, training: Mt19937 | null): Float32Array {
    const override = training === null ? null : this.dropTrees(training);
    const end = range.end === 0 ? this.rounds : range.end;
    const reusable = override === null && this.weightDrop.length === 0 && data.baseMargin === null && range.begin === 0;
    const cached = reusable ? this.cache.get(data) : undefined;
    let begin = range.begin;
    let margins: Float32Array;
    if (cached !== undefined && cached.version <= end) {
      margins = cached.margins;
      begin = cached.version;
    } else {
      margins = this.initialMargins(data);
    }
    const layers = this.layers({ begin, end });
    if (layers.end > layers.begin) {
      const { state } = this;
      const forest = this.forest(override ?? undefined);
      // They come back when they are complete.
      if (cached !== undefined) this.cache.delete(data);
      const columns = this.splitColumns(data, layers.begin, layers.end);
      const q: Question = { kind: 'margins', begin: layers.begin, end: layers.end, forest, state, recode: this.recode(data), columns };
      reliably(() => answerTogether(q, data, state.outputs, margins) ?? answer(q, data, this.explainer, margins));
    }
    if (reusable && !(cached !== undefined && cached.version > end)) this.cache.set(data, { version: end, margins });
    return margins;
  }

  private fromStart(range: RoundRange): { end: number; rounds: number } {
    if (range.begin !== 0) {
      throw invalidParam('This kind of prediction starts at the first round. Slice the model to select later rounds.');
    }
    return this.layers(range);
  }

  predictLeaf(data: Dataset, range: RoundRange): LeafPrediction {
    const { end, rounds } = this.fromStart(range);
    const trees = this.trees.slice(0, end);
    return {
      values: this.answer('leaves', data, end, end),
      rounds,
      trees: end,
      forest: rounds === 0 ? this.model.values.num_parallel_tree : end / (rounds * this.state.outputs),
      vector: trees.some((t) => t.isVector),
    };
  }

  predictContributions(data: Dataset, range: RoundRange, approximate: boolean): Float32Array {
    const { end } = this.fromStart(range);
    const { outputs, numFeature } = this.state;
    return this.answer(approximate ? 'approximations' : 'contributions', data, end, outputs * (numFeature + 1));
  }

  predictInteractions(data: Dataset, range: RoundRange): Float32Array {
    const { end } = this.fromStart(range);
    const { outputs, numFeature } = this.state;
    return this.answer('interactions', data, end, outputs * (numFeature + 1) ** 2);
  }

  featureScores(type: ImportanceType, trees: readonly number[] | null): FeatureScores {
    if (!IMPORTANCE_TYPES.includes(type)) {
      throw invalidParam(`Unknown importance type "${type}". Available: ${IMPORTANCE_TYPES.join(', ')}.`);
    }
    const { numFeature } = this.state;
    const counts = new Uint32Array(numFeature);
    const scores = new Float32Array(numFeature);
    for (const i of trees ?? this.trees.keys()) {
      const tree = this.trees[i];
      if (tree === undefined) throw invalidParam(`Tree ${i} is out of range, the model has ${this.trees.length} trees.`);
      const value = type.endsWith('gain') ? tree.lossChg : tree.sumHess;
      tree.walk((nid) => {
        if (tree.isLeaf(nid)) return;
        const f = tree.splitIndex[nid]!;
        ++counts[f]!;
        if (type === 'weight') scores[f] = counts[f]!;
        else scores[f]! += value[nid]!;
      });
    }
    const features: number[] = [];
    for (let f = 0; f < numFeature; ++f) {
      if (counts[f] === 0) continue;
      if (type === 'gain' || type === 'cover') scores[f]! /= f32(counts[f]!);
      features.push(f);
    }
    return { features, scores: Float32Array.from(features, (f) => scores[f]!) };
  }

  dump(fmap: FeatureMap, withStats: boolean, format: DumpFormat, style?: GraphvizStyle): string[] {
    return this.trees.map((t) => {
      if (format === 'json') return dumpJson(t, fmap, withStats);
      return format === 'dot' ? dumpDot(t, fmap, withStats, style) : dumpText(t, fmap, withStats);
    });
  }

  slice(begin: number, end: number, step: number, state: ModelState): GBTree {
    if (end === 0) end = this.rounds;
    if (step < 1) throw invalidParam('The step of a slice must be at least 1.');
    if (end === begin) throw invalidParam('The slice is empty.');
    if (begin < 0 || end < begin || end > this.rounds) {
      throw invalidParam(`The slice ${begin} to ${end} is out of range, the model has ${this.rounds} rounds.`);
    }
    if (this.toUpdate.length > 0 && this.toUpdate.length !== this.trees.length) {
      throw invalidParam('Slice the model before updating a part of its trees.');
    }
    const out = new GBTree(state);
    out.loadConfig(this.saveConfig());
    for (let l = begin; l < end; l += step) {
      for (let t = this.indptr[l]!; t < this.indptr[l + 1]!; ++t) {
        out.trees.push(this.trees[t]!.copy());
        out.groups.push(this.groups[t]!);
        if (this.weightDrop.length > 0) out.weightDrop.push(this.weightDrop[t]!);
      }
      out.indptr.push(out.trees.length);
    }
    out.model.values.num_trees = out.trees.length;
    out.model.values.num_parallel_tree = this.model.values.num_parallel_tree;
    out.categories = this.categories;
    return out;
  }

  clearCache(): void {
    this.forget();
    this.toUpdate = [];
    this.keptWeights = [];
    this.dropped = [];
  }

  saveModel(): JsonObject {
    const model: JsonObject = {
      gbtree_model_param: this.model.toJson(),
      trees: this.trees.map(saveTree),
      tree_info: this.groups.slice(),
      iteration_indptr: this.indptr.slice(),
      cats: this.categories.save(),
    };
    if (this.weightDrop.length > 0) model['weight_drop'] = new FloatList(this.weightDrop);
    return { name: this.name, model };
  }

  loadModel(json: Json): void {
    const legacy = text(member(json, 'name'), 'name') === 'dart';
    const model = member(legacy ? member(json, 'gbtree') : json, 'model');
    this.model.fromJson(member(model, 'gbtree_model_param'));
    const { num_trees: count, num_parallel_tree: parallel } = this.model.values;
    const { outputs, numFeature } = this.state;
    const trees = member(model, 'trees');
    if (!Array.isArray(trees) || trees.length !== count) throw invalidModel(`Expected ${count} trees.`);
    this.trees = Array.from(trees, (t, i) => {
      if (integer(optional(t, 'id') ?? i, 'id') !== i) throw invalidModel(`Tree ${i} is stored out of order.`);
      return loadTree(t, numFeature, outputs);
    });
    if (count > 0 && count < outputs && !this.trees[0]!.isVector) throw invalidModel(`${count} trees are too few for ${outputs} outputs.`);
    this.groups = Array.from(numbers(member(model, 'tree_info'), 'tree_info'));
    if (this.groups.length !== count || this.groups.some((g) => !(Number.isInteger(g) && g >= 0 && g < outputs))) {
      throw invalidModel('`tree_info` does not match the trees and outputs of the model.');
    }
    const indptr = optional(model, 'iteration_indptr');
    if (indptr !== undefined) this.indptr = Array.from(numbers(indptr, 'iteration_indptr'));
    else {
      const perRound = parallel * (this.groups.reduce((a, b) => Math.max(a, b), 0) + 1);
      this.indptr = Array.from({ length: Math.floor(count / perRound) + 1 }, (_, i) => i * perRound);
    }
    const ordered = this.indptr.every((v, i) => (i === 0 ? v === 0 : Number.isInteger(v) && v >= this.indptr[i - 1]!));
    if (!ordered || this.indptr[this.indptr.length - 1] !== count) {
      throw invalidModel('`iteration_indptr` does not match the number of trees.');
    }
    const weights = optional(legacy ? json : model, 'weight_drop');
    this.weightDrop = weights === undefined ? [] : Array.from(numbers(weights, 'weight_drop'), f32);
    if (this.weightDrop.length > count) throw invalidModel('`weight_drop` has more entries than there are trees.');
    while (this.weightDrop.length > 0 && this.weightDrop.length < count) this.weightDrop.push(1);
    this.categories = Categories.load(optional(model, 'cats'));
    this.clearCache();
  }

  saveConfig(): JsonObject {
    return {
      name: this.name,
      gbtree_train_param: { ...this.train.toJson(), process_type: 'default' },
      tree_train_param: this.tree.toJson(),
      dart_train_param: this.dart.toJson(),
      gbtree_model_param: this.model.toJson(),
      updater: this.updaters.map((name): JsonObject => {
        if (name === 'grow_colmaker') return { name, colmaker_train_param: this.exact.toJson() };
        return modifiesTrees(name) ? { name } : { name, hist_train_param: this.hist.toJson() };
      }),
      specified_updater: this.specifiedUpdater,
    };
  }

  loadConfig(json: Json): void {
    const legacy = text(member(json, 'name'), 'name') === 'dart';
    const config = legacy ? member(json, 'gbtree') : json;
    this.train.fromJson(optional(config, 'gbtree_train_param'));
    this.train.values.process_type = 'default';
    this.tree.fromJson(optional(config, 'tree_train_param'));
    this.dart.fromJson(optional(config, 'dart_train_param') ?? optional(json, 'dart_train_param'));
    const updaters = optional(config, 'updater');
    this.resetUpdaters();
    if (Array.isArray(updaters)) {
      for (const u of updaters) {
        this.hist.fromJson(optional(u, 'hist_train_param'));
        this.exact.fromJson(optional(u, 'colmaker_train_param'));
      }
    }
    this.updaters = parseUpdaters(this.train.values.updater_seq);
    this.specifiedUpdater = optional(config, 'specified_updater') === true;
  }
}
