/** Finds splits for the nodes of a histogram tree and applies them. */
import type { Mt19937 } from '../math/random.ts';
import { InteractionConstraints } from './constraints.ts';
import { thresholdLossChange } from './gain.ts';
import type { TreeParams } from './params.ts';
import type { RegTree } from './regtree.ts';
import type { ColumnSampler } from './sampler.ts';
import { SplitScanner, type BinInfo, type ExpandEntry, type NodeHist } from './split.ts';

const DBL_EPSILON = 2.220446049250313e-16;

/** A node whose best split is wanted. */
export interface SearchRequest {
  readonly nid: number;
  readonly hist: NodeHist;
  /** Features to look at, in ascending order. */
  readonly features: ArrayLike<number> & Iterable<number>;
  /** Gradient sums of the node. */
  readonly sum: Float64Array;
  readonly gain: number;
}

/** Finds the feature with the best split of every node, or -1 where no split has a gain. */
export type Search = (requests: readonly SearchRequest[]) => readonly number[];

/** Finds splits for the nodes of a tree and applies them. */
export class HistEvaluator extends SplitScanner {
  private readonly interactions: InteractionConstraints;
  private readonly sampler: ColumnSampler;
  /** Gain of every node before splitting. */
  private gain: number[] = [];
  /** Gradient sums of every node. */
  private stats: Float64Array[] = [];

  constructor(
    param: TreeParams,
    nCol: number,
    targets: number,
    sampler: ColumnSampler,
    rng: Mt19937,
    featureWeights: Float32Array | null,
  ) {
    super(param, nCol, targets);
    this.interactions = new InteractionConstraints(param.interactionConstraints);
    this.sampler = sampler;
    sampler.init(rng, nCol, featureWeights, param);
  }

  /** Features that can be used in the current tree. */
  get treeFeatures(): Uint32Array {
    return this.sampler.treeFeatures;
  }

  initRoot(sum: Float64Array): Float32Array {
    this.stats = [sum];
    const w = new Float32Array(this.k);
    for (let t = 0; t < this.k; ++t) w[t] = this.nodeWeight(0, t, sum[2 * t]!, sum[2 * t + 1]!);
    this.gain = [this.nodeGain(0, sum)];
    return w;
  }

  /** Finds the best split of every entry in place, with the help of `search` when given. */
  evaluate(entries: ExpandEntry[], hists: (nid: number) => NodeHist, bins: BinInfo, search: Search | null): void {
    const requests = entries.map(({ nid, depth }): SearchRequest => {
      const hist = hists(nid);
      const { used } = hist;
      let features = this.sampler.featureSet(depth);
      // Features without values in the node can not separate its rows.
      if (used !== null) features = features.filter((f) => used[f] === 1);
      if (this.interactions.active) features = features.filter((f) => this.interactions.allows(nid, f));
      return { nid, hist, features, sum: this.stats[nid]!, gain: this.gain[nid]! };
    });
    const winners = search?.(requests);
    requests.forEach(({ nid, hist, features, sum, gain }, i) => {
      const best = entries[i]!.split;
      // One more look at the winner gives the same split as a look at all features.
      const f = winners?.[i];
      for (const fidx of f === undefined ? features : f < 0 ? [] : [f]) this.scan(hist.sums, bins, fidx, nid, sum, gain, best);
      best.lossChg = thresholdLossChange(best.lossChg, gain, this.k * DBL_EPSILON);
    });
  }

  /** Applies a split to the tree and prepares the bookkeeping of its children. */
  apply(entry: ExpandEntry, tree: RegTree): number {
    const { nid, split } = entry;
    const { k } = this;
    const parent = this.stats[nid]!;
    const base = new Float32Array(k);
    const lw = new Float32Array(k);
    const rw = new Float32Array(k);
    let lh = 0;
    let rh = 0;
    for (let t = 0; t < k; ++t) {
      const g0 = split.leftSum[2 * t]!;
      const h0 = split.leftSum[2 * t + 1]!;
      const g1 = split.rightSum[2 * t]!;
      const h1 = split.rightSum[2 * t + 1]!;
      base[t] = this.nodeWeight(nid, t, parent[2 * t]!, parent[2 * t + 1]!);
      let l = this.nodeWeight(nid, t, g0, h0);
      let r = this.nodeWeight(nid, t, g1, h1);
      if (this.bounds.active && !this.bounds.ordered(split.feature, l, r)) {
        l = r = this.pooledWeight(nid, t, g0 + g1, h0 + h1);
      }
      lw[t] = l;
      rw[t] = r;
      lh += h0;
      rh += h1;
    }
    const left = tree.expand({
      nid,
      feature: split.feature,
      value: split.value,
      defaultLeft: split.defaultLeft,
      catBits: split.isCat ? split.catBits : null,
      lossChg: split.lossChg,
      parentWeight: base,
      parentHess: lh + rh,
      leftWeight: lw,
      leftHess: lh,
      rightWeight: rw,
      rightHess: rh,
    });
    const right = left + 1;
    this.bounds.addSplit(nid, left, right, split.feature, lw, rw);
    this.interactions.split(nid, split.feature, left, right);
    this.gain[left] = this.nodeGain(left, split.leftSum);
    this.gain[right] = this.nodeGain(right, split.rightSum);
    this.stats[left] = split.leftSum;
    this.stats[right] = split.rightSum;
    return left;
  }
}
