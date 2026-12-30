/** Histogram based tree construction. */
import type { BinnedMatrix } from '../data/binned.ts';
import { addBlock, BLOCK, gather } from './columns.ts';
import { Driver, hessian } from './driver.ts';
import type { HistEvaluator } from './evaluate.ts';
import type { HistKernel } from './kernel.ts';
import type { TreeParams } from './params.ts';
import { categoryGoesRight, type RegTree } from './regtree.ts';
import type { Gradient } from './sampler.ts';
import { addRows, binOf, clearFeatures, markFeatures, subtract } from './sparse.ts';
import { makeEntry, type ExpandEntry, type NodeHist } from './split.ts';
import type { HistRequest, TreeTeam } from './team.ts';

/** Marks of the features with values in `rows[beg, end)`, where that is worth it. */
function usedFeatures(m: BinnedMatrix, rows: Uint32Array | null, beg: number, end: number): Uint8Array | null {
  if (m.sparse === null || rows === null) return null;
  const out = new Uint8Array(m.nCol);
  return markFeatures(m.sparse, rows, beg, end, out) ? out : null;
}

/** Sums one target of the gradient over `rows[beg, end)` (all rows when null) in the empty histogram of one node. */
function buildHistogram(
  m: BinnedMatrix,
  features: Uint32Array,
  grad: Gradient,
  target: number,
  rows: Uint32Array | null,
  beg: number,
  end: number,
  h: Float64Array,
): void {
  const { nRow, histPtr, grid, sparse } = m;
  const { data } = grad;
  const base = 2 * target * nRow;
  if (sparse !== null) return addRows(sparse, data, base, rows, beg, end, h);
  for (let b = beg; b < end; b += BLOCK) {
    const n = Math.min(BLOCK, end - b);
    gather(data, base, rows, b, n);
    addBlock(grid!, nRow, histPtr, features, rows, b, n, h);
  }
}

/** Unused single-thread histograms for the next tree of this booster. */
export class HistPool {
  private layout: Uint32Array | null = null;
  private targets = 0;
  private readonly free: NodeHist[] = [];

  forTree(layout: Uint32Array, targets: number, limit: number): NodeHist[] {
    // Even layouts with the same total size may need different ranges cleared for sparse features.
    if (layout !== this.layout || targets !== this.targets) {
      this.free.length = 0;
      this.layout = layout;
      this.targets = targets;
    }
    if (this.free.length > limit) {
      this.free.length = limit;
    }
    return this.free;
  }
}

/** Ownership of the per node histograms with the bookkeeping of the bounded cache. */
class HistCache {
  private readonly histPtr: Uint32Array;
  private readonly targets: number;
  private readonly limit: number;
  private readonly known = new Set<number>();
  private readonly live = new Map<number, NodeHist>();
  private readonly pool: NodeHist[];
  private readonly team: TreeTeam | null;
  private exceeded = false;

  constructor(histPtr: Uint32Array, targets: number, limit: number, team: TreeTeam | null, pool: HistPool) {
    this.histPtr = histPtr;
    this.targets = targets;
    this.limit = limit;
    this.team = team;
    // A team already reuses shared slabs. Its slot assignments last only one tree.
    this.pool = team === null ? pool.forTree(histPtr, targets, limit) : [];
  }

  get(nid: number): NodeHist {
    return this.live.get(nid)!;
  }

  /** The team and the dense kernel overwrite the histogram. Only the JS loops need it empty. */
  allocate(nid: number, overwrite: boolean): NodeHist {
    let h = this.pool.pop();
    if (this.team !== null) h ??= this.team.allocate();
    else if (h === undefined) {
      const size = 2 * this.histPtr[this.histPtr.length - 1]!;
      h = { sums: Array.from({ length: this.targets }, () => new Float64Array(size)), used: null };
    } else if (!overwrite) {
      for (const a of h.sums) {
        clearFeatures(a, h.used, this.histPtr);
      }
      h.used = null;
    }
    this.known.add(nid);
    this.live.set(nid, h);
    return h;
  }

  release(nid: number): void {
    const h = this.live.get(nid);
    if (h === undefined) return;
    this.live.delete(nid);
    this.pool.push(h);
  }

  /** Hands the histogram of a parent over to one of its children. */
  transfer(parent: number, child: number): NodeHist {
    const h = this.live.get(parent)!;
    this.live.delete(parent);
    this.known.add(child);
    this.live.set(child, h);
    return h;
  }

  /**
   * Makes room for `count` nodes and tells which parents still have a histogram. Parents that were
   * evicted make both of their children scan the rows.
   */
  reserve(count: number): (parent: number) => boolean {
    const fits = count + this.known.size <= this.limit;
    if (fits && !this.exceeded) return () => true;
    if (!fits) {
      this.known.clear();
      for (const nid of [...this.live.keys()]) this.release(nid);
      this.exceeded = true;
    }
    return (parent) => this.known.has(parent);
  }
}

export interface GrowInput {
  readonly bins: BinnedMatrix;
  readonly pool: HistPool;
  readonly isCat: Uint8Array | null;
  readonly param: TreeParams;
  readonly evaluator: HistEvaluator;
  readonly grad: Gradient;
  /** `hist` sums the first feature of dense data to get the root statistics, `approx` sums rows. */
  readonly rootFromHist: boolean;
}

/** Result of growing one tree: which leaf every row ended up in. The next tree on the same bins may use its memory. */
export class RowPartition {
  readonly rows: Uint32Array;
  begin: number[];
  end: number[];
  private readonly team: TreeTeam | null;

  constructor(nRow: number, team: TreeTeam | null, kernel: HistKernel | null) {
    this.team = team;
    const rows = team?.rows ?? kernel?.rows ?? new Uint32Array(nRow);
    for (let i = 0; i < nRow; ++i) rows[i] = i;
    this.rows = rows;
    this.begin = [0];
    this.end = [nRow];
  }

  size(nid: number): number {
    return this.end[nid]! - this.begin[nid]!;
  }

  /** Leaf of every row. */
  positions(tree: RegTree): Int32Array {
    if (this.team !== null) {
      const leaves: { nid: number; begin: number; end: number }[] = [];
      for (let nid = 0; nid < tree.numNodes; ++nid) if (tree.isLeaf(nid)) leaves.push({ nid, begin: this.begin[nid]!, end: this.end[nid]! });
      return this.team.positions(leaves);
    }
    const out = new Int32Array(this.rows.length);
    for (let nid = 0; nid < tree.numNodes; ++nid) {
      if (!tree.isLeaf(nid)) continue;
      for (let i = this.begin[nid]!; i < this.end[nid]!; ++i) out[this.rows[i]!] = nid;
    }
    return out;
  }
}

/** Tells for every bin of the split feature, and for missing values at the end, whether its rows go left. */
function sides(m: BinnedMatrix, tree: RegTree, nid: number, isCat: Uint8Array | null): Uint8Array {
  const f = tree.splitIndex[nid]!;
  const lo = m.cuts.ptrs[f]!;
  const nb = m.cuts.ptrs[f + 1]! - lo;
  const goLeft = new Uint8Array(nb + 1);
  if (isCat !== null && isCat[f]) {
    const bits = tree.catBits[nid]!;
    for (let b = 0; b < nb; ++b) goLeft[b] = categoryGoesRight(bits, m.cuts.values[lo + b]!) ? 0 : 1;
  } else {
    const v = tree.splitCond[nid]!;
    for (let b = 0; b < nb && m.cuts.values[lo + b]! <= v; ++b) goLeft[b] = 1;
  }
  goLeft[nb] = tree.defaultLeft[nid]!;
  return goLeft;
}

/** Stable partition of a node's rows. Returns where those that go right begin. */
function splitRows(
  { rows }: RowPartition,
  scratch: Uint32Array,
  m: BinnedMatrix,
  f: number,
  goLeft: Uint8Array,
  beg: number,
  end: number,
): number {
  if (m.kernel !== null) return m.kernel.split(f, goLeft, beg, end, scratch);
  let l = beg;
  let r = 0;
  const { grid, sparse } = m;
  if (grid !== null) {
    const base = f * m.nRow;
    for (let i = beg; i < end; ++i) {
      const row = rows[i]!;
      const s = goLeft[grid[base + row]!]!;
      rows[l] = row;
      scratch[r] = row;
      l += s;
      r += 1 - s;
    }
  } else {
    for (let i = beg; i < end; ++i) {
      const row = rows[i]!;
      if (goLeft[binOf(sparse!, row, f)] === 1) rows[l++] = row;
      else scratch[r++] = row;
    }
  }
  rows.set(r === scratch.length ? scratch : scratch.subarray(0, r), l);
  return l;
}

/** Nodes that still have the histogram of their parent, with the sibling to subtract. */
export type Siblings = Map<number, number>;

/** Gradient statistics of all rows from the bins of the first feature. The order of the sum counts for the last bits. */
function sumFirstFeature(bins: BinnedMatrix, grad: Gradient, features: Uint32Array, root: readonly Float64Array[]): Float64Array {
  const { n, k } = grad;
  const sum = new Float64Array(2 * k);
  // If column sampling left the first feature out, only its bins need temporary storage.
  const size = 2 * bins.cuts.ptrs[1]!;
  const first = features.includes(0) ? null : new Uint32Array(1);
  const scratch = first === null ? null : new Float64Array(size);
  for (let t = 0; t < k; ++t) {
    const h = scratch ?? root[t]!;
    if (first !== null) {
      buildHistogram(bins, first, grad, t, null, 0, n, h.fill(0));
    }
    for (let b = 0; b < size; b += 2) {
      sum[2 * t]! += h[b]!;
      sum[2 * t + 1]! += h[b + 1]!;
    }
  }
  return sum;
}

function sumRows({ n, k, data }: Gradient): Float64Array {
  const sum = new Float64Array(2 * k);
  for (let t = 0; t < k; ++t) {
    let g = 0;
    let h = 0;
    for (let i = 0, p = 2 * t * n; i < n; ++i, p += 2) {
      g += data[p]!;
      h += data[p + 1]!;
    }
    sum[2 * t] = g;
    sum[2 * t + 1] = h;
  }
  return sum;
}

/** Grows one tree. The caller finalizes the leaves. */
export function growTree(input: GrowInput, tree: RegTree): RowPartition {
  const { bins, isCat, param, evaluator, grad, rootFromHist } = input;
  const { n, k } = grad;
  const features = evaluator.treeFeatures;
  const team = bins.shared?.team(features, grad, param) ?? null;
  const part = new RowPartition(n, team, bins.kernel);
  const scratch = new Uint32Array(team === null ? n : 0);
  bins.kernel?.load(grad);
  const { cuts, histPtr } = bins;
  const cache = new HistCache(histPtr, k, param.maxCachedHistNode, team, input.pool);
  const driver = new Driver(param, k, tree.numTargets);

  const build = (nodes: readonly number[]): void => {
    if (team !== null) {
      return team.build(nodes.map((nid): HistRequest => ({ hist: cache.allocate(nid, true), begin: part.begin[nid]!, end: part.end[nid]! })));
    }
    const rows = nodes[0] === 0 ? null : part.rows;
    for (const nid of nodes) {
      const begin = part.begin[nid]!;
      const end = part.end[nid]!;
      const kernel = bins.kernel?.worthwhile(end - begin, features.length) ? bins.kernel : null;
      const hist = cache.allocate(nid, kernel !== null);
      for (let t = 0; t < k; ++t) {
        if (kernel !== null) {
          kernel.build(histPtr, features, grad, t, begin, end, hist.sums[t]!);
        } else {
          buildHistogram(bins, features, grad, t, rows, begin, end, hist.sums[t]!);
        }
      }
      hist.used = usedFeatures(bins, rows, begin, end);
    }
  };
  const takeOff = (h: NodeHist, { sums, used }: NodeHist): void => {
    for (let t = 0; t < k; ++t) {
      const x = h.sums[t]!;
      const y = sums[t]!;
      if (used === null && features.length === bins.nCol) subtract(x, y, 0, x.length);
      else for (const f of features) if (used === null || used[f] === 1) subtract(x, y, 2 * histPtr[f]!, 2 * histPtr[f + 1]!);
    }
  };

  cache.reserve(1);
  build([0]);
  const rootSum = rootFromHist && bins.isDense ? sumFirstFeature(bins, grad, features, cache.get(0).sums) : sumRows(grad);
  let rootHess = 0;
  for (let t = 0; t < k; ++t) rootHess = Math.fround(rootHess + Math.fround(rootSum[2 * t + 1]!));
  tree.setRoot(evaluator.initRoot(rootSum), rootHess);

  const info = { cuts, histPtr, isCat };
  const hists = (nid: number): NodeHist => cache.get(nid);
  const evaluate = (entries: ExpandEntry[], siblings: Siblings): void =>
    evaluator.evaluate(entries, hists, info, team?.search(evaluator.bounds, hists, siblings) ?? null);
  const root = makeEntry(0, 0, k);
  evaluate([root], new Map());
  driver.pushRoot(root);

  /** Fills the histograms of the children of these nodes, finds their best splits and queues them. */
  const open = (parents: readonly ExpandEntry[], hasHist: (parent: number) => boolean): void => {
    const best: ExpandEntry[] = [];
    const scan: number[] = [];
    const siblings: Siblings = new Map();
    for (const e of parents) {
      const l = tree.left[e.nid]!;
      const r = l + 1;
      const fewerRight = hessian(e.split.rightSum) < hessian(e.split.leftSum);
      const small = fewerRight ? r : l;
      const large = fewerRight ? l : r;
      scan.push(small);
      if (hasHist(e.nid)) siblings.set(large, small);
      else scan.push(large);
      best.push(makeEntry(l, e.depth + 1, k), makeEntry(r, e.depth + 1, k));
    }
    build(scan);
    for (const [large, small] of siblings) {
      const hist = cache.transfer(tree.parent[large]!, large);
      if (team === null) takeOff(hist, cache.get(small));
    }
    evaluate(best, siblings);
    for (const e of best) {
      // Queued splits own their sums. Only their children can need the full histogram again.
      if (!driver.push(e) || !driver.childrenMaySplit(e)) {
        cache.release(e.nid);
      }
    }
  };

  const rejected: ExpandEntry[] = [];
  for (;;) {
    const accepted = driver.pop(rejected);
    for (const e of rejected) cache.release(e.nid);
    rejected.length = 0;
    if (accepted.length === 0) break;
    for (const e of accepted) evaluator.apply(e, tree);
    const requests = accepted.map(({ nid }) => ({
      feature: tree.splitIndex[nid]!,
      goLeft: sides(bins, tree, nid, isCat),
      begin: part.begin[nid]!,
      end: part.end[nid]!,
    }));
    const middles =
      team?.split(requests) ?? requests.map((r) => splitRows(part, scratch, bins, r.feature, r.goLeft, r.begin, r.end));
    accepted.forEach(({ nid }, i) => {
      const l = tree.left[nid]!;
      part.begin[l] = part.begin[nid]!;
      part.end[l] = middles[i]!;
      part.begin[l + 1] = middles[i]!;
      part.end[l + 1] = part.end[nid]!;
    });
    const parents: ExpandEntry[] = [];
    for (const e of accepted) {
      if (driver.childrenMaySplit(e)) parents.push(e);
      else cache.release(e.nid);
    }
    if (parents.length === 0) continue;
    const hasHist = cache.reserve(2 * parents.length);
    // Several threads take whole levels. One thread finishes two siblings while the cache of the processor holds them.
    if (team !== null) open(parents, hasHist);
    else for (const e of parents) open([e], hasHist);
  }
  return part;
}
