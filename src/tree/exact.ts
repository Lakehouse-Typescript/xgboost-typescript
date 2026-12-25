/** Exact greedy tree construction on sorted columns. */
import type { Dataset } from '../data/dataset.ts';
import { unsupported } from '../errors.ts';
import { FLT_EPSILON } from '../math/float.ts';
import type { Mt19937 } from '../math/random.ts';
import { isShared, scoped } from '../threads/memory.ts';
import { InteractionConstraints } from './constraints.ts';
import { ColumnTeam } from './exact-team.ts';
import { thresholdLossChange } from './gain.ts';
import type { TreeParams } from './params.ts';
import type { RegTree } from './regtree.ts';
import { ColumnSampler, type Gradient } from './sampler.ts';
import { BACKWARD, ColumnScanner, FORWARD } from './scanner.ts';

/** Statistics that the tree gets for all of its nodes at the end. */
const LATER = { lossChg: 0, parentWeight: [0], parentHess: 0, leftWeight: [0], leftHess: 0, rightWeight: [0], rightHess: 0 };

class ExactBuilder {
  private readonly p: TreeParams;
  private readonly data: Dataset;
  private readonly grad: Gradient;
  private readonly interactions: InteractionConstraints;
  private readonly sampler: ColumnSampler;
  private readonly position: Int32Array;
  private readonly scanner: ColumnScanner;
  private readonly team: ColumnTeam | null;

  constructor(p: TreeParams, data: Dataset, grad: Gradient, rng: Mt19937, sampler: ColumnSampler) {
    this.p = p;
    this.data = data;
    this.grad = grad;
    this.interactions = new InteractionConstraints(p.interactionConstraints);
    this.sampler = sampler;
    const { n } = grad;
    this.team = ColumnTeam.create(p, data, grad.data);
    this.position = this.team?.position ?? new Int32Array(n);
    this.scanner = new ColumnScanner(p, data.nCol, grad.data, this.position);
    for (let i = 0; i < n; ++i) if (grad.data[2 * i + 1]! < 0) this.reject(i);
    if (p.subsample < 1) {
      for (let i = 0; i < n; ++i) if (this.position[i]! >= 0 && !(rng.uniformF64() < p.subsample)) this.reject(i);
    }
    sampler.init(rng, data.nCol, data.featureWeights, p);
  }

  private reject(row: number): void {
    this.position[row] = ~this.position[row]!;
  }

  private initStats(nodes: number[], boundsOf: (nid: number) => number, numNodes: number): void {
    const { position, scanner } = this;
    const t = scanner.nodes;
    t.resize(numNodes);
    const { n, data } = this.grad;
    for (let i = 0; i < n; ++i) {
      const nid = position[i]!;
      if (nid < 0) continue;
      t.sumG[nid]! += data[2 * i]!;
      t.sumH[nid]! += data[2 * i + 1]!;
    }
    for (const nid of nodes) {
      const g = t.sumG[nid]!;
      const h = t.sumH[nid]!;
      const w = scanner.weightOf(boundsOf(nid), g, h);
      t.weight[nid] = w;
      t.gain[nid] = scanner.gainGivenWeight(g, h, w);
    }
  }

  build(tree: RegTree): Int32Array {
    const { p } = this;
    const { nodes: t, bounds } = this.scanner;
    if (p.maxDepth <= 0) throw unsupported('The exact tree method needs a depth limit, set `maxDepth` above 0.');
    let level = [0];
    this.initStats(level, () => 0, 1);
    for (let depth = 0; depth < p.maxDepth; ++depth) {
      this.findSplits(depth, level, tree);
      this.move(level, tree);
      const next: number[] = [];
      for (const nid of level) if (!tree.isLeaf(nid)) next.push(tree.left[nid]!, tree.right[nid]!);
      this.initStats(next, (nid) => tree.parent[nid]!, tree.numNodes);
      for (const nid of level) {
        if (tree.isLeaf(nid)) continue;
        const l = tree.left[nid]!;
        const r = tree.right[nid]!;
        const f = t.feature[nid]!;
        bounds.addSplit(nid, l, r, f, [t.weight[l]!], [t.weight[r]!]);
        this.interactions.split(nid, f, l, r);
      }
      level = next;
      if (level.length === 0) break;
    }
    for (let nid = 0; nid < tree.numNodes; ++nid) {
      tree.lossChg[nid] = t.loss[nid]!;
      tree.baseWeight[nid] = t.weight[nid]!;
      tree.sumHess[nid] = t.sumH[nid]!;
    }
    tree.finalizeLeaves(p.learningRate);
    const out = this.position;
    for (let i = 0; i < out.length; ++i) if (out[i]! < 0) out[i] = ~out[i]!;
    return out;
  }

  private findSplits(depth: number, level: number[], tree: RegTree): void {
    const columns = this.data.sortedColumns();
    const density = this.data.columnDensity();
    const { optDenseCol, defaultDirection } = this.p;
    const features = this.sampler.featureSet(depth);
    const ways = Uint8Array.from(features, (f) => {
      const b = columns.colPtr[f]!;
      const e = columns.colPtr[f + 1]!;
      const constant = e > b && columns.value[b]! === columns.value[e - 1]!;
      const forward = defaultDirection === 'learn' ? density[f]! < optDenseCol && !constant : defaultDirection === 'right';
      return (forward ? FORWARD : 0) | (defaultDirection === 'right' ? 0 : BACKWARD);
    });
    const { scanner, interactions } = this;
    if (this.team?.search(scanner, level, features, ways, interactions) !== true) {
      features.forEach((f, i) => scanner.scan(columns, f, level, level.filter((nid) => interactions.allows(nid, f)), ways[i]!));
    }
    const t = scanner.nodes;
    for (const nid of level) {
      if (!(thresholdLossChange(t.loss[nid]!, t.gain[nid]!, FLT_EPSILON) > 0)) {
        tree.setLeaf(nid, 0);
        continue;
      }
      const split = { nid, feature: t.feature[nid]!, value: t.value[nid]!, defaultLeft: t.backward[nid] === 1, catBits: null };
      tree.expand({ ...split, ...LATER }, 0);
    }
  }

  /** Sends rows to the children, or marks them finished when their node stays a leaf. */
  private move(level: number[], tree: RegTree): void {
    const { position } = this;
    const m = this.data.table;
    const n = position.length;
    const set = (r: number, nid: number): void => {
      position[r] = position[r]! < 0 ? ~nid : nid;
    };
    const settle = (r: number, nid: number): void => {
      if (tree.isLeaf(nid)) {
        if (tree.right[nid] === -1) position[r] = ~nid;
      } else {
        set(r, tree.defaultChild(nid));
      }
    };
    if (m.kind === 'dense') {
      for (let r = 0; r < n; ++r) {
        const nid = position[r]! < 0 ? ~position[r]! : position[r]!;
        if (tree.isLeaf(nid)) {
          settle(r, nid);
          continue;
        }
        const v = m.values[r * m.nCol + tree.splitIndex[nid]!]!;
        if (v !== v) set(r, tree.defaultChild(nid));
        else set(r, v < tree.splitCond[nid]! ? tree.left[nid]! : tree.right[nid]!);
      }
      return;
    }
    const features = [...new Set(level.filter((nid) => !tree.isLeaf(nid)).map((nid) => tree.splitIndex[nid]!))];
    const c = this.data.sortedColumns();
    for (const f of features) {
      for (let j = c.colPtr[f]!; j < c.colPtr[f + 1]!; ++j) {
        const r = c.row[j]!;
        const nid = position[r]! < 0 ? ~position[r]! : position[r]!;
        if (tree.isLeaf(nid) || tree.splitIndex[nid] !== f) continue;
        set(r, c.value[j]! < tree.splitCond[nid]! ? tree.left[nid]! : tree.right[nid]!);
      }
    }
    for (let r = 0; r < n; ++r) settle(r, position[r]! < 0 ? ~position[r]! : position[r]!);
  }
}

/** Grows trees with the `grow_colmaker` updater and returns the leaf of every row. */
export function growExact(
  p: TreeParams,
  data: Dataset,
  grad: Gradient,
  trees: readonly RegTree[],
  rng: Mt19937,
): Int32Array[] {
  if (data.isCat !== null) throw unsupported('Categorical features need the `hist` or `approx` tree method.');
  if (p.colsampleBynode !== 1) throw unsupported('`colsampleBynode` needs the `hist` or `approx` tree method.');
  if (p.subsample < 1 && p.samplingMethod !== 'uniform') {
    throw unsupported('Gradient based sampling needs the `hist` tree method.');
  }
  const sampler = new ColumnSampler();
  return trees.map((tree) =>
    scoped(() => {
      const position = new ExactBuilder(p, data, grad, rng, sampler).build(tree);
      return isShared(position) ? position.slice() : position;
    }),
  );
}
