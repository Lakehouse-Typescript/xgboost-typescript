/** Decision tree storage for scalar and vector leaves. */
import { invalidCat } from '../data/cuts.ts';
import { FLT_DENORM_MIN } from '../math/float.ts';

const f32 = Math.fround;
/** Split index that marks a node removed by pruning. */
const DELETED = 0x7fffffff;
/** Parent index stored for the root of scalar trees. */
const ROOT_PARENT = 0x7fffffff;

export interface SplitUpdate {
  nid: number;
  feature: number;
  value: number;
  defaultLeft: boolean;
  /** Bit set of the categories that go right, null for numerical splits. */
  catBits: Uint32Array | null;
  lossChg: number;
  parentWeight: ArrayLike<number>;
  parentHess: number;
  leftWeight: ArrayLike<number>;
  leftHess: number;
  rightWeight: ArrayLike<number>;
  rightHess: number;
}

/** A regression tree in struct-of-arrays layout. Node 0 is the root. */
export class RegTree {
  readonly numFeature: number;
  /** Width of a leaf, 1 for ordinary trees. */
  readonly numTargets: number;
  /** Number of gradient targets the structure was grown with. */
  numSplitTargets: number;
  numNodes = 1;
  /** Ids of pruned nodes, reused by later splits. */
  deleted: number[] = [];

  left: Int32Array;
  right: Int32Array;
  parent: Int32Array;
  splitIndex: Uint32Array;
  /** Threshold of split nodes, leaf value of scalar leaves. */
  splitCond: Float32Array;
  defaultLeft: Uint8Array;
  lossChg: Float32Array;
  sumHess: Float32Array;
  /** Weight of every node before shrinkage, `numSplitTargets` values per node. */
  baseWeight: Float32Array;
  isCat: Uint8Array;
  catBits: (Uint32Array | null)[] = [null];
  /** Leaf vectors of vector-leaf trees, `right[leaf]` is the row. */
  leafWeights: Float32Array = new Float32Array(0);

  constructor(numTargets: number, numFeature: number, capacity = 16) {
    this.numTargets = numTargets;
    this.numSplitTargets = numTargets;
    this.numFeature = numFeature;
    this.left = new Int32Array(capacity).fill(-1);
    this.right = new Int32Array(capacity).fill(-1);
    this.parent = new Int32Array(capacity).fill(-1);
    this.splitIndex = new Uint32Array(capacity);
    this.splitCond = new Float32Array(capacity);
    this.defaultLeft = new Uint8Array(capacity);
    this.lossChg = new Float32Array(capacity);
    this.sumHess = new Float32Array(capacity);
    this.baseWeight = new Float32Array(capacity * numTargets);
    this.isCat = new Uint8Array(capacity);
    if (this.isVector) this.splitCond[0] = FLT_DENORM_MIN;
    else this.parent[0] = ROOT_PARENT;
  }

  get isVector(): boolean {
    return this.numTargets > 1;
  }

  private grow(n: number): void {
    if (n <= this.left.length) return;
    const cap = Math.max(n, this.left.length * 2);
    const resize = <T extends Int32Array | Uint32Array | Float32Array | Uint8Array>(a: T, len: number): T => {
      const b = new (a.constructor as new (n: number) => T)(len);
      b.set(a);
      return b;
    };
    const old = this.left.length;
    this.left = resize(this.left, cap).fill(-1, old);
    this.right = resize(this.right, cap).fill(-1, old);
    this.parent = resize(this.parent, cap).fill(-1, old);
    this.splitIndex = resize(this.splitIndex, cap);
    this.splitCond = resize(this.splitCond, cap);
    this.defaultLeft = resize(this.defaultLeft, cap);
    this.lossChg = resize(this.lossChg, cap);
    this.sumHess = resize(this.sumHess, cap);
    this.baseWeight = resize(this.baseWeight, cap * this.numSplitTargets);
    this.isCat = resize(this.isCat, cap);
  }

  private alloc(): number {
    const reuse = this.deleted.pop();
    if (reuse !== undefined) {
      this.splitIndex[reuse] = 0;
      this.defaultLeft[reuse] = 0;
      return reuse;
    }
    const nid = this.numNodes++;
    this.grow(this.numNodes);
    this.catBits.push(null);
    return nid;
  }

  isLeaf(nid: number): boolean {
    return this.left[nid] === -1;
  }
  isDeleted(nid: number): boolean {
    return !this.isVector && this.splitIndex[nid] === DELETED && this.defaultLeft[nid] === 1;
  }
  defaultChild(nid: number): number {
    return this.defaultLeft[nid] === 1 ? this.left[nid]! : this.right[nid]!;
  }
  leafValue(nid: number): number {
    return this.splitCond[nid]!;
  }
  hasCategorical(): boolean {
    for (let i = 0; i < this.numNodes; ++i) if (this.isCat[i]) return true;
    return false;
  }

  setRoot(weight: ArrayLike<number>, sumHess: number): void {
    const k = weight.length;
    if (k !== this.numSplitTargets) {
      this.numSplitTargets = k;
      this.baseWeight = new Float32Array(this.left.length * k);
    }
    for (let t = 0; t < k; ++t) this.baseWeight[t] = weight[t]!;
    this.sumHess[0] = sumHess;
    this.lossChg[0] = 0;
  }

  /** Turns a leaf into a split node and returns the id of the left child. */
  expand(s: SplitUpdate, leafRight = -1): number {
    const { nid } = s;
    const l = this.alloc();
    const r = this.alloc();
    const k = this.numSplitTargets;
    const vector = this.isVector;
    this.left[nid] = l;
    this.right[nid] = r;
    this.parent[l] = nid;
    this.parent[r] = nid;
    this.splitIndex[nid] = s.feature;
    this.splitCond[nid] = s.catBits === null ? s.value : FLT_DENORM_MIN;
    this.defaultLeft[nid] = s.defaultLeft ? 1 : 0;
    this.isCat[nid] = s.catBits === null ? 0 : 1;
    this.catBits[nid] = s.catBits;
    this.left[l] = -1;
    this.left[r] = -1;
    this.right[l] = leafRight;
    this.right[r] = leafRight;
    this.splitCond[l] = vector ? FLT_DENORM_MIN : 0;
    this.splitCond[r] = vector ? FLT_DENORM_MIN : 0;
    this.lossChg[nid] = s.lossChg;
    this.lossChg[l] = 0;
    this.lossChg[r] = 0;
    this.sumHess[nid] = s.parentHess;
    this.sumHess[l] = s.leftHess;
    this.sumHess[r] = s.rightHess;
    for (let t = 0; t < k; ++t) {
      this.baseWeight[nid * k + t] = s.parentWeight[t]!;
      this.baseWeight[l * k + t] = s.leftWeight[t]!;
      this.baseWeight[r * k + t] = s.rightWeight[t]!;
    }
    return l;
  }

  setLeaf(nid: number, value: number, right = -1): void {
    this.splitCond[nid] = value;
    this.left[nid] = -1;
    this.right[nid] = right;
  }

  /** Writes leaf values as `base weight * learning rate`. */
  finalizeLeaves(learningRate: number): void {
    const n = this.numNodes;
    if (!this.isVector) {
      for (let i = 0; i < n; ++i) {
        if (this.isLeaf(i) && !this.isDeleted(i)) this.setLeaf(i, f32(this.baseWeight[i]! * learningRate));
      }
      return;
    }
    const k = this.numTargets;
    const leaves: number[] = [];
    for (let i = 0; i < n; ++i) if (this.isLeaf(i)) leaves.push(i);
    const w = new Float32Array(leaves.length * k);
    leaves.forEach((nid, row) => {
      for (let t = 0; t < k; ++t) w[row * k + t] = this.baseWeight[nid * k + t]!;
    });
    this.setLeafVectors(leaves, w, learningRate);
  }

  setLeafVectors(leaves: number[], weights: Float32Array, learningRate: number): void {
    this.leafWeights = new Float32Array(weights.length);
    for (let i = 0; i < weights.length; ++i) this.leafWeights[i] = weights[i]! * learningRate;
    leaves.forEach((nid, row) => (this.right[nid] = row));
  }

  private deleteNode(nid: number): void {
    const p = this.parent[nid]!;
    if (this.left[p] === nid) this.left[p] = -1;
    else this.right[p] = -1;
    this.deleted.push(nid);
    this.splitIndex[nid] = DELETED;
    this.defaultLeft[nid] = 1;
  }

  /** Removes both children, which must be leaves, and makes the node a leaf. */
  changeToLeaf(nid: number, value: number): void {
    this.deleteNode(this.left[nid]!);
    this.deleteNode(this.right[nid]!);
    this.setLeaf(nid, value);
  }

  depth(nid: number): number {
    let d = 0;
    while (nid !== 0) {
      nid = this.parent[nid]!;
      ++d;
    }
    return d;
  }

  maxDepth(): number {
    let deepest = 0;
    const open = [0, 0];
    while (open.length > 0) {
      const depth = open.pop()!;
      const n = open.pop()!;
      deepest = Math.max(deepest, depth);
      if (!this.isLeaf(n)) open.push(this.left[n]!, depth + 1, this.right[n]!, depth + 1);
    }
    return deepest;
  }

  numLeaves(): number {
    let n = 0;
    for (let i = 0; i < this.numNodes; ++i) if (this.isLeaf(i) && !this.isDeleted(i)) ++n;
    return n;
  }

  /** Visits reachable nodes in the order of the reference implementation (right branch first). */
  walk(fn: (nid: number) => void): void {
    const stack = [0];
    while (stack.length > 0) {
      const nid = stack.pop()!;
      fn(nid);
      if (!this.isLeaf(nid)) stack.push(this.left[nid]!, this.right[nid]!);
    }
  }

  /** Child that a feature value is sent to. NaN means missing. */
  next(nid: number, v: number): number {
    if (v !== v) return this.defaultChild(nid);
    if (this.isCat[nid]) return categoryGoesRight(this.catBits[nid]!, v) ? this.right[nid]! : this.left[nid]!;
    return v < this.splitCond[nid]! ? this.left[nid]! : this.right[nid]!;
  }

  copy(): RegTree {
    const t = new RegTree(this.numTargets, this.numFeature, Math.max(1, this.numNodes));
    const n = this.numNodes;
    t.numNodes = n;
    t.numSplitTargets = this.numSplitTargets;
    t.deleted = this.deleted.slice();
    t.left = this.left.slice(0, n);
    t.right = this.right.slice(0, n);
    t.parent = this.parent.slice(0, n);
    t.splitIndex = this.splitIndex.slice(0, n);
    t.splitCond = this.splitCond.slice(0, n);
    t.defaultLeft = this.defaultLeft.slice(0, n);
    t.lossChg = this.lossChg.slice(0, n);
    t.sumHess = this.sumHess.slice(0, n);
    t.baseWeight = this.baseWeight.slice(0, n * this.numSplitTargets);
    t.isCat = this.isCat.slice(0, n);
    t.catBits = this.catBits.map((b) => (b === null ? null : b.slice()));
    t.leafWeights = this.leafWeights.slice();
    return t;
  }
}

/** Categories inside the bit set go right; unknown and invalid ones go left. */
export function categoryGoesRight(bits: Uint32Array, v: number): boolean {
  if (invalidCat(v)) return false;
  const c = v | 0;
  const word = c >>> 5;
  return word < bits.length && ((bits[word]! >>> (c & 31)) & 1) === 1;
}

/** Category codes contained in a bit set. */
export function bitsToCategories(bits: Uint32Array): number[] {
  const out: number[] = [];
  for (let w = 0; w < bits.length; ++w) {
    for (let b = 0; b < 32; ++b) if ((bits[w]! >>> b) & 1) out.push(w * 32 + b);
  }
  return out;
}

export function categoriesToBits(cats: ArrayLike<number>): Uint32Array {
  let max = 0;
  for (let i = 0; i < cats.length; ++i) max = Math.max(max, cats[i]!);
  const bits = new Uint32Array((max >>> 5) + 1);
  for (let i = 0; i < cats.length; ++i) bits[cats[i]! >>> 5]! |= 1 << (cats[i]! & 31);
  return bits;
}
