/** Which splits and weights the constraints of a tree allow. */
import { FLT_MAX } from '../math/float.ts';
import { hasMonotone, type TreeParams } from './params.ts';

const f32 = Math.fround;

/** Per node weight bounds that enforce monotone constraints. */
export class MonotoneBounds {
  readonly active: boolean;
  readonly targets: number;
  private readonly constraint: Int32Array;
  private lower = new Float32Array(0);
  private upper = new Float32Array(0);

  constructor(p: TreeParams, nCol: number, targets: number) {
    this.active = hasMonotone(p);
    this.targets = targets;
    this.constraint = new Int32Array(nCol);
    for (let i = 0; i < p.monotoneConstraints.length && i < nCol; ++i) {
      this.constraint[i] = p.monotoneConstraints[i]!;
    }
    if (this.active) this.ensure(256);
  }

  private ensure(nodes: number): void {
    const n = nodes * this.targets;
    if (this.lower.length >= n) return;
    const cap = Math.max(n, this.lower.length * 2);
    const lo = new Float32Array(cap).fill(-FLT_MAX);
    const hi = new Float32Array(cap).fill(FLT_MAX);
    lo.set(this.lower);
    hi.set(this.upper);
    this.lower = lo;
    this.upper = hi;
  }

  constraintOf(fidx: number): number {
    return this.active ? this.constraint[fidx]! : 0;
  }

  /** Copies the bounds of a node to `out`, all lower ones first. */
  save(nid: number, out: Float32Array, at: number): void {
    if (!this.active) return;
    const { targets: k } = this;
    out.set(this.lower.subarray(nid * k, (nid + 1) * k), at);
    out.set(this.upper.subarray(nid * k, (nid + 1) * k), at + k);
  }

  /** Takes the bounds of a node from {@link save}. */
  load(nid: number, from: Float32Array, at: number): void {
    if (!this.active) return;
    const { targets: k } = this;
    this.ensure(nid + 1);
    this.lower.set(from.subarray(at, at + k), nid * k);
    this.upper.set(from.subarray(at + k, at + 2 * k), nid * k);
  }

  clamp(nid: number, t: number, w: number): number {
    if (!this.active) return w;
    const i = nid * this.targets + t;
    if (w < this.lower[i]!) return this.lower[i]!;
    if (w > this.upper[i]!) return this.upper[i]!;
    return w;
  }

  ordered(fidx: number, l: number, r: number): boolean {
    const c = this.constraint[fidx]!;
    return c === 0 || (c > 0 && l <= r) || (c < 0 && l >= r);
  }

  addSplit(nid: number, left: number, right: number, fidx: number, lw: ArrayLike<number>, rw: ArrayLike<number>): void {
    if (!this.active) return;
    this.ensure(Math.max(left, right) + 1);
    const k = this.targets;
    const { lower, upper } = this;
    for (let t = 0; t < k; ++t) {
      const p = nid * k + t;
      const l = left * k + t;
      const r = right * k + t;
      lower[l] = lower[p]!;
      upper[l] = upper[p]!;
      lower[r] = lower[p]!;
      upper[r] = upper[p]!;
      const mid = f32(lw[t]! + f32(0.5 * f32(rw[t]! - lw[t]!)));
      const c = this.constraint[fidx]!;
      if (c < 0) {
        lower[l] = mid;
        upper[r] = mid;
      } else if (c > 0) {
        upper[l] = mid;
        lower[r] = mid;
      }
    }
  }
}

/** Tracks which features may be used below each node. */
export class InteractionConstraints {
  private readonly groups: Set<number>[] | null;
  private allowed: (Set<number> | null)[] = [null];
  private splits: Set<number>[] = [new Set()];

  constructor(groups: number[][] | null) {
    this.groups = groups === null || groups.length === 0 ? null : groups.map((g) => new Set(g));
  }

  get active(): boolean {
    return this.groups !== null;
  }

  allows(nid: number, fidx: number): boolean {
    if (this.groups === null) return true;
    const a = this.allowed[nid];
    return a === null || a === undefined ? nid === 0 : a.has(fidx);
  }

  split(nid: number, fidx: number, left: number, right: number): void {
    if (this.groups === null) return;
    const path = new Set(this.splits[nid]);
    path.add(fidx);
    const size = Math.max(left, right) + 1;
    this.splits.length = size;
    // Sets survive between the trees of one `approx` update, their content is merged.
    this.allowed.length = size;
    this.splits[left] = path;
    this.splits[right] = path;
    for (const nidx of [left, right]) {
      const allowed = new Set(this.allowed[nidx] ?? []);
      for (const f of path) allowed.add(f);
      for (const g of this.groups) {
        let all = true;
        for (const f of path) if (!g.has(f)) all = false;
        if (all) for (const f of g) allowed.add(f);
      }
      this.allowed[nidx] = allowed;
    }
  }
}
