/** Expansion queue that decides which node is split next. */
import type { TreeParams } from './params.ts';
import type { ExpandEntry } from './split.ts';

const f32 = Math.fround;
const MAX_BATCH = 256;

/** Binary heap, `before(a, b)` is true when `a` leaves the queue first. */
class Heap<T> {
  private readonly items: T[] = [];
  private readonly before: (a: T, b: T) => boolean;

  constructor(before: (a: T, b: T) => boolean) {
    this.before = before;
  }

  get size(): number {
    return this.items.length;
  }

  peek(): T {
    return this.items[0]!;
  }

  push(v: T): void {
    const a = this.items;
    let i = a.length;
    a.push(v);
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (!this.before(v, a[p]!)) break;
      a[i] = a[p]!;
      i = p;
    }
    a[i] = v;
  }

  pop(): T {
    const a = this.items;
    const top = a[0]!;
    const v = a.pop()!;
    const n = a.length;
    if (n > 0) {
      let i = 0;
      for (;;) {
        let c = 2 * i + 1;
        if (c >= n) break;
        if (c + 1 < n && this.before(a[c + 1]!, a[c]!)) ++c;
        if (!this.before(a[c]!, v)) break;
        a[i] = a[c]!;
        i = c;
      }
      a[i] = v;
    }
    return top;
  }
}

function depthWise(a: ExpandEntry, b: ExpandEntry): boolean {
  return a.nid < b.nid;
}

function lossGuide(a: ExpandEntry, b: ExpandEntry): boolean {
  const x = a.split.lossChg;
  const y = b.split.lossChg;
  return x === y ? a.nid < b.nid : x > y;
}

export class Driver {
  private readonly p: TreeParams;
  private readonly minSplitLoss: number;
  private readonly minChildHess: number;
  private readonly queue: Heap<ExpandEntry>;
  private numLeaves = 1;

  constructor(p: TreeParams, splitTargets: number, targets: number) {
    this.p = p;
    this.minSplitLoss = f32(p.minSplitLoss * f32(f32(splitTargets) / f32(targets)));
    this.minChildHess = 2 * p.minChildWeight * splitTargets;
    this.queue = new Heap(p.growPolicy === 'depthwise' ? depthWise : lossGuide);
  }

  pushRoot(e: ExpandEntry): void {
    this.queue.push(e);
  }

  push(e: ExpandEntry): boolean {
    if (!(e.split.lossChg > 0)) return false;
    this.queue.push(e);
    return true;
  }

  /** Next batch of nodes to split. `rejected` receives the nodes that stay leaves. */
  pop(rejected: ExpandEntry[]): ExpandEntry[] {
    const out: ExpandEntry[] = [];
    const q = this.queue;
    const one = (): void => {
      const e = q.pop();
      if (this.valid(e)) {
        ++this.numLeaves;
        out.push(e);
      } else {
        rejected.push(e);
      }
    };
    if (this.p.growPolicy === 'lossguide') {
      if (q.size > 0) one();
      return out;
    }
    while (q.size > 0 && out.length === 0) {
      const { depth } = q.peek();
      do one();
      while (q.size > 0 && q.peek().depth === depth && out.length < MAX_BATCH);
    }
    return out;
  }

  private valid(e: ExpandEntry): boolean {
    const { p } = this;
    const loss = e.split.lossChg;
    if (!(loss > 0) || loss < this.minSplitLoss) return false;
    if (p.maxDepth > 0 && e.depth === p.maxDepth) return false;
    return !(p.maxLeaves > 0 && this.numLeaves === p.maxLeaves);
  }

  /** Whether the children of an accepted node can be split again. */
  childrenMaySplit(e: ExpandEntry): boolean {
    const { p } = this;
    if (p.maxDepth > 0 && e.depth + 1 >= p.maxDepth) return false;
    if (p.maxLeaves > 0 && this.numLeaves >= p.maxLeaves) return false;
    return hessian(e.split.leftSum) >= this.minChildHess || hessian(e.split.rightSum) >= this.minChildHess;
  }
}

/** Sum of the hessians of an interleaved gradient sum. */
export function hessian(sum: Float64Array): number {
  let h = 0;
  for (let i = 1; i < sum.length; i += 2) h += sum[i]!;
  return h;
}
