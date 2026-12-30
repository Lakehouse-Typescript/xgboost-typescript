/**
 * Weighted quantile sketch. Every arithmetic step is rounded to single precision in the order the
 * reference implementation uses, which makes the resulting histogram cuts identical.
 */
import { introsortIndex, sortFloats } from '../math/sort.ts';

const f32 = Math.fround;

/** A quantile summary: parallel arrays of (rmin, rmax, wmin, value) sorted by value. */
export class Summary {
  size = 0;
  rmin: Float32Array;
  rmax: Float32Array;
  wmin: Float32Array;
  value: Float32Array;

  constructor(capacity = 0) {
    this.rmin = new Float32Array(capacity);
    this.rmax = new Float32Array(capacity);
    this.wmin = new Float32Array(capacity);
    this.value = new Float32Array(capacity);
  }

  reserve(capacity: number): void {
    if (capacity <= this.value.length) return;
    const grow = (a: Float32Array): Float32Array => {
      const b = new Float32Array(capacity);
      b.set(a);
      return b;
    };
    this.rmin = grow(this.rmin);
    this.rmax = grow(this.rmax);
    this.wmin = grow(this.wmin);
    this.value = grow(this.value);
  }

  private set(i: number, rmin: number, rmax: number, wmin: number, value: number): void {
    this.rmin[i] = rmin;
    this.rmax[i] = rmax;
    this.wmin[i] = wmin;
    this.value[i] = value;
  }

  copyFrom(src: Summary): void {
    const n = src.size;
    this.reserve(n);
    this.size = n;
    this.rmin.set(src.rmin.subarray(0, n));
    this.rmax.set(src.rmax.subarray(0, n));
    this.wmin.set(src.wmin.subarray(0, n));
    this.value.set(src.value.subarray(0, n));
  }

  /** Fills the summary from entries sorted by value; `order` may map positions to entries. */
  setFromSorted(value: Float32Array, weight: Float32Array, order: Uint32Array | null, n: number): void {
    this.reserve(n);
    let wsum = 0;
    let size = 0;
    for (let i = 0; i < n; ) {
      const at = order === null ? i : order[i]!;
      const v = value[at]!;
      let w = weight[at]!;
      let j = i + 1;
      for (; j < n; ++j) {
        const bt = order === null ? j : order[j]!;
        if (value[bt]! !== v) break;
        w = f32(w + weight[bt]!);
      }
      const next = f32(wsum + w);
      this.set(size++, wsum, next, w, v);
      wsum = next;
      i = j;
    }
    this.size = size;
  }

  /** With unit weights, one or two distinct values only need their counts as ranks. */
  private setBinary(values: Float32Array, n: number): boolean {
    const a = values[0]!;
    let i = 1;
    while (i < n && values[i] === a) {
      ++i;
    }
    if (i === n) {
      this.reserve(1);
      this.set(0, 0, n, n, a);
      this.size = 1;
      return true;
    }
    const b = values[i]!;
    let count = i;
    while (++i < n) {
      const v = values[i]!;
      // Test both values together to avoid a branch on each binary feature.
      const first = Number(v === a);
      if ((first | Number(v === b)) === 0) {
        return false;
      }
      count += first;
    }
    this.reserve(2);
    const split = a < b ? count : n - count;
    this.set(0, 0, split, split, Math.min(a, b));
    this.set(1, split, n, n - split, Math.max(a, b));
    this.size = 2;
    return true;
  }

  /** Fast path of {@link setFromSorted} for values that all have weight one. */
  setFromUnit(values: Float32Array, n: number): void {
    if (n > 0 && this.setBinary(values, n)) {
      return;
    }
    if (sorted.length < n) {
      sorted = new Float32Array(values.length);
    }
    const value = sortFloats(values, sorted, n);
    this.reserve(n);
    let size = 0;
    for (let i = 0; i < n; ) {
      const v = value[i]!;
      let j = i + 1;
      while (j < n && value[j]! === v) ++j;
      this.set(size++, i, j, j - i, v);
      i = j;
    }
    this.size = size;
  }

  /** Builds a pruned summary from one feature column that is already sorted by value. */
  setPruneSorted(
    value: Float32Array,
    row: Uint32Array,
    begin: number,
    end: number,
    weights: Float32Array,
    maxSize: number,
  ): void {
    this.reserve(maxSize + 1);
    this.size = 0;
    if (begin === end) return;
    let sumTotal = 0;
    let unique = 0;
    for (let i = begin; i < end; ++i) {
      if (i === begin || value[i - 1]! !== value[i]!) ++unique;
      sumTotal += weights[row[i]!]!;
    }
    let rmin = 0;
    let wmin = weights[row[begin]!]!;
    let last = value[begin]!;
    let size = 0;
    if (unique <= maxSize) {
      for (let i = begin + 1; i < end; ++i) {
        const v = value[i]!;
        const w = weights[row[i]!]!;
        if (last === v) {
          wmin += w;
          continue;
        }
        const rmax = rmin + wmin;
        this.set(size++, rmin, rmax, wmin, last);
        rmin = rmax;
        last = v;
        wmin = w;
      }
      this.set(size++, rmin, rmin + wmin, wmin, last);
      this.size = size;
      return;
    }
    let nextGoal = 0;
    for (let i = begin + 1; i < end; ++i) {
      const v = value[i]!;
      const w = weights[row[i]!]!;
      if (last === v) {
        wmin += w;
        continue;
      }
      const rmax = rmin + wmin;
      if (rmax >= nextGoal && size !== maxSize) {
        if (size === 0 || last > this.value[size - 1]!) this.set(size++, rmin, rmax, wmin, last);
        nextGoal = size === maxSize ? sumTotal * 2 + 9.999999747378752e-6 : f32((size * sumTotal) / maxSize);
      }
      rmin = rmax;
      wmin = w;
      last = v;
    }
    if (size === 0 || last > this.value[size - 1]!) this.set(size++, rmin, rmin + wmin, wmin, last);
    this.size = size;
  }

  prune(maxSize: number): void {
    if (maxSize === 0) {
      this.size = 0;
      return;
    }
    const n0 = this.size;
    if (n0 <= maxSize) return;
    if (maxSize === 1) {
      this.size = 1;
      return;
    }
    const { rmin, rmax, wmin, value } = this;
    const begin = rmax[0]!;
    const range = f32(rmin[n0 - 1]! - rmax[0]!);
    const n = maxSize - 1;
    const fn = f32(n);
    const tail = n0 - 1;
    const tr = rmin[tail]!;
    const tR = rmax[tail]!;
    const tw = wmin[tail]!;
    const tv = value[tail]!;
    // The write position never passes the read position, but `left` can be overwritten before it is
    // emitted, so both candidates are held in locals.
    let lr = rmin[1]!;
    let lR = rmax[1]!;
    let lw = wmin[1]!;
    let lv = value[1]!;
    let rr = rmin[2]!;
    let rR = rmax[2]!;
    let rw = wmin[2]!;
    let rv = value[2]!;
    let size = 1;
    let i = 1;
    let lastIdx = 0;
    for (let k = 1; k < n; ++k) {
      const dx2 = f32(2 * f32(f32(f32(k * range) / fn) + begin));
      while (i < n0 - 1 && dx2 >= f32(rR + rr)) {
        ++i;
        lr = rr;
        lR = rR;
        lw = rw;
        lv = rv;
        if (i < n0 - 1) {
          rr = rmin[i + 1]!;
          rR = rmax[i + 1]!;
          rw = wmin[i + 1]!;
          rv = value[i + 1]!;
        }
      }
      if (i === n0 - 1) break;
      if (dx2 < f32(f32(lr + lw) + f32(rR - rw))) {
        if (i !== lastIdx) {
          this.set(size++, lr, lR, lw, lv);
          lastIdx = i;
        }
      } else if (i + 1 !== lastIdx) {
        this.set(size++, rr, rR, rw, rv);
        lastIdx = i + 1;
      }
    }
    if (lastIdx !== n0 - 1) this.set(size++, tr, tR, tw, tv);
    this.size = size;
  }

  /** Merges `other` into this summary. `tmp` is scratch space whose arrays are swapped in. */
  combine(other: Summary, tmp: Summary): void {
    if (other.size === 0) return;
    if (this.size === 0) {
      this.copyFrom(other);
      return;
    }
    const na = this.size;
    const nb = other.size;
    tmp.reserve(Math.max(na + nb, this.value.length));
    const ar = this.rmin;
    const aR = this.rmax;
    const aw = this.wmin;
    const av = this.value;
    const br = other.rmin;
    const bR = other.rmax;
    const bw = other.wmin;
    const bv = other.value;
    const dr = tmp.rmin;
    const dR = tmp.rmax;
    const dw = tmp.wmin;
    const dv = tmp.value;
    let a = 0;
    let b = 0;
    let d = 0;
    let aprev = 0;
    let bprev = 0;
    while (a !== na && b !== nb) {
      if (av[a]! === bv[b]!) {
        dr[d] = ar[a]! + br[b]!;
        dR[d] = aR[a]! + bR[b]!;
        dw[d] = aw[a]! + bw[b]!;
        dv[d] = av[a]!;
        aprev = f32(ar[a]! + aw[a]!);
        bprev = f32(br[b]! + bw[b]!);
        ++a;
        ++b;
      } else if (av[a]! < bv[b]!) {
        dr[d] = ar[a]! + bprev;
        dR[d] = aR[a]! + f32(bR[b]! - bw[b]!);
        dw[d] = aw[a]!;
        dv[d] = av[a]!;
        aprev = f32(ar[a]! + aw[a]!);
        ++a;
      } else {
        dr[d] = br[b]! + aprev;
        dR[d] = bR[b]! + f32(aR[a]! - aw[a]!);
        dw[d] = bw[b]!;
        dv[d] = bv[b]!;
        bprev = f32(br[b]! + bw[b]!);
        ++b;
      }
      ++d;
    }
    if (a !== na) {
      const brmax = bR[nb - 1]!;
      for (; a !== na; ++a, ++d) {
        dr[d] = ar[a]! + bprev;
        dR[d] = aR[a]! + brmax;
        dw[d] = aw[a]!;
        dv[d] = av[a]!;
      }
    }
    if (b !== nb) {
      const armax = aR[na - 1]!;
      for (; b !== nb; ++b, ++d) {
        dr[d] = br[b]! + aprev;
        dR[d] = bR[b]! + armax;
        dw[d] = bw[b]!;
        dv[d] = bv[b]!;
      }
    }
    // Repair rounding damage so that ranks stay monotone.
    let prevMin = 0;
    let prevMax = 0;
    for (let i = 0; i < d; ++i) {
      if (dr[i]! < prevMin) dr[i] = prevMin;
      else prevMin = dr[i]!;
      if (dR[i]! < prevMax) dR[i] = prevMax;
      const next = f32(dr[i]! + dw[i]!);
      if (dR[i]! < next) dR[i] = next;
      prevMax = dR[i]!;
    }
    this.rmin = dr;
    this.rmax = dR;
    this.wmin = dw;
    this.value = dv;
    this.size = d;
    tmp.rmin = ar;
    tmp.rmax = aR;
    tmp.wmin = aw;
    tmp.value = av;
  }

  /** Bin boundaries for at most `maxBin` bins. */
  queryCuts(maxBin: number, out: number[]): void {
    const n = this.size;
    const { rmin, rmax, wmin, value } = this;
    if (n === 0) {
      out.push(f32(1e-5));
      return;
    }
    const advance = (cursor: number, v: number): number => {
      while (cursor < n && value[cursor]! <= v) ++cursor;
      return cursor;
    };
    let last = value[0]!;
    let next = advance(1, last);
    if (n <= maxBin) {
      while (next < n) {
        last = value[next]!;
        out.push(last);
        next = advance(next + 1, last);
      }
    } else {
      const total = rmax[n - 1]!;
      let q = 0;
      for (let i = 1; i < maxBin; ++i) {
        const rank2 = 2 * ((i * total) / maxBin);
        while (q < n - 2 && rank2 >= f32(rmin[q + 1]! + rmax[q + 1]!)) ++q;
        const mid = f32(f32(rmin[q]! + wmin[q]!) + f32(rmax[q + 1]! - wmin[q + 1]!));
        let cpt = rank2 < mid ? value[q]! : value[q + 1]!;
        if (cpt <= last) {
          next = advance(next, last);
          if (next === n) break;
          cpt = value[next]!;
        } else if (next < n && value[next]! <= cpt) {
          next = advance(next + 1, cpt);
        }
        out.push(cpt);
        last = cpt;
      }
    }
    out.push(cutAbove(value[n - 1]!));
  }
}

/** The last boundary of a column with this maximum. */
export const cutAbove = (most: number): number => f32(most + f32(Math.abs(most) + f32(1e-5)));

function limitSizeLevel(maxn: number, eps: number): number {
  if (maxn === 0) return 1;
  const internal = eps / 2;
  let level = 1;
  for (;;) {
    const limit = Math.min(maxn, Math.ceil(level / internal) + 1);
    if (2 ** level * limit >= maxn) return limit;
    ++level;
  }
}

function sketchEpsilon(maxBins: number, n: number): number {
  return 1 / Math.min(maxBins, Math.max(1, n));
}

/** Largest summary that is kept for the final cut query. */
function summaryBudget(maxBins: number, n: number): number {
  return limitSizeLevel(n, sketchEpsilon(maxBins, n));
}

/** Scratch space for sorting. */
let sorted = new Float32Array(0);

/** Streaming sketch of one feature. */
export class QuantileSketch {
  private readonly limit: number;
  private qv: Float32Array;
  private readonly qw: Float32Array;
  private readonly unit: boolean;
  private qn = 0;
  private count = 0;
  private levels: Summary[] = [];
  private tmp: Summary;
  private readonly work = new Summary();

  /**
   * @param maxn number of non-missing values in the column
   * @param unit true when every weight is one and no value is -0, which makes the order of equal values irrelevant
   */
  constructor(maxn: number, maxBins: number, unit: boolean) {
    this.limit = limitSizeLevel(maxn, sketchEpsilon(maxBins, maxn));
    const cap = Math.min(this.limit * 2, Math.max(1, maxn));
    this.unit = unit && maxn <= 16777216;
    this.qv = new Float32Array(cap);
    this.qw = new Float32Array(this.unit ? 0 : cap);
    this.tmp = new Summary();
  }

  /** Pushes `value[at]`, `value[at + stride]`, ... skipping NaN. */
  pushStrided(value: Float32Array, at: number, stride: number, n: number, weight: Float32Array | null, row: number): void {
    const { qv, qw } = this;
    const max = this.limit * 2;
    if (this.unit) {
      // Repeated values share a slot in the reference queue, which only moves the flush points.
      // Those points matter, so the slot count is tracked the same way.
      this.pushUnit(value, at, stride, n);
      return;
    }
    for (let i = 0; i < n; ++i, at += stride) {
      const v = value[at]!;
      if (v !== v) continue;
      const w = weight === null ? 1 : weight[row + i]!;
      if (w === 0) continue;
      ++this.count;
      const q = this.qn;
      if (q !== 0 && qv[q - 1]! === v) {
        qw[q - 1] = qw[q - 1]! + w;
        continue;
      }
      if (q === max) this.flush();
      qv[this.qn] = v;
      qw[this.qn++] = w;
    }
  }

  push(v: number, w: number): void {
    if (w === 0) return;
    ++this.count;
    if (this.unit) {
      if (this.runs === 0 || this.lastPushed !== v) {
        if (this.runs === this.limit * 2) {
          this.flush();
        }
        ++this.runs;
        this.lastPushed = v;
      }
      this.unitQueue(1)[this.qn++] = v;
      return;
    }
    const { qv } = this;
    let q = this.qn;
    if (q !== 0 && qv[q - 1]! === v) {
      this.qw[q - 1] = this.qw[q - 1]! + w;
      return;
    }
    if (q === this.limit * 2) {
      this.flush();
      q = 0;
    }
    qv[q] = v;
    this.qw[q] = w;
    this.qn = q + 1;
  }

  // Unit weights keep all values in the queue. Only the number of runs triggers a flush.
  private runs = 0;
  private lastPushed = 0;

  private unitQueue(n: number): Float32Array {
    if (this.qn + n > this.qv.length) {
      const g = new Float32Array(Math.max(this.qn + n, this.qv.length * 2));
      g.set(this.qv);
      this.qv = g;
    }
    return this.qv;
  }

  private pushUnit(value: Float32Array, at: number, stride: number, n: number): void {
    const max = this.limit * 2;
    const queue = this.unitQueue(n);
    let size = this.qn;
    let runs = this.runs;
    let last = this.lastPushed;
    let count = 0;
    for (let i = 0; i < n; ++i, at += stride) {
      const v = value[at]!;
      if (v !== v) continue;
      ++count;
      if (runs === max && last !== v) {
        this.qn = size;
        this.flush();
        size = 0;
        runs = 0;
      }
      runs += Number(runs === 0 || last !== v);
      last = v;
      queue[size++] = v;
    }
    this.qn = size;
    this.runs = runs;
    this.lastPushed = last;
    this.count += count;
  }

  private flush(): void {
    const tmp = this.tmp;
    if (this.unit) {
      tmp.setFromUnit(this.qv, this.qn);
      this.runs = 0;
    } else {
      const n = this.qn;
      const order = new Uint32Array(n);
      for (let i = 0; i < n; ++i) order[i] = i;
      introsortIndex(order, this.qv);
      tmp.setFromSorted(this.qv, this.qw, order, n);
    }
    this.qn = 0;
    this.pushSummary();
  }

  /** Adds a column that is sorted by value, as the approx tree method does. */
  pushSorted(
    value: Float32Array,
    row: Uint32Array,
    begin: number,
    end: number,
    weights: Float32Array,
    retained: number,
  ): void {
    for (let i = begin; i < end; ++i) if (weights[row[i]!]! !== 0) ++this.count;
    this.tmp.setPruneSorted(value, row, begin, end, weights, retained);
    if (begin !== end) this.pushSummary();
  }

  private pushSummary(): void {
    const { tmp, limit, levels } = this;
    let l = 0;
    for (;;) {
      if (levels.length < l + 1) {
        // Growing the level list starts from empty levels, as the reference does.
        for (const s of levels) s.size = 0;
        levels.push(new Summary());
      }
      tmp.prune(limit);
      tmp.combine(levels[l]!, this.work);
      levels[l]!.size = 0;
      if (tmp.size <= limit) break;
      ++l;
    }
    levels[l]!.copyFrom(tmp);
    tmp.size = 0;
  }

  /** Final summary for this column. */
  finish(maxBins: number): Summary {
    this.flush();
    const maxSize = summaryBudget(maxBins, this.count);
    const pruneSize = Math.max(maxSize, this.limit);
    const out = new Summary();
    for (const level of this.levels) {
      out.combine(level, this.work);
      out.prune(pruneSize);
    }
    out.prune(maxSize);
    return out;
  }
}
