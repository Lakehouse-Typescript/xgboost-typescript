/** The best split of a feature on histograms, shared by the `hist` and `approx` tree methods. */
import type { Cuts } from '../data/cuts.ts';
import { argsortStable } from '../math/sort.ts';
import { MonotoneBounds } from './constraints.ts';
import { GainMath } from './gain.ts';
import type { TreeParams } from './params.ts';

const f32 = Math.fround;
/** Slightly less than one, by more than the rounding errors of a split gain. */
const BELOW = 1 - 1e-7;
/** Smallest gain above which single precision keeps all of its digits. */
const FULL_PRECISION = 1e-37;

/** Best split found for a node so far. */
export interface SplitEntry {
  lossChg: number;
  feature: number;
  defaultLeft: boolean;
  value: number;
  isCat: boolean;
  catBits: Uint32Array | null;
  /** Interleaved gradient and hessian sums per target. */
  leftSum: Float64Array;
  rightSum: Float64Array;
}

/** A node that is waiting to be split. */
export interface ExpandEntry {
  nid: number;
  depth: number;
  split: SplitEntry;
}

export function makeEntry(nid: number, depth: number, targets: number): ExpandEntry {
  return {
    nid,
    depth,
    split: {
      lossChg: 0,
      feature: 0,
      defaultLeft: false,
      value: 0,
      isCat: false,
      catBits: null,
      leftSum: new Float64Array(2 * targets),
      rightSum: new Float64Array(2 * targets),
    },
  };
}

/** Histograms of one node. */
export interface NodeHist {
  /** Gradient and hessian of every bin, one array per target. */
  readonly sums: readonly Float64Array[];
  /** Marks the features with values in the node. All others are empty. `null` when unknown. */
  used: Uint8Array | null;
}

/** What the bins stand for. */
export interface BinInfo {
  readonly cuts: Cuts;
  readonly histPtr: Uint32Array;
  readonly isCat: Uint8Array | null;
}

function improves(best: SplitEntry, loss: number, feature: number): boolean {
  return loss !== Infinity && loss !== -Infinity && (best.feature <= feature ? loss > best.lossChg : !(best.lossChg > loss));
}

/** Finds the best split of a single feature. */
export class SplitScanner {
  readonly math: GainMath;
  readonly bounds: MonotoneBounds;
  protected readonly param: TreeParams;
  protected readonly k: number;
  private readonly simple: boolean;
  // Gain and hessians of every candidate of a feature with several targets.
  private gains = new Float64Array(0);
  private scanned = new Float64Array(0);
  private others = new Float64Array(0);

  constructor(param: TreeParams, nCol: number, targets: number) {
    this.param = param;
    this.k = targets;
    this.math = new GainMath(param.regLambda, param.regAlpha, param.maxDeltaStep, param.minChildWeight);
    this.bounds = new MonotoneBounds(param, nCol, targets);
    this.simple = !this.bounds.active && param.regAlpha === 0 && param.maxDeltaStep === 0;
  }

  /** Bounded node weight in single precision. */
  nodeWeight(nid: number, t: number, g: number, h: number): number {
    return this.bounds.clamp(nid, t, f32(this.math.weight(g, h)));
  }

  protected nodeGain(nid: number, sum: Float64Array): number {
    let gain = 0;
    for (let t = 0; t < this.k; ++t) {
      const g = sum[2 * t]!;
      const h = sum[2 * t + 1]!;
      gain += this.bounds.active
        ? this.math.gainGivenWeight(g, h, this.nodeWeight(nid, t, g, h))
        : this.math.gain(g, h);
    }
    return gain;
  }

  protected pooledWeight(nid: number, t: number, g: number, h: number): number {
    const m = this.math;
    let w = 0;
    if (h > 0) {
      const alpha = f32(2 * m.alpha);
      const s = g > alpha ? g - alpha : g < -alpha ? g + alpha : 0;
      w = -s / (h + f32(2 * m.lambda));
      const d = m.maxDelta;
      if (d !== 0 && (w > d || w < -d)) w = w > 0 ? d : -d;
    }
    return this.bounds.clamp(nid, t, f32(w));
  }

  /** Gain of splitting one target into (lg, lh) and (rg, rh), before the validity check. */
  private targetGain(nid: number, fidx: number, t: number, lg: number, lh: number, rg: number, rh: number): number {
    const m = this.math;
    if (!this.bounds.active) return m.gain(lg, lh) + m.gain(rg, rh);
    let lw = this.nodeWeight(nid, t, lg, lh);
    let rw = this.nodeWeight(nid, t, rg, rh);
    const single = this.k === 1;
    if (!this.bounds.ordered(fidx, lw, rw)) {
      if (single) return -Infinity;
      lw = rw = this.pooledWeight(nid, t, lg + rg, lh + rh);
    }
    if (single && lw === rw) return -Infinity;
    return m.gainGivenWeight(lg, lh, lw) + m.gainGivenWeight(rg, rh, rw);
  }

  private valid(lh: number, rh: number): boolean {
    const m = this.math.minChildWeight;
    const l = lh / this.k;
    const r = rh / this.k;
    return l > 0 && r > 0 && l >= m && r >= m;
  }

  private splitGain(nid: number, fidx: number, left: Float64Array, right: Float64Array): number {
    let lh = 0;
    let rh = 0;
    let gain = 0;
    for (let t = 0; t < this.k; ++t) {
      const a = left[2 * t]!;
      const b = left[2 * t + 1]!;
      const c = right[2 * t]!;
      const d = right[2 * t + 1]!;
      lh += b;
      rh += d;
      gain += this.targetGain(nid, fidx, t, a, b, c, d);
    }
    return this.valid(lh, rh) ? gain : -Infinity;
  }

  private update(
    best: SplitEntry, loss: number, feature: number, value: number, defaultLeft: boolean, isCat: boolean,
    left: Float64Array, right: Float64Array,
  ): boolean {
    if (!improves(best, loss, feature)) {
      return false;
    }
    best.lossChg = loss;
    best.feature = feature;
    best.defaultLeft = defaultLeft;
    best.value = value;
    best.isCat = isCat;
    best.leftSum.set(left);
    best.rightSum.set(right);
    return true;
  }

  /**
   * Scans the bins of a numerical feature for one target. Returns whether the bins do not add up to
   * the parent, which means that there are missing values.
   */
  private scanScalar(
    hist: Float64Array,
    base: number,
    cuts: Cuts,
    fidx: number,
    nid: number,
    parent: Float64Array,
    parentGain: number,
    backward: boolean,
    best: SplitEntry,
  ): boolean {
    const beg = cuts.ptrs[fidx]!;
    const n = cuts.ptrs[fidx + 1]! - beg;
    const pg = parent[0]!;
    const ph = parent[1]!;
    const { lambda, minChildWeight: mcw } = this.math;
    const { simple } = this;
    let sg = 0;
    let sh = 0;
    let bestLoss = best.lossChg;
    // The first candidate competes with splits of other features under the feature order rule.
    const strict = best.feature <= fidx;
    // Gains below this can not win. The margin covers the rounding of the comparison.
    let limit = bestLoss > FULL_PRECISION ? (parentGain + bestLoss) * BELOW : 0;
    let at = -1;
    let bg = 0;
    let bh = 0;
    const step = backward ? -2 : 2;
    const first = 2 * (backward ? base + n - 1 : base);
    for (let p = first, end = first + n * step; p !== end; p += step) {
      const g = hist[p]!;
      const h = hist[p + 1]!;
      if (!simple && g === 0 && h === 0) {
        continue;
      }
      sg += g;
      sh += h;
      const og = pg - sg;
      const oh = ph - sh;
      // Check the gain bound before testing weights or dividing. For plain gains this
      // also avoids branching on empty bins: a repeated sum cannot beat the first cut.
      const a = sh + lambda;
      const b = oh + lambda;
      if (simple && sg * sg * b + og * og * a < limit * (a * b)) {
        continue;
      }
      if (!(sh > 0 && oh > 0 && sh >= mcw && oh >= mcw)) {
        continue;
      }
      let gain: number;
      if (simple) {
        gain = (sg * sg) / a + (og * og) / b;
      } else if (backward) {
        gain = this.targetGain(nid, fidx, 0, og, oh, sg, sh);
      } else {
        gain = this.targetGain(nid, fidx, 0, sg, sh, og, oh);
      }
      const loss = f32(gain - parentGain);
      if (loss === Infinity || loss === -Infinity) continue;
      if (strict || at !== -1 ? loss > bestLoss : !(bestLoss > loss)) {
        bestLoss = loss;
        limit = loss > FULL_PRECISION ? (parentGain + loss) * BELOW : 0;
        at = (p >> 1) - base;
        bg = sg;
        bh = sh;
      }
    }
    if (at !== -1) {
      best.lossChg = bestLoss;
      best.feature = fidx;
      best.defaultLeft = backward;
      best.isCat = false;
      best.catBits = null;
      const s = backward ? best.rightSum : best.leftSum;
      const o = backward ? best.leftSum : best.rightSum;
      s[0] = bg;
      s[1] = bh;
      o[0] = pg - bg;
      o[1] = ph - bh;
      best.value = backward ? (at === 0 ? -Infinity : cuts.values[beg + at - 1]!) : cuts.values[beg + at]!;
    }
    return !(sg === pg && sh === ph);
  }

  /** The same for several targets with plain gains: one pass per target adds to the gain of every candidate. */
  private scanVectorSimple(
    hist: readonly Float64Array[],
    base: number,
    cuts: Cuts,
    fidx: number,
    parent: Float64Array,
    parentGain: number,
    backward: boolean,
    best: SplitEntry,
  ): boolean {
    const beg = cuts.ptrs[fidx]!;
    const n = cuts.ptrs[fidx + 1]! - beg;
    const { k } = this;
    const { lambda } = this.math;
    if (this.gains.length < n) {
      this.gains = new Float64Array(n);
      this.scanned = new Float64Array(n);
      this.others = new Float64Array(n);
    }
    const gains = this.gains.fill(0, 0, n);
    const scanned = this.scanned.fill(0, 0, n);
    const others = this.others.fill(0, 0, n);
    const first = 2 * (backward ? base + n - 1 : base);
    const step = backward ? -2 : 2;
    let missing = false;
    for (let t = 0; t < k; ++t) {
      const h = hist[t]!;
      const pg = parent[2 * t]!;
      const ph = parent[2 * t + 1]!;
      let sg = 0;
      let sh = 0;
      for (let pos = 0, p = first; pos < n; ++pos, p += step) {
        sg += h[p]!;
        sh += h[p + 1]!;
        const og = pg - sg;
        const oh = ph - sh;
        gains[pos]! += (sh <= 0 ? 0 : (sg * sg) / (sh + lambda)) + (oh <= 0 ? 0 : (og * og) / (oh + lambda));
        scanned[pos]! += sh;
        others[pos]! += oh;
      }
      if (sg !== pg || sh !== ph) missing = true;
    }
    const strict = best.feature <= fidx;
    let bestLoss = best.lossChg;
    let at = -1;
    for (let pos = 0; pos < n; ++pos) {
      if (!this.valid(scanned[pos]!, others[pos]!)) continue;
      const loss = f32(gains[pos]! - parentGain);
      if (loss === Infinity || loss === -Infinity) continue;
      if (strict || at !== -1 ? loss > bestLoss : !(bestLoss > loss)) {
        bestLoss = loss;
        at = pos;
      }
    }
    if (at !== -1) {
      best.lossChg = bestLoss;
      best.feature = fidx;
      best.defaultLeft = backward;
      best.isCat = false;
      best.value = backward ? (at === n - 1 ? -Infinity : cuts.values[beg + n - 2 - at]!) : cuts.values[beg + at]!;
      const sum = backward ? best.rightSum : best.leftSum;
      const other = backward ? best.leftSum : best.rightSum;
      for (let i = 0; i < 2 * k; ++i) {
        const h = hist[i >> 1]!;
        let s = 0;
        for (let pos = 0, p = first + (i & 1); pos <= at; ++pos, p += step) s += h[p]!;
        sum[i] = s;
        other[i] = parent[i]! - s;
      }
    }
    if (!best.isCat) best.catBits = null;
    return missing;
  }

  private scanVector(
    hist: readonly Float64Array[],
    base: number,
    cuts: Cuts,
    fidx: number,
    nid: number,
    parent: Float64Array,
    parentGain: number,
    backward: boolean,
    best: SplitEntry,
  ): boolean {
    if (this.simple) return this.scanVectorSimple(hist, base, cuts, fidx, parent, parentGain, backward, best);
    const beg = cuts.ptrs[fidx]!;
    const n = cuts.ptrs[fidx + 1]! - beg;
    const { k } = this;
    const sum = new Float64Array(2 * k);
    const other = new Float64Array(2 * k);
    for (let pos = 0; pos < n; ++pos) {
      const i = backward ? n - 1 - pos : pos;
      const p = 2 * (base + i);
      for (let t = 0; t < k; ++t) {
        const h = hist[t]!;
        sum[2 * t]! += h[p]!;
        sum[2 * t + 1]! += h[p + 1]!;
        other[2 * t] = parent[2 * t]! - sum[2 * t]!;
        other[2 * t + 1] = parent[2 * t + 1]! - sum[2 * t + 1]!;
      }
      const left = backward ? other : sum;
      const right = backward ? sum : other;
      const loss = f32(this.splitGain(nid, fidx, left, right) - parentGain);
      const value = backward ? (i === 0 ? -Infinity : cuts.values[beg + i - 1]!) : cuts.values[beg + i]!;
      this.update(best, loss, fidx, value, backward, false, left, right);
    }
    if (!best.isCat) best.catBits = null;
    for (let i = 0; i < 2 * k; ++i) if (sum[i]! !== parent[i]!) return true;
    return false;
  }

  /** One target needs just two running sums. Try missing on the left first, as in the vector scan. */
  private scanOneHotScalar(
    hist: Float64Array, base: number, n: number, fidx: number, nid: number,
    parent: Float64Array, parentGain: number, best: SplitEntry,
  ): number {
    const pg = parent[0]!;
    const ph = parent[1]!;
    const { minChildWeight: min, lambda } = this.math;
    let g = 0;
    let h = 0;
    for (let p = 2 * base; p < 2 * (base + n); p += 2) {
      g += hist[p]!;
      h += hist[p + 1]!;
    }
    const mg = pg - g;
    const mh = ph - h;
    const directions = mg === 0 && mh === 0 ? 1 : 2;
    let at = -1;
    for (let i = 0; i < n; ++i) {
      let rg = hist[2 * (base + i)]!;
      let rh = hist[2 * (base + i) + 1]!;
      for (let d = 0; d < directions; ++d) {
        if (d === 1) {
          rg += mg;
          rh += mh;
        }
        const lh = ph - rh;
        if (!(lh > 0 && rh > 0 && lh >= min && rh >= min)) {
          continue;
        }
        const lg = pg - rg;
        const gain = this.simple ? (lg * lg) / (lh + lambda) + (rg * rg) / (rh + lambda) : this.targetGain(nid, fidx, 0, lg, lh, rg, rh);
        const loss = f32(gain - parentGain);
        if (improves(best, loss, fidx)) {
          at = i;
          best.lossChg = loss;
          best.feature = fidx;
          best.defaultLeft = d === 0;
          best.leftSum[0] = lg;
          best.leftSum[1] = lh;
          best.rightSum[0] = rg;
          best.rightSum[1] = rh;
        }
      }
    }
    return at;
  }

  private scanOneHotVector(
    hist: readonly Float64Array[], base: number, n: number, fidx: number, nid: number,
    parent: Float64Array, parentGain: number, best: SplitEntry,
  ): number {
    const { k } = this;
    const left = new Float64Array(2 * k);
    const right = new Float64Array(2 * k);
    const missing = new Float64Array(2 * k);
    for (let t = 0; t < 2 * k; ++t) {
      const h = hist[t >> 1]!;
      let s = 0;
      for (let b = 0; b < n; ++b) s += h[2 * (base + b) + (t & 1)]!;
      missing[t] = parent[t]! - s;
    }
    const directions = missing.some((v) => v !== 0) ? 2 : 1;
    let at = -1;
    for (let i = 0; i < n; ++i) {
      for (let d = 0; d < directions; ++d) {
        for (let t = 0; t < 2 * k; ++t) {
          let r = hist[t >> 1]![2 * (base + i) + (t & 1)]!;
          if (d === 1) r += missing[t]!;
          right[t] = r;
          left[t] = parent[t]! - r;
        }
        const loss = f32(this.splitGain(nid, fidx, left, right) - parentGain);
        if (this.update(best, loss, fidx, i, d === 0, true, left, right)) {
          at = i;
        }
      }
    }
    return at;
  }

  private weightCat(g: number, h: number): number {
    return h <= 0 ? 0 : f32(-g / h);
  }

  private scanPartition(
    hist: readonly Float64Array[], base: number, cuts: Cuts, fidx: number, nid: number,
    parent: Float64Array, parentGain: number, best: SplitEntry,
  ): void {
    const beg = cuts.ptrs[fidx]!;
    const n = cuts.ptrs[fidx + 1]! - beg;
    const { k } = this;
    // Single-target scores are already rounded to float32. Only the sum across targets needs doubles.
    const scores = k === 1 ? new Float32Array(n) : new Float64Array(n);
    for (let b = 0; b < n; ++b) {
      const p = 2 * (base + b);
      if (k === 1) {
        scores[b] = this.weightCat(hist[0]![p]!, hist[0]![p + 1]!);
        continue;
      }
      let s = 0;
      for (let t = 0; t < k; ++t) {
        const pw = this.weightCat(parent[2 * t]!, parent[2 * t + 1]!);
        s += f32(pw * this.weightCat(hist[t]![p]!, hist[t]![p + 1]!));
      }
      scores[b] = s;
    }
    const order = argsortStable(scores);
    const size = Math.min(n, this.param.maxCatThreshold);
    const candidates = size > 0 ? size - 1 : 0;
    for (const forward of [true, false]) {
      const sum = new Float64Array(2 * k);
      const other = new Float64Array(2 * k);
      let nRight = 0;
      for (let o = 0; o < candidates; ++o) {
        const pos = forward ? o : n - 1 - o;
        const p = 2 * (base + order[pos]!);
        for (let t = 0; t < 2 * k; ++t) {
          sum[t]! += hist[t >> 1]![p + (t & 1)]!;
          other[t] = parent[t]! - sum[t]!;
        }
        const left = forward ? other : sum;
        const right = forward ? sum : other;
        const loss = f32(this.splitGain(nid, fidx, left, right) - parentGain);
        if (this.update(best, loss, fidx, NaN, forward, true, left, right)) nRight = pos + (forward ? 1 : 0);
      }
      if (nRight > 0) {
        const bits = new Uint32Array((n + 31) >>> 5);
        for (let i = 0; i < nRight; ++i) {
          const cat = cuts.values[beg + order[i]!]!;
          bits[cat >>> 5]! |= 1 << (cat & 31);
        }
        best.catBits = bits;
      }
    }
  }

  /** Improves `best` with the splits of a feature. Features have to come in ascending order. */
  scan(
    hist: readonly Float64Array[],
    { cuts, histPtr, isCat }: BinInfo,
    fidx: number,
    nid: number,
    parent: Float64Array,
    parentGain: number,
    best: SplitEntry,
  ): void {
    const base = histPtr[fidx]!;
    if (isCat !== null && isCat[fidx]) {
      const bins = cuts.ptrs[fidx + 1]! - cuts.ptrs[fidx]!;
      if (bins >= this.param.maxCatToOnehot) {
        this.scanPartition(hist, base, cuts, fidx, nid, parent, parentGain, best);
        return;
      }
      const at = this.k === 1
        ? this.scanOneHotScalar(hist[0]!, base, bins, fidx, nid, parent, parentGain, best)
        : this.scanOneHotVector(hist, base, bins, fidx, nid, parent, parentGain, best);
      if (at !== -1) {
        best.isCat = true;
        best.value = cuts.values[cuts.ptrs[fidx]! + at]!;
        const bits = new Uint32Array((bins + 32) >>> 5);
        bits[best.value >>> 5]! |= 1 << (best.value & 31);
        best.catBits = bits;
      }
    } else if (this.k === 1) {
      if (this.scanScalar(hist[0]!, base, cuts, fidx, nid, parent, parentGain, false, best)) {
        this.scanScalar(hist[0]!, base, cuts, fidx, nid, parent, parentGain, true, best);
      }
    } else if (this.scanVector(hist, base, cuts, fidx, nid, parent, parentGain, false, best)) {
      this.scanVector(hist, base, cuts, fidx, nid, parent, parentGain, true, best);
    }
  }
}
