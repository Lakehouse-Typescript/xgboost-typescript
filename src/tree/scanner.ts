/** Search for splits in sorted columns. */
import type { ColumnMatrix } from '../data/matrix.ts';
import { RT_EPS } from '../math/float.ts';
import { MonotoneBounds } from './constraints.ts';
import { GainMath } from './gain.ts';
import type { TreeParams } from './params.ts';

const f32 = Math.fround;

// Entries of a node in `NodeTable.scan`: gradient and hessian of the scanned side, the previous value,
// both sums of the node, and the gain that a split has to reach.
const G = 0;
const H = 1;
const LAST = 2;
const SUM_G = 3;
const SUM_H = 4;
const NEED = 5;
const STRIDE = 8;

/** Growable per node arrays, the scan state and the best split of every node. */
export class NodeTable {
  size = 0;
  sumG: Float64Array = new Float64Array(64);
  sumH: Float64Array = new Float64Array(64);
  gain: Float32Array = new Float32Array(64);
  weight: Float32Array = new Float32Array(64);
  /** State of the current feature, side by side for every node. */
  scan: Float64Array = new Float64Array(64 * STRIDE);
  // Best split so far. Missing values go to the left when the column was scanned backward.
  loss: Float32Array = new Float32Array(64);
  feature: Uint32Array = new Uint32Array(64);
  value: Float32Array = new Float32Array(64);
  backward: Uint8Array = new Uint8Array(64);

  resize(n: number): void {
    if (n > this.sumG.length) {
      const cap = Math.max(n, this.sumG.length * 2);
      const f64 = (a: Float64Array): Float64Array => {
        const b = new Float64Array(cap);
        b.set(a);
        return b;
      };
      const single = (a: Float32Array): Float32Array => {
        const b = new Float32Array(cap);
        b.set(a);
        return b;
      };
      this.sumG = f64(this.sumG);
      this.sumH = f64(this.sumH);
      this.scan = new Float64Array(cap * STRIDE);
      this.gain = single(this.gain);
      this.weight = single(this.weight);
      this.loss = single(this.loss);
      this.value = single(this.value);
      const feature = new Uint32Array(cap);
      feature.set(this.feature);
      this.feature = feature;
      const backward = new Uint8Array(cap);
      backward.set(this.backward);
      this.backward = backward;
    }
    this.size = n;
  }

  /** Copies the best split of a node to `out`. */
  save(node: number, out: Float64Array, at: number): void {
    out[at] = this.loss[node]!;
    out[at + 1] = this.feature[node]!;
    out[at + 2] = this.value[node]!;
    out[at + 3] = this.backward[node]!;
  }

  /** Takes a split from {@link save} when it is better. */
  offer(node: number, from: Float64Array, at: number): void {
    if (!(from[at]! > this.loss[node]!)) return;
    this.loss[node] = from[at]!;
    this.feature[node] = from[at + 1]!;
    this.value[node] = from[at + 2]!;
    this.backward[node] = from[at + 3]!;
  }
}
/** Numbers of a split in {@link NodeTable.save}. */
export const SPLIT = 4;

/** Ways to go through a column: from its smallest value, from its largest, or both. */
export const FORWARD = 1;
export const BACKWARD = 2;

/** Looks through columns for the best split of every node of a level. */
export class ColumnScanner {
  readonly nodes = new NodeTable();
  readonly bounds: MonotoneBounds;
  /** Node of every row, negative for those that take no part. */
  private readonly position: Int32Array;
  private readonly gradient: Float32Array;
  private readonly math: GainMath;

  constructor(p: TreeParams, nCol: number, gradient: Float32Array, position: Int32Array) {
    this.gradient = gradient;
    this.position = position;
    this.math = new GainMath(p.regLambda, p.regAlpha, p.maxDeltaStep, p.minChildWeight);
    this.bounds = new MonotoneBounds(p, nCol, 1);
  }

  weightOf(nid: number, g: number, h: number): number {
    return this.bounds.clamp(nid, 0, f32(this.math.weight(g, h)));
  }

  gainGivenWeight(g: number, h: number, w: number): number {
    return h <= 0 ? 0 : f32(this.math.gainGivenWeight(g, h, w));
  }

  /** Gain of the split with (sg, sh) on the scanned side and (og, oh) on the other one. */
  private splitGain(nid: number, f: number, sg: number, sh: number, og: number, oh: number, back: boolean): number {
    const m = this.math;
    if (!(sh > 0 && oh > 0 && sh >= m.minChildWeight && oh >= m.minChildWeight)) return -Infinity;
    const sw = this.weightOf(nid, sg, sh);
    const ow = this.weightOf(nid, og, oh);
    const gain = f32(this.gainGivenWeight(sg, sh, sw) + this.gainGivenWeight(og, oh, ow));
    const c = this.bounds.constraintOf(f);
    if (c === 0) return gain;
    const lw = back ? ow : sw;
    const rw = back ? sw : ow;
    return (c > 0 ? lw <= rw : lw >= rw) ? gain : -Infinity;
  }

  /**
   * Gain that a split of the node has to reach at least to replace the best one, a little lower to leave room
   * for rounding. Negative when single precision could lose digits.
   */
  private need(nid: number): number {
    const t = this.nodes;
    const need = t.loss[nid]! + t.gain[nid]!;
    const exact = t.gain[nid]! >= 0 && need > 1e-30 && need > (t.sumH[nid]! + this.math.lambda) * 1e-38;
    return exact ? need * (1 - 1e-5) : -1;
  }

  private propose(nid: number, f: number, value: number, back: boolean): void {
    const t = this.nodes;
    const sg = t.scan[nid * STRIDE + G]!;
    const sh = t.scan[nid * STRIDE + H]!;
    const og = t.sumG[nid]! - sg;
    const oh = t.sumH[nid]! - sh;
    const loss = f32(this.splitGain(nid, f, sg, sh, og, oh, back) - t.gain[nid]!);
    if (loss === Infinity || loss === -Infinity || !(loss > t.loss[nid]!)) return;
    t.loss[nid] = loss;
    t.feature[nid] = f;
    t.value[nid] = value;
    t.backward[nid] = back ? 1 : 0;
    t.scan[nid * STRIDE + NEED] = this.need(nid);
  }

  /** Looks at all splits by a feature, for those nodes of the level that can use it. */
  scan(c: ColumnMatrix, f: number, level: readonly number[], usable: readonly number[], ways: number): void {
    if ((ways & FORWARD) !== 0) this.scanOnce(c, f, level, usable, false);
    if ((ways & BACKWARD) !== 0) this.scanOnce(c, f, level, usable, true);
  }

  private scanOnce(c: ColumnMatrix, f: number, level: readonly number[], usable: readonly number[], back: boolean): void {
    const t = this.nodes;
    const { position, gradient } = this;
    const { minChildWeight: mcw, lambda } = this.math;
    const s = t.scan;
    for (const nid of level) s.fill(0, nid * STRIDE, (nid + 1) * STRIDE);
    for (const nid of usable) {
      const o = nid * STRIDE;
      s[o + SUM_G] = t.sumG[nid]!;
      s[o + SUM_H] = t.sumH[nid]!;
      s[o + NEED] = this.need(nid);
    }
    const beg = c.colPtr[f]!;
    const end = c.colPtr[f + 1]!;
    const { row, value } = c;
    const step = back ? -1 : 1;
    for (let at = back ? end - 1 : beg, left = end - beg; left > 0; at += step, --left) {
      const r = row[at]!;
      const nid = position[r]!;
      if (nid < 0) continue;
      const o = nid * STRIDE;
      const v = value[at]!;
      const h = s[o + H]!;
      const g = s[o + G]!;
      const last = s[o + LAST]!;
      const oh = s[o + SUM_H]! - h;
      if (h !== 0 && v !== last && h >= mcw && oh >= mcw) {
        // No weights give more than the unrestricted ones, whose gain is g² / (h + lambda) on both sides.
        const og = s[o + SUM_G]! - g;
        const a = h + lambda;
        const b = oh + lambda;
        if (!(g * g * b + og * og * a < s[o + NEED]! * a * b)) {
          const mid = f32(f32(v + last) * 0.5);
          this.propose(nid, f, mid === v ? last : mid, back);
        }
      }
      s[o + G] = g + gradient[2 * r]!;
      s[o + H] = h + gradient[2 * r + 1]!;
      s[o + LAST] = v;
    }
    for (const nid of usable) {
      const h = s[nid * STRIDE + H]!;
      if (!(h >= mcw && t.sumH[nid]! - h >= mcw)) continue;
      const last = s[nid * STRIDE + LAST]!;
      const gap = f32(Math.abs(last) + RT_EPS);
      this.propose(nid, f, f32(last + (back ? -gap : gap)), back);
    }
  }
}
