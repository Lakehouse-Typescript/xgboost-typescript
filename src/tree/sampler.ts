/** Row and column sampling with the random streams of the reference implementation. */
import { logf, FLT_MAX, RT_EPS } from '../math/float.ts';
import { Mt19937, RowSamplingRng, shuffle } from '../math/random.ts';
import { argsortStable, introsort, sortFloats } from '../math/sort.ts';
import { isShared, sharedFloat32 } from '../threads/memory.ts';
import { limits, parallel, threads, type Kind } from '../threads/pool.ts';
import type { TreeParams } from './params.ts';

const f32 = Math.fround;

/**
 * Gradient pairs of `k` targets for `n` rows. Pairs are interleaved (gradient, hessian) and stored
 * target after target.
 */
export interface Gradient {
  readonly n: number;
  readonly k: number;
  readonly data: Float32Array;
}

export function copyGradient(g: Gradient): Gradient {
  return { n: g.n, k: g.k, data: g.data.slice() };
}

function truncRows(n: number, ratio: number): number {
  return Math.trunc(f32(f32(n) * ratio));
}

/** Work per row, in cells. A random number takes as long as about ten of them. */
const ROW_CELLS = 10;

/** Threads that drop rows. They only do so in shared memory. */
const samplers = ({ n, data }: Gradient): number => (isShared(data) ? threads(n * ROW_CELLS) : 1);

/** Room for samples of a gradient. */
export function scratchGradient(g: Gradient): Gradient {
  const { length } = g.data;
  return { n: g.n, k: g.k, data: samplers(g) > 1 ? sharedFloat32(length) : new Float32Array(length) };
}

interface RawSample extends Gradient {
  readonly ratio: number;
  readonly seed: number;
  /** Rows of a unit. */
  readonly rows: number;
}

export const SAMPLES: Kind<RawSample, RawSample> = {
  id: 8,
  attach: (raw) => raw,
  run: (o, _op, unit) => dropRows(o, unit * o.rows, Math.min((unit + 1) * o.rows, o.n)),
};

/** Zeroes the gradient of the rows from `begin` to `end` that are not part of the sample. */
function dropRows({ n, k, data, ratio, seed }: RawSample, begin: number, end: number): void {
  const rng = new RowSamplingRng(seed, begin);
  for (let i = begin; i < end; ++i) {
    if (rng.uniformF64() < ratio) continue;
    for (let t = 0; t < k; ++t) {
      const at = 2 * (t * n + i);
      data[at] = 0;
      data[at + 1] = 0;
    }
  }
}

/** Zeroes or reweights the gradient of rows that are not part of the sample. */
export class RowSampler {
  private readonly param: TreeParams;
  private active = false;
  private seed = 0;

  constructor(param: TreeParams) {
    this.param = param;
  }

  sample(g: Gradient, rng: Mt19937): void {
    const { n } = g;
    const rows = truncRows(n, this.param.subsample);
    if (rows >= n || n === 0) {
      this.active = false;
      return;
    }
    this.active = true;
    this.seed = rng.next();
    if (this.param.samplingMethod === 'uniform') {
      this.uniform(g);
    } else if (rows === 0) {
      g.data.fill(0);
    } else {
      this.gradientBased(g, g, rows);
    }
  }

  /** Repeats the last selection on another gradient, used for full gradients of projected trees. */
  apply(split: Gradient, value: Gradient): void {
    if (!this.active) return;
    if (this.param.samplingMethod === 'uniform') {
      this.uniform(value);
      return;
    }
    const rows = truncRows(split.n, this.param.subsample);
    if (rows === 0) value.data.fill(0);
    else this.gradientBased(split, value, rows);
  }

  private uniform(g: Gradient): void {
    const raw: RawSample = { ...g, ratio: this.param.subsample, seed: this.seed, rows: limits.rows };
    const size = samplers(g);
    if (size > 1) parallel(SAMPLES, raw, 0, Math.ceil(g.n / raw.rows), size);
    else dropRows(raw, 0, g.n);
  }

  private gradientBased(split: Gradient, out: Gradient, rows: number): void {
    const { n, k, data } = split;
    const lambda = f32(0.1);
    const mag = new Float32Array(n);
    let hasNaN = false;
    for (let i = 0; i < n; ++i) {
      let s = 0;
      for (let t = 0; t < k; ++t) {
        const g = data[2 * (t * n + i)]!;
        const h = data[2 * (t * n + i) + 1]!;
        s = f32(s + f32(f32(g * g) + f32(lambda * f32(h * h))));
      }
      if (s !== s) {
        hasNaN = true;
      }
      mag[i] = Math.sqrt(s);
    }
    // Squared magnitudes cannot produce -0. Only NaN needs the reference sort's ordering.
    let sorted = mag.slice();
    let csum = new Float32Array(n);
    if (hasNaN) {
      introsort(sorted);
    } else if (sortFloats(sorted, csum, n) === csum) {
      // Reuse whichever buffer the sort left free for the cumulative sums.
      [sorted, csum] = [csum, sorted];
    }
    let acc = sorted[0]!;
    csum[0] = acc;
    for (let i = 1; i < n; ++i) csum[i] = acc = f32(acc + sorted[i]!);
    let u = selectThreshold(sorted, csum, n, rows);
    if (Math.abs(u) < RT_EPS) u = u < 0 || Object.is(u, -0) ? -RT_EPS : RT_EPS;

    const rng = new RowSamplingRng(this.seed);
    const od = out.data;
    for (let i = 0; i < n; ++i) {
      const p = u === Infinity ? 0 : f32(mag[i]! / u);
      const r = rng.uniformF32();
      if (p >= 1) continue;
      const keep = p > 0 && r <= p;
      const scale = keep ? f32(1 / p) : 0;
      for (let t = 0; t < out.k; ++t) {
        const at = 2 * (t * n + i);
        od[at] = keep ? od[at]! * scale : 0;
        od[at + 1] = keep ? od[at + 1]! * scale : 0;
      }
    }
  }
}

function selectThreshold(sorted: Float32Array, csum: Float32Array, n: number, rows: number): number {
  let lo = 0;
  let hi = n - 1;
  while (lo <= hi) {
    const i = lo + Math.floor((hi - lo) / 2);
    const lower = sorted[i]!;
    const upper = i + 1 < n ? sorted[i + 1]! : FLT_MAX;
    const denom = f32(f32(rows) - f32(n - i - 1));
    if (denom <= 0) {
      lo = i + 1;
      continue;
    }
    const u = f32(csum[i]! / denom);
    if (u > lower && u <= upper) return u;
    if (u <= lower) hi = i - 1;
    else lo = i + 1;
  }
  if (rows === 0) return FLT_MAX;
  return f32(csum[n - 1]! / f32(rows));
}

/** Column sampling by tree, level and node. */
export class ColumnSampler {
  private tree: Uint32Array = new Uint32Array(0);
  private levels = new Map<number, Uint32Array>();
  private weights: Float32Array | null = null;
  private byLevel = 1;
  private byNode = 1;
  private rng: Mt19937 | null = null;

  init(rng: Mt19937, nCol: number, weights: Float32Array | null, p: TreeParams): void {
    this.rng = rng;
    this.weights = weights !== null && weights.length > 0 ? weights : null;
    this.byLevel = p.colsampleBylevel;
    this.byNode = p.colsampleBynode;
    this.levels.clear();
    const all = new Uint32Array(nCol);
    for (let i = 0; i < nCol; ++i) all[i] = i;
    this.tree = this.draw(all, p.colsampleBytree);
  }

  /** Features sampled for the current tree. */
  get treeFeatures(): Uint32Array {
    return this.tree;
  }

  featureSet(depth: number): Uint32Array {
    if (this.byLevel === 1 && this.byNode === 1) return this.tree;
    let level = this.levels.get(depth);
    if (level === undefined) {
      level = this.draw(this.tree, this.byLevel);
      this.levels.set(depth, level);
    }
    return this.byNode === 1 ? level : this.draw(level, this.byNode);
  }

  private draw(features: Uint32Array, ratio: number): Uint32Array {
    if (ratio === 1) return features;
    const n = Math.max(1, Math.trunc(f32(ratio * f32(features.length))));
    const rng = new Mt19937(this.rng!.next());
    let out: Uint32Array;
    if (this.weights !== null) {
      const keys = new Float32Array(features.length);
      for (let i = 0; i < features.length; ++i) {
        const w = Math.max(this.weights[features[i]!]!, RT_EPS);
        keys[i] = logf(rng.uniformF32()) / w;
      }
      out = argsortStable(keys, true).slice(0, n).map((i) => features[i]!);
    } else {
      out = features.slice();
      shuffle(out, rng);
      out = out.slice(0, n);
    }
    return out.sort();
  }
}
