/**
 * Random number generation compatible with libstdc++, so that sampling with a given seed selects the
 * same rows, columns and trees as XGBoost does.
 */
import { invalidModel } from '../errors.ts';
import { log } from './double.ts';

const f32 = Math.fround;
const TWO32 = 4294967296;
const N = 624;
const M = 397;

/** Two neighbours in the state of the generator make a new number. */
const mix = (a: number, b: number): number => (((a & 0x80000000) | (b & 0x7fffffff)) >>> 1) ^ (-(b & 1) & 0x9908b0df);

/** `std::mt19937`. */
export class Mt19937 {
  private readonly x = new Uint32Array(N);
  private p = N;

  constructor(seed = 5489) {
    this.seed(seed);
  }

  seed(seed: number): void {
    const x = this.x;
    x[0] = seed >>> 0;
    for (let i = 1; i < N; ++i) {
      const v = x[i - 1]! ^ (x[i - 1]! >>> 30);
      x[i] = Math.imul(1812433253, v) + i;
    }
    this.p = N;
  }

  private twist(): void {
    const { x } = this;
    for (let k = 0; k < N - M; ++k) x[k] = x[k + M]! ^ mix(x[k]!, x[k + 1]!);
    for (let k = N - M; k < N - 1; ++k) x[k] = x[k + M - N]! ^ mix(x[k]!, x[k + 1]!);
    x[N - 1] = x[M - 1]! ^ mix(x[N - 1]!, x[0]!);
    this.p = 0;
  }

  /** Next unsigned 32-bit integer. */
  next(): number {
    if (this.p >= N) this.twist();
    let z = this.x[this.p++]!;
    z ^= z >>> 11;
    z ^= (z << 7) & 0x9d2c5680;
    z ^= (z << 15) & 0xefc60000;
    z ^= z >>> 18;
    return z >>> 0;
  }

  /** Returns a function that brings the current state back. */
  remember(): () => void {
    const x = this.x.slice();
    const { p } = this;
    return () => {
      this.x.set(x);
      this.p = p;
    };
  }

  /** State as libstdc++ prints it. */
  serialize(): string {
    let s = '';
    for (let i = 0; i < N; ++i) s += `${this.x[i]!} `;
    return s + String(this.p);
  }

  deserialize(state: string): void {
    const parts = state.trim().split(/\s+/);
    if (parts.length !== N + 1) throw invalidModel('Random generator state is malformed.');
    for (let i = 0; i < N; ++i) this.x[i] = Number(parts[i]);
    this.p = Number(parts[N]);
    if (!(this.p >= 0 && this.p <= N)) throw invalidModel('Random generator state is malformed.');
  }

  /** `std::uniform_real_distribution<float>{0, 1}`. */
  uniformF32(): number {
    const r = f32(f32(this.next()) / TWO32);
    return r >= 1 ? 0.9999999403953552 : r;
  }

  /** `std::uniform_real_distribution<double>{0, 1}`. */
  uniformF64(): number {
    const lo = this.next();
    const r = (lo + this.next() * TWO32) / 18446744073709551616;
    return r >= 1 ? 0.9999999999999999 : r;
  }

  /** `std::uniform_int_distribution<size_t>{0, max}` for `max < 2^32`. */
  uniformInt(max: number): number {
    if (max === 0xffffffff) return this.next();
    const range = max + 1;
    let g = this.next();
    let low = Math.imul(g, range) >>> 0;
    if (low < range) {
      const threshold = (TWO32 - range) % range;
      while (low < threshold) {
        g = this.next();
        low = Math.imul(g, range) >>> 0;
      }
    }
    return mulhi(g, range);
  }
}

/** High 32 bits of the product of two unsigned 32-bit integers. */
function mulhi(a: number, b: number): number {
  const al = a & 0xffff;
  const ah = a >>> 16;
  const bl = b & 0xffff;
  const bh = b >>> 16;
  const ll = al * bl;
  const m1 = ah * bl + (ll >>> 16);
  const m2 = al * bh + (m1 % 65536);
  return (ah * bh + Math.floor(m1 / 65536) + Math.floor(m2 / 65536)) >>> 0;
}

/** `std::shuffle` of `a` in place. */
export function shuffle(a: Uint32Array, rng: Mt19937): void {
  const n = a.length;
  if (n === 0) return;
  const swap = (i: number, j: number): void => {
    const t = a[i]!;
    a[i] = a[j]!;
    a[j] = t;
  };
  if (Math.floor(0xffffffff / n) >= n) {
    let i = 1;
    if (n % 2 === 0) swap(i++, rng.uniformInt(1));
    while (i !== n) {
      const range = i + 1;
      const x = rng.uniformInt(range * (range + 1) - 1);
      const first = Math.floor(x / (range + 1));
      const second = x % (range + 1);
      swap(i++, first);
      swap(i++, second);
    }
    return;
  }
  for (let i = 1; i < n; ++i) swap(i, rng.uniformInt(i));
}

/** `std::normal_distribution<double>{0, 1}`. */
export class NormalDistribution {
  private saved = 0;
  private available = false;

  next(rng: Mt19937): number {
    if (this.available) {
      this.available = false;
      return this.saved;
    }
    let x: number;
    let y: number;
    let r2: number;
    do {
      x = 2 * rng.uniformF64() - 1;
      y = 2 * rng.uniformF64() - 1;
      r2 = x * x + y * y;
    } while (r2 > 1 || r2 === 0);
    const mult = Math.sqrt((-2 * log(r2)) / r2);
    this.saved = x * mult;
    this.available = true;
    return y * mult;
  }
}

/** `std::discrete_distribution<size_t>` built from `weights`, drawn once. */
export function drawDiscrete(weights: ArrayLike<number>, rng: Mt19937): number {
  const n = weights.length;
  if (n < 2) return 0;
  let sum = 0;
  for (let i = 0; i < n; ++i) sum += weights[i]!;
  const cp = new Float64Array(n);
  let acc = 0;
  for (let i = 0; i < n; ++i) {
    acc += weights[i]! / sum;
    cp[i] = acc;
  }
  cp[n - 1] = 1;
  const p = rng.uniformF64();
  let lo = 0;
  let hi = n;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (cp[mid]! < p) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

/**
 * `std::linear_congruential_engine<uint64_t, 16807, 0, 2^63>`, the engine used for row sampling.
 * The state is kept as a 31-bit high word and a 32-bit low word, both as the signed integers that engines
 * calculate with fastest.
 */
export class RowSamplingRng {
  private hi: number;
  private lo: number;

  /** Starts behind the first `skip` numbers. */
  constructor(seed: number, skip = 0) {
    let state = BigInt(seed >>> 0 || 1);
    for (let n = skip, factor = 16807n; n > 0; n = Math.floor(n / 2), factor = BigInt.asUintN(63, factor * factor)) {
      if (n % 2 === 1) state = BigInt.asUintN(63, state * factor);
    }
    this.hi = Number(state >> 32n);
    this.lo = Number(state & 0xffffffffn) | 0;
  }

  private step(): void {
    const { lo } = this;
    const carry = (((lo >>> 0) * 16807) / TWO32) | 0;
    this.lo = Math.imul(lo, 16807);
    this.hi = (Math.imul(this.hi, 16807) + carry) & 0x7fffffff;
  }

  /** `generate_canonical<double, 53>`. */
  uniformF64(): number {
    this.step();
    const r = (this.hi * TWO32 + ((this.lo >>> 0) - 1)) / 9223372036854775808;
    return r >= 1 ? 0.9999999999999999 : r;
  }

  /** `std::uniform_real_distribution<float>{0, 1}`. */
  uniformF32(): number {
    this.step();
    let hi = this.hi;
    let lo = (this.lo >>> 0) - 1;
    if (lo < 0) {
      lo += TWO32;
      hi -= 1;
    }
    // Keep a sticky bit so that rounding through double equals direct rounding to single.
    if (hi >= 2097152) {
      const low = lo % 1024;
      lo -= low;
      if (low !== 0 && (lo / 1024) % 2 === 0) lo += 1024;
    }
    const r = f32(f32(hi * TWO32 + lo) / 9223372036854775808);
    return r >= 1 ? 0.9999999403953552 : r;
  }
}

/** `std::minstd_rand`, the engine that samples document pairs for ranking. */
export class MinStdRand {
  private x: number;

  constructor(seed: number) {
    this.x = seed % 2147483647 || 1;
  }

  next(): number {
    return (this.x = (this.x * 48271) % 2147483647);
  }

  /** `std::uniform_int_distribution<size_t>{0, max}` for ranges below the range of the engine. */
  uniformInt(max: number): number {
    const range = max + 1;
    const scaling = Math.floor(2147483645 / range);
    const past = range * scaling;
    let r: number;
    do r = this.next() - 1;
    while (r >= past);
    return Math.floor(r / scaling);
  }
}
