/**
 * Single precision math that reproduces the C library used by XGBoost builds.
 *
 * `expf` and `logf` follow the table based algorithms of Arm's optimized-routines (the ones glibc
 * ships), so results agree to the last bit and are identical in every JavaScript engine.
 */
import { expm1, log1p, tanh } from './double.ts';

const f32 = Math.fround;
const f32buf = new Float32Array(1);
const u32buf = new Uint32Array(f32buf.buffer);
const f64buf = new Float64Array(1);
const u64buf = new Uint32Array(f64buf.buffer);

/** Tolerance that XGBoost uses for "is this split worth it" and similar checks. */
export const RT_EPS = f32(1e-6);
export const FLT_MAX = 3.4028234663852886e38;
export const FLT_MIN = 1.1754943508222875e-38;
export const FLT_EPSILON = 1.1920928955078125e-7;
export const FLT_DENORM_MIN = 1.401298464324817e-45;

export function floatBits(x: number): number {
  f32buf[0] = x;
  return u32buf[0]!;
}
export function bitsFloat(b: number): number {
  u32buf[0] = b;
  return f32buf[0]!;
}

const EXP_HI = [
  0x3ff00000, 0x3fefd9b0, 0x3fefb558, 0x3fef9301, 0x3fef72b8, 0x3fef5487, 0x3fef387a, 0x3fef1e9d,
  0x3fef06fe, 0x3feef1a7, 0x3feedea6, 0x3feece08, 0x3feebfda, 0x3feeb42b, 0x3feeab07, 0x3feea47e,
  0x3feea09e, 0x3fee9f75, 0x3feea114, 0x3feea589, 0x3feeace5, 0x3feeb737, 0x3feec491, 0x3feed503,
  0x3feee89f, 0x3feeff76, 0x3fef199b, 0x3fef3720, 0x3fef5818, 0x3fef7c97, 0x3fefa4af, 0x3fefd076,
];
const EXP_LO = [
  0x00000000, 0xd3158574, 0x6cf9890f, 0xd0125b51, 0x3c7d517b, 0x3168b9aa, 0x6e756238, 0xf51fdee1,
  0x0a31b715, 0x373aa9cb, 0x4c123422, 0x6061892d, 0xd5362a27, 0x569d4f82, 0xdd485429, 0xb03a5585,
  0x667f3bcd, 0xe8ec5f74, 0x73eb0187, 0x994cce13, 0x422aa0db, 0xb0cdc5e5, 0x82a3f090, 0xb23e255d,
  0x995ad3ad, 0xf2fb5e47, 0xdd85529c, 0xdcef9069, 0xdcfba487, 0x337b9b5f, 0xa2a490da, 0x5b6e4540,
];
/** 2^(i/32) for i in [0, 32). */
const EXP_TAB = new Float64Array(32);
for (let i = 0; i < 32; ++i) {
  u64buf[1] = EXP_HI[i]! + (i << 15);
  u64buf[0] = EXP_LO[i]!;
  EXP_TAB[i] = f64buf[0]!;
}
const POW2_OFFSET = 160;
const POW2 = new Float64Array(320);
for (let i = 0; i < POW2.length; ++i) POW2[i] = 2 ** (i - POW2_OFFSET);

const INV_LN2_N = 1.4426950408889634 * 32;
const SHIFT = 6755399441055744;
const EC0 = 0.05550361559341535 / 32 / 32 / 32;
const EC1 = 0.2402284522445722 / 32 / 32;
const EC2 = 0.6931471806916203 / 32;

/** `expf`: e^x in single precision. `x` must already be a single precision value. */
export function expf(x: number): number {
  if (!(x < 88 && x > -88)) {
    if (x !== x) return NaN;
    if (x > 88.72283172607422) return Infinity;
    if (x < -103.97207641601562) return 0;
  }
  const z0 = INV_LN2_N * x;
  const kd = z0 + SHIFT - SHIFT;
  const r = z0 - kd;
  const k = kd | 0;
  const s = EXP_TAB[k & 31]! * POW2[(k >> 5) + POW2_OFFSET]!;
  const z = EC0 * r + EC1;
  const r2 = r * r;
  let y = EC2 * r + 1;
  y = z * r2 + y;
  return f32(y * s);
}

const LOG_INVC = new Float64Array([
  1.398907162146528, 1.3403141896637998, 1.286432210124115, 1.2367150214269895, 1.1906977166711752,
  1.1479821020556429, 1.1082251448272158, 1.0711297413057381, 1.036437278977283, 1.0,
  0.9492859795739057, 0.8951049428609004, 0.8476821620351103, 0.8050314851692001,
  0.7664671008843108, 0.731428603316328,
]);
const LOG_LOGC = new Float64Array([
  -0.33569133332882284, -0.2929040563774074, -0.2518726580937369, -0.21245868807117255,
  -0.17453945183745634, -0.1380057072319758, -0.10275976698545139, -0.06871392447020525,
  -0.0357891387398228, 0.0, 0.05204517742929496, 0.11081431298787942, 0.1652495223695143,
  0.21687389031699977, 0.2659635028121397, 0.3127556664073557,
]);
const LN2 = 0.6931471805599453;
const LA0 = -0.25089342214237154;
const LA1 = 0.333456765744066;
const LA2 = -0.4999997485802103;

/** `logf`: natural logarithm in single precision. `x` must already be a single precision value. */
export function logf(x: number): number {
  f32buf[0] = x;
  let ix = u32buf[0]!;
  if (ix < 0x00800000 || ix >= 0x7f800000) {
    if (x === 0) return -Infinity;
    if (x === Infinity) return Infinity;
    if (!(x > 0)) return NaN;
    f32buf[0] = x * 8388608;
    ix = u32buf[0]! - (23 << 23);
  }
  const tmp = (ix - 0x3f330000) | 0;
  const i = (tmp >>> 19) & 15;
  const k = tmp >> 23;
  u32buf[0] = ix - (tmp & 0xff800000);
  const z = f32buf[0]!;
  const r = z * LOG_INVC[i]! - 1;
  const y0 = LOG_LOGC[i]! + k * LN2;
  const r2 = r * r;
  let y = LA1 * r + LA2;
  y = LA0 * r2 + y;
  y = y * r2 + (y0 + r);
  return f32(y);
}

/** `log1pf`. */
export function log1pf(x: number): number {
  return f32(log1p(x));
}
/** Remembers what `make` returns for an array as long as the array is around. Nobody may change the two. */
export function once<T extends object>(make: (values: Float32Array) => T): (values: Float32Array) => T {
  const made = new WeakMap<Float32Array, T>();
  return (values) => {
    let result = made.get(values);
    if (result === undefined) made.set(values, (result = make(values)));
    return result;
  };
}

/** `log1pf` of all labels. */
export const log1pOfLabels: (labels: Float32Array) => Float32Array = once((labels) => labels.map(log1pf));

/** `expm1f`. */
export function expm1f(x: number): number {
  return f32(expm1(x));
}

/** `hypotf`, which is infinite when one side is, even next to NaN. */
export function hypotf(x: number, y: number): number {
  const length = f32(Math.sqrt(x * x + y * y));
  return length === length || (Math.abs(x) !== Infinity && Math.abs(y) !== Infinity) ? length : Infinity;
}
/** `tanhf`. */
export function tanhf(x: number): number {
  return f32(tanh(x));
}
/** log(1 + e^x) in single precision. */
export function softplusf(x: number): number {
  return x > 0 ? f32(x + log1pf(expf(-x))) : log1pf(expf(x));
}
/** Inverse of {@link softplusf}. */
export function softplusInvf(x: number): number {
  x = Math.max(x, RT_EPS);
  return f32(x + logf(-expm1f(-x)));
}

/** Logistic function with the clipping XGBoost applies. */
export function sigmoidf(x: number): number {
  const y = 88.69999694824219 < -x ? 88.69999694824219 : -x;
  return f32(1 / f32(f32(expf(y) + 1) + 1e-16));
}
