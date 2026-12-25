/**
 * Exponentials and logarithms in double precision. JavaScript engines round the last bit of `Math.exp` and its
 * relatives in different ways. These follow fdlibm like the ones in V8, so that every engine comes to the same results.
 */

const f64 = new Float64Array(1);
const words = new Int32Array(f64.buffer);

/** The upper half of the bits: sign, exponent and the first digits. */
function high(x: number): number {
  f64[0] = x;
  return words[1]!;
}

/** `x` without the lower half of its bits. */
export function upper(x: number): number {
  f64[0] = x;
  words[0] = 0;
  return f64[0]!;
}

// Processors read a table faster than a number whose halves were just written.
const LEAST = -1074;
const POWERS = new Float64Array(1024 - LEAST);
for (let i = 0, p = 5e-324; i < POWERS.length; ++i, p *= 2) POWERS[i] = p;

/** 2^k */
const power = (k: number): number => POWERS[k - LEAST]!;

// About half and one and a half times ln 2.
const HALF = 0.3465735912322998;
const MORE = 1.0397205352783203;
// ln 2 in two parts, of which multiples of the first one are exact.
const LN2_HI = 6.93147180369123816490e-1;
const LN2_LO = 1.90821492927058770002e-10;
const INV_LN2 = 1.44269504088896338700;
const TWO1023 = 8.98846567431158e307;

/** e^x = 1 + x + x c / (2 - c) for small numbers. This is c. */
function remainder(x: number): number {
  const t = x * x;
  return (
    x -
    t *
      (1.66666666666666019037e-1 +
        t * (-2.77777777770155933842e-3 + t * (6.61375632143793436117e-5 + t * (-1.65339022054652515390e-6 + t * 4.13813679705723846039e-8))))
  );
}

/** `Math.exp` */
export function exp(x: number): number {
  const a = Math.abs(x);
  if (!(a < 709)) {
    if (x !== x) return NaN;
    if (x > 7.09782712893383973096e2) return Infinity;
    if (x < -7.45133219101941108420e2) return 0;
  }
  let k = 0;
  let hi = 0;
  let lo = 0;
  if (a >= HALF) {
    if (x === 1) return Math.E;
    if (a < MORE) k = x < 0 ? -1 : 1;
    else k = (INV_LN2 * x + (x < 0 ? -0.5 : 0.5)) | 0;
    hi = x - k * LN2_HI;
    lo = k * LN2_LO;
    x = hi - lo;
  } else if (a < 2 ** -28) return 1 + x;
  const c = remainder(x);
  if (k === 0) return 1 - ((x * c) / (c - 2) - x);
  const y = 1 - (lo - (x * c) / (2 - c) - hi);
  if (k === 1024) return y * 2 * TWO1023;
  return k >= -1021 ? y * power(k) : y * power(k + 1000) * 9.33263618503218878990e-302;
}

/** `Math.expm1`: e^x - 1. */
export function expm1(x: number): number {
  const a = Math.abs(x);
  if (!(a < 38.81622314453125)) {
    if (x !== x) return NaN;
    if (x > 7.09782712893383973096e2) return Infinity;
    if (x < 0) return -1;
  }
  let k = 0;
  let c = 0;
  if (a >= HALF) {
    if (a < MORE) k = x < 0 ? -1 : 1;
    else k = (INV_LN2 * x + (x < 0 ? -0.5 : 0.5)) | 0;
    const hi = x - k * LN2_HI;
    const lo = k * LN2_LO;
    x = hi - lo;
    c = hi - x - lo;
  } else if (a < 2 ** -54) return x;
  const half = 0.5 * x;
  const s = x * half;
  const r =
    1 +
    s *
      (-3.33333333333331316428e-2 +
        s * (1.58730158725481460165e-3 + s * (-7.93650757867487942473e-5 + s * (4.00821782732936239552e-6 + s * -2.01099218183624371326e-7))));
  const t = 3 - r * half;
  const e = s * ((r - t) / (6 - x * t));
  return k === 0 ? x - (x * e - s) : scaled(k, x, x * (e - c) - c - s);
}

/** 2^k (1 + x - e) - 1 */
function scaled(k: number, x: number, e: number): number {
  if (k === -1) return 0.5 * (x - e) - 0.5;
  if (k === 1) return x < -0.25 ? -2 * (e - (x + 0.5)) : 1 + 2 * (x - e);
  if (k <= -2 || k > 56) {
    const y = 1 - (e - x);
    return (k === 1024 ? y * 2 * TWO1023 : y * power(k)) - 1;
  }
  if (k < 20) return (1 - power(-k) - (e - x)) * power(k);
  return (x - (e + power(-k)) + 1) * power(k);
}

/** `Math.tanh` */
export function tanh(x: number): number {
  const a = Math.abs(x);
  if (x !== x || a < 2 ** -28) return x;
  let z = 1;
  if (a < 1) {
    const t = expm1(-2 * a);
    z = -t / (t + 2);
  } else if (a < 22) z = 1 - 2 / (expm1(2 * a) + 2);
  return x < 0 ? -z : z;
}

/** log(1 + f) = f - f^2 / 2 + s * (f^2 / 2 + R) for s = f / (2 + f). This is R, for z = s^2. */
function rest(z: number): number {
  const w = z * z;
  const even = w * (3.999999999940941908e-1 + w * (2.222219843214978396e-1 + w * 1.531383769920937332e-1));
  const odd = z * (6.666666666666735130e-1 + w * (2.857142874366239149e-1 + w * (1.818357216161805012e-1 + w * 1.479819860511658591e-1)));
  return odd + even;
}

/** Exponent of a normal number whose mantissa stays between the square roots of 1/2 and 2. `hx` is its upper half. */
const exponent = (hx: number): number => (hx >> 20) - 1023 + (((hx & 0xfffff) + 0x95f64) >> 20);

/** `Math.log` */
export function log(x: number): number {
  if (!(x > 0 && x < Infinity)) return x === 0 ? -Infinity : x === Infinity ? x : NaN;
  const small = x < 2 ** -1022;
  if (small) x *= 2 ** 54;
  const word = high(x);
  const k = exponent(word);
  return logOf(small ? k - 54 : k, x * power(-k) - 1, word & 0xfffff);
}

/** k ln 2 + log(1 + f) */
function logOf(k: number, f: number, digits: number): number {
  if (((2 + digits) & 0xfffff) < 3) {
    if (f === 0) return k * LN2_HI + k * LN2_LO;
    const r = f * f * (0.5 - 0.33333333333333333 * f);
    return k === 0 ? f - r : k * LN2_HI - (r - k * LN2_LO - f);
  }
  const s = f / (2 + f);
  const r = rest(s * s);
  if (((digits - 0x6147a) | (0x6b851 - digits)) > 0) {
    const half = 0.5 * f * f;
    return k === 0 ? f - (half - s * (half + r)) : k * LN2_HI - (half - (s * (half + r) + k * LN2_LO) - f);
  }
  return k === 0 ? f - s * (f - r) : k * LN2_HI - (s * (f - r) - k * LN2_LO - f);
}

/** `Math.log2` of a number from 1 on. */
export function log2(x: number): number {
  if (!(x > 1 && x < Infinity)) return x === 1 ? 0 : x;
  const k = exponent(high(x));
  const f = x * power(-k) - 1;
  const half = 0.5 * f * f;
  const s = f / (2 + f);
  const r = s * (half + rest(s * s));
  const hi = upper(f - half);
  const lo = f - hi - half + r;
  const top = hi * 1.44269504072144627571;
  const w = k + top;
  return (lo + hi) * 1.67517131648865118353e-10 + lo * 1.44269504072144627571 + (k - w + top) + w;
}

/** `Math.log1p`: log(1 + x). Rare cases stand apart, which keeps this short enough for engines to insert it into loops. */
export function log1p(x: number): number {
  if (!(x > -1 && x < Infinity && (x >= 2 ** -29 || x <= -(2 ** -29)))) return log1pOfEdge(x);
  let k = 0;
  let f = x;
  let c = 0;
  let digits = 1;
  // Between the square roots of 1/2 and 2 the number is its own mantissa.
  if (x >= 0.4142136573791504 || x <= -0.292893648147583) {
    const large = x >= 2 ** 53;
    const u = large ? x : 1 + x;
    const hu = high(u);
    k = (hu >> 20) - 1023;
    if (!large) c = (k > 0 ? 1 - (u - x) : x - (u - 1)) / u;
    digits = hu & 0xfffff;
    if (digits >= 0x6a09e) {
      ++k;
      digits = (0x100000 - digits) >> 2;
    }
    f = u * power(-k) - 1;
  }
  if (digits === 0) return log1pOfPower(k, f, c);
  const half = 0.5 * f * f;
  const s = f / (2 + f);
  const r = s * (half + series(s * s));
  return k === 0 ? f - (half - r) : k * LN2_HI - (half - (r + (k * LN2_LO + c)) - f);
}

function log1pOfEdge(x: number): number {
  if (x > -1 && x < Infinity) return Math.abs(x) < 2 ** -54 ? x : x - x * x * 0.5;
  return x === -1 ? -Infinity : x === Infinity ? x : NaN;
}

/** For 1 + x next to a power of two. */
function log1pOfPower(k: number, f: number, c: number): number {
  if (f === 0) return k === 0 ? 0 : k * LN2_HI + (c + k * LN2_LO);
  const r = 0.5 * f * f * (1 - 0.66666666666666666 * f);
  return k === 0 ? f - r : k * LN2_HI - (r - (k * LN2_LO + c) - f);
}

/** Like `rest`, in another order. */
function series(z: number): number {
  return (
    z *
    (6.666666666666735130e-1 +
      z *
        (3.999999999940941908e-1 +
          z *
            (2.857142874366239149e-1 +
              z * (2.222219843214978396e-1 + z * (1.818357216161805012e-1 + z * (1.531383769920937332e-1 + z * 1.479819860511658591e-1))))))
  );
}

/** `x ** y` for numbers from 0 on and exponents from 0 to 1. */
export function pow(x: number, y: number): number {
  if (y === 0) return 1;
  if (y === 1 || x === 1 || x === Infinity) return x;
  if (!(x > 0)) return x === 0 ? 0 : NaN;
  if (y === 0.5) return Math.sqrt(x);
  // x = 2^n * a, with a near 1 or near 1.5.
  let n = 0;
  if (x < 2 ** -1022) {
    x *= 2 ** 53;
    n = -53;
  }
  let word = high(x);
  const digits = word & 0xfffff;
  let k = (word >> 20) - 1023;
  const middle = digits > 0x3988e && digits < 0xbb67a;
  if (digits >= 0xbb67a) ++k;
  const a = x * power(-k);
  n += k;
  word = high(a);
  const near = middle ? 1.5 : 1;
  // log2(a) in two parts, from s = (a - near) / (a + near).
  const u = a - near;
  const v = 1 / (a + near);
  const s = u * v;
  const sHi = upper(s);
  f64[0] = 0;
  words[1] = ((word >> 1) | 0x20000000) + 0x80000 + (middle ? 0x40000 : 0);
  let tHi = f64[0]!;
  let tLo = a - (tHi - near);
  const sLo = v * (u - sHi * tHi - sHi * tLo);
  const z = s * s;
  const r =
    z *
      z *
      (5.99999999999994648725e-1 +
        z *
          (4.28571428578550184252e-1 +
            z * (3.33333329818377432918e-1 + z * (2.72728123808534006489e-1 + z * (2.30660745775561754067e-1 + z * 2.06975017800338417784e-1))))) +
    sLo * (sHi + s);
  const square = sHi * sHi;
  tHi = upper(3 + square + r);
  tLo = r - (tHi - 3 - square);
  const p = sHi * tHi;
  const q = sLo * tHi + tLo * s;
  const pHi = upper(p + q);
  const pLo = q - (pHi - p);
  const zHi = 9.61796700954437255859e-1 * pHi;
  const zLo = -7.02846165095275826516e-9 * pHi + pLo * 9.61796693925975554329e-1 + (middle ? 1.35003920212974897128e-8 : 0);
  const offset = middle ? 5.84962487220764160156e-1 : 0;
  const logHi = upper(zHi + zLo + offset + n);
  const logLo = zLo - (logHi - n - offset - zHi);
  // y * log2(x) in two parts, then 2 to the power of it.
  const yHi = upper(y);
  const low = (y - yHi) * logHi + y * logLo;
  let top = yHi * logHi;
  const rounded = upper(low + top);
  const size = Math.abs(rounded) > 0.5 ? Math.floor(Math.abs(rounded) + 0.5) : 0;
  const whole = rounded < 0 ? -size : size;
  top -= whole;
  const t = upper(low + top);
  const g = t * 6.93147182464599609375e-1;
  const h = (low - (t - top)) * 6.93147180559945286227e-1 + t * -1.90465429995776804525e-9;
  const e = g + h;
  const w = h - (e - g);
  const c = remainder(e);
  const out = 1 - ((e * c) / (c - 2 - (w + e * w)) - e);
  return whole > 0 ? out * 2 * power(whole - 1) : out * power(whole);
}
