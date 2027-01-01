/** Number formatting that matches C++ streams. */

/** `toExponential` with `digits` significant digits that settles exact ties on the even digit. */
function roundedExponential(x: number, digits: number): string {
  const s = x.toExponential(digits - 1);
  const e = s.indexOf('e');
  if ('02468'.includes(s[e - 1]!)) return s;
  const full = x.toExponential(100);
  const at = full.indexOf('.') + digits;
  if (full[at] !== '5' || !/^50*e/.test(full.slice(at))) return s;
  return full.slice(0, digits === 1 ? at - 1 : at) + full.slice(full.indexOf('e'));
}

/** `%.<precision>g`, including round-half-even on exact ties. */
export function formatG(x: number, precision: number): string {
  if (Number.isNaN(x)) return 'nan';
  if (x === Infinity) return 'inf';
  if (x === -Infinity) return '-inf';
  if (x === 0) return Object.is(x, -0) ? '-0' : '0';
  const exp = roundedExponential(x, precision);
  const e = exp.indexOf('e');
  const mantissa = exp.slice(0, e);
  const power = Number(exp.slice(e + 1));
  const neg = mantissa[0] === '-' ? '-' : '';
  const digits = mantissa.replace('-', '').replace('.', '').replace(/0+$/, '') || '0';
  if (power < -4 || power >= precision) {
    const frac = digits.length > 1 ? '.' + digits.slice(1) : '';
    const p = Math.abs(power);
    return `${neg}${digits[0]}${frac}e${power < 0 ? '-' : '+'}${p < 10 ? '0' : ''}${p}`;
  }
  if (power < 0) return `${neg}0.${'0'.repeat(-power - 1)}${digits}`;
  if (digits.length <= power + 1) return neg + digits + '0'.repeat(power + 1 - digits.length);
  return `${neg}${digits.slice(0, power + 1)}.${digits.slice(power + 1)}`;
}

const POWERS = Array.from({ length: 13 }, (_, k) => 10 ** k);
const scratchF32 = new Float32Array(1);
const scratchU32 = new Uint32Array(scratchF32.buffer);

/** Decimal with `p` digits that reads back as `x`, or an empty string. */
function decimalWithDigits(x: number, p: number): string {
  const s = roundedExponential(x, p);
  if (Math.fround(Number(s)) === x) return s;
  scratchF32[0] = x;
  if ((scratchU32[0]! & 0x7fffff) !== 0) return '';
  // Powers of two have a wider rounding interval on the side away from zero.
  const e = s.indexOf('e');
  const neg = s[0] === '-';
  const digits = Number(s.slice(neg ? 1 : 0, e).replace('.', '')) + 1;
  const up = `${neg ? '-' : ''}${digits}e${Number(s.slice(e + 1)) - (p - 1)}`;
  return Math.fround(Number(up)) === x ? up : '';
}

/** Shortest decimal that reads back as the single precision value `x`, as a double. */
function shortestF32(x: number): number {
  // Values with up to 7 digits have no shorter form.
  if (!Number.isFinite(x) || x === 0 || String(x).length <= 7) return x;
  let best = decimalWithDigits(x, 8);
  if (best === '') return Number(x.toExponential(8));
  for (let p = 7; p > 0; --p) {
    const shorter = decimalWithDigits(x, p);
    if (shorter === '') break;
    best = shorter;
  }
  return Number(best);
}

/** Text of `digits` times a power of ten, which belongs to the first digit. */
function scientific(digits: number, power: number, negative: boolean): string {
  const s = String(digits);
  let end = s.length;
  while (s.charCodeAt(end - 1) === 48) --end;
  return `${negative ? '-' : ''}${s[0]}${end > 1 ? '.' : ''}${s.slice(1, end)}E${power}`;
}

/**
 * {@link scientificF32} for numbers from 1e-4 to 1e9, null for others. All products are exact in double
 * precision: 25 bits for the number or the middle between two, and 28 bits for the odd part of 1e12.
 */
function scientificInRange(x: number): string | null {
  const a = Math.abs(x);
  if (!(a >= 1e-4 && a < 1e9)) return null;
  scratchF32[0] = a;
  const bits = scratchU32[0]!;
  // Powers of two have a narrower interval on one side, which matters only for fractions and long numbers.
  if ((bits & 0x7fffff) === 0 && !(a < 1e7 && Number.isInteger(a))) return null;
  // Scaled to 9 digits before the point.
  let k = 8 - Math.floor(Math.log10(a));
  if (k > 12) return null;
  let v = a * POWERS[k]!;
  if (v >= 1e9) v = a * POWERS[--k]!;
  else if (v < 1e8) {
    if (k === 12) return null;
    v = a * POWERS[++k]!;
  }
  scratchU32[0] = bits & 0x7f800000;
  const half = scratchF32[0]! * 2 ** -24 * POWERS[k]!;
  const inclusive = (bits & 1) === 0;
  let best = 0;
  for (let unit = 1; unit <= 1e8; unit *= 10) {
    let m = Math.floor(v / unit);
    const rest = 2 * (v - m * unit);
    if (rest > unit || (rest === unit && m % 2 === 1)) ++m;
    const off = Math.abs(m * unit - v);
    if (unit > 1 && !(off < half || (off === half && inclusive))) break;
    best = m * unit;
  }
  return best >= 1e9 ? scientific(best / 10, 9 - k, x < 0) : scientific(best, 8 - k, x < 0);
}

/** Shortest scientific notation, such as `5E-1`, as XGBoost writes single precision numbers. */
export function scientificF32(x: number): string {
  const quick = scientificInRange(x);
  if (quick !== null) return quick;
  if (Number.isNaN(x)) return 'NaN';
  if (x === Infinity) return 'Infinity';
  if (x === -Infinity) return '-Infinity';
  if (x === 0) return Object.is(x, -0) ? '-0E0' : '0E0';
  const s = shortestF32(x).toExponential();
  const e = s.indexOf('e');
  return s[e + 1] === '+' ? `${s.slice(0, e)}E${s.slice(e + 2)}` : `${s.slice(0, e)}E${s.slice(e + 1)}`;
}

/** Shortest text of a double in the notation of Python's `repr`. */
export function reprF64(x: number): string {
  if (Number.isNaN(x)) return 'nan';
  if (!Number.isFinite(x)) return x > 0 ? 'inf' : '-inf';
  if (Number.isInteger(x) && Math.abs(x) < 1e16) return `${Object.is(x, -0) ? '-0' : x}.0`;
  const a = Math.abs(x);
  const text = a >= 1e16 || a < 1e-4 ? x.toExponential() : String(x);
  return text.replace(/e([+-])(\d)$/, 'e$10$2');
}

/** Text with a fixed number of decimals. Rounds ties to even like Python and C. */
export function fixed(x: number, digits: number): string {
  if (Number.isNaN(x)) return 'nan';
  if (!Number.isFinite(x)) return x > 0 ? 'inf' : '-inf';
  const a = Math.abs(x);
  const sign = x < 0 || Object.is(x, -0) ? '-' : '';
  if (digits === 0) {
    const lower = Math.floor(a);
    return sign + (a - lower === 0.5 && lower % 2 === 0 ? lower : BigInt(Math.round(a)));
  }
  if (a >= 1e21) return `${sign}${BigInt(a)}.${'0'.repeat(digits)}`;
  // Values with exactly one more binary digit after the point lie in the middle of two results.
  if (Number.isInteger(a * 2 ** (digits + 1)) && !Number.isInteger(a * 2 ** digits)) {
    const down = a.toFixed(digits + 1).slice(0, -1);
    if (Number(down[down.length - 1]) % 2 === 0) return sign + down;
  }
  return sign + a.toFixed(digits);
}

/** Rounds to 17 decimals. XGBoost reports metrics in this form. */
export function round17(x: number): number {
  return Math.abs(x) < 1 ? Number(fixed(x, 17)) : x;
}
