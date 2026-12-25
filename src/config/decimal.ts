/** Numbers of parameters. XGBoost gets them as text and reads it in its own way, which decides the last bit. */

const f32 = Math.fround;
const same = (v: number): number => v;
/** Largest power of ten in single and in double precision. */
const MOST = { f32: 38, f64: 308 };
/** Decimals that count. */
const DECIMALS = 19;

/** Text that Python writes for a number. It has an exponent from other sizes on than in JavaScript. */
function pythonText(v: number): string {
  const size = Math.abs(v);
  return size > 0 && (size < 1e-4 || size >= 1e16) ? v.toExponential() : String(v);
}

/**
 * Reads a number like XGBoost: it rounds the part before the point and the part after it on their own
 * and applies the exponent in steps. Gives NaN for text that is no number.
 */
export function readDecimal(raw: number | string, kind: 'f32' | 'f64'): number {
  const text = typeof raw === 'number' ? pythonText(raw) : raw.trim();
  if (/^[+-]?inf(inity)?$/i.test(text)) return text[0] === '-' ? -Infinity : Infinity;
  const parts = /^([+-]?)(\d*)(?:\.(\d*))?(?:e([+-]?)(\d+))?$/i.exec(text);
  if (parts === null || !/\d/.test(text)) return NaN;
  const [, sign, whole = '', decimals = '', direction, exponent = '0'] = parts;
  const round = kind === 'f32' ? f32 : same;
  const steps = Number(exponent);
  // XGBoost has no answer here.
  if (steps > MOST[kind]) return round(Number(text));
  const digits = decimals.slice(0, DECIMALS);
  let v = round(round(Number(whole)) + round(Number(digits) / Number(`1e${digits.length}`)));
  let scale = 1;
  for (let left = steps; left > 0; left -= left >= 8 ? 8 : 1) scale = round(scale * (left >= 8 ? 1e8 : 10));
  v = round(direction === '-' ? v / scale : v * scale);
  return sign === '-' ? -v : v;
}
