/**
 * The document model shared by XGBoost's JSON and UBJSON formats. Writers produce the same bytes as
 * the reference implementation: keys are sorted and single precision numbers use their shortest form.
 */
import { invalidModel } from '../errors.ts';
import { scientificF32 } from '../math/format.ts';

export type TypedArray =
  | Float32Array
  | Float64Array
  | Int8Array
  | Uint8Array
  | Int16Array
  | Int32Array
  | BigInt64Array;
export type Json = null | boolean | number | string | Json[] | JsonObject | TypedArray | FloatList;
export interface JsonObject {
  [key: string]: Json;
}

/** Plain list whose entries are always written as single precision numbers. Reads back as an array. */
export class FloatList {
  readonly values: Float32Array;

  constructor(values: ArrayLike<number>) {
    this.values = Float32Array.from(values);
  }
}

export function isObject(v: Json | undefined): v is JsonObject {
  return typeof v === 'object' && v !== null && !Array.isArray(v) && !ArrayBuffer.isView(v);
}

/** Member of an object that has to exist. */
export function member(v: Json | undefined, key: string): Json {
  if (!isObject(v)) throw invalidModel(`Expected an object with the member \`${key}\`.`);
  const out = Object.hasOwn(v, key) ? v[key] : undefined;
  if (out === undefined) throw invalidModel(`The model lacks the member \`${key}\`.`);
  return out;
}
export function optional(v: Json | undefined, key: string): Json | undefined {
  return isObject(v) && Object.hasOwn(v, key) ? v[key] : undefined;
}
export function text(v: Json | undefined, what: string): string {
  if (typeof v !== 'string') throw invalidModel(`Expected \`${what}\` to be a string.`);
  return v;
}
/** Integer stored as a number or as text. */
export function integer(v: Json | undefined, what: string): number {
  const n = typeof v === 'string' && v.trim() !== '' ? Number(v) : v;
  if (typeof n !== 'number' || !Number.isInteger(n)) throw invalidModel(`Expected \`${what}\` to be an integer.`);
  return n;
}
/** Numbers of a plain or typed array. Booleans count as 0 and 1. */
export function numbers(v: Json | undefined, what: string): ArrayLike<number> {
  if (v instanceof BigInt64Array) return Float64Array.from(v, Number);
  if (v instanceof FloatList) return v.values;
  if (ArrayBuffer.isView(v)) return v;
  if (!Array.isArray(v)) throw invalidModel(`Expected \`${what}\` to be an array of numbers.`);
  let clean = true;
  for (let i = 0; i < v.length && clean; ++i) clean = typeof v[i] === 'number';
  if (clean) return v as number[];
  return v.map((x) => {
    if (typeof x === 'boolean') return x ? 1 : 0;
    if (typeof x !== 'number') throw invalidModel(`Expected \`${what}\` to be an array of numbers.`);
    return x;
  });
}
export function strings(v: Json | undefined, what: string): string[] {
  if (Array.isArray(v) && Array.from(v).every((x) => typeof x === 'string')) return v as string[];
  if (ArrayBuffer.isView(v) && v.byteLength === 0) return [];
  throw invalidModel(`Expected \`${what}\` to be an array of strings.`);
}

// ---------------------------------------------------------------- JSON text

/**
 * Parses JSON including the `NaN`, `Infinity` and `-Infinity` literals found in models. XGBoost has no
 * unicode escapes: it writes a backslash before a `u` once and reads both unchanged. Values of
 * `attributes`, which often hold JSON themselves, follow this rule. Elsewhere four digits after `\\u`
 * are the escape of standard JSON, which other programs write.
 */
export function parseJson(source: string): Json {
  if (source.includes('\\u')) return new TextReader(source).document();
  try {
    return JSON.parse(source) as Json;
  } catch (cause) {
    if (!/NaN|Infinity/.test(source)) throw invalidModel(`Malformed JSON: ${(cause as Error).message}`, cause);
  }
  return new TextReader(source).document();
}

/** An escape sequence, with its digits when it is a complete unicode escape. */
const ESCAPE = /\\(?:u([0-9a-fA-F]{4})|.)/gs;

class TextReader {
  private readonly s: string;
  private at = 0;

  constructor(s: string) {
    this.s = s;
  }

  document(): Json {
    const v = this.value(0);
    this.space();
    if (this.at !== this.s.length) this.fail();
    return v;
  }

  private fail(): never {
    throw invalidModel(`Malformed JSON at position ${this.at}.`);
  }

  private space(): void {
    for (;;) {
      const c = this.s.charCodeAt(this.at);
      if (c === 32 || c === 10 || c === 13 || c === 9) ++this.at;
      else return;
    }
  }

  private literal(word: string, v: Json): Json {
    if (!this.s.startsWith(word, this.at)) this.fail();
    this.at += word.length;
    return v;
  }

  private string(verbatim: boolean): string {
    const start = this.at++;
    for (; this.at < this.s.length; ++this.at) {
      const c = this.s[this.at];
      if (c === '\\') ++this.at;
      else if (c === '"') {
        ++this.at;
        try {
          return JSON.parse(this.s.slice(start, this.at).replace(ESCAPE, (e, digits?: string) => {
            if (e[1] !== 'u' || (digits !== undefined && !verbatim)) return e;
            return `\\${e}`;
          })) as string;
        } catch {
          this.at = start;
          this.fail();
        }
      }
    }
    return this.fail();
  }

  private value(depth: number, verbatim = false): Json {
    if (depth > 512) this.fail();
    this.space();
    const c = this.s[this.at];
    if (c === '{') {
      const out: JsonObject = {};
      ++this.at;
      this.space();
      if (this.s[this.at] === '}') return ++this.at, out;
      for (;;) {
        this.space();
        if (this.s[this.at] !== '"') this.fail();
        const key = this.string(verbatim);
        this.space();
        if (this.s[this.at++] !== ':') this.fail();
        setOwn(out, key, this.value(depth + 1, verbatim || key === 'attributes'));
        this.space();
        const d = this.s[this.at++];
        if (d === '}') return out;
        if (d !== ',') this.fail();
      }
    }
    if (c === '[') {
      const out: Json[] = [];
      ++this.at;
      this.space();
      if (this.s[this.at] === ']') return ++this.at, out;
      for (;;) {
        out.push(this.value(depth + 1));
        this.space();
        const d = this.s[this.at++];
        if (d === ']') return out;
        if (d !== ',') this.fail();
      }
    }
    if (c === '"') return this.string(verbatim);
    if (c === 't') return this.literal('true', true);
    if (c === 'f') return this.literal('false', false);
    if (c === 'n') return this.literal('null', null);
    if (c === 'N') return this.literal('NaN', NaN);
    if (c === 'I') return this.literal('Infinity', Infinity);
    if (c === '-' && this.s[this.at + 1] === 'I') return this.literal('-Infinity', -Infinity);
    const re = /-?\d+(?:\.\d*)?(?:[eE][+-]?\d+)?/y;
    re.lastIndex = this.at;
    const m = re.exec(this.s);
    if (m === null) return this.fail();
    this.at = re.lastIndex;
    return Number(m[0]);
  }
}

/** Assigns without touching the prototype, whatever the key is. */
function setOwn(target: JsonObject, key: string, value: Json): void {
  if (key === '__proto__') Object.defineProperty(target, key, { value, enumerable: true, configurable: true, writable: true });
  else target[key] = value;
}

const encoder = new TextEncoder();
// Each length-delimited string is data, including any leading U+FEFF.
const decoder = new TextDecoder('utf-8', { fatal: true, ignoreBOM: true });

export function decodeUtf8(bytes: Uint8Array): string {
  try {
    return decoder.decode(bytes);
  } catch (cause) {
    throw invalidModel('The model contains invalid UTF-8 text.', cause);
  }
}

/** Orders keys by their UTF-8 bytes. */
function sortedKeys(o: JsonObject): string[] {
  const keys = Object.keys(o);
  if (keys.every((k) => /^[\x00-\x7f]*$/.test(k))) return keys.sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
  const bytes = new Map(keys.map((k) => [k, encoder.encode(k)]));
  return keys.sort((a, b) => {
    const x = bytes.get(a)!;
    const y = bytes.get(b)!;
    for (let i = 0; i < Math.min(x.length, y.length); ++i) if (x[i] !== y[i]) return x[i]! - y[i]!;
    return x.length - y.length;
  });
}

export function writeJson(v: Json): string {
  const out: string[] = [];
  put(v, out);
  return out.join('');
}

function put(v: Json, out: string[], verbatim = false): void {
  if (v === null) out.push('null');
  else if (typeof v === 'boolean') out.push(v ? 'true' : 'false');
  else if (typeof v === 'number') out.push(Number.isInteger(v) ? String(v) : scientificF32(v));
  else if (typeof v === 'string') out.push(quote(v, verbatim));
  else if (v instanceof FloatList) put(v.values, out);
  else if (v instanceof Float32Array || v instanceof Float64Array) {
    const parts = new Array<string>(v.length);
    for (let i = 0; i < v.length; ++i) parts[i] = scientificF32(v[i]!);
    out.push('[', parts.join(','), ']');
  } else if (ArrayBuffer.isView(v)) out.push('[', v.join(','), ']');
  else if (Array.isArray(v)) {
    out.push('[');
    for (let i = 0; i < v.length; ++i) {
      if (i > 0) out.push(',');
      put(v[i]!, out);
    }
    out.push(']');
  } else {
    out.push('{');
    let first = true;
    for (const k of sortedKeys(v)) {
      if (!first) out.push(',');
      first = false;
      out.push(quote(k, verbatim), ':');
      put(v[k]!, out, verbatim || k === 'attributes');
    }
    out.push('}');
  }
}

function quote(s: string, verbatim: boolean): string {
  const text = JSON.stringify(s);
  if (!verbatim || !s.includes('\\u')) return text;
  return text.replace(ESCAPE, (e, _digits, at: number) => (/^\\\\u[0-9a-fA-F]{4}/.test(text.slice(at, at + 7)) ? '\\' : e));
}

// ---------------------------------------------------------------- UBJSON

const LITTLE = new Uint8Array(new Uint16Array([1]).buffer)[0] === 1;
const TYPES = [
  ['d', Float32Array, 4],
  ['D', Float64Array, 8],
  ['i', Int8Array, 1],
  ['U', Uint8Array, 1],
  ['I', Int16Array, 2],
  ['l', Int32Array, 4],
  ['L', BigInt64Array, 8],
] as const;

/** Bytes in memory of their own, which `Blob`, `Response` and `writeFile` take. */
export type Bytes = ReturnType<Uint8Array['slice']>;

class ByteWriter {
  private buf = new Uint8Array(1 << 14);
  private view = new DataView(this.buf.buffer);
  private n = 0;

  /** Reserves space and returns its offset. This can replace `buf` and `view`, so call it first. */
  private room(bytes: number): number {
    const at = this.n;
    if (at + bytes > this.buf.length) {
      const next = new Uint8Array(Math.max(this.buf.length * 2, at + bytes));
      next.set(this.buf.subarray(0, at));
      this.buf = next;
      this.view = new DataView(next.buffer);
    }
    this.n = at + bytes;
    return at;
  }
  mark(c: string): void {
    const at = this.room(c.length);
    for (let i = 0; i < c.length; ++i) this.buf[at + i] = c.charCodeAt(i);
  }
  private int64(v: number): void {
    const at = this.room(8);
    this.view.setBigInt64(at, BigInt(v));
  }
  length(v: number): void {
    this.mark('L');
    this.int64(v);
  }
  float(v: number): void {
    this.mark('d');
    const at = this.room(4);
    if (Number.isNaN(v)) this.view.setUint32(at, NAN);
    else this.view.setFloat32(at, v);
  }
  string(s: string): void {
    const bytes = encoder.encode(s);
    this.length(bytes.length);
    const at = this.room(bytes.length);
    this.buf.set(bytes, at);
  }
  number(v: number): void {
    if (!Number.isInteger(v)) this.float(v);
    else if (v > -128 && v < 127) {
      this.mark('i');
      const at = this.room(1);
      this.view.setInt8(at, v);
    } else if (v > -32768 && v < 32767) {
      this.mark('I');
      const at = this.room(2);
      this.view.setInt16(at, v);
    } else if (v > -2147483648 && v < 2147483647) {
      this.mark('l');
      const at = this.room(4);
      this.view.setInt32(at, v);
    } else {
      this.mark('L');
      this.int64(v);
    }
  }
  array(values: TypedArray): void {
    const v = values instanceof Float32Array ? sameNaN(values) : values;
    const type = TYPES.find(([, ctor]) => v instanceof ctor)!;
    this.mark('[$' + type[0] + '#');
    this.length(v.length);
    const at = this.room(v.byteLength);
    let bytes = new Uint8Array(v.buffer, v.byteOffset, v.byteLength);
    if (LITTLE && type[2] > 1) swapBytes((bytes = bytes.slice()), type[2]);
    this.buf.set(bytes, at);
  }
  done(): Bytes {
    return this.buf.slice(0, this.n);
  }
}

/** The form of NaN in files. In memory the engine picks any of them, but equal models have equal files. */
const NAN = 0x7fc00000;

/** The same numbers with this form of NaN. */
function sameNaN(v: Float32Array): Float32Array {
  if (!v.includes(NaN)) return v;
  const out = v.slice();
  const bits = new Uint32Array(out.buffer);
  v.forEach((x, i) => {
    if (Number.isNaN(x)) bits[i] = NAN;
  });
  return out;
}

/** Turns the byte order of numbers around. The bytes begin their buffer, as those of a copy do. */
function swapBytes(b: Uint8Array, width: number): void {
  if (width === 1) return;
  if (width >= 4) {
    const words = new Int32Array(b.buffer, 0, b.length >> 2);
    for (let i = 0; i < words.length; ++i) {
      const w = words[i]!;
      words[i] = (w << 24) | ((w & 0xff00) << 8) | ((w >>> 8) & 0xff00) | (w >>> 24);
    }
    for (let i = 0; width === 8 && i < words.length; i += 2) {
      const w = words[i]!;
      words[i] = words[i + 1]!;
      words[i + 1] = w;
    }
    return;
  }
  for (let i = 0; i < b.length; i += width) {
    for (let lo = i, hi = i + width - 1; lo < hi; ++lo, --hi) {
      const t = b[lo]!;
      b[lo] = b[hi]!;
      b[hi] = t;
    }
  }
}

export function writeUbjson(v: Json): Bytes {
  const w = new ByteWriter();
  putBinary(v, w);
  return w.done();
}

function putBinary(v: Json, w: ByteWriter): void {
  if (v === null) w.mark('Z');
  else if (typeof v === 'boolean') w.mark(v ? 'T' : 'F');
  else if (typeof v === 'number') w.number(v);
  else if (typeof v === 'string') {
    w.mark('S');
    w.string(v);
  } else if (v instanceof FloatList) {
    w.mark('[#');
    w.length(v.values.length);
    for (const x of v.values) w.float(x);
  } else if (ArrayBuffer.isView(v)) w.array(v);
  else if (Array.isArray(v)) {
    w.mark('[#');
    w.length(v.length);
    for (const x of v) putBinary(x, w);
  } else {
    w.mark('{');
    for (const k of sortedKeys(v)) {
      w.string(k);
      putBinary(v[k]!, w);
    }
    w.mark('}');
  }
}

export function parseUbjson(bytes: Uint8Array): Json {
  const r = new ByteReader(bytes);
  const v = r.value(0);
  r.finish();
  return v;
}

class ByteReader {
  private readonly b: Uint8Array;
  private readonly view: DataView;
  private at = 0;

  constructor(b: Uint8Array) {
    this.b = b;
    this.view = new DataView(b.buffer, b.byteOffset, b.byteLength);
  }

  finish(): void {
    while (this.at < this.b.length && (this.b[this.at] === 78 || this.b[this.at] === 0)) ++this.at;
    if (this.at !== this.b.length) throw invalidModel(`Unexpected bytes after the end of the UBJSON document at offset ${this.at}.`);
  }

  private take(n: number): number {
    const at = this.at;
    if (!(n >= 0) || at + n > this.b.length) throw invalidModel('The UBJSON document ends too early.');
    this.at = at + n;
    return at;
  }
  private marker(): string {
    return String.fromCharCode(this.b[this.take(1)]!);
  }
  private scalar(type: string): number {
    switch (type) {
      case 'd':
        return this.view.getFloat32(this.take(4));
      case 'D':
        return this.view.getFloat64(this.take(8));
      case 'i':
        return this.view.getInt8(this.take(1));
      case 'U':
      case 'C':
        return this.b[this.take(1)]!;
      case 'I':
        return this.view.getInt16(this.take(2));
      case 'l':
        return this.view.getInt32(this.take(4));
      case 'L':
        return Number(this.view.getBigInt64(this.take(8)));
      default:
        throw invalidModel(`Unknown UBJSON marker \`${type}\` at offset ${this.at - 1}.`);
    }
  }
  private size(): number {
    const type = this.marker();
    if (!'iUIlL'.includes(type)) throw invalidModel(`Invalid UBJSON length at offset ${this.at - 1}.`);
    const n = this.scalar(type);
    if (n < 0) throw invalidModel(`Invalid UBJSON length at offset ${this.at - 1}.`);
    return n;
  }
  private string(): string {
    const n = this.size();
    const at = this.take(n);
    return decodeUtf8(this.b.subarray(at, at + n));
  }
  private array(depth: number): Json {
    let next = this.marker();
    if (next === '$') {
      const type = this.marker();
      if (this.marker() !== '#') throw invalidModel('Typed UBJSON arrays need a length.');
      const n = this.size();
      const spec = TYPES.find(([m]) => m === type);
      if (spec === undefined) throw invalidModel(`Unsupported UBJSON array type \`${type}\`.`);
      const at = this.take(n * spec[2]);
      const copy = this.b.slice(at, at + n * spec[2]);
      if (LITTLE) swapBytes(copy, spec[2]);
      return new spec[1](copy.buffer as ArrayBuffer);
    }
    const out: Json[] = [];
    if (next === '#') {
      const n = this.size();
      for (let i = 0; i < n; ++i) out.push(this.value(depth + 1));
      return out;
    }
    while (next !== ']') {
      --this.at;
      out.push(this.value(depth + 1));
      next = this.marker();
    }
    return out;
  }

  value(depth: number): Json {
    if (depth > 512) throw invalidModel('The UBJSON document is nested too deeply.');
    const type = this.marker();
    switch (type) {
      case '{': {
        const out: JsonObject = {};
        while (this.b[this.at] !== 125) setOwn(out, this.string(), this.value(depth + 1));
        ++this.at;
        return out;
      }
      case '[':
        return this.array(depth);
      case 'Z':
        return null;
      case 'T':
        return true;
      case 'F':
        return false;
      case 'S':
        return this.string();
      default:
        return this.scalar(type);
    }
  }
}
