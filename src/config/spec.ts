/** Declarative parameter groups: parsing, range checks and the string form stored in models. */
import { invalidModel, invalidParam, show } from '../errors.ts';
import { readDecimal } from './decimal.ts';
import { formatG, scientificF32 } from '../math/format.ts';
import { parseJson, type Json, type JsonObject } from '../io/json.ts';

/** Name in the API of this package. */
export const toCamel = (name: string): string => name.replace(/_([a-z])/g, (_, c: string) => c.toUpperCase());

/** Raw parameters keyed by their XGBoost name. */
export type Args = ReadonlyMap<string, unknown>;

interface Base {
  /** Other accepted names. */
  readonly alias?: readonly string[];
}
export interface NumberField extends Base {
  readonly kind: 'f32' | 'f64' | 'int';
  readonly def: number;
  readonly lo?: number;
  readonly hi?: number;
}
export interface BoolField extends Base {
  readonly kind: 'bool';
  readonly def: boolean;
}
export interface EnumField<V extends string = string> extends Base {
  readonly kind: 'enum';
  readonly def: V;
  readonly values: readonly V[];
}
export interface TextField extends Base {
  readonly kind: 'text';
  readonly def: string;
}
export interface FloatsField extends Base {
  readonly kind: 'f32s';
  readonly def: readonly number[];
}
/** List of small integers written as a tuple, `(1,0,-1)`. */
export interface IntsField extends Base {
  readonly kind: 'ints';
  readonly def: readonly number[];
}
/** Nested lists of feature indices, kept in the text form they were given in. */
export interface SetsField extends Base {
  readonly kind: 'sets';
  readonly def: string;
}
export type Field = NumberField | BoolField | EnumField | TextField | FloatsField | IntsField | SetsField;
export type Spec = Readonly<Record<string, Field>>;

type ValueOf<F> = F extends NumberField
  ? number
  : F extends BoolField
    ? boolean
    : F extends EnumField<infer V>
      ? V
      : F extends FloatsField | IntsField
        ? readonly number[]
        : string;
export type Values<S extends Spec> = { -readonly [K in keyof S]: ValueOf<S[K]> };

/** Integers beyond 2^53 that appear in saved configurations. */
const U64_MAX = '18446744073709551615';

let journal: (() => void)[] | null = null;

/** Runs a change that either succeeds or is undone by the steps passed to {@link onRollback}. */
export function allOrNothing<T>(change: () => T): T {
  const outer = journal;
  const steps: (() => void)[] = [];
  journal = steps;
  try {
    return change();
  } catch (e) {
    for (const undo of steps.reverse()) undo();
    throw e;
  } finally {
    journal = outer;
  }
}

/** Registers how to undo the change that follows. */
export function onRollback(undo: () => void): void {
  journal?.push(undo);
}

export class ParamGroup<S extends Spec> {
  readonly spec: S;
  readonly values: Values<S>;
  private readonly lookup = new Map<string, string>();

  constructor(spec: S) {
    this.spec = spec;
    const values: Record<string, unknown> = {};
    for (const [key, field] of Object.entries(spec)) {
      values[key] = field.def;
      this.lookup.set(key, key);
      for (const a of field.alias ?? []) this.lookup.set(a, key);
    }
    this.values = values as Values<S>;
  }

  /** Applies the parameters that belong to this group and returns the names it consumed. */
  update(args: Args): Set<string> {
    const saved = { ...this.values };
    onRollback(() => Object.assign(this.values, saved));
    const used = new Set<string>();
    for (const [name, raw] of args) {
      const key = this.lookup.get(name);
      if (key === undefined) continue;
      (this.values as Record<string, unknown>)[key] = parseField(name, this.spec[key]!, raw);
      used.add(name);
    }
    return used;
  }

  /** Back to the defaults. */
  reset(): void {
    const saved = { ...this.values };
    onRollback(() => Object.assign(this.values, saved));
    for (const [key, field] of Object.entries(this.spec)) (this.values as Record<string, unknown>)[key] = field.def;
  }

  toJson(): JsonObject {
    const out: JsonObject = {};
    for (const [key, field] of Object.entries(this.spec)) {
      const text = printField(field, (this.values as Record<string, unknown>)[key]);
      out[key] = text;
      for (const a of field.alias ?? []) out[a] = text;
    }
    return out;
  }

  fromJson(json: Json | undefined): void {
    if (json === undefined || json === null) return;
    if (typeof json !== 'object' || Array.isArray(json) || ArrayBuffer.isView(json)) {
      throw invalidModel('Expected an object of parameters.');
    }
    this.update(new Map(Object.entries(json)));
  }
}

function parseNumber(name: string, raw: unknown, kind: 'f32' | 'f64'): number {
  const v = typeof raw === 'bigint' ? String(raw) : raw;
  const number = typeof v === 'number' || typeof v === 'string' ? readDecimal(v, kind) : NaN;
  if (Number.isNaN(number)) throw invalidParam(`\`${toCamel(name)}\` expects a number, received ${show(raw)}.`);
  return number;
}

function parseField(name: string, field: Field, raw: unknown): unknown {
  switch (field.kind) {
    case 'f32':
    case 'f64':
    case 'int': {
      const v = parseNumber(name, raw, field.kind === 'f32' ? 'f32' : 'f64');
      if (field.kind === 'int' && !Number.isInteger(v)) {
        throw invalidParam(`\`${toCamel(name)}\` expects an integer, received ${show(raw)}.`);
      }
      const { lo = -Infinity, hi = Infinity } = field;
      if (v < lo || v > hi) {
        const range = hi === Infinity ? `at least ${lo}` : lo === -Infinity ? `at most ${hi}` : `between ${lo} and ${hi}`;
        throw invalidParam(`\`${toCamel(name)}\` must be ${range}, received ${show(raw)}.`);
      }
      return v;
    }
    case 'bool': {
      if (typeof raw === 'boolean') return raw;
      const text = String(raw).toLowerCase();
      if (text === 'true' || text === '1') return true;
      if (text === 'false' || text === '0') return false;
      throw invalidParam(`\`${toCamel(name)}\` expects a boolean, received ${show(raw)}.`);
    }
    case 'enum': {
      const text = String(raw);
      if (!field.values.includes(text)) {
        throw invalidParam(`\`${toCamel(name)}\` must be one of ${field.values.map((v) => `"${v}"`).join(', ')}, received ${show(raw)}.`);
      }
      return text;
    }
    case 'f32s':
      return parseFloats(name, raw);
    case 'ints': {
      const v = parseFloats(name, raw);
      if (!v.every((x) => Number.isInteger(x))) {
        throw invalidParam(`\`${toCamel(name)}\` expects a list of integers, received ${show(raw)}.`);
      }
      return v;
    }
    case 'sets': {
      const text = typeof raw === 'string' ? raw : Array.isArray(raw) ? JSON.stringify(raw) : show(raw);
      parseSets(name, text);
      return text;
    }
    case 'text':
      if (typeof raw !== 'string') throw invalidParam(`\`${toCamel(name)}\` expects a string, received ${show(raw)}.`);
      return raw;
  }
}

/** Accepts a number, an array, or text such as `[0.1, 0.9]` and `(0.1, 0.9)`. */
export function parseFloats(name: string, raw: unknown): number[] {
  let v: unknown = raw;
  if (typeof raw === 'string') {
    const text = raw.trim().replace(/^\(/, '[').replace(/,?\s*\)$/, ']');
    try {
      v = parseJson(text);
    } catch (cause) {
      throw invalidParam(`\`${toCamel(name)}\` expects a list of numbers, received ${show(raw)}.`);
    }
  }
  if (typeof v === 'number') return [Math.fround(v)];
  if (Array.isArray(v) || ArrayBuffer.isView(v)) {
    return Array.from(v as ArrayLike<unknown>, (x) => {
      if (typeof x !== 'number' || Number.isNaN(x)) {
        throw invalidParam(`\`${toCamel(name)}\` expects a list of numbers, received ${show(raw)}.`);
      }
      return Math.fround(x);
    });
  }
  throw invalidParam(`\`${toCamel(name)}\` expects a number or a list of numbers, received ${show(raw)}.`);
}

/** Reads groups of feature indices such as `[[0, 1], [2, 3]]`. */
export function parseSets(name: string, source: string): number[][] {
  if (source.trim() === '') return [];
  let v: unknown;
  try {
    v = parseJson(source.replace(/\(/g, '[').replace(/,?\s*\)/g, ']'));
  } catch {
    v = null;
  }
  const ok = Array.isArray(v) && v.every((g) => Array.isArray(g) && g.every((i) => Number.isInteger(i) && i >= 0));
  if (!ok) throw invalidParam(`\`${toCamel(name)}\` expects groups of feature indices such as [[0, 1], [2, 3]], received ${source}.`);
  return v as number[][];
}

export function printFloats(v: readonly number[]): string {
  return `[${v.map(scientificF32).join(',')}]`;
}

function printField(field: Field, v: unknown): string {
  switch (field.kind) {
    case 'f32':
      return formatG(v as number, 9);
    case 'f64':
      return formatG(v as number, 17);
    case 'int':
      return (v as number) >= 18446744073709551615 ? U64_MAX : String(v);
    case 'bool':
      return v ? '1' : '0';
    case 'f32s':
      return printFloats(v as readonly number[]);
    case 'ints': {
      const list = v as readonly number[];
      return `(${list.join(',')}${list.length === 1 ? ',' : ''})`;
    }
    default:
      return String(v);
  }
}
