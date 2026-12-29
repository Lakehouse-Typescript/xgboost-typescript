/** Names of the categories behind the integer codes of categorical columns. */
import { XGBoostError, invalidModel } from '../errors.ts';
import { decodeUtf8, isObject, member, numbers, optional, type Json, type JsonObject } from '../io/json.ts';

/** Type tags of integer categories in saved models. */
const INTEGER_TYPES: Record<number, string> = {
  9: 'int8',
  10: 'uint8',
  11: 'int16',
  12: 'uint16',
  13: 'int32',
  14: 'uint32',
  15: 'int64',
  16: 'uint64',
};
const INT64 = 15;

/** Values of one column: names, integers with their type tag, or null for other columns. */
export type CategoryColumn =
  | { readonly kind: 'text'; readonly values: readonly string[] }
  | { readonly kind: 'integer'; readonly values: readonly number[]; readonly type: number }
  | null;

const encoder = new TextEncoder();

function compareBytes(a: Uint8Array, b: Uint8Array): number {
  const n = Math.min(a.length, b.length);
  for (let i = 0; i < n; ++i) if (a[i] !== b[i]) return a[i]! - b[i]!;
  return a.length - b.length;
}

/** Positions of the values in ascending order, strings by their UTF-8 bytes. */
function sortedPositions(c: CategoryColumn): number[] {
  if (c === null) return [];
  const idx = c.values.map((_, i) => i);
  if (c.kind === 'integer') return idx.sort((a, b) => c.values[a]! - c.values[b]!);
  const bytes = c.values.map((v) => encoder.encode(v));
  return idx.sort((a, b) => compareBytes(bytes[a]!, bytes[b]!));
}

function size(c: CategoryColumn): number {
  return c === null ? 0 : c.values.length;
}

export class Categories {
  readonly columns: readonly CategoryColumn[];
  /** Total number of categories over all columns. */
  readonly total: number;
  /** Names of the columns for messages. */
  private readonly names: readonly string[];
  /** Categories that a model does not know are missing values to it. */
  private readonly lenient: boolean;
  /** Codes by category for the columns that needed them so far. */
  private readonly codes: (ReadonlyMap<string | number, number> | undefined)[] = [];

  constructor(columns: readonly CategoryColumn[], names: readonly string[] = [], lenient = false) {
    this.columns = columns;
    this.names = names;
    this.lenient = lenient;
    this.total = columns.reduce((n, c) => n + size(c), 0);
  }

  static readonly none = new Categories([]);

  /** Builds categories from the distinct values of every column. */
  static from(columns: readonly (readonly string[] | readonly number[] | null)[], names: readonly string[], lenient: boolean): Categories {
    return new Categories(
      columns.map((v) => {
        if (v === null) return null;
        return typeof v[0] !== 'number'
          ? { kind: 'text', values: v as readonly string[] }
          : { kind: 'integer', values: v as readonly number[], type: INT64 };
      }),
      names,
      lenient,
    );
  }

  /** The categories of every column in the order of their codes, null when no column has any. */
  list(): (readonly (string | number)[] | null)[] | null {
    return this.columns.length === 0 ? null : this.columns.map((c) => (c === null ? null : c.values.slice()));
  }

  /**
   * Code in `this` for every code in `other`, per column, or NaN for a missing value. Returns null when
   * both use the same codes.
   */
  mappingFrom(other: Categories): (Float32Array | null)[] | null {
    if (other.columns.length !== this.columns.length) {
      throw new XGBoostError(
        'ERR_FEATURE_MISMATCH',
        `The model has categories for ${this.columns.length} columns, the data for ${other.columns.length}.`,
      );
    }
    let identity = true;
    const maps = this.columns.map((own, f) => {
      const theirs = other.columns[f]!;
      const name = JSON.stringify(other.names[f] ?? `f${f}`);
      if (size(own) + size(theirs) === 0 || (theirs !== null && size(theirs) === 0)) return null;
      if (own === null || theirs === null || (size(own) > 0 && own.kind !== theirs.kind)) {
        throw new XGBoostError(
          'ERR_FEATURE_MISMATCH',
          `The feature ${name} has ${describe(theirs)} in the data and ${describe(own)} in the model.`,
        );
      }
      const lookup = (this.codes[f] ??= new Map((own.values as readonly (string | number)[]).map((v, i) => [v, i])));
      return Float32Array.from(theirs.values as readonly (string | number)[], (v, i) => {
        const code = lookup.get(v) ?? NaN;
        if (code !== code && !other.lenient) {
          throw new XGBoostError(
            'ERR_FEATURE_MISMATCH',
            `The feature ${name} contains the category ${JSON.stringify(v)}, which is absent from the training data. Set \`unknownCategories: 'missing'\` to read new categories as missing values, for a \`DMatrix\` in its own options.`,
          );
        }
        if (code !== i) identity = false;
        return code;
      });
    });
    return identity ? null : maps;
  }

  save(): JsonObject {
    const enc = this.columns.map((c): JsonObject => {
      if (c === null) return { offsets: new Int32Array(0), utf8_bytes: new Uint8Array(0) };
      if (c.kind === 'integer') return { type: c.type, values: saveIntegers(c.values, c.type) };
      const names = c.values.map((v) => encoder.encode(v));
      const offsets = new Int32Array(names.length + 1);
      names.forEach((b, i) => (offsets[i + 1] = offsets[i]! + b.length));
      const bytes = new Uint8Array(offsets[names.length]!);
      names.forEach((b, i) => bytes.set(b, offsets[i]!));
      return { offsets, utf8_bytes: bytes };
    });
    const segments = new Int32Array(this.columns.length === 0 ? 0 : this.columns.length + 1);
    this.columns.forEach((c, i) => (segments[i + 1] = segments[i]! + size(c)));
    return { enc, feature_segments: segments, sorted_idx: Int32Array.from(this.columns.flatMap(sortedPositions)) };
  }

  static load(json: Json | undefined): Categories {
    if (json === undefined || json === null) return Categories.none;
    const enc = member(json, 'enc');
    if (!Array.isArray(enc)) throw invalidModel('Expected `enc` to be an array.');
    return new Categories(Array.from(enc, loadColumn));
  }
}

function describe(c: CategoryColumn): string {
  return c === null ? 'no categories' : `${c.kind === 'text' ? 'string' : 'integer'} categories`;
}

function saveIntegers(v: readonly number[], type: number): Json {
  switch (type) {
    case 9:
      return Int8Array.from(v);
    case 10:
      return Uint8Array.from(v);
    case 11:
    case 12:
      return Int16Array.from(v);
    case 13:
    case 14:
      return Int32Array.from(v);
    default:
      return BigInt64Array.from(v, BigInt);
  }
}

function loadColumn(json: Json): CategoryColumn {
  if (!isObject(json)) throw invalidModel('Expected categories to be stored as objects.');
  if (optional(json, 'offsets') !== undefined) {
    const offsets = numbers(json['offsets'], 'offsets');
    const raw = numbers(optional(json, 'utf8_bytes') ?? member(json, 'values'), 'utf8_bytes');
    const bytes = Uint8Array.from(raw, (v) => {
      if (!Number.isInteger(v) || v < -128 || v > 255) throw invalidModel('Expected bytes in the text category list.');
      return v & 255;
    });
    if (offsets.length === 0 && bytes.length === 0) return null;
    if (offsets[0] !== 0 || offsets[offsets.length - 1] !== bytes.length) {
      throw invalidModel('Text category offsets must span the category bytes.');
    }
    const values: string[] = [];
    for (let i = 0; i + 1 < offsets.length; ++i) {
      const start = offsets[i]!;
      const end = offsets[i + 1]!;
      if (!Number.isInteger(end) || end < start || end > bytes.length) throw invalidModel('Invalid text category offsets.');
      values.push(decodeUtf8(bytes.subarray(start, end)));
    }
    if (new Set(values).size !== values.length) throw invalidModel('Expected unique text categories.');
    return { kind: 'text', values };
  }
  const type = Number(member(json, 'type'));
  if (INTEGER_TYPES[type] === undefined) throw invalidModel(`Unknown category type ${type}.`);
  // Unsigned categories are stored with the bits of the signed type of the same width.
  const wrap = type === 12 ? 65536 : type === 14 ? 4294967296 : 0;
  const values = Array.from(numbers(member(json, 'values'), 'values'), (v) => {
    // Negative uint64 storage represents a value at or above 2^63.
    if (!Number.isSafeInteger(v) || (type === 16 && v < 0)) {
      throw invalidModel(`Category IDs of type ${INTEGER_TYPES[type]} must be JavaScript safe integers. Use string categories for wider IDs.`);
    }
    return v < 0 ? v + wrap : v;
  });
  if (new Set(values).size !== values.length) throw invalidModel('Expected unique integer categories.');
  return values.length === 0 ? null : { kind: 'integer', values, type };
}
